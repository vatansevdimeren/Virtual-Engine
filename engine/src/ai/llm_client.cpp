#include "geai/llm.hpp"

#include "geai/json.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <thread>
#include <tuple>

namespace geai::ai {

namespace {

constexpr usize kMaxAnswerBytes = 32u * 1024u * 1024u;
constexpr usize kMaxErrorText = 500u;
constexpr const char* kAnthropicVersion = "2026-10-21";
constexpr const char* kFallbackBeta = "server-side-fallback-2026-07-01";

struct ProviderInfo {
    Provider provider;
    const char* name;
    const char* base_url;
    const char* key_variable;
    const char* default_model;  // "" = the user has to choose one
};

constexpr ProviderInfo kProviders[] = {
    {Provider::Anthropic, "anthropic", "https://api.anthropic.com", "ANTHROPIC_API_KEY", "claude-opus-5-6"},
    {Provider::OpenAI, "openai", "https://api.openai.com", "OPENAI_API_KEY", ""},
    {Provider::Gemini, "gemini", "https://generativelanguage.googleapis.com", "GEMINI_API_KEY", ""},
    {Provider::Compatible, "ollama", "http://localhost:11434", "", ""},
};

const ProviderInfo& info(Provider provider) noexcept {
    return kProviders[static_cast<usize>(provider)];
}

bool starts_with(std::string_view text, std::string_view prefix) noexcept {
    return text.substr(0, prefix.size()) == prefix;
}

bool starts_with_ci(std::string_view text, std::string_view prefix) noexcept {
    if (text.size() < prefix.size()) {
        return false;
    }
    for (usize i = 0; i < prefix.size(); ++i) {
        char a = text[i];
        char b = prefix[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) {
            return false;
        }
    }
    return true;
}

// Claude models of generation 5 take the effort parameter and long outputs.
bool is_claude_5(std::string_view model) noexcept {
    for (const char* prefix : {"claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "claude-fable-5", "claude-mythos-5"}) {
        if (starts_with(model, prefix)) {
            return true;
        }
    }
    return false;
}

// Models for which the API itself can hand a declined request to another Claude model.
bool has_server_fallback(std::string_view model) noexcept {
    for (const char* prefix : {"claude-opus-5", "claude-fable-5", "claude-sonnet-5-5", "claude-sonnet-5-6"}) {
        if (starts_with(model, prefix)) {
            return true;
        }
    }
    return false;
}

bool is_loopback(std::string_view url) noexcept {
    for (const char* prefix : {"http://localhost", "http://127.0.0.1", "http://[::1]"}) {
        if (starts_with_ci(url, prefix)) {
            // Only a port may follow: in "http://localhost:80@example.com" the host is example.com.
            std::string_view rest = url.substr(std::string_view(prefix).size());
            if (!rest.empty() && rest[0] == ':') {
                rest.remove_prefix(1u);
                while (!rest.empty() && rest[0] >= '0' && rest[0] <= '9') {
                    rest.remove_prefix(1u);
                }
            }
            return rest.empty() || rest[0] == '/';
        }
    }
    return false;
}

json::Value text_object(std::string_view key, std::string text) {
    json::Value v = json::Value::make_object();
    v.set(key, json::Value::make_string(std::move(text)));
    return v;
}

json::Value string_value(std::string_view text) {
    return json::Value::make_string(std::string(text));
}

json::Value chat_message(const char* role, const std::string& content) {
    json::Value m = json::Value::make_object();
    m.set("role", string_value(role));
    m.set("content", string_value(content));
    return m;
}

// Not shortened: that has to wait until the key has been removed, see tidy().
std::string error_message(std::string_view body) {
    json::Value doc;
    json::ParseError parse_error;
    if (json::parse(body, doc, parse_error)) {
        const json::Value* root = &doc;
        if (doc.is_array() && doc.size() > 0u) {
            root = &doc[0];
        }
        if (const json::Value* e = root->find("error")) {
            const std::string_view message = e->is_string() ? std::string_view(e->as_string()) : e->string_at("message");
            if (!message.empty()) {
                return std::string(message);
            }
        }
    }
    return std::string(body);
}

LlmResult failure(LlmResult::Status status, std::string message) {
    LlmResult r{};
    r.status = status;
    r.error = std::move(message);
    return r;
}

u64 count_of(const json::Value* obj, std::string_view key) noexcept {
    const json::Value* v = obj != nullptr ? obj->find(key) : nullptr;
    const f64 n = v != nullptr ? v->as_number() : 0.0;
    return n > 0.0 && n < 1e15 ? static_cast<u64>(n) : 0u;
}

// Collects the answer from the provider's stream events, or from one complete response object.
class AnswerReader {
public:
    explicit AnswerReader(Provider provider) : provider_(provider) {}

    // Returns false once nothing more is needed.
    bool event(std::string_view data) {
        if (data == "[DONE]") {
            finished_ = true;
            return false;
        }
        json::Value v;
        json::ParseError parse_error;
        if (!json::parse(data, v, parse_error) || !v.is_object()) {
            bad_event_ = !at_end_;  // The last event may have been cut off with the connection
            return false;
        }
        if (const json::Value* e = v.find("error"); e != nullptr && !e->is_null()) {
            stream_error_ = error_message(data);
            stream_error_type_ = std::string(e->string_at("type"));
            return false;
        }
        switch (provider_) {
            case Provider::Anthropic: anthropic(v); break;
            case Provider::Gemini: gemini(v); break;
            case Provider::OpenAI:
            case Provider::Compatible:
            default: openai(v); break;
        }
        too_long_ = text_.size() > kMaxAnswerBytes;
        return !finished_ && !too_long_;
    }

    void set_at_end() noexcept { at_end_ = true; }

    usize characters() const noexcept { return text_.size(); }

    LlmResult result() {
        LlmResult r{};
        r.model = std::move(model_);
        r.input_tokens = input_tokens_;
        r.output_tokens = output_tokens_;
        if (too_long_) {
            r.status = LlmResult::Status::BadResponse;
            r.error = "response is too long";
            return r;
        }
        if (!stream_error_.empty() || !stream_error_type_.empty()) {
            r.status = status_of_error(stream_error_type_);
            r.error = "service reported an error: " + stream_error_;
        } else if (bad_event_) {
            r.status = LlmResult::Status::BadResponse;
            r.error = "could not read service response";
        } else if (stop_ == "refusal" || stop_ == "content_filter" || stop_ == "SAFETY" || stop_ == "PROHIBITED_CONTENT" ||
                   stop_ == "BLOCKLIST" || stop_ == "RECITATION") {
            r.status = LlmResult::Status::Refused;
            r.error = "model refused this request (" + stop_ + ")";
        } else if (stop_ == "max_tokens" || stop_ == "length" || stop_ == "MAX_TOKENS" ||
                   stop_ == "model_context_window_exceeded") {
            r.status = LlmResult::Status::Truncated;
            r.error = "response was truncated at the length limit";
        } else if (!finished_ && stop_.empty()) {
            r.status = LlmResult::Status::Network;
            r.error = "response was cut off mid-stream";
        } else if (text_.empty()) {
            r.status = LlmResult::Status::BadResponse;
            r.error = "model returned an empty response";
        } else {
            r.status = LlmResult::Status::Ok;
        }
        r.text = std::move(text_);
        return r;
    }

private:
    static LlmResult::Status status_of_error(std::string_view type) noexcept {
        using S = LlmResult::Status;
        if (type == "rate_limit_error") {
            return S::RateLimited;
        }
        if (type == "invalid_request_error" || type == "request_too_large") {
            return S::BadRequest;
        }
        if (type == "authentication_error" || type == "permission_error" || type == "billing_error") {
            return S::Auth;
        }
        return type == "not_found_error" ? S::NotFound : S::ServerError;
    }

    void anthropic(const json::Value& v) {
        const std::string_view type = v.string_at("type");
        if (type == "message_start") {
            if (const json::Value* m = v.find("message")) {
                model_ = std::string(m->string_at("model"));
                const json::Value* usage = m->find("usage");
                input_tokens_ = count_of(usage, "input_tokens") + count_of(usage, "cache_read_input_tokens") +
                                count_of(usage, "cache_creation_input_tokens");
            }
        } else if (type == "content_block_delta") {
            if (const json::Value* d = v.find("delta"); d != nullptr && d->string_at("type") == "text_delta") {
                text_ += d->string_at("text");
            }
        } else if (type == "message_delta") {
            if (const json::Value* d = v.find("delta"); d != nullptr && !d->string_at("stop_reason").empty()) {
                stop_ = std::string(d->string_at("stop_reason"));
            }
            output_tokens_ = std::max(output_tokens_, count_of(v.find("usage"), "output_tokens"));
        } else if (type == "message_stop") {
            finished_ = true;
        } else if (type == "message") {  // Not streamed
            model_ = std::string(v.string_at("model"));
            stop_ = std::string(v.string_at("stop_reason"));
            if (const json::Value* content = v.find("content")) {
                for (const json::Value& block : content->items()) {
                    text_ += block.string_at("type") == "text" ? block.string_at("text") : std::string_view{};
                }
            }
            input_tokens_ = count_of(v.find("usage"), "input_tokens");
            output_tokens_ = count_of(v.find("usage"), "output_tokens");
        }
    }

    void openai(const json::Value& v) {
        if (!v.string_at("model").empty()) {
            model_ = std::string(v.string_at("model"));
        }
        if (const json::Value* usage = v.find("usage"); usage != nullptr && usage->is_object()) {
            input_tokens_ = count_of(usage, "prompt_tokens");
            output_tokens_ = count_of(usage, "completion_tokens");
        }
        const json::Value* choices = v.find("choices");
        if (choices == nullptr || choices->size() == 0u) {
            return;
        }
        const json::Value& choice = (*choices)[0];
        for (const char* key : {"delta", "message"}) {
            if (const json::Value* m = choice.find(key)) {
                text_ += m->string_at("content");
                if (!m->string_at("refusal").empty()) {
                    stop_ = "refusal";
                }
            }
        }
        if (!choice.string_at("finish_reason").empty() && stop_ != "refusal") {
            stop_ = std::string(choice.string_at("finish_reason"));
        }
    }

    void gemini(const json::Value& v) {
        if (!v.string_at("modelVersion").empty()) {
            model_ = std::string(v.string_at("modelVersion"));
        }
        if (const json::Value* usage = v.find("usageMetadata")) {
            input_tokens_ = count_of(usage, "promptTokenCount");
            output_tokens_ = count_of(usage, "candidatesTokenCount") + count_of(usage, "thoughtsTokenCount");
        }
        if (const json::Value* feedback = v.find("promptFeedback"); feedback != nullptr && !feedback->string_at("blockReason").empty()) {
            stop_ = "SAFETY";
        }
        const json::Value* candidates = v.find("candidates");
        if (candidates == nullptr || candidates->size() == 0u) {
            return;
        }
        const json::Value& candidate = (*candidates)[0];
        if (const json::Value* content = candidate.find("content")) {
            if (const json::Value* parts = content->find("parts")) {
                for (const json::Value& part : parts->items()) {
                    const json::Value* thought = part.find("thought");
                    if (thought == nullptr || !thought->as_bool()) {
                        text_ += part.string_at("text");
                    }
                }
            }
        }
        if (!candidate.string_at("finishReason").empty()) {
            stop_ = std::string(candidate.string_at("finishReason"));
        }
    }

    Provider provider_;
    std::string text_;
    std::string stop_;
    std::string model_;
    std::string stream_error_;
    std::string stream_error_type_;
    u64 input_tokens_ = 0u;
    u64 output_tokens_ = 0u;
    bool finished_ = false;
    bool bad_event_ = false;
    bool too_long_ = false;
    bool at_end_ = false;
};

u32 parse_retry_after(std::string_view text) noexcept {
    f64 seconds = 0.0;
    const auto res = std::from_chars(text.data(), text.data() + text.size(), seconds);
    if (res.ec != std::errc{} || !(seconds > 0.0)) {
        return 0u;  // Missing, or a date: use the normal delay
    }
    return static_cast<u32>(std::min(seconds, 120.0) * 1000.0);
}

// Returns false if cancelled.
bool sleep_for(u32 milliseconds, const CancelToken& cancel) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(milliseconds);
    while (std::chrono::steady_clock::now() < until) {
        if (cancel.is_cancelled()) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return !cancel.is_cancelled();
}

}  // namespace

// ============================================================================
// Configuration
// ============================================================================

const char* provider_name(Provider provider) noexcept {
    return info(provider).name;
}

bool parse_provider(std::string_view name, Provider& out) noexcept {
    for (const ProviderInfo& p : kProviders) {
        if (name == p.name) {
            out = p.provider;
            return true;
        }
    }
    if (name == "compatible" || name == "local") {
        out = Provider::Compatible;
        return true;
    }
    if (name == "google") {
        out = Provider::Gemini;
        return true;
    }
    return false;
}

bool resolve_config(const ConfigOverrides& overrides, std::string_view file_text, const EnvironmentLookup& env,
                    LlmConfig& out, std::string& error) {
    json::Value file = json::Value::make_object();
    if (!file_text.empty()) {
        if (starts_with(file_text, "\xEF\xBB\xBF")) {
            file_text.remove_prefix(3u);  // Notepad may add a byte order mark
        }
        json::ParseError parse_error;
        if (!json::parse(file_text, file, parse_error) || !file.is_object()) {
            error = parse_error.line == 0u ? std::string("geai.config.json must be a JSON object: {\"provider\": ...}")
                                           : "could not parse geai.config.json at line " + std::to_string(parse_error.line) +
                                                 ": syntax error, trailing comma, or missing quote";
            return false;
        }
        for (const std::string& key : file.keys()) {
            const bool known = key == "provider" || key == "model" || key == "base_url" || key == "api_key" ||
                               key == "effort" || key == "max_output_tokens" || key == "idle_timeout_seconds";
            if (!known) {
                error = "unknown setting in geai.config.json: \"" + key + "\"";
                return false;
            }
        }
    }
    if (!file.string_at("api_key").empty() && file.string_at("provider").empty()) {
        error = "geai.config.json sets \"api_key\" without \"provider\"; specify which provider the key belongs to: "
                "anthropic, openai, gemini, or ollama";
        return false;
    }
    bool use_environment = true;  // GEAI_MODEL, GEAI_BASE_URL and GEAI_API_KEY
    const auto pick = [&](const std::string& override_value, const char* variable, const char* key) {
        if (!override_value.empty()) {
            return override_value;
        }
        std::string value = use_environment ? env(variable) : std::string();
        return !value.empty() ? value : std::string(file.string_at(key));
    };
    // "http://host/v1" is what other tools ask for; the paths used here contain the version.
    const auto tidy_url = [](std::string url) {
        // Upper and lower case mean the same up to the end of the host.
        const usize scheme = url.find("://");
        const usize host_end = scheme == std::string::npos ? 0u : std::min(url.find_first_of("/?#", scheme + 3u), url.size());
        for (usize i = 0; i < host_end; ++i) {
            url[i] = url[i] >= 'A' && url[i] <= 'Z' ? static_cast<char>(url[i] - 'A' + 'a') : url[i];
        }
        while (!url.empty() && url.back() == '/') {
            url.pop_back();
        }
        for (const std::string_view suffix : {std::string_view("/v1"), std::string_view("/v1beta")}) {
            if (url.size() > suffix.size() && std::string_view(url).substr(url.size() - suffix.size()) == suffix) {
                url.resize(url.size() - suffix.size());
            }
        }
        return url;
    };

    LlmConfig c{};
    const std::string provider = pick(overrides.provider, "GEAI_PROVIDER", "provider");
    if (!provider.empty()) {
        if (!parse_provider(provider, c.provider)) {
            error = "unknown provider \"" + provider + "\"; valid providers: anthropic, openai, gemini, ollama";
            return false;
        }
    } else {
        c.provider = Provider::Compatible;
        c.is_fallback = true;
        for (const ProviderInfo& p : kProviders) {
            if (p.key_variable[0] != '\0' && !env(p.key_variable).empty()) {
                c.provider = p.provider;
                c.is_fallback = false;
                break;
            }
        }
    }
    const ProviderInfo& defaults = info(c.provider);
    Provider env_provider = c.provider;
    const std::string raw_env_provider = env("GEAI_PROVIDER");
    if (!raw_env_provider.empty()) {
        use_environment = parse_provider(raw_env_provider, env_provider) && env_provider == c.provider;
    }
    // The file's model, address and key belong to the file's provider. If another one was chosen on
    // the command line they must not be mixed, above all not the key.
    Provider file_provider = c.provider;
    if (!file.string_at("provider").empty() && !parse_provider(file.string_at("provider"), file_provider)) {
        error = "unknown provider in geai.config.json: \"" + std::string(file.string_at("provider")) +
                "\"; valid providers: anthropic, openai, gemini, ollama";
        return false;
    }
    if (file_provider != c.provider) {
        for (const char* key : {"model", "base_url", "api_key"}) {
            file.erase(key);
        }
    }

    c.model = pick(overrides.model, "GEAI_MODEL", "model");
    if (c.model.empty()) {
        c.model = defaults.default_model;
    }
    c.base_url = pick(overrides.base_url, "GEAI_BASE_URL", "base_url");
    if (c.base_url.empty()) {
        c.base_url = defaults.base_url;
    }
    c.base_url = tidy_url(std::move(c.base_url));
    c.is_fallback = c.is_fallback && c.base_url == defaults.base_url;
    const std::string file_url = tidy_url(std::string(file.string_at("base_url")));
    const bool url_from_file = !file_url.empty() && overrides.base_url.empty() &&
                               (!use_environment || env("GEAI_BASE_URL").empty());

    c.api_key = use_environment ? env("GEAI_API_KEY") : std::string();
    c.key_source = "GEAI_API_KEY";
    bool key_from_file = false;
    if (c.api_key.empty()) {
        // "ollama" can be any server, so there the file's key belongs to the file's address.
        const bool same_server = c.provider != Provider::Compatible ||
                                 c.base_url == (file_url.empty() ? std::string(defaults.base_url) : file_url);
        c.api_key = same_server ? std::string(file.string_at("api_key")) : std::string();
        c.key_source = "geai.config.json";
        key_from_file = !c.api_key.empty();
    }
    if (c.api_key.empty() && defaults.key_variable[0] != '\0') {
        c.api_key = env(defaults.key_variable);
        c.key_source = defaults.key_variable;
    }
    if (!c.api_key.empty() && !key_from_file && url_from_file && c.base_url != defaults.base_url &&
        !is_loopback(c.base_url)) {
        error = "geai.config.json sends requests to \"" + c.base_url + "\", but the key comes from " + c.key_source +
                "; to use both together, pass the URL via --base-url or GEAI_BASE_URL, or put the key in geai.config.json";
        return false;
    }
    if (c.api_key.empty()) {
        c.key_source.clear();
    }
    if (!file.string_at("effort").empty()) {
        c.effort = std::string(file.string_at("effort"));
    }
    for (const auto& [key, target, most] : {std::tuple<const char*, u32*, f64>{"max_output_tokens", &c.max_output_tokens, 1e6},
                                            std::tuple<const char*, u32*, f64>{"idle_timeout_seconds", &c.idle_timeout_seconds, 86400.0}}) {
        if (const json::Value* v = file.find(key)) {
            const f64 n = v->as_number(-1.0);
            if (!(n >= 1.0 && n <= most)) {
                error = "setting \"" + std::string(key) + "\" in geai.config.json must be a positive number";
                return false;
            }
            *target = static_cast<u32>(n);
        }
    }
    out = std::move(c);
    return true;
}

// ============================================================================
// Requests
// ============================================================================

std::string build_request_body(const LlmConfig& config, const LlmRequest& request) {
    json::Value body = json::Value::make_object();
    const auto number = [](u32 n) { return json::Value::make_number(static_cast<f64>(n)); };
    switch (config.provider) {
        case Provider::Anthropic: {
            const bool modern = is_claude_5(config.model);
            body.set("model", string_value(config.model));
            body.set("max_tokens", number(config.max_output_tokens != 0u ? config.max_output_tokens : (modern ? 64000u : 32000u)));
            body.set("stream", json::Value::make_bool(true));
            if (modern) {
                body.set("output_config", text_object("effort", config.effort));
            }
            if (has_server_fallback(config.model)) {
                body.set("fallbacks", string_value("default"));
            }
            json::Value block = json::Value::make_object();
            block.set("type", string_value("text"));
            block.set("text", string_value(request.system));
            block.set("cache_control", text_object("type", "ephemeral"));
            json::Value system = json::Value::make_array();
            system.push_back(std::move(block));
            body.set("system", std::move(system));
            json::Value messages = json::Value::make_array();
            messages.push_back(chat_message("user", request.user));
            body.set("messages", std::move(messages));
            break;
        }
        case Provider::Gemini: {
            const auto content = [](const std::string& text) {
                json::Value parts = json::Value::make_array();
                parts.push_back(text_object("text", text));
                json::Value v = json::Value::make_object();
                v.set("parts", std::move(parts));
                return v;
            };
            if (!request.system.empty()) {
                body.set("systemInstruction", content(request.system));
            }
            json::Value user = content(request.user);
            user.set("role", string_value("user"));
            json::Value contents = json::Value::make_array();
            contents.push_back(std::move(user));
            body.set("contents", std::move(contents));
            json::Value generation = json::Value::make_object();
            if (config.max_output_tokens != 0u) {
                generation.set("maxOutputTokens", number(config.max_output_tokens));
            }
            if (request.json) {
                generation.set("responseMimeType", string_value("application/json"));
            }
            if (generation.size() > 0u) {
                body.set("generationConfig", std::move(generation));
            }
            break;
        }
        case Provider::OpenAI:
        case Provider::Compatible:
        default: {
            body.set("model", string_value(config.model));
            body.set("stream", json::Value::make_bool(true));
            if (config.max_output_tokens != 0u) {
                body.set(config.provider == Provider::OpenAI ? "max_completion_tokens" : "max_tokens",
                         number(config.max_output_tokens));
            }
            if (request.json) {
                body.set("response_format", text_object("type", "json_object"));
            }
            json::Value messages = json::Value::make_array();
            messages.push_back(chat_message("system", request.system));
            messages.push_back(chat_message("user", request.user));
            body.set("messages", std::move(messages));
            break;
        }
    }
    return json::dump(body);
}

// ============================================================================
// SSE
// ============================================================================

bool SseParser::line(std::string_view text, const std::function<bool(std::string_view)>& on_event) {
    if (!text.empty() && text.back() == '\r') {
        text.remove_suffix(1u);
    }
    if (text.empty()) {
        if (!has_data_) {
            return true;
        }
        const std::string data = std::move(data_);
        data_.clear();
        has_data_ = false;
        return on_event(data);
    }
    if (starts_with(text, "data:")) {
        text.remove_prefix(5u);
        if (!text.empty() && text[0] == ' ') {
            text.remove_prefix(1u);
        }
        if (has_data_) {
            data_.push_back('\n');
        }
        data_.append(text);
        has_data_ = true;
    }
    return true;  // Comments and other fields are not needed
}

bool SseParser::feed(std::string_view bytes, const std::function<bool(std::string_view)>& on_event) {
    const usize searched = buffer_.size();  // What was there before contains no line end
    buffer_.append(bytes);
    usize start = 0u;
    bool go_on = true;
    for (usize end = buffer_.find('\n', searched); go_on && end != std::string::npos; end = buffer_.find('\n', start)) {
        go_on = line(std::string_view(buffer_).substr(start, end - start), on_event);
        start = end + 1u;
    }
    buffer_.erase(0, start);
    overflowed_ = buffer_.size() + data_.size() > kMaxAnswerBytes;
    return go_on && !overflowed_;
}

bool SseParser::finish(const std::function<bool(std::string_view)>& on_event) {
    const std::string rest = std::move(buffer_);
    buffer_.clear();
    return line(rest, on_event) && line({}, on_event);
}

// ============================================================================
// Client
// ============================================================================

LlmClient::LlmClient(LlmConfig config, std::unique_ptr<HttpTransport> transport)
    : config_(std::move(config)), transport_(std::move(transport)) {}

std::string LlmClient::tidy(std::string text) const {
    constexpr std::string_view kReplacement = "[key]";
    const std::string& key = config_.api_key;
    if (!key.empty()) {
        for (usize at = text.find(key); at != std::string::npos; at = text.find(key, at + kReplacement.size())) {
            text.replace(at, key.size(), kReplacement);
        }
        // The text may have been cut off in the middle of the key.
        if (key.size() >= 4u) {
            for (usize n = std::min(key.size() - 1u, text.size()); n >= 4u; --n) {
                if (text.compare(text.size() - n, n, key, 0, n) == 0) {
                    text.replace(text.size() - n, n, kReplacement);
                    break;
                }
            }
        }
    }
    if (text.size() > kMaxErrorText) {
        usize end = kMaxErrorText;
        while (end > 0u && (static_cast<unsigned char>(text[end]) & 0xC0u) == 0x80u) {
            --end;  // Not in the middle of a character
        }
        text.resize(end);
        text += "...";
    }
    return text;
}

LlmResult check_config(const LlmConfig& config) {
    using S = LlmResult::Status;
    const ProviderInfo& p = info(config.provider);
    for (const unsigned char ch : config.base_url) {
        if (ch <= 0x20u || ch == 0x7Fu || ch == '\\') {
            return failure(S::BadConfig, "invalid character in URL \"" + config.base_url + "\"");
        }
    }
    if (!starts_with_ci(config.base_url, "https://") && !starts_with_ci(config.base_url, "http://")) {
        return failure(S::BadConfig, "URL \"" + config.base_url + "\" must start with https:// or http://");
    }
    const usize host = config.base_url.find("://") + 3u;
    if (config.base_url.substr(host, config.base_url.find_first_of("/?#", host) - host).find('@') != std::string::npos) {
        return failure(S::BadConfig, "URL \"" + config.base_url + "\" must not contain user info (\"@\")");
    }
    if (!config.model.empty()) {
        if (config.model.find("..") != std::string::npos) {
            return failure(S::BadConfig, "model name contains invalid path segment (\"..\")");
        }
        for (const unsigned char ch : config.model) {
            const bool allowed = (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                                 (ch >= '0' && ch <= '9') ||
                                 ch == '.' || ch == '_' || ch == ':' || ch == '/' || ch == '-';
            if (!allowed) {
                return failure(S::BadConfig, "model name contains an invalid character");
            }
        }
    }
    if (config.api_key.empty() && config.provider != Provider::Compatible) {
        return failure(S::BadConfig, std::string("missing API key: set the ") + p.key_variable +
                                         " environment variable or set \"provider\" and \"api_key\" in geai.config.json");
    }
    for (const char c : config.api_key) {
        if (c < '!' || c > '~') {
            return failure(S::BadConfig, "API key (source: " + config.key_source + ") contains whitespace or an invalid character");
        }
    }
    if (!config.api_key.empty() && !starts_with_ci(config.base_url, "https://") && !is_loopback(config.base_url)) {
        return failure(S::BadConfig, "API key can only be sent over https; \"" + config.base_url + "\" is not encrypted");
    }
    LlmResult ok{};
    ok.status = S::Ok;
    return ok;
}

HttpRequest LlmClient::base_request(std::string path) const {
    HttpRequest r{};
    r.url = config_.base_url + path;
    r.idle_timeout_ms = std::min(config_.idle_timeout_seconds, 86400u) * 1000u;
    r.headers.emplace_back("Content-Type", "application/json");
    switch (config_.provider) {
        case Provider::Anthropic:
            r.headers.emplace_back("x-api-key", config_.api_key);
            r.headers.emplace_back("anthropic-version", kAnthropicVersion);
            break;
        case Provider::Gemini:
            r.headers.emplace_back("x-goog-api-key", config_.api_key);
            break;
        case Provider::OpenAI:
        case Provider::Compatible:
        default:
            if (!config_.api_key.empty()) {
                r.headers.emplace_back("Authorization", "Bearer " + config_.api_key);
            }
            break;
    }
    return r;
}

namespace {

LlmResult::Status status_of_http(u32 status) noexcept {
    using S = LlmResult::Status;
    if (status == 401u || status == 403u) {
        return S::Auth;
    }
    if (status == 404u) {
        return S::NotFound;
    }
    if (status == 429u) {
        return S::RateLimited;
    }
    if (status >= 500u || status == 408u) {
        return S::ServerError;
    }
    return S::BadRequest;
}

}  // namespace

LlmResult LlmClient::attempt(const LlmRequest& request, const CancelToken& cancel,
                             const std::function<void(usize)>& on_characters, u32& retry_after_ms) {
    retry_after_ms = 0u;
    std::string path = "/v1/chat/completions";
    if (config_.provider == Provider::Anthropic) {
        path = "/v1/messages";
    } else if (config_.provider == Provider::Gemini) {
        const std::string_view model = config_.model;
        path = "/v1beta/" + std::string(starts_with(model, "models/") ? "" : "models/") + std::string(model) +
               ":streamGenerateContent?alt=sse";
    }
    HttpRequest http = base_request(std::move(path));
    http.headers.emplace_back("Accept", "text/event-stream, application/json");
    if (config_.provider == Provider::Anthropic && has_server_fallback(config_.model)) {
        http.headers.emplace_back("anthropic-beta", kFallbackBeta);
    }
    http.body = build_request_body(config_, request);

    AnswerReader reader(config_.provider);
    SseParser sse;
    std::string plain;            // Everything that did not look like an event stream
    enum class Form { Unknown, Events, Plain } form = Form::Unknown;
    bool too_long = false;
    bool stopped = false;
    const auto on_event = [&](std::string_view data) {
        const bool go_on = reader.event(data);
        stopped = stopped || !go_on;
        if (on_characters) {
            on_characters(reader.characters());
        }
        return go_on;
    };
    const HttpResponse response = transport_->send(
        http,
        [&](std::string_view data) {
            if (form == Form::Unknown) {
                // The status is not known yet; errors and simple servers answer with plain JSON.
                const usize first = data.find_first_not_of(" \r\n\t");
                if (first == std::string_view::npos) {
                    return true;
                }
                form = data[first] == '{' || data[first] == '[' || data[first] == '<' ? Form::Plain : Form::Events;
            }
            if (form == Form::Events) {
                if (plain.size() < 1000u) {
                    plain.append(data.substr(0, 1000u));  // In case it is an error message after all
                }
                return sse.feed(data, on_event);
            }
            plain.append(data);
            too_long = plain.size() > kMaxAnswerBytes;
            return !too_long;
        },
        cancel);

    using S = LlmResult::Status;
    if (response.outcome == HttpResponse::Outcome::Cancelled || cancel.is_cancelled()) {
        return failure(S::Cancelled, "cancelled");
    }
    if (response.status != 0u && (response.status < 200u || response.status > 299u)) {
        retry_after_ms = parse_retry_after(response.retry_after);
        const S status = status_of_http(response.status);
        LlmResult failed = failure(status, "HTTP " + std::to_string(response.status) + ": " + tidy(error_message(plain)));
        json::Value body;
        json::ParseError ignored;
        if ((status == S::RateLimited || response.status == 503u) && json::parse(plain, body, ignored)) {
            const json::Value* root = body.is_array() && body.size() > 0u ? &body[0] : &body;
            const json::Value* error = root->find("error");
            // Waiting does not bring money.
            failed.permanent = error != nullptr && (error->string_at("code") == "insufficient_quota" ||
                                                    error->string_at("type") == "insufficient_quota");
            const json::Value* details = error != nullptr ? error->find("details") : nullptr;
            for (usize i = 0; details != nullptr && details->is_array() && retry_after_ms == 0u && i < details->size(); ++i) {
                retry_after_ms = parse_retry_after((*details)[i].string_at("retryDelay"));  // Gemini: "41s"
            }
        }
        return failed;
    }
    if (response.outcome != HttpResponse::Outcome::Ok) {
        LlmResult failed = failure(response.bad_address ? S::BadConfig : S::Network, tidy(response.error));
        failed.permanent = response.permanent;
        return failed;
    }
    if (too_long || sse.overflowed()) {
        return failure(S::BadResponse, "response is too long");
    }
    if (form == Form::Plain) {
        (void)on_event(plain);
    } else if (!stopped) {
        reader.set_at_end();
        (void)sse.finish(on_event);
    }
    LlmResult result = reader.result();
    result.error = tidy(std::move(result.error));
    return result;
}

std::string pick_model(const std::vector<std::string>& names) {
    for (const std::string& name : names) {
        std::string lower = name;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; });
        if (lower.find("embed") == std::string::npos && lower.find("rerank") == std::string::npos) {
            return name;
        }
    }
    return names.empty() ? std::string() : names.front();
}

LlmResult LlmClient::complete(const LlmRequest& request, const CancelToken& cancel,
                              const std::function<void(const LlmProgress&)>& on_progress) {
    using S = LlmResult::Status;
    if (LlmResult bad = check_config(config_); !bad.ok()) {
        bad.attempts = 1u;
        return bad;
    }
    if (config_.model.empty()) {
        std::vector<std::string> models;
        if (config_.provider != Provider::Compatible) {
            return failure(S::BadConfig, std::string("no model selected for ") + provider_name(config_.provider) +
                                             ": set GEAI_MODEL or \"model\" in geai.config.json (list models with: geai_studio models)");
        }
        LlmResult listed = list_models(models, cancel);
        if (!listed.ok()) {
            return listed;
        }
        if (models.empty()) {
            return failure(S::NotFound, "no models available on local server at " + config_.base_url +
                                            "; install one first, e.g.: ollama pull MODEL");
        }
        config_.model = pick_model(models);
        if (LlmResult bad = check_config(config_); !bad.ok()) {
            bad.attempts = 1u;
            return bad;
        }
    }

    LlmProgress progress{};
    LlmResult result{};
    for (u32 n = 0;; ++n) {
        progress = LlmProgress{0u, n + 1u, false, false};
        if (on_progress) {
            on_progress(progress);
        }
        u32 retry_after_ms = 0u;
        LlmRequest current = request;
        current.json = request.json && json_mode_;
        if (!system_role_) {
            current.user = current.system + "\n\n" + current.user;
            current.system.clear();
        }
        result = attempt(
            current, cancel,
            [&](usize characters) {
                progress.characters = characters;
                if (on_progress) {
                    on_progress(progress);
                }
            },
            retry_after_ms);
        result.attempts = n + 1u;
        const auto complains = [&](std::string_view about) { return result.error.find(about) != std::string::npos; };
        if (result.status == S::BadRequest && current.json && config_.provider != Provider::Anthropic &&
            (complains("response_format") ||
             (config_.provider == Provider::Gemini &&
              (complains("JSON mode") || complains("responseMimeType") || complains("response_mime_type"))))) {
            json_mode_ = false;  // LM Studio, for example; the answer is JSON anyway, as it was told to
            continue;
        }
        if (result.status == S::BadRequest && system_role_ && config_.provider == Provider::Gemini &&
            (complains("Developer instruction") || complains("systemInstruction") || complains("system_instruction"))) {
            system_role_ = false;  // Gemma
            continue;
        }
        // English and JSON have about three to four bytes per token, never eight.
        result.prompt_cut = config_.provider == Provider::Compatible && result.input_tokens > 0u &&
                            (request.system.size() + request.user.size()) / result.input_tokens > 8u;
        const bool temporary = result.status == S::Network || result.status == S::RateLimited || result.status == S::ServerError;
        if (!temporary || result.permanent || n >= config_.max_retries) {
            return result;
        }
        progress.waiting_to_retry = true;
        progress.unreachable = result.status == S::Network;
        if (on_progress) {
            on_progress(progress);
        }
        u64 delay_ms = static_cast<u64>(config_.retry_base_ms) << std::min(n, 6u);
        if (result.status == S::RateLimited && retry_after_ms == 0u) {
            // The limits are mostly per minute.
            delay_ms = std::min(delay_ms * 8u, static_cast<u64>(config_.retry_base_ms) * 60u);
        }
        const u32 delay = std::max(retry_after_ms, static_cast<u32>(std::min<u64>(delay_ms, 600000u)));
        if (!sleep_for(delay, cancel)) {
            result = failure(S::Cancelled, "cancelled");
            result.attempts = n + 1u;
            return result;
        }
    }
}

LlmResult LlmClient::list_models(std::vector<std::string>& out, const CancelToken& cancel) {
    using S = LlmResult::Status;
    out.clear();
    if (LlmResult bad = check_config(config_); !bad.ok()) {
        bad.attempts = 1u;
        return bad;
    }
    const bool gemini = config_.provider == Provider::Gemini;
    HttpRequest http = base_request(gemini ? "/v1beta/models?pageSize=1000"
                                           : (config_.provider == Provider::Anthropic ? "/v1/models?limit=1000" : "/v1/models"));
    http.method = "GET";
    http.idle_timeout_ms = std::min(http.idle_timeout_ms, 30000u);
    std::string body;
    const HttpResponse response = transport_->send(
        http,
        [&](std::string_view data) {
            body.append(data);
            return body.size() <= kMaxAnswerBytes;
        },
        cancel);
    if (response.outcome == HttpResponse::Outcome::Cancelled) {
        return failure(S::Cancelled, "cancelled");
    }
    if (response.outcome != HttpResponse::Outcome::Ok) {
        LlmResult failed = failure(response.bad_address ? S::BadConfig : S::Network, tidy(response.error));
        failed.permanent = response.permanent;
        return failed;
    }
    if (response.status != 200u) {
        const S status = status_of_http(response.status);
        return failure(status, "HTTP " + std::to_string(response.status) + ": " + tidy(error_message(body)));
    }
    json::Value doc;
    json::ParseError parse_error;
    const json::Value* list = json::parse(body, doc, parse_error) ? doc.find(gemini ? "models" : "data") : nullptr;
    if (list == nullptr || (!list->is_array() && !list->is_null())) {
        return failure(S::BadResponse, "could not read service response");
    }
    for (const json::Value& item : list->items()) {
        std::string_view name = item.string_at(gemini ? "name" : "id");
        if (starts_with(name, "models/")) {
            name.remove_prefix(7u);
        }
        if (gemini) {
            const json::Value* methods = item.find("supportedGenerationMethods");
            const bool generates = methods == nullptr ||
                                   std::any_of(methods->items().begin(), methods->items().end(),
                                               [](const json::Value& m) { return m.as_string() == "generateContent"; });
            if (!generates) {
                continue;
            }
        }
        if (!name.empty()) {
            out.emplace_back(name);
        }
    }
    LlmResult ok{};
    ok.status = S::Ok;
    return ok;
}

}  // namespace geai::ai
