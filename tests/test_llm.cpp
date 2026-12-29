#include "geai/json.hpp"
#include "geai/llm.hpp"
#include "test_support.hpp"

#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
    #include <winsock2.h>
    #include <ws2tcpip.h>
#endif

using namespace geai;
using namespace geai::ai;
using Status = LlmResult::Status;

namespace {

// ----------------------------------------------------------------------------
// Without a network
// ----------------------------------------------------------------------------

struct Env {
    std::map<std::string, std::string> values;
    std::string operator()(const char* name) const {
        const auto it = values.find(name);
        return it != values.end() ? it->second : std::string();
    }
};

LlmConfig config_of(const Env& env, std::string_view file = "", const ConfigOverrides& overrides = {}) {
    LlmConfig c;
    std::string error;
    if (!resolve_config(overrides, file, env, c, error)) {
        std::fprintf(stderr, "[FAIL] config: %s\n", error.c_str());
        ++test::g_failures;
    }
    return c;
}

void test_config() {
    LlmConfig c = config_of({});
    CHECK(c.provider == Provider::Compatible && c.base_url == "http://localhost:11434" && c.model.empty());
    c = config_of(Env{{{"ANTHROPIC_API_KEY", "k1"}, {"OPENAI_API_KEY", "k2"}}});
    CHECK(c.provider == Provider::Anthropic && c.api_key == "k1" && c.model == "claude-opus-5-6");
    CHECK(c.key_source == "ANTHROPIC_API_KEY");
    c = config_of(Env{{{"OPENAI_API_KEY", "k2"}}});
    CHECK(c.provider == Provider::OpenAI && c.api_key == "k2" && c.model.empty());

    const char* file = "\xEF\xBB\xBF{\"provider\":\"gemini\",\"model\":\"m\",\"api_key\":\"filekey\",\"base_url\":\"https://x/v1beta/\",\"max_output_tokens\":5000}";
    c = config_of({}, file);
    CHECK(c.provider == Provider::Gemini && c.model == "m" && c.api_key == "filekey" && c.base_url == "https://x");
    CHECK(c.max_output_tokens == 5000u);
    c = config_of(Env{{{"GEAI_MODEL", "e"}}}, file, {"", "o", ""});
    CHECK(c.model == "o" && c.api_key == "filekey");
    // Another provider on the command line must not receive the file's key, model or address.
    c = config_of(Env{{{"OPENAI_API_KEY", "k2"}}}, file, {"openai", "", ""});
    CHECK(c.api_key == "k2" && c.model.empty() && c.base_url == "https://api.openai.com");
    c = config_of({}, file, {"ollama", "", ""});
    CHECK(c.api_key.empty() && c.base_url == "http://localhost:11434");

    // The GEAI_ variables belong to GEAI_PROVIDER in the same way.
    const Env mine{{{"GEAI_PROVIDER", "openai"}, {"GEAI_MODEL", "m"}, {"GEAI_BASE_URL", "https://y"}, {"GEAI_API_KEY", "secret"},
                    {"ANTHROPIC_API_KEY", "k1"}}};
    c = config_of(mine);
    CHECK(c.api_key == "secret" && c.model == "m" && c.base_url == "https://y");
    c = config_of(mine, "", {"anthropic", "", ""});
    CHECK(c.api_key == "k1" && c.model == "claude-opus-5-6" && c.base_url == "https://api.anthropic.com");
    c = config_of(mine, "", {"ollama", "", ""});
    CHECK(c.api_key.empty() && c.base_url == "http://localhost:11434");

    std::string error;
    // A file, perhaps from somebody else's project, must not redirect a key from the environment.
    for (const char* variable : {"ANTHROPIC_API_KEY", "GEAI_API_KEY"}) {
        const Env key{{{variable, "secret"}}};
        const char* redirect = "{\"provider\":\"anthropic\",\"base_url\":\"https://elsewhere/v1\"}";
        CHECK(!resolve_config({}, redirect, key, c, error));
        CHECK(error.find("https://elsewhere") != std::string::npos && error.find("secret") == std::string::npos);
        c = config_of(key, redirect, {"", "", "https://elsewhere"});  // Said by the user: fine
        CHECK(c.api_key == "secret" && c.base_url == "https://elsewhere");
        c = config_of(key, "{\"provider\":\"anthropic\",\"base_url\":\"https://api.anthropic.com/v1/\"}");
        CHECK(c.api_key == "secret");
        c = config_of(key, "{\"provider\":\"anthropic\",\"base_url\":\"http://localhost:8080\"}");
        CHECK(c.api_key == "secret");
    }
    CHECK(!resolve_config({}, "{\"api_key\":\"secret\"}", Env{}, c, error) && error.find("provider") != std::string::npos);
    const char* server = "{\"provider\":\"ollama\",\"base_url\":\"https://mine\",\"api_key\":\"secret\"}";
    CHECK(config_of({}, server).api_key == "secret");
    CHECK(config_of({}, server, {"", "", "https://other"}).api_key.empty());

    CHECK(!resolve_config({"nope", "", ""}, "", Env{}, c, error) && error.find("nope") != std::string::npos);
    CHECK(!resolve_config({}, "{\"key\":1}", Env{}, c, error) && !resolve_config({}, "{", Env{}, c, error));
    CHECK(!resolve_config({}, "{\"max_output_tokens\":-1}", Env{}, c, error));

    // Invalid GEAI_PROVIDER must not leak GEAI_API_KEY when CLI --provider overrides it.
    const Env bad_env{{{"GEAI_PROVIDER", "invalid_provider"}, {"GEAI_API_KEY", "leak-secret"}}};
    c = config_of(bad_env, "", {"openai", "gpt-test", ""});
    CHECK(c.provider == Provider::OpenAI && c.api_key.empty());

    // Case-insensitive HTTPS and loopback validation.
    LlmConfig ci_cfg{};
    ci_cfg.provider = Provider::OpenAI;
    ci_cfg.api_key = "k";
    ci_cfg.model = "m";
    ci_cfg.base_url = "HTTPS://api.openai.com";
    CHECK(check_config(ci_cfg).ok());
    ci_cfg.base_url = "HTTP://LOCALHOST:11434";
    CHECK(check_config(ci_cfg).ok());
    ci_cfg.base_url = "HTTP://example.com";
    CHECK(!check_config(ci_cfg).ok());
}

json::Value parsed(const std::string& text) {
    json::Value v;
    json::ParseError e;
    CHECK(json::parse(text, v, e));
    return v;
}

void test_bodies() {
    LlmConfig c = config_of(Env{{{"ANTHROPIC_API_KEY", "k"}}});
    const LlmRequest request{"sys \"q\"", "user \xC3\xA7", true};
    json::Value b = parsed(build_request_body(c, request));
    CHECK(b.string_at("model") == "claude-opus-5-6" && b.find("stream")->as_bool() && b.find("max_tokens")->as_number() == 64000.0);
    CHECK(json::resolve(b, "/system/0/cache_control/type")->as_string() == "ephemeral");
    CHECK(json::resolve(b, "/system/0/text")->as_string() == request.system);
    CHECK(json::resolve(b, "/messages/0/content")->as_string() == request.user);
    CHECK(b.string_at("fallbacks") == "default" && json::resolve(b, "/output_config/effort")->as_string() == "medium");
    CHECK(b.find("temperature") == nullptr && b.find("thinking") == nullptr);
    c.model = "claude-haiku-5-5";
    b = parsed(build_request_body(c, request));
    CHECK(b.find("fallbacks") == nullptr && b.find("output_config") != nullptr);
    c.model = "claude-haiku-4-5";
    b = parsed(build_request_body(c, request));
    CHECK(b.find("fallbacks") == nullptr && b.find("output_config") == nullptr);

    c = config_of(Env{{{"OPENAI_API_KEY", "k"}, {"GEAI_MODEL", "m"}}});
    c.max_output_tokens = 9u;
    b = parsed(build_request_body(c, request));
    CHECK(b.find("max_completion_tokens")->as_number() == 9.0 && json::resolve(b, "/response_format/type")->as_string() == "json_object");
    CHECK(json::resolve(b, "/messages/0/role")->as_string() == "system");
    c.provider = Provider::Gemini;
    b = parsed(build_request_body(c, request));
    CHECK(json::resolve(b, "/contents/0/parts/0/text")->as_string() == request.user);
    CHECK(json::resolve(b, "/generationConfig/responseMimeType")->as_string() == "application/json");
}

void test_sse() {
    const std::string stream = ": hello\r\nevent: x\r\ndata: one\r\n\r\ndata: two\ndata:three\n\nid: 5\n\ndata: last";
    for (usize step = 1u; step <= stream.size(); ++step) {
        std::vector<std::string> events;
        const auto on_event = [&](std::string_view data) {
            events.emplace_back(data);
            return true;
        };
        SseParser sse;
        for (usize i = 0; i < stream.size(); i += step) {
            CHECK(sse.feed(std::string_view(stream).substr(i, step), on_event));
        }
        CHECK(sse.finish(on_event));
        CHECK(events == (std::vector<std::string>{"one", "two\nthree", "last"}));
    }
    SseParser sse;
    int calls = 0;
    CHECK(!sse.feed("data: a\n\ndata: b\n\n", [&](std::string_view) { ++calls; return false; }));
    CHECK(calls == 1);
}

void test_refuses_unsafe_setups() {
    struct Forbidden final : HttpTransport {
        HttpResponse send(const HttpRequest&, const std::function<bool(std::string_view)>&, const CancelToken&) override {
            ++test::g_failures;
            std::fprintf(stderr, "[FAIL] a request was sent\n");
            return {};
        }
    };
    const CancelToken cancel;
    const auto status = [&](LlmConfig c) {
        LlmClient client(std::move(c), std::make_unique<Forbidden>());
        const LlmResult r = client.complete({"s", "u", false}, cancel);
        CHECK(!r.error.empty() && r.error.find("secret") == std::string::npos);
        return r.status;
    };
    LlmConfig c = config_of(Env{{{"ANTHROPIC_API_KEY", "secret-key"}}});
    c.base_url = "http://example.com";
    CHECK(status(c) == Status::BadConfig);
    CHECK(config_of(Env{{{"OPENAI_API_KEY", "k"}, {"GEAI_MODEL", "m"}}}, "", {"openai", "", "HTTP://LocalHost:80/Path/v1"}).base_url == "http://localhost:80/Path");
    // What follows the "@" is the host that would get the key.
    for (const char* url : {"http://localhost:80@127.0.0.1:1", "http://127.0.0.1:x@example.com", "https://api.anthropic.com@example.com"}) {
        c.base_url = url;
        CHECK(status(c) == Status::BadConfig);
        LlmConfig from_file{};
        std::string why;
        const Env key{{{"ANTHROPIC_API_KEY", "secret-key"}}};
        CHECK(!resolve_config({}, std::string("{\"base_url\":\"") + url + "\"}", key, from_file, why));
    }
    c.base_url = "http://localhost.example.com";
    CHECK(status(c) == Status::BadConfig);
    c.base_url = "ftp://x";
    CHECK(status(c) == Status::BadConfig);
    c = config_of(Env{{{"ANTHROPIC_API_KEY", "secret\r\nX-Evil: 1"}}});
    CHECK(status(c) == Status::BadConfig);
    CHECK(status(config_of({}, "", {"anthropic", "", ""})) == Status::BadConfig);
    CHECK(status(config_of(Env{{{"OPENAI_API_KEY", "secret-key"}}})) == Status::BadConfig);  // No model chosen
}

// ----------------------------------------------------------------------------
// With a local server and the real WinHTTP transport
// ----------------------------------------------------------------------------

#if defined(_WIN32)

class LocalServer {
public:
    using Handler = std::function<void(LocalServer&, SOCKET, const std::string& request, int number)>;

    explicit LocalServer(Handler handler) : handler_(std::move(handler)) {
        WSADATA data{};
        CHECK(WSAStartup(MAKEWORD(2, 2), &data) == 0);
        listener_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        CHECK(bind(listener_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
        CHECK(listen(listener_, 8) == 0);
        int length = sizeof(address);
        CHECK(getsockname(listener_, reinterpret_cast<sockaddr*>(&address), &length) == 0);
        port_ = ntohs(address.sin_port);
        thread_ = std::thread([this] { serve(); });
    }
    ~LocalServer() {
        stopping_.store(true);
        closesocket(listener_);
        thread_.join();
        WSACleanup();
    }
    LocalServer(const LocalServer&) = delete;
    LocalServer& operator=(const LocalServer&) = delete;

    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
    bool stopping() const { return stopping_.load(); }
    std::vector<std::string> requests() {
        const std::lock_guard<std::mutex> lock(mutex_);
        return requests_;
    }

    static void write(SOCKET s, const std::string& text) {
        (void)::send(s, text.data(), static_cast<int>(text.size()), 0);
    }
    static void answer(SOCKET s, const std::string& status, const std::string& type, const std::string& body,
                       const std::string& extra = "") {
        write(s, "HTTP/1.1 " + status + "\r\nContent-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) +
                     "\r\nConnection: close\r\n" + extra + "\r\n" + body);
    }

private:
    void serve() {
        for (int number = 0;; ++number) {
            const SOCKET s = accept(listener_, nullptr, nullptr);
            if (s == INVALID_SOCKET) {
                return;
            }
            const DWORD timeout = 5000;
            setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
            std::string request;
            char buffer[4096];
            usize need = std::string::npos;
            while (request.size() < need) {
                const int n = recv(s, buffer, sizeof(buffer), 0);
                if (n <= 0) {
                    break;
                }
                request.append(buffer, static_cast<usize>(n));
                const usize end = request.find("\r\n\r\n");
                if (need == std::string::npos && end != std::string::npos) {
                    const usize at = request.find("Content-Length: ");
                    need = end + 4u + (at < end ? static_cast<usize>(std::stoul(request.substr(at + 16u))) : 0u);
                }
            }
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                requests_.push_back(request);
            }
            handler_(*this, s, request, number);
            shutdown(s, SD_SEND);
            closesocket(s);
        }
    }

    Handler handler_;
    SOCKET listener_ = INVALID_SOCKET;
    u16 port_ = 0u;
    std::atomic<bool> stopping_{false};
    std::mutex mutex_;
    std::vector<std::string> requests_;
    std::thread thread_;
};

const char* kStreamHeader = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";

std::string chunk(const std::string& text) {
    char size[16];
    std::snprintf(size, sizeof(size), "%zx\r\n", text.size());
    return size + text + "\r\n";
}

LlmConfig local(const LocalServer& server, Provider provider, std::string model) {
    LlmConfig c{};
    c.provider = provider;
    c.base_url = server.url();
    c.model = std::move(model);
    c.api_key = "secret-key";
    c.retry_base_ms = 10u;
    c.max_retries = 2u;
    return c;
}

LlmResult ask(const LlmConfig& c) {
    LlmClient client(c, make_http_transport());
    const CancelToken cancel;
    return client.complete({"system", "user", true}, cancel);
}

bool contains(const std::string& text, std::string_view part) {
    return text.find(part) != std::string::npos;
}

const std::string kAnthropicStream =
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-6\",\"usage\":{\"input_tokens\":7,\"cache_read_input_tokens\":100}}}\n\n"
    "event: ping\ndata: {\"type\":\"ping\"}\n\n"
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n"
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hidden\"}}\n\n"
    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Merhaba \"}}\n\n"
    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"d\xC3\xBCnya\"}}\n\n"
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"STOP\"},\"usage\":{\"output_tokens\":12}}\n\n"
    "data: {\"type\":\"message_stop\"}\n\n";

std::string anthropic_stream(const std::string& stop) {
    std::string s = kAnthropicStream;
    s.replace(s.find("STOP"), 4u, stop);
    return s;
}

void test_streaming() {
    LocalServer server([](LocalServer&, SOCKET s, const std::string&, int) {
        LocalServer::write(s, kStreamHeader);
        const std::string stream = anthropic_stream("end_turn");
        for (usize i = 0; i < stream.size(); i += 37u) {  // Pieces that respect neither lines nor characters
            LocalServer::write(s, chunk(stream.substr(i, 37u)));
        }
        LocalServer::write(s, "0\r\n\r\n");
    });
    LlmClient client(local(server, Provider::Anthropic, "claude-opus-5-6"), make_http_transport());
    const CancelToken cancel;
    usize last = 0u;
    const LlmResult r = client.complete({"system", "user", true}, cancel, [&](const LlmProgress& p) { last = p.characters; });
    CHECK(r.ok() && r.text == "Merhaba d\xC3\xBCnya" && r.input_tokens == 107u && r.output_tokens == 12u && r.attempts == 1u);
    CHECK(last == r.text.size());
    const std::string request = server.requests().at(0);
    CHECK(request.rfind("POST /v1/messages HTTP/1.1\r\n", 0) == 0u);
    CHECK(contains(request, "x-api-key: secret-key") && contains(request, "anthropic-version: 2026-10-21"));
    CHECK(contains(request, "anthropic-beta: server-side-fallback-2026-07-01"));
}

// Progress must be visible while the server is still sending.
void test_streaming_is_live() {
    std::atomic<bool> seen{false};
    std::atomic<bool> in_time{false};
    LocalServer server([&](LocalServer&, SOCKET s, const std::string&, int) {
        const std::string stream = anthropic_stream("end_turn");
        const usize half = stream.find("data: {\"type\":\"message_delta\"");
        LocalServer::write(s, kStreamHeader + chunk(stream.substr(0, half)));
        for (int i = 0; i < 300 && !seen.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        in_time = seen.load();
        LocalServer::write(s, chunk(stream.substr(half)) + "0\r\n\r\n");
    });
    LlmClient client(local(server, Provider::Anthropic, "claude-opus-5-6"), make_http_transport());
    const CancelToken cancel;
    const LlmResult r = client.complete({"s", "u", false}, cancel, [&](const LlmProgress& p) { seen = seen || p.characters > 0u; });
    CHECK(r.ok() && in_time.load());
}

// What some models of Gemini's service do not take is left out, and the time to wait is in the text.
void test_gemini_troubles() {
    std::atomic<int> asked{0};
    LocalServer server([&](LocalServer&, SOCKET s, const std::string& request, int) {
        ++asked;
        const char* kJson = "application/json";
        if (contains(request, "systemInstruction")) {
            LocalServer::answer(s, "400 Bad Request", kJson, R"({"error":{"message":"Developer instruction is not enabled for models/m"}})");
        } else if (contains(request, "responseMimeType")) {
            LocalServer::answer(s, "400 Bad Request", kJson, R"({"error":{"message":"JSON mode is not enabled for models/m"}})");
        } else if (asked == 3) {
            LocalServer::answer(s, "429 Too Many Requests", kJson,
                                R"({"error":{"message":"Please retry","details":[{"@type":"x"},{"retryDelay":"0.3s"}]}})");
        } else {
            CHECK(contains(request, "RULES") && contains(request, "WISH"));
            LocalServer::answer(s, "200 OK", kJson, R"({"candidates":[{"content":{"parts":[{"text":"{}"}]},"finishReason":"STOP"}]})");
        }
    });
    LlmConfig c = local(server, Provider::Gemini, "m");
    c.max_retries = 3u;
    c.retry_base_ms = 1u;
    LlmClient client(c, make_http_transport());
    const CancelToken cancel;
    const auto start = std::chrono::steady_clock::now();
    LlmResult r = client.complete({"RULES", "WISH", true}, cancel, {});
    CHECK(r.ok() && r.text == "{}" && asked == 4);
    CHECK(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(290));

    // Waiting does not help if there is no money left.
    std::atomic<int> refused{0};
    LocalServer poor([&](LocalServer&, SOCKET s, const std::string&, int) {
        ++refused;
        LocalServer::answer(s, "429 Too Many Requests", "application/json", R"({"error":{"message":"quota","code":"insufficient_quota"}})");
    });
    LlmConfig o = local(poor, Provider::Compatible, "m");
    o.max_retries = 3u;
    r = LlmClient(o, make_http_transport()).complete({"s", "u", true}, cancel, {});
    CHECK(r.status == Status::RateLimited && refused == 1);

    // A server that has read only the end of a long request.
    LocalServer small([&](LocalServer&, SOCKET s, const std::string&, int) {
        LocalServer::answer(s, "200 OK", "application/json",
                            R"({"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":1}})");
    });
    LlmClient forgetful(local(small, Provider::Compatible, "m"), make_http_transport());
    r = forgetful.complete({std::string(20000u, 'x'), "u", true}, cancel, {});
    CHECK(r.ok() && r.prompt_cut);
    r = forgetful.complete({"short", "u", true}, cancel, {});
    CHECK(r.ok() && !r.prompt_cut);
}

// Servers that only know "json_schema" get the request again without a format, once.
void test_unknown_response_format() {
    LocalServer server([](LocalServer&, SOCKET s, const std::string& request, int) {
        if (contains(request, "response_format")) {
            LocalServer::answer(s, "400 Bad Request", "application/json", R"({"error":"'response_format.type' must be 'json_schema' or 'text'"})");
        } else {
            LocalServer::answer(s, "200 OK", "application/json", R"({"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]})");
        }
    });
    LlmConfig c = local(server, Provider::Compatible, "m");
    c.max_retries = 0u;
    LlmClient client(c, make_http_transport());
    const CancelToken cancel;
    CHECK(client.complete({"s", "u", true}, cancel).ok() && server.requests().size() == 2u);
    CHECK(client.complete({"s", "u", true}, cancel).ok() && server.requests().size() == 3u);
}

void test_limits_and_secrets() {
    const std::string key = "secret-key-0123456789-0123456789";
    std::atomic<int> mode{0};
    LocalServer server([&](LocalServer&, SOCKET s, const std::string&, int) {
        const std::string head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        switch (mode.load()) {
            case 0:  // The key lies across the place where the text is shortened
                LocalServer::answer(s, "400 Bad", "application/json", "{\"error\":{\"message\":\"" + std::string(490u, 'x') + key + "\"}}");
                break;
            case 1: LocalServer::answer(s, "400 Bad", "text/plain", std::string(985u, 'x') + key + " and more"); break;
            case 2: LocalServer::answer(s, "400 Bad", "text/plain", "bad key: " + key.substr(0, 20)); break;
            case 3: LocalServer::answer(s, "400 Bad", "text/plain", std::string(499u, 'x') + "\xC3\xBC\xC3\xBC"); break;
            case 4: LocalServer::write(s, head + kAnthropicStream.substr(0, 640)); break;  // Cut inside an event
            case 5: LocalServer::answer(s, "200 OK", "text/event-stream",
                                        "data: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"no\"}}\n\n");
                break;
            default: {  // A line without an end
                LocalServer::write(s, head + "data: ");
                const std::string block(1024u * 1024u, 'x');
                for (int i = 0; i < 80; ++i) {
                    if (::send(s, block.data(), static_cast<int>(block.size()), 0) <= 0) {
                        break;
                    }
                }
                break;
            }
        }
    });
    LlmConfig c = local(server, Provider::Anthropic, "claude-opus-5-6");
    c.api_key = key;
    for (mode = 0; mode < 3; ++mode) {
        const LlmResult r = ask(c);
        CHECK(r.status == Status::BadRequest && !contains(r.error, "secret") && r.error.size() < 700u);
    }
    LlmResult r = ask(c);  // 3
    json::Value v;
    json::ParseError e;
    std::string quoted;
    json::append_quoted(quoted, r.error);
    CHECK(json::parse(quoted, v, e) && v.as_string() == r.error);  // Still valid UTF-8
    mode = 4;
    r = ask(c);
    CHECK(r.status == Status::Network && r.attempts == 3u && contains(r.error, "cut off"));
    mode = 5;
    r = ask(c);
    CHECK(r.status == Status::BadRequest && r.attempts == 1u);
    mode = 6;
    r = ask(c);
    CHECK(r.status == Status::BadResponse && r.attempts == 1u && contains(r.error, "too long"));

    c.api_key = "[key]";  // Contained in its own replacement
    mode = 2;
    CHECK(ask(c).status == Status::BadRequest);
    c.api_key = "key]";
    CHECK(ask(c).status == Status::BadRequest);
    c.base_url = "https://bad host/";
    r = ask(c);
    CHECK(r.status == Status::BadConfig && r.attempts == 1u);
}

void test_other_providers() {
    LocalServer server([](LocalServer&, SOCKET s, const std::string& request, int) {
        if (contains(request, "GET /v1/models")) {
            LocalServer::answer(s, "200 OK", "application/json", R"({"object":"list","data":[{"id":"local-model"},{"id":"other"}]})");
        } else if (contains(request, "GET /v1beta/models")) {
            LocalServer::answer(s, "200 OK", "application/json",
                                R"({"models":[{"name":"models/g1","supportedGenerationMethods":["generateContent"]},{"name":"models/embed","supportedGenerationMethods":["embedContent"]}]})");
        } else if (contains(request, "models/no:streamGenerateContent")) {
            LocalServer::answer(s, "200 OK", "text/event-stream", "data: {\"promptFeedback\":{\"blockReason\":\"SAFETY\"}}\n\n");
        } else if (contains(request, "\"model\":\"refuser\"")) {
            LocalServer::answer(s, "200 OK", "text/event-stream",
                                "data: {\"choices\":[{\"delta\":{\"refusal\":\"No.\"},\"finish_reason\":null}]}\n\n"
                                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
        } else if (contains(request, "\"model\":\"locked\"")) {
            LocalServer::answer(s, "403 Forbidden", "application/json", R"({"error":{"message":"not allowed"}})");
        } else if (contains(request, ":streamGenerateContent")) {
            LocalServer::answer(s, "200 OK", "text/event-stream",
                                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"plan\",\"thought\":true},{\"text\":\"a\"}]}}]}\r\n\r\n"
                                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":2}}\r\n\r\n");
        } else if (contains(request, "\"model\":\"plain\"")) {
            LocalServer::answer(s, "200 OK", "application/json",
                                R"({"model":"plain","choices":[{"message":{"content":"xy"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2}})");
        } else {
            LocalServer::answer(s, "200 OK", "text/event-stream",
                                "data: {\"model\":\"local-model\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"x\"},\"finish_reason\":null}]}\n\n"
                                "data: {\"choices\":[{\"delta\":{\"content\":\"y\"},\"finish_reason\":\"stop\"}]}\n\n"
                                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n");
        }
    });
    LlmConfig c = local(server, Provider::Compatible, "");
    c.api_key.clear();
    LlmResult r = ask(c);  // Picks the first local model
    CHECK(r.ok() && r.text == "xy" && r.model == "local-model" && r.input_tokens == 4u);
    CHECK(contains(server.requests().at(1), "\"model\":\"local-model\"") && !contains(server.requests().at(1), "Authorization"));
    r = ask(local(server, Provider::OpenAI, "plain"));
    CHECK(r.ok() && r.text == "xy" && r.output_tokens == 2u);
    CHECK(contains(server.requests().back(), "Authorization: Bearer secret-key"));
    r = ask(local(server, Provider::Gemini, "g1"));
    CHECK(r.ok() && r.text == "ab" && r.input_tokens == 3u);
    CHECK(contains(server.requests().back(), "/v1beta/models/g1:streamGenerateContent?alt=sse") &&
          contains(server.requests().back(), "x-goog-api-key: secret-key"));

    CHECK(ask(local(server, Provider::OpenAI, "refuser")).status == Status::Refused);
    CHECK(ask(local(server, Provider::Gemini, "no")).status == Status::Refused);
    r = ask(local(server, Provider::OpenAI, "locked"));
    CHECK(r.status == Status::Auth && r.attempts == 1u);
    CHECK(pick_model({"nomic-embed-text", "bge-reranker", "llama3"}) == "llama3");
    CHECK(pick_model({"Embedder"}) == "Embedder" && pick_model({}).empty());

    const CancelToken cancel;
    std::vector<std::string> models;
    LlmClient gemini(local(server, Provider::Gemini, ""), make_http_transport());
    CHECK(gemini.list_models(models, cancel).ok() && models == (std::vector<std::string>{"g1"}));
}

void test_errors_and_retries() {
    std::atomic<int> mode{0};
    LocalServer server([&](LocalServer&, SOCKET s, const std::string&, int number) {
        const std::string ok = anthropic_stream("end_turn");
        switch (mode.load()) {
            case 0:  // Busy once, then fine
                if (number == 0) {
                    LocalServer::answer(s, "529 Overloaded", "application/json", R"({"type":"error","error":{"type":"overloaded_error","message":"busy"}})");
                } else if (number == 1) {
                    LocalServer::write(s, std::string(kStreamHeader) + chunk(ok.substr(0, 500)));  // Connection lost
                } else {
                    LocalServer::answer(s, "200 OK", "text/event-stream", ok);
                }
                break;
            case 1:
                LocalServer::answer(s, "401 Unauthorized", "application/json",
                                    R"({"error":{"type":"authentication_error","message":"invalid key secret-key"}})");
                break;
            case 2: LocalServer::answer(s, "302 Found", "text/html", "<html>", "Location: http://127.0.0.1:9/steal\r\n"); break;
            case 3: LocalServer::answer(s, "200 OK", "text/event-stream", anthropic_stream("refusal")); break;
            case 4: LocalServer::answer(s, "200 OK", "text/event-stream", anthropic_stream("max_tokens")); break;
            case 5: LocalServer::answer(s, "200 OK", "text/event-stream", "data: {broken\n\n"); break;
            case 6:
                LocalServer::answer(s, "200 OK", "text/event-stream",
                                    "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"later\"}}\n\n");
                break;
            case 7: LocalServer::answer(s, "404 Not Found", "application/json", R"({"error":{"message":"model: nope"}})"); break;
            case 8: LocalServer::answer(s, "429 Too Many", "application/json", "{}", "Retry-After: 0.3\r\n"); break;
            default: LocalServer::answer(s, "200 OK", "text/html", "<html>login</html>"); break;
        }
    });
    const LlmConfig c = local(server, Provider::Anthropic, "claude-opus-5-6");
    LlmResult r = ask(c);
    CHECK(r.ok() && r.attempts == 3u && r.text == "Merhaba d\xC3\xBCnya");  // Nothing left over from the lost answer
    mode = 1;
    r = ask(c);
    CHECK(r.status == Status::Auth && r.attempts == 1u && contains(r.error, "[key]") && !contains(r.error, "secret-key"));
    mode = 2;
    r = ask(c);
    CHECK(r.status == Status::BadRequest && contains(r.error, "302"));
    mode = 3;
    CHECK(ask(c).status == Status::Refused);
    mode = 4;
    r = ask(c);
    CHECK(r.status == Status::Truncated && !r.text.empty());
    mode = 5;
    CHECK(ask(c).status == Status::BadResponse);
    mode = 6;
    r = ask(c);
    CHECK(r.status == Status::ServerError && r.attempts == 3u && contains(r.error, "later"));
    mode = 7;
    r = ask(c);
    CHECK(r.status == Status::NotFound && contains(r.error, "nope"));
    mode = 8;
    const auto start = std::chrono::steady_clock::now();
    r = ask(c);
    CHECK(r.status == Status::RateLimited && r.attempts == 3u);
    CHECK(std::chrono::steady_clock::now() - start > std::chrono::milliseconds(550));  // Waited twice as told
    mode = 9;
    CHECK(ask(c).status == Status::BadResponse);

    LlmConfig nobody = c;
    nobody.base_url = "http://127.0.0.1:1";
    nobody.max_retries = 0u;
    r = ask(nobody);
    CHECK(r.status == Status::Network && !r.error.empty());
}

void test_cancel_and_timeout() {
    LocalServer server([](LocalServer& self, SOCKET s, const std::string&, int number) {
        if (number % 2 == 1) {
            LocalServer::write(s, std::string(kStreamHeader) + chunk(kAnthropicStream.substr(0, 300)));
        }
        for (int i = 0; i < 200 && !self.stopping(); ++i) {  // Then silence, until the client gives up
            fd_set readable;
            FD_ZERO(&readable);
            FD_SET(s, &readable);
            timeval tv{0, 20000};
            if (select(0, &readable, nullptr, nullptr, &tv) > 0) {
                break;
            }
        }
    });
    // Cancelled while waiting for the headers, and in the middle of the body.
    for (int round = 0; round < 6; ++round) {
        LlmClient client(local(server, Provider::Anthropic, "claude-opus-5-6"), make_http_transport());
        CancelToken cancel;
        std::thread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            cancel.cancel();
        });
        const auto start = std::chrono::steady_clock::now();
        const LlmResult r = client.complete({"s", "u", false}, cancel);
        canceller.join();
        CHECK(r.status == Status::Cancelled);
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(3));
    }
    LlmConfig c = local(server, Provider::Anthropic, "claude-opus-5-6");
    c.idle_timeout_seconds = 1u;
    c.max_retries = 0u;
    const LlmResult r = ask(c);
    CHECK(r.status == Status::Network && contains(r.error, "timed out"));
}

void test_transport_exception_safety() {
    LocalServer server([](LocalServer&, SOCKET s, const std::string&, int) {
        const std::string hdr = kStreamHeader;
        if (send(s, hdr.data(), static_cast<int>(hdr.size()), 0) <= 0) {
            return;
        }
        const std::string piece = chunk("data: payload_chunk_0123456789\n\n");
        for (int i = 0; i < 64; ++i) {
            if (send(s, piece.data(), static_cast<int>(piece.size()), 0) <= 0) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });

    auto transport = make_http_transport();
    for (int round = 0; round < 16; ++round) {
        HttpRequest req{};
        req.method = "GET";
        req.url = server.url() + "/stream";
        req.connect_timeout_ms = 5000u;
        req.idle_timeout_ms = 5000u;
        CancelToken cancel;
        bool caught = false;
        try {
            (void)transport->send(
                req,
                [](std::string_view) -> bool { throw std::runtime_error("on_data_boom"); },
                cancel);
        } catch (const std::runtime_error& ex) {
            caught = (std::string_view(ex.what()) == "on_data_boom");
        }
        CHECK(caught);
    }
}

#endif

}  // namespace

int main() {
    test_config();
    test_bodies();
    test_sse();
    test_refuses_unsafe_setups();
#if defined(_WIN32)
    test_streaming();
    test_streaming_is_live();
    test_unknown_response_format();
    test_gemini_troubles();
    test_limits_and_secrets();
    test_other_providers();
    test_errors_and_retries();
    test_cancel_and_timeout();
    test_transport_exception_safety();
#endif
    return test::finish("test_llm");
}
