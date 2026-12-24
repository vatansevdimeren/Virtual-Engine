#pragma once

#include "geai/types.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace geai::ai {

// ============================================================================
// Built-in LLM client: talks HTTP directly to Anthropic, OpenAI, Gemini, or any server with the
// OpenAI chat completions API (Ollama, LM Studio, llama.cpp, ...). No SDK, no MCP.
// ============================================================================

// Set from any thread to stop a running request.
class CancelToken {
public:
    void cancel() noexcept { flag_.store(true, std::memory_order_release); }
    void reset() noexcept { flag_.store(false, std::memory_order_release); }
    bool is_cancelled() const noexcept { return flag_.load(std::memory_order_acquire); }

private:
    std::atomic<bool> flag_{false};
};

// ----------------------------------------------------------------------------
// HTTP
// ----------------------------------------------------------------------------

using Headers = std::vector<std::pair<std::string, std::string>>;

struct HttpRequest {
    std::string method = "POST";
    std::string url;
    Headers headers;
    std::string body;
    u32 connect_timeout_ms = 15000u;
    u32 idle_timeout_ms = 600000u;   // Longest wait for the next piece of the answer
};

struct HttpResponse {
    enum class Outcome : u8 { Ok, Cancelled, Failed };
    Outcome outcome = Outcome::Failed;
    u32 status = 0u;
    std::string content_type;
    std::string retry_after;
    std::string error;               // If Failed: what went wrong, without secrets
    bool permanent = false;          // If Failed: trying again at once would not help
    bool bad_address = false;        // If Failed: because the URL is unusable
};

class HttpTransport {
public:
    virtual ~HttpTransport() = default;
    // Blocks. on_data receives the body in pieces and returns false to stop early.
    virtual HttpResponse send(const HttpRequest& request, const std::function<bool(std::string_view)>& on_data,
                              const CancelToken& cancel) = 0;
};

// WinHTTP on Windows; elsewhere a transport whose requests fail. Certificates are verified,
// redirects are not followed (they could carry the key to another host).
std::unique_ptr<HttpTransport> make_http_transport();

// ----------------------------------------------------------------------------
// Configuration
// ----------------------------------------------------------------------------

enum class Provider : u8 { Anthropic, OpenAI, Gemini, Compatible };

const char* provider_name(Provider provider) noexcept;
bool parse_provider(std::string_view name, Provider& out) noexcept;

struct LlmConfig {
    Provider provider = Provider::Anthropic;
    std::string base_url;            // Without a trailing slash
    std::string model;               // May be empty for Compatible: the first local model is used
    std::string api_key;
    std::string key_source;          // Where the key came from, for messages; never the key
    std::string effort = "medium";   // Anthropic only
    u32 max_output_tokens = 0u;      // 0 = suitable for the provider
    u32 idle_timeout_seconds = 600u;
    u32 max_retries = 4u;
    u32 retry_base_ms = 1000u;
    bool is_fallback = false;        // Nobody chose anything: a local Ollama server is just tried
};

using EnvironmentLookup = std::function<std::string(const char*)>;
std::string read_environment(const char* name);

struct ConfigOverrides {             // From the command line; empty = not given
    std::string provider;
    std::string model;
    std::string base_url;
};

// Order of precedence: overrides, GEAI_PROVIDER / GEAI_MODEL / GEAI_BASE_URL / GEAI_API_KEY, the
// JSON file (its text; "" if there is none), then whichever of ANTHROPIC_API_KEY, OPENAI_API_KEY,
// GEMINI_API_KEY is set, and finally a local Ollama server.
// A key only goes where it belongs: the GEAI_ variables and the entries of the file are ignored if
// they are for another provider than the one chosen, and a key from the environment is not combined
// with an address from the file, which may have come with somebody else's project.
// File: {"provider","model","base_url","api_key","effort","max_output_tokens","idle_timeout_seconds"}
bool resolve_config(const ConfigOverrides& overrides, std::string_view file_text, const EnvironmentLookup& env,
                    LlmConfig& out, std::string& error);

// ----------------------------------------------------------------------------
// Client
// ----------------------------------------------------------------------------

struct LlmRequest {
    std::string system;              // Large and stable: cached by the provider where possible
    std::string user;
    bool json = false;               // Ask for a JSON object where the provider supports it
};

struct LlmResult {
    enum class Status : u8 {
        Ok, Cancelled, BadConfig, Network, Auth, NotFound, BadRequest, RateLimited, ServerError,
        Refused, Truncated, BadResponse
    };
    Status status = Status::BadConfig;
    std::string text;
    std::string error;               // For people; never contains the key
    std::string model;               // The one that answered
    u64 input_tokens = 0u;
    u64 output_tokens = 0u;
    u32 attempts = 0u;
    bool permanent = false;          // Do not try again automatically
    bool prompt_cut = false;         // A local server seems to have read only a part of the request

    bool ok() const noexcept { return status == Status::Ok; }
};

struct LlmProgress {
    usize characters = 0u;           // Received so far
    u32 attempt = 1u;
    bool waiting_to_retry = false;
    bool unreachable = false;        // Why it waits: there was no connection, otherwise the service is busy
};

// Is the configuration usable? Sends nothing.
LlmResult check_config(const LlmConfig& config);

// The model to use if none was chosen: the first one that can write texts.
std::string pick_model(const std::vector<std::string>& names);

// What the director needs from a model; tests provide scripted ones.
class LanguageModel {
public:
    virtual ~LanguageModel() = default;
    virtual LlmResult complete(const LlmRequest& request, const CancelToken& cancel,
                               const std::function<void(const LlmProgress&)>& on_progress) = 0;
};

class LlmClient final : public LanguageModel {
public:
    LlmClient(LlmConfig config, std::unique_ptr<HttpTransport> transport);

    LlmResult complete(const LlmRequest& request, const CancelToken& cancel,
                       const std::function<void(const LlmProgress&)>& on_progress = {}) override;

    // Names of the models the endpoint offers. Gives up soon if there is no answer.
    LlmResult list_models(std::vector<std::string>& out, const CancelToken& cancel);

    const LlmConfig& config() const noexcept { return config_; }

private:
    LlmResult attempt(const LlmRequest& request, const CancelToken& cancel,
                      const std::function<void(usize)>& on_characters, u32& retry_after_ms);
    HttpRequest base_request(std::string path) const;
    std::string tidy(std::string text) const;  // Removes the key, then shortens

    LlmConfig config_;
    std::unique_ptr<HttpTransport> transport_;
    bool json_mode_ = true;          // Cleared if the server does not know "json_object"
    bool system_role_ = true;        // Gemini: cleared if the model takes no instructions of their own
};

// Builds the request body; separate so that it can be inspected.
std::string build_request_body(const LlmConfig& config, const LlmRequest& request);

// Splits a server-sent event stream into the data of its events.
class SseParser {
public:
    // Calls on_event for each complete event; stops and returns false if it returns false.
    bool feed(std::string_view bytes, const std::function<bool(std::string_view data)>& on_event);
    bool finish(const std::function<bool(std::string_view data)>& on_event);  // End of the stream
    bool overflowed() const noexcept { return overflowed_; }  // A single event was unreasonably long

private:
    bool line(std::string_view text, const std::function<bool(std::string_view data)>& on_event);
    std::string buffer_;
    std::string data_;
    bool has_data_ = false;
    bool overflowed_ = false;
};

}  // namespace geai::ai
