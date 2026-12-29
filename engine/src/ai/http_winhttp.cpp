#include "geai/llm.hpp"

#include <algorithm>
#include <cstdlib>
#include <cwchar>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <winhttp.h>
#endif

namespace geai::ai {

#if defined(_WIN32)

namespace {

std::wstring to_wide(std::string_view utf8) {
    if (utf8.empty() || utf8.size() > 0x7FFFFFFFu) {
        return {};
    }
    const int length = static_cast<int>(utf8.size());
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), length, nullptr, 0);
    std::wstring wide(static_cast<usize>(std::max(n, 0)), L'\0');
    if (n > 0) {
        MultiByteToWideChar(CP_UTF8, 0, utf8.data(), length, wide.data(), n);
    }
    return wide;
}

std::string to_utf8(std::wstring_view wide) {
    if (wide.empty() || wide.size() > 0x7FFFFFFFu) {
        return {};
    }
    const int length = static_cast<int>(wide.size());
    const int n = WideCharToMultiByte(CP_UTF8, 0, wide.data(), length, nullptr, 0, nullptr, nullptr);
    std::string text(static_cast<usize>(std::max(n, 0)), '\0');
    if (n > 0) {
        WideCharToMultiByte(CP_UTF8, 0, wide.data(), length, text.data(), n, nullptr, nullptr);
    }
    return text;
}

std::string describe(DWORD code) {
    switch (code) {
        case ERROR_WINHTTP_TIMEOUT: return "server timed out";
        case ERROR_WINHTTP_NAME_NOT_RESOLVED: return "could not resolve server host name; check your internet connection";
        case ERROR_WINHTTP_CANNOT_CONNECT: return "could not connect to server; is it running?";
        case ERROR_WINHTTP_CONNECTION_ERROR: return "connection was lost";
        case ERROR_WINHTTP_SECURE_FAILURE: return "server certificate or secure connection is invalid";
        case ERROR_WINHTTP_INVALID_URL:
        case ERROR_WINHTTP_UNRECOGNIZED_SCHEME: return "invalid URL";
        case ERROR_WINHTTP_INVALID_SERVER_RESPONSE: return "server returned an unreadable response";
        default: return "network error " + std::to_string(code);
    }
}

void set_error(HttpResponse& response, DWORD code) {
    response.error = describe(code);
    response.bad_address = code == ERROR_WINHTTP_INVALID_URL || code == ERROR_WINHTTP_UNRECOGNIZED_SCHEME;
    response.permanent = response.bad_address || code == ERROR_WINHTTP_SECURE_FAILURE;
}

// Closes a WinHTTP handle at the end of the scope.
struct Handle {
    HINTERNET h = nullptr;
    Handle() = default;
    explicit Handle(HINTERNET handle) : h(handle) {}
    ~Handle() { close(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    void close() noexcept {
        if (h != nullptr) {
            WinHttpCloseHandle(h);
            h = nullptr;
        }
    }
    explicit operator bool() const noexcept { return h != nullptr; }
};

// State shared with WinHTTP's worker threads for one request.
struct Operation {
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);    // The pending call completed
    HANDLE closed = CreateEventW(nullptr, TRUE, FALSE, nullptr);   // No further callbacks will come
    std::atomic<DWORD> error{0};
    std::atomic<DWORD> bytes{0};

    Operation() = default;
    ~Operation() {
        if (done != nullptr) {
            CloseHandle(done);
        }
        if (closed != nullptr) {
            CloseHandle(closed);
        }
    }
    Operation(const Operation&) = delete;
    Operation& operator=(const Operation&) = delete;
};

void CALLBACK on_status(HINTERNET, DWORD_PTR context, DWORD status, LPVOID info, DWORD length) {
    auto* op = reinterpret_cast<Operation*>(context);
    if (op == nullptr) {
        return;
    }
    switch (status) {
        case WINHTTP_CALLBACK_STATUS_SENDREQUEST_COMPLETE:
        case WINHTTP_CALLBACK_STATUS_HEADERS_AVAILABLE:
            SetEvent(op->done);
            break;
        case WINHTTP_CALLBACK_STATUS_DATA_AVAILABLE:
            op->bytes.store(info != nullptr ? *static_cast<const DWORD*>(info) : 0);
            SetEvent(op->done);
            break;
        case WINHTTP_CALLBACK_STATUS_READ_COMPLETE:
            op->bytes.store(length);
            SetEvent(op->done);
            break;
        case WINHTTP_CALLBACK_STATUS_REQUEST_ERROR: {
            const auto* result = static_cast<const WINHTTP_ASYNC_RESULT*>(info);
            op->error.store(result != nullptr && result->dwError != 0 ? result->dwError : ERROR_WINHTTP_INTERNAL_ERROR);
            SetEvent(op->done);
            break;
        }
        case WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING:
            SetEvent(op->closed);
            break;
        default:
            break;
    }
}

std::string header(HINTERNET request, DWORD which) {
    DWORD bytes = 0;
    WinHttpQueryHeaders(request, which, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER, &bytes,
                        WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0) {
        return {};
    }
    std::wstring value(bytes / sizeof(wchar_t), L'\0');
    if (WinHttpQueryHeaders(request, which, WINHTTP_HEADER_NAME_BY_INDEX, value.data(), &bytes,
                            WINHTTP_NO_HEADER_INDEX) == FALSE) {
        return {};
    }
    value.resize(bytes / sizeof(wchar_t));
    return to_utf8(value);
}

bool is_valid_header_name(std::string_view name) noexcept {
    if (name.empty()) {
        return false;
    }
    for (const unsigned char c : name) {
        const bool is_alpha = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        const bool is_digit = (c >= '0' && c <= '9');
        const bool is_tchar = is_alpha || is_digit ||
                              c == '!' || c == '#' || c == '$' || c == '%' || c == '&' ||
                              c == '\'' || c == '*' || c == '+' || c == '-' || c == '.' ||
                              c == '^' || c == '_' || c == '`' || c == '|' || c == '~';
        if (!is_tchar) {
            return false;
        }
    }
    return true;
}

bool is_valid_header_value(std::string_view value) noexcept {
    for (const char c : value) {
        if (c == '\r' || c == '\n' || c == '\0') {
            return false;
        }
    }
    return true;
}

class WinHttpTransport final : public HttpTransport {
public:
    HttpResponse send(const HttpRequest& request, const std::function<bool(std::string_view)>& on_data,
                      const CancelToken& cancel) override {
        HttpResponse response{};
        const auto fail = [&](DWORD code) {
            response.outcome = HttpResponse::Outcome::Failed;
            set_error(response, code);
            return response;
        };

        if (request.url.find('\0') != std::string::npos) {
            return fail(ERROR_WINHTTP_INVALID_URL);
        }
        const std::wstring url = to_wide(request.url);
        URL_COMPONENTS parts{};
        parts.dwStructSize = sizeof(parts);
        parts.dwHostNameLength = static_cast<DWORD>(-1);
        parts.dwUrlPathLength = static_cast<DWORD>(-1);
        parts.dwExtraInfoLength = static_cast<DWORD>(-1);
        if (url.empty() || WinHttpCrackUrl(url.c_str(), 0, 0, &parts) == FALSE || parts.dwHostNameLength == 0) {
            return fail(ERROR_WINHTTP_INVALID_URL);
        }
        if (parts.nScheme != INTERNET_SCHEME_HTTP && parts.nScheme != INTERNET_SCHEME_HTTPS) {
            return fail(ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
        }
        const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
        std::wstring lower_host = host;
        for (wchar_t& ch : lower_host) {
            if (ch >= L'A' && ch <= L'Z') {
                ch = static_cast<wchar_t>(ch - L'A' + L'a');
            }
        }
        std::wstring path(parts.lpszUrlPath, parts.dwUrlPathLength);
        path.append(parts.lpszExtraInfo, parts.dwExtraInfoLength);
        const bool secure = parts.nScheme == INTERNET_SCHEME_HTTPS;
        const bool local = lower_host == L"localhost" || lower_host == L"127.0.0.1" ||
                           lower_host == L"[::1]" || lower_host == L"::1";

        // Declared before the handles, so that it outlives all callbacks.
        Operation op;
        if (op.done == nullptr || op.closed == nullptr) {
            return fail(GetLastError());
        }
        const Handle session(WinHttpOpen(L"geai/0.1",
                                         local ? WINHTTP_ACCESS_TYPE_NO_PROXY : WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                         WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, WINHTTP_FLAG_ASYNC));
        if (!session) {
            return fail(GetLastError());
        }
        DWORD protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
        if (WinHttpSetOption(session.h, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols)) == FALSE) {
            protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;  // Windows 10 has no TLS 1.3
            if (WinHttpSetOption(session.h, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols)) == FALSE) {
                return fail(GetLastError());
            }
        }
        const int connect_ms = static_cast<int>(std::min<u32>(request.connect_timeout_ms, 0x7FFFFFFFu));
        const int idle_ms = static_cast<int>(std::min<u32>(request.idle_timeout_ms, 0x7FFFFFFFu));
        WinHttpSetTimeouts(session.h, connect_ms, connect_ms, idle_ms, idle_ms);
        // Since Windows 10 the headers have a limit of their own, 90 seconds by default.
        DWORD header_ms = static_cast<DWORD>(idle_ms);
        WinHttpSetOption(session.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, &header_ms, sizeof(header_ms));

        const Handle connection(WinHttpConnect(session.h, host.c_str(), parts.nPort, 0));
        if (!connection) {
            return fail(GetLastError());
        }
        Handle http(WinHttpOpenRequest(connection.h, to_wide(request.method).c_str(), path.empty() ? L"/" : path.c_str(),
                                       nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                       secure ? WINHTTP_FLAG_SECURE : 0));
        if (!http) {
            return fail(GetLastError());
        }
        DWORD no_redirects = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        DWORD_PTR context = reinterpret_cast<DWORD_PTR>(&op);
        if (WinHttpSetOption(http.h, WINHTTP_OPTION_REDIRECT_POLICY, &no_redirects, sizeof(no_redirects)) == FALSE ||
            WinHttpSetOption(http.h, WINHTTP_OPTION_CONTEXT_VALUE, &context, sizeof(context)) == FALSE) {
            return fail(GetLastError());
        }
        for (const auto& [name, value] : request.headers) {
            if (!is_valid_header_name(name) || !is_valid_header_value(value)) {
                return fail(ERROR_INVALID_PARAMETER);
            }
            const std::wstring line = to_wide(name + ": " + value);
            if (WinHttpAddRequestHeaders(http.h, line.c_str(), static_cast<DWORD>(line.size()),
                                         WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE) == FALSE) {
                return fail(GetLastError());
            }
        }
        std::vector<char> buffer(16384u);
        if (WinHttpSetStatusCallback(http.h, &on_status,
                                     WINHTTP_CALLBACK_FLAG_ALL_COMPLETIONS | WINHTTP_CALLBACK_FLAG_HANDLES,
                                     0) == WINHTTP_INVALID_STATUS_CALLBACK) {
            return fail(GetLastError());
        }

        // Closing cancels whatever is pending. op and buffer may only go away once WinHTTP has
        // confirmed that it will not touch them any more — including when run() or on_data throws.
        struct AsyncCloseGuard {
            Handle& handle;
            Operation& operation;
            AsyncCloseGuard(Handle& h, Operation& op_ref) noexcept : handle(h), operation(op_ref) {}
            ~AsyncCloseGuard() noexcept {
                if (handle) {
                    handle.close();
                    WaitForSingleObject(operation.closed, INFINITE);
                }
            }
            AsyncCloseGuard(const AsyncCloseGuard&) = delete;
            AsyncCloseGuard& operator=(const AsyncCloseGuard&) = delete;
        } close_guard{http, op};

        run(http.h, request, buffer, op, on_data, cancel, response);
        return response;
    }

private:
    enum class Wait { Done, Failed, Cancelled };

    static Wait wait(Operation& op, const CancelToken& cancel) {
        while (WaitForSingleObject(op.done, 25) == WAIT_TIMEOUT) {
            if (cancel.is_cancelled()) {
                return Wait::Cancelled;
            }
        }
        if (cancel.is_cancelled()) {
            return Wait::Cancelled;
        }
        return op.error.load() == 0 ? Wait::Done : Wait::Failed;
    }

    static void run(HINTERNET http, const HttpRequest& request, std::vector<char>& buffer, Operation& op,
                    const std::function<bool(std::string_view)>& on_data, const CancelToken& cancel,
                    HttpResponse& response) {
        response.outcome = HttpResponse::Outcome::Failed;
        // Returns true if the asynchronous call that just started has completed successfully.
        const auto fail = [&](DWORD code) {
            set_error(response, code);
            return false;
        };
        const auto completed = [&](BOOL started) {
            if (started == FALSE) {
                return fail(GetLastError());
            }
            switch (wait(op, cancel)) {
                case Wait::Done: return true;
                case Wait::Cancelled: response.outcome = HttpResponse::Outcome::Cancelled; return false;
                case Wait::Failed:
                default: return fail(op.error.load());
            }
        };

        if (request.body.size() > 0x7FFFFFFFu) {
            response.error = "the request is too large";
            return;
        }
        const DWORD size = static_cast<DWORD>(request.body.size());
        // WinHTTP only reads from the body, although the parameter is not const.
        void* body = size == 0 ? WINHTTP_NO_REQUEST_DATA : const_cast<char*>(request.body.data());
        if (!completed(WinHttpSendRequest(http, WINHTTP_NO_ADDITIONAL_HEADERS, 0, body, size, size,
                                          reinterpret_cast<DWORD_PTR>(&op))) ||
            !completed(WinHttpReceiveResponse(http, nullptr))) {
            return;
        }

        DWORD status = 0;
        DWORD bytes = sizeof(status);
        WinHttpQueryHeaders(http, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                            &status, &bytes, WINHTTP_NO_HEADER_INDEX);
        response.status = status;
        response.content_type = header(http, WINHTTP_QUERY_CONTENT_TYPE);
        response.retry_after = header(http, WINHTTP_QUERY_RETRY_AFTER);

        for (;;) {
            // Reading alone would wait until the buffer is full; the answer should arrive live.
            if (!completed(WinHttpQueryDataAvailable(http, nullptr))) {
                return;
            }
            const DWORD available = op.bytes.load();
            if (available == 0) {
                break;  // End of the body
            }
            if (!completed(WinHttpReadData(http, buffer.data(),
                                           std::min(available, static_cast<DWORD>(buffer.size())), nullptr))) {
                return;
            }
            const DWORD received = op.bytes.load();
            if (received == 0) {
                break;  // End of the body
            }
            if (on_data && !on_data(std::string_view(buffer.data(), received))) {
                break;
            }
        }
        response.outcome = HttpResponse::Outcome::Ok;
    }
};

}  // namespace

std::unique_ptr<HttpTransport> make_http_transport() {
    return std::make_unique<WinHttpTransport>();
}

std::string read_environment(const char* name) {
    const std::wstring wide_name = to_wide(name);
    std::wstring value(256u, L'\0');
    for (;;) {
        const DWORD n = GetEnvironmentVariableW(wide_name.c_str(), value.data(), static_cast<DWORD>(value.size()));
        if (n == 0) {
            return {};
        }
        if (n < value.size()) {
            value.resize(n);
            return to_utf8(value);
        }
        value.resize(n);
    }
}

#else

namespace {

class NoTransport final : public HttpTransport {
public:
    HttpResponse send(const HttpRequest&, const std::function<bool(std::string_view)>&, const CancelToken&) override {
        HttpResponse response{};
        response.error = "network access is only implemented for Windows";
        return response;
    }
};

}  // namespace

std::unique_ptr<HttpTransport> make_http_transport() {
    return std::make_unique<NoTransport>();
}

std::string read_environment(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
}

#endif

}  // namespace geai::ai
