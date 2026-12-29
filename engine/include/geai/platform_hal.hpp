#pragma once

#include "geai/types.hpp"

#include <chrono>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace geai::hal {

// ============================================================================
// Compile-Time Platform, Architecture & Backend Detection
// ============================================================================

enum class PlatformOS : u8 {
    Windows,
    Linux,
    MacOS,
    Unknown,
};

enum class RenderBackend : u8 {
    DirectX11,
    Vulkan,
    Metal,
    OpenGL,
    Software,
};

constexpr PlatformOS current_os() noexcept {
#if defined(_WIN32) || defined(_WIN64)
    return PlatformOS::Windows;
#elif defined(__linux__)
    return PlatformOS::Linux;
#elif defined(__APPLE__) && defined(__MACH__)
    return PlatformOS::MacOS;
#else
    return PlatformOS::Unknown;
#endif
}

constexpr RenderBackend default_render_backend() noexcept {
    switch (current_os()) {
        case PlatformOS::Windows:
            return RenderBackend::DirectX11;
        case PlatformOS::Linux:
            return RenderBackend::Vulkan;
        case PlatformOS::MacOS:
            return RenderBackend::Metal;
        case PlatformOS::Unknown:
        default:
            return RenderBackend::Software;
    }
}

constexpr const char* platform_name() noexcept {
    switch (current_os()) {
        case PlatformOS::Windows:
            return "Windows";
        case PlatformOS::Linux:
            return "Linux";
        case PlatformOS::MacOS:
            return "macOS";
        case PlatformOS::Unknown:
        default:
            return "Unknown";
    }
}

constexpr const char* render_backend_name(RenderBackend backend) noexcept {
    switch (backend) {
        case RenderBackend::DirectX11:
            return "DirectX11";
        case RenderBackend::Vulkan:
            return "Vulkan";
        case RenderBackend::Metal:
            return "Metal";
        case RenderBackend::OpenGL:
            return "OpenGL";
        case RenderBackend::Software:
            return "Software";
        default:
            return "Unknown";
    }
}

constexpr const char* shared_lib_extension() noexcept {
    switch (current_os()) {
        case PlatformOS::Windows:
            return ".dll";
        case PlatformOS::MacOS:
            return ".dylib";
        case PlatformOS::Linux:
        case PlatformOS::Unknown:
        default:
            return ".so";
    }
}

// ============================================================================
// System Hardware Query
// ============================================================================

struct SystemInfo {
    PlatformOS os = current_os();
    RenderBackend default_gpu = default_render_backend();
    u32 cpu_cores = 1u;
    u64 page_size_bytes = 4096u;
};

inline SystemInfo query_system_info() noexcept {
    SystemInfo info{};
    info.os = current_os();
    info.default_gpu = default_render_backend();

    const unsigned int hw_threads = std::thread::hardware_concurrency();
    info.cpu_cores = (hw_threads > 0u) ? static_cast<u32>(hw_threads) : 1u;

#if defined(_WIN32) || defined(_WIN64)
    SYSTEM_INFO sys_info{};
    ::GetSystemInfo(&sys_info);
    if (sys_info.dwPageSize > 0u) {
        info.page_size_bytes = static_cast<u64>(sys_info.dwPageSize);
    }
#else
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size > 0) {
        info.page_size_bytes = static_cast<u64>(page_size);
    }
#endif

    return info;
}

// ============================================================================
// High-Resolution Monotonic Clock
// ============================================================================

struct HighResClock {
    static u64 now_ns() noexcept {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    }

    static f64 now_sec() noexcept {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        return std::chrono::duration<f64>(now).count();
    }
};

// ============================================================================
// RAII Move-Only Dynamic Library Loader
// ============================================================================

namespace detail {

#if defined(_WIN32) || defined(_WIN64)
inline std::wstring utf8_to_wide(std::string_view utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int needed = ::MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) {
        return {};
    }
    std::wstring out(static_cast<usize>(needed), L'\0');
    (void)::MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed);
    return out;
}

inline std::string wide_to_utf8(std::wstring_view wide) {
    if (wide.empty()) {
        return {};
    }
    const int needed = ::WideCharToMultiByte(
        CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) {
        return {};
    }
    std::string out(static_cast<usize>(needed), '\0');
    (void)::WideCharToMultiByte(
        CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), needed, nullptr, nullptr);
    return out;
}
#endif

}  // namespace detail

class DynamicLibrary {
public:
    DynamicLibrary() noexcept = default;

    ~DynamicLibrary() noexcept {
        close();
    }

    DynamicLibrary(const DynamicLibrary&) = delete;
    DynamicLibrary& operator=(const DynamicLibrary&) = delete;

    DynamicLibrary(DynamicLibrary&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    DynamicLibrary& operator=(DynamicLibrary&& other) noexcept {
        if (this != &other) {
            close();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    bool open(const std::string& path, std::string& out_error) {
        close();
        out_error.clear();

        if (path.empty()) {
            out_error = "DynamicLibrary::open: path is empty";
            return false;
        }

#if defined(_WIN32) || defined(_WIN64)
        const std::wstring wpath = detail::utf8_to_wide(path);
        if (wpath.empty()) {
            out_error = "DynamicLibrary::open: invalid UTF-8 path";
            return false;
        }
        HMODULE mod = ::LoadLibraryW(wpath.c_str());
        if (mod == nullptr) {
            const DWORD err = ::GetLastError();
            out_error = format_win32_error(path, err);
            return false;
        }
        handle_ = static_cast<void*>(mod);
        return true;
#else
        void* mod = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (mod == nullptr) {
            const char* err = ::dlerror();
            out_error = "dlopen failed for '" + path + "': " + (err != nullptr ? err : "unknown error");
            return false;
        }
        handle_ = mod;
        return true;
#endif
    }

    void* symbol(const char* name) const noexcept {
        if (handle_ == nullptr || name == nullptr || name[0] == '\0') {
            return nullptr;
        }

#if defined(_WIN32) || defined(_WIN64)
        return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
        return ::dlsym(handle_, name);
#endif
    }

    void close() noexcept {
        if (handle_ == nullptr) {
            return;
        }

#if defined(_WIN32) || defined(_WIN64)
        ::FreeLibrary(static_cast<HMODULE>(handle_));
#else
        ::dlclose(handle_);
#endif
        handle_ = nullptr;
    }

    bool is_open() const noexcept {
        return handle_ != nullptr;
    }

    explicit operator bool() const noexcept {
        return is_open();
    }

private:
#if defined(_WIN32) || defined(_WIN64)
    static std::string format_win32_error(const std::string& path, DWORD err) {
        wchar_t* msg_buf = nullptr;
        const DWORD len = ::FormatMessageW(
            FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
            nullptr,
            err,
            MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
            reinterpret_cast<LPWSTR>(&msg_buf),
            0,
            nullptr);

        std::string message;
        if (len > 0 && msg_buf != nullptr) {
            message = detail::wide_to_utf8(std::wstring_view(msg_buf, len));
            while (!message.empty() &&
                   (message.back() == '\r' || message.back() == '\n' || message.back() == ' ')) {
                message.pop_back();
            }
            ::LocalFree(msg_buf);
        } else {
            message = "error code " + std::to_string(static_cast<u64>(err));
        }

        return "LoadLibraryW failed for '" + path + "': " + message;
    }
#endif

    void* handle_ = nullptr;
};

// ============================================================================
// Cross-Platform Path Utilities
// ============================================================================

struct PlatformPaths {
    static std::string normalize_separators(std::string_view input) {
        std::string out;
        out.reserve(input.size());
        const bool has_unc_prefix =
            input.size() >= 2u &&
            (input[0] == '/' || input[0] == '\\') &&
            (input[1] == '/' || input[1] == '\\');
        size_t start = 0u;
        if (has_unc_prefix) {
            out.append("//");
            start = 2u;
            while (start < input.size() && (input[start] == '/' || input[start] == '\\')) {
                ++start;
            }
        }
        for (size_t i = start; i < input.size(); ++i) {
            const char norm = (input[i] == '\\') ? '/' : input[i];
            if (norm == '/' && !out.empty() && out.back() == '/') {
                continue;
            }
            out.push_back(norm);
        }
        return out;
    }

    static std::string join_normalized(std::string_view a, std::string_view b) {
        std::string left = normalize_separators(a);
        std::string right = normalize_separators(b);

        while (!left.empty() && left.back() == '/' && left.size() > 1u &&
               !(left.size() == 3u && left[1] == ':')) {
            left.pop_back();
        }
        while (!right.empty() && right.front() == '/') {
            right.erase(right.begin());
        }

        if (left.empty()) {
            return right;
        }
        if (right.empty()) {
            return left;
        }
        if (left.back() == '/') {
            return left + right;
        }
        return left + '/' + right;
    }

    static std::string executable_dir() {
#if defined(_WIN32) || defined(_WIN64)
        std::vector<wchar_t> buffer(MAX_PATH, L'\0');
        for (;;) {
            const DWORD copied = ::GetModuleFileNameW(
                nullptr,
                buffer.data(),
                static_cast<DWORD>(buffer.size()));
            if (copied == 0u) {
                return {};
            }
            if (copied < static_cast<DWORD>(buffer.size()) - 1u) {
                const std::filesystem::path p(std::wstring_view(buffer.data(), copied));
                return normalize_separators(detail::wide_to_utf8(p.parent_path().wstring()));
            }
            buffer.resize(buffer.size() * 2u, L'\0');
        }
#elif defined(__linux__)
        std::vector<char> buffer(1024u, '\0');
        for (;;) {
            const ssize_t copied = ::readlink("/proc/self/exe", buffer.data(), buffer.size() - 1u);
            if (copied < 0) {
                return {};
            }
            if (static_cast<usize>(copied) < buffer.size() - 1u) {
                const std::string exe_path(buffer.data(), static_cast<usize>(copied));
                const std::filesystem::path p(exe_path);
                return normalize_separators(p.parent_path().string());
            }
            buffer.resize(buffer.size() * 2u, '\0');
        }
#elif defined(__APPLE__)
        uint32_t size = 0;
        (void)::_NSGetExecutablePath(nullptr, &size);
        if (size == 0) {
            return {};
        }
        std::vector<char> buffer(size, '\0');
        if (::_NSGetExecutablePath(buffer.data(), &size) != 0) {
            return {};
        }
        const std::filesystem::path p(buffer.data());
        return normalize_separators(p.parent_path().string());
#else
        return {};
#endif
    }

    static std::string temp_dir() {
        std::error_code ec;
        const std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
        if (!ec && !tmp.empty()) {
#if defined(_WIN32) || defined(_WIN64)
            return normalize_separators(detail::wide_to_utf8(tmp.wstring()));
#else
            return normalize_separators(tmp.string());
#endif
        }

#if defined(_WIN32) || defined(_WIN64)
        wchar_t buffer[MAX_PATH + 1]{};
        const DWORD len = ::GetTempPathW(static_cast<DWORD>(MAX_PATH + 1), buffer);
        if (len > 0u && len <= MAX_PATH) {
            return normalize_separators(detail::wide_to_utf8(std::wstring_view(buffer, len)));
        }
        return {};
#else
        return "/tmp";
#endif
    }
};

// ============================================================================
// Abstract Platform Backend Interfaces
// ============================================================================

class IWindowBackend {
public:
    virtual ~IWindowBackend() = default;

    virtual bool create(const char* title, u32 width, u32 height) = 0;
    virtual void destroy() = 0;
    virtual bool poll_events() = 0;
    virtual bool is_open() const = 0;
    virtual u32 width() const = 0;
    virtual u32 height() const = 0;
    virtual void* native_handle() const = 0;
};

class IAudioBackend {
public:
    virtual ~IAudioBackend() = default;

    virtual bool initialize(u32 sample_rate, u32 channels) = 0;
    virtual void shutdown() = 0;
    virtual bool submit_pcm_f32(const f32* samples, usize frame_count) = 0;
    virtual bool is_initialized() const = 0;
    virtual u32 sample_rate() const = 0;
    virtual u32 channels() const = 0;
};

class IRenderBackend {
public:
    virtual ~IRenderBackend() = default;

    virtual RenderBackend type() const noexcept = 0;
    virtual bool initialize(void* native_window_handle, u32 width, u32 height) = 0;
    virtual void shutdown() = 0;
    virtual void resize(u32 width, u32 height) = 0;
    virtual void begin_frame(f32 r, f32 g, f32 b, f32 a) = 0;
    virtual void end_frame(bool vsync) = 0;
    virtual bool is_initialized() const = 0;
};

}  // namespace geai::hal
