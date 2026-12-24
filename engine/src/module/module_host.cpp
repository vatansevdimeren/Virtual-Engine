#include "geai/module_host.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <utility>

#if GEAI_PLATFORM_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace geai::module {

namespace {

std::atomic<u64> g_shadow_counter{1ULL};

#if GEAI_PLATFORM_WINDOWS

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) {
        return {};
    }
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) {
        return {};
    }
    std::wstring out(static_cast<usize>(needed), L'\0');
    (void)MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

std::string format_win32_error(DWORD code) {
    LPSTR buf = nullptr;
    const DWORD len = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr,
        code,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf),
        0,
        nullptr);
    std::string msg;
    if (len > 0 && buf != nullptr) {
        msg.assign(buf, len);
        while (!msg.empty() && (msg.back() == '\r' || msg.back() == '\n' || msg.back() == ' ')) {
            msg.pop_back();
        }
        LocalFree(buf);
    } else {
        msg = "Win32 error " + std::to_string(static_cast<u64>(code));
    }
    return msg;
}

bool get_file_mtime_ns(const std::filesystem::path& p, i64& out_ns) noexcept {
    std::error_code ec;
    const auto ft = std::filesystem::last_write_time(p, ec);
    if (ec) {
        return false;
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count();
    out_ns = static_cast<i64>(ns);
    return true;
}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace

ModuleHost::~ModuleHost() noexcept {
    unload(nullptr);
}

ModuleHost::ModuleHost(ModuleHost&& other) noexcept
    : lib_handle_(other.lib_handle_),
      exports_(other.exports_),
      source_path_(std::move(other.source_path_)),
      shadow_path_(std::move(other.shadow_path_)),
      manifests_(std::move(other.manifests_)),
      loaded_mtime_ns_(other.loaded_mtime_ns_),
      reload_count_(other.reload_count_) {
    other.lib_handle_ = nullptr;
    other.exports_ = nullptr;
    other.loaded_mtime_ns_ = 0;
    other.reload_count_ = 0;
}

ModuleHost& ModuleHost::operator=(ModuleHost&& other) noexcept {
    if (this != &other) {
        unload(nullptr);
        lib_handle_ = other.lib_handle_;
        exports_ = other.exports_;
        source_path_ = std::move(other.source_path_);
        shadow_path_ = std::move(other.shadow_path_);
        manifests_ = std::move(other.manifests_);
        loaded_mtime_ns_ = other.loaded_mtime_ns_;
        reload_count_ = other.reload_count_;

        other.lib_handle_ = nullptr;
        other.exports_ = nullptr;
        other.loaded_mtime_ns_ = 0;
        other.reload_count_ = 0;
    }
    return *this;
}

bool ModuleHost::load(const std::string& dll_path, std::string& out_error) {
    out_error.clear();
    unload(nullptr);

#if !GEAI_PLATFORM_WINDOWS
    (void)dll_path;
    out_error = "ModuleHost dynamic DLL loading is only implemented on Windows";
    return false;
#else
    if (dll_path.empty()) {
        out_error = "DLL path is empty";
        return false;
    }

    const std::filesystem::path src_path(utf8_to_wide(dll_path));
    std::error_code ec;
    if (!std::filesystem::exists(src_path, ec) || ec) {
        out_error = "Module DLL not found: " + dll_path;
        return false;
    }
    if (!std::filesystem::is_regular_file(src_path, ec) || ec) {
        out_error = "Module DLL path is not a regular file: " + dll_path;
        return false;
    }

    i64 mtime_ns = 0;
    if (!get_file_mtime_ns(src_path, mtime_ns)) {
        out_error = "Failed to query modification time for: " + dll_path;
        return false;
    }

    const u64 counter = g_shadow_counter.fetch_add(1ULL, std::memory_order_relaxed);
    const std::filesystem::path parent = src_path.parent_path();
    const std::filesystem::path stem = src_path.stem();
    const std::string shadow_suffix = ".loaded_" + std::to_string(counter) + ".dll";
    const std::filesystem::path shadow_fs_path =
        parent / (stem.string() + shadow_suffix);

    std::filesystem::copy_file(src_path, shadow_fs_path, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        out_error = "Failed to copy shadow DLL: " + ec.message();
        return false;
    }

    const std::wstring shadow_w = shadow_fs_path.wstring();
    HMODULE mod = LoadLibraryW(shadow_w.c_str());
    if (mod == nullptr) {
        const DWORD err = GetLastError();
        std::error_code rm_ec;
        (void)std::filesystem::remove(shadow_fs_path, rm_ec);
        out_error = "LoadLibraryW failed for '" + shadow_fs_path.string() + "': " + format_win32_error(err);
        return false;
    }

    const FARPROC raw_sym = GetProcAddress(mod, GEAI_MODULE_ENTRY_SYMBOL);
    if (raw_sym == nullptr) {
        FreeLibrary(mod);
        std::error_code rm_ec;
        (void)std::filesystem::remove(shadow_fs_path, rm_ec);
        out_error = "Missing entry point symbol '" GEAI_MODULE_ENTRY_SYMBOL "' in: " + dll_path;
        return false;
    }

    const auto entry_fn = reinterpret_cast<GeaiModuleEntryFn>(reinterpret_cast<void*>(raw_sym));
    const GeaiModuleExports* exp = entry_fn();
    if (exp == nullptr) {
        FreeLibrary(mod);
        std::error_code rm_ec;
        (void)std::filesystem::remove(shadow_fs_path, rm_ec);
        out_error = "Entry point returned null GeaiModuleExports for: " + dll_path;
        return false;
    }

    if (exp->api_version != GEAI_MODULE_API_VERSION) {
        FreeLibrary(mod);
        std::error_code rm_ec;
        (void)std::filesystem::remove(shadow_fs_path, rm_ec);
        out_error = "API version mismatch in '" + dll_path + "': expected " +
                    std::to_string(GEAI_MODULE_API_VERSION) + ", got " +
                    std::to_string(exp->api_version);
        return false;
    }

    std::vector<GeaiSystemManifest> collected;
    if (exp->system_count > 0 && exp->get_manifest != nullptr) {
        collected.reserve(exp->system_count);
        for (u32 i = 0; i < exp->system_count; ++i) {
            const GeaiSystemManifest* m = exp->get_manifest(i);
            if (m != nullptr) {
                collected.push_back(*m);
            }
        }
    }

    lib_handle_ = static_cast<void*>(mod);
    exports_ = exp;
    source_path_ = dll_path;
    shadow_path_ = shadow_fs_path.string();
    manifests_ = std::move(collected);
    loaded_mtime_ns_ = mtime_ns;
    return true;
#endif
}

bool ModuleHost::check_and_reload(GeaiHostContext* ctx, std::string& out_error) {
    out_error.clear();

#if !GEAI_PLATFORM_WINDOWS
    (void)ctx;
    return false;
#else
    if (!is_loaded() || source_path_.empty()) {
        return false;
    }

    const std::filesystem::path src_path(utf8_to_wide(source_path_));
    i64 current_mtime_ns = 0;
    if (!get_file_mtime_ns(src_path, current_mtime_ns)) {
        // File might be mid-write by the compiler; wait for next poll.
        return false;
    }

    if (current_mtime_ns <= loaded_mtime_ns_) {
        return false;
    }

    const std::string saved_source = source_path_;
    const u32 next_reload_count = reload_count_ + 1u;

    unload(nullptr);

    if (!load(saved_source, out_error)) {
        return false;
    }

    reload_count_ = next_reload_count;

    if (exports_ != nullptr && exports_->on_hot_reload != nullptr) {
        const int rc = exports_->on_hot_reload(ctx);
        if (rc != 0) {
            out_error = "on_hot_reload failed with code " + std::to_string(rc);
            return false;
        }
    }

    return true;
#endif
}

void ModuleHost::unload(GeaiHostContext* ctx) {
    if (ctx != nullptr && exports_ != nullptr && exports_->on_shutdown != nullptr) {
        exports_->on_shutdown(ctx);
    }

#if GEAI_PLATFORM_WINDOWS
    if (lib_handle_ != nullptr) {
        FreeLibrary(static_cast<HMODULE>(lib_handle_));
        lib_handle_ = nullptr;
    }
    if (!shadow_path_.empty()) {
        std::error_code ec;
        (void)std::filesystem::remove(std::filesystem::path(utf8_to_wide(shadow_path_)), ec);
        shadow_path_.clear();
    }
#else
    lib_handle_ = nullptr;
    shadow_path_.clear();
#endif

    exports_ = nullptr;
    manifests_.clear();
    source_path_.clear();
    loaded_mtime_ns_ = 0;
}

}  // namespace geai::module
