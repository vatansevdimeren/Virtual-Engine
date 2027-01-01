// ============================================================================
// Hot-Reloadable Multi-DLL Orchestrator Overview (module_host.cpp)
// ============================================================================
// Implements ModuleHost (single gameplay DLL lifecycle) and
// MultiModuleOrchestrator (multi-DLL deterministic scheduler & state manager):
//
//   1. Shadow-copy DLL loading:
//      The OS loader locks any mapped DLL file on disk. Before calling
//      LoadLibraryExW / dlopen, shadow_load_dll() copies the module to a
//      unique temporary path under <temp>/geai_shadows/ so MSVC (or the host
//      toolchain) can recompile and overwrite the original .dll while the
//      engine stays live.
//
//   2. SEH crash isolation:
//      On MSVC, every module callback (entry point, get_manifest, on_init,
//      on_hot_reload, on_tick, on_shutdown, state_hash) executes inside a
//      __try / __except guard. Faults (e.g. ACCESS_VIOLATION, STACK_OVERFLOW)
//      are captured as CrashDiagnostic records instead of terminating the host.
//
//   3. Deterministic (phase, name) topological scheduling & parallel batches:
//      finalize_schedule() validates all cross-DLL GeaiSystemManifest
//      contracts via conflict::analyze_systems() and produces a deterministic
//      execution order. compute_parallel_batches() groups adjacent systems in
//      the same phase that share no module state, no `after` dependency, no
//      R/W component hazard, and no event publisher/subscriber edge.
//
//   4. Per-tick GeaiEvent bus & LinearArena persistent state snapshots:
//      Each module receives an isolated cache-line-aligned LinearArena slice
//      for persistent_state. Events are cleared at the start of every tick
//      and committed deterministically (capped at kMaxEventsPerTick).
//      save_all_snapshots() / restore_all_snapshots() copy all module state
//      slices and queued events verbatim for deterministic rollback & replay.
// ============================================================================

#include "geai/module_host.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#if GEAI_PLATFORM_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef exception_code
#undef exception_code
#endif
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace geai::module {

#if defined(_MSC_VER)
static int invoke_init_seh(int (*fn)(GeaiHostContext*),
                           GeaiHostContext* ctx,
                           unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return 0;
    }
    int rc = 0;
    __try {
        rc = fn(ctx);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        const unsigned long code = GetExceptionCode();
        if (code == EXCEPTION_STACK_OVERFLOW) {
            (void)_resetstkoflw();
        }
        if (out_exc_code != nullptr) {
            *out_exc_code = code;
        }
        return -1;
    }
    return rc;
}

static int invoke_tick_seh(int (*fn)(GeaiHostContext*),
                           GeaiHostContext* ctx,
                           unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return 0;
    }
    int rc = 0;
    __try {
        rc = fn(ctx);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        const unsigned long code = GetExceptionCode();
        if (code == EXCEPTION_STACK_OVERFLOW) {
            (void)_resetstkoflw();
        }
        if (out_exc_code != nullptr) {
            *out_exc_code = code;
        }
        return -1;
    }
    return rc;
}

static void invoke_shutdown_seh(void (*fn)(GeaiHostContext*),
                                GeaiHostContext* ctx,
                                unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return;
    }
    __try {
        fn(ctx);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        const unsigned long code = GetExceptionCode();
        if (code == EXCEPTION_STACK_OVERFLOW) {
            (void)_resetstkoflw();
        }
        if (out_exc_code != nullptr) {
            *out_exc_code = code;
        }
    }
}

static u64 invoke_state_hash_seh(uint64_t (*fn)(const GeaiHostContext*),
                                 const GeaiHostContext* ctx,
                                 unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return 0ULL;
    }
    u64 h = 0ULL;
    __try {
        h = fn(ctx);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        const unsigned long code = GetExceptionCode();
        if (code == EXCEPTION_STACK_OVERFLOW) {
            (void)_resetstkoflw();
        }
        if (out_exc_code != nullptr) {
            *out_exc_code = code;
        }
        return 0ULL;
    }
    return h;
}

static const GeaiModuleExports* invoke_entry_seh(GeaiModuleEntryFn fn,
                                                 unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return nullptr;
    }
    const GeaiModuleExports* exp = nullptr;
    __try {
        exp = fn();
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        const unsigned long code = GetExceptionCode();
        if (code == EXCEPTION_STACK_OVERFLOW) {
            (void)_resetstkoflw();
        }
        if (out_exc_code != nullptr) {
            *out_exc_code = code;
        }
        return nullptr;
    }
    return exp;
}

static const GeaiSystemManifest* invoke_get_manifest_seh(
    const GeaiSystemManifest* (*fn)(uint32_t),
    uint32_t index,
    unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return nullptr;
    }
    const GeaiSystemManifest* manifest_ptr = nullptr;
    __try {
        manifest_ptr = fn(index);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        const unsigned long code = GetExceptionCode();
        if (code == EXCEPTION_STACK_OVERFLOW) {
            (void)_resetstkoflw();
        }
        if (out_exc_code != nullptr) {
            *out_exc_code = code;
        }
        return nullptr;
    }
    return manifest_ptr;
}
#else
static int invoke_init_seh(int (*fn)(GeaiHostContext*),
                           GeaiHostContext* ctx,
                           unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return 0;
    }
    return fn(ctx);
}

static int invoke_tick_seh(int (*fn)(GeaiHostContext*),
                           GeaiHostContext* ctx,
                           unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return 0;
    }
    return fn(ctx);
}

static void invoke_shutdown_seh(void (*fn)(GeaiHostContext*),
                                GeaiHostContext* ctx,
                                unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return;
    }
    fn(ctx);
}

static u64 invoke_state_hash_seh(uint64_t (*fn)(const GeaiHostContext*),
                                 const GeaiHostContext* ctx,
                                 unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return 0ULL;
    }
    return fn(ctx);
}

static const GeaiModuleExports* invoke_entry_seh(GeaiModuleEntryFn fn,
                                                 unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return nullptr;
    }
    return fn();
}

static const GeaiSystemManifest* invoke_get_manifest_seh(
    const GeaiSystemManifest* (*fn)(uint32_t),
    uint32_t index,
    unsigned long* out_exc_code) noexcept {
    if (out_exc_code != nullptr) {
        *out_exc_code = 0UL;
    }
    if (fn == nullptr) {
        return nullptr;
    }
    return fn(index);
}
#endif

namespace {

const char* exception_code_name(u32 code) noexcept {
    switch (code) {
        case 0xC0000005u: return "ACCESS_VIOLATION";
        case 0xC0000094u: return "INT_DIVIDE_BY_ZERO";
        case 0xC000001Du: return "ILLEGAL_INSTRUCTION";
        case 0xC00000FDu: return "STACK_OVERFLOW";
        case 0xC000008Cu: return "ARRAY_BOUNDS_EXCEEDED";
        default:          return "UNKNOWN_EXCEPTION";
    }
}

std::string resolve_module_name(const GeaiModuleExports* exp, const std::string& fallback_path) {
    if (exp != nullptr && exp->module_name != nullptr && exp->module_name[0] != '\0') {
        return std::string(exp->module_name);
    }
    if (!fallback_path.empty()) {
        return fallback_path;
    }
    return "<unknown>";
}

CrashDiagnostic make_crash_diagnostic(unsigned long exc_code,
                                      u64 tick,
                                      std::string module_name,
                                      std::string phase) {
    CrashDiagnostic diag;
    diag.crashed = true;
    diag.exception_code = static_cast<u32>(exc_code);
    diag.tick = tick;
    diag.module_name = module_name.empty() ? std::string("<unknown>") : std::move(module_name);
    diag.phase = std::move(phase);

    char hex_buf[16];
    std::snprintf(hex_buf, sizeof(hex_buf), "0x%08X", static_cast<unsigned int>(diag.exception_code));
    diag.summary = "Module '" + diag.module_name + "' crashed during " + diag.phase +
                   " at tick " + std::to_string(diag.tick) + " with " +
                   exception_code_name(diag.exception_code) + " (" + hex_buf + ")";
    return diag;
}

std::atomic<u64> g_shadow_counter{1ULL};

std::string trim_ascii(std::string_view sv) {
    usize start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) {
        ++start;
    }
    usize end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

std::vector<std::string> split_csv(const char* csv) {
    std::vector<std::string> out;
    if (csv == nullptr || csv[0] == '\0') {
        return out;
    }
    std::string_view sv(csv);
    usize pos = 0;
    while (pos <= sv.size()) {
        const usize comma = sv.find(',', pos);
        const std::string_view part =
            (comma == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, comma - pos);
        std::string cleaned = trim_ascii(part);
        if (!cleaned.empty()) {
            out.push_back(std::move(cleaned));
        }
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out;
}

bool checked_align_up(usize value, usize alignment, usize& out) noexcept {
    if (alignment == 0) {
        out = value;
        return true;
    }
    const usize mask = alignment - 1;
    if (value > (std::numeric_limits<usize>::max)() - mask) {
        return false;
    }
    out = (value + mask) & ~mask;
    return true;
}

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

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) {
        return {};
    }
    const int needed = WideCharToMultiByte(
        CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) {
        return {};
    }
    std::string out(static_cast<usize>(needed), '\0');
    (void)WideCharToMultiByte(
        CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), needed, nullptr, nullptr);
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

#endif  // GEAI_PLATFORM_WINDOWS

bool get_file_mtime_ns(const std::filesystem::path& file_path, i64& out_ns) noexcept {
    std::error_code error_code;
    const auto write_time = std::filesystem::last_write_time(file_path, error_code);
    if (error_code) {
        return false;
    }
    const auto elapsed_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(write_time.time_since_epoch()).count();
    out_ns = static_cast<i64>(elapsed_ns);
    return true;
}

void release_shadow_library(void* handle, const std::filesystem::path& shadow_path) noexcept {
    if (handle != nullptr) {
#if GEAI_PLATFORM_WINDOWS
        FreeLibrary(static_cast<HMODULE>(handle));
#else
        dlclose(handle);
#endif
    }
    if (!shadow_path.empty()) {
        std::error_code ec;
        (void)std::filesystem::remove(shadow_path, ec);
    }
}

bool shadow_load_dll(const std::filesystem::path& src_fs_path,
                     const std::string& display_path,
                     void*& out_handle,
                     const GeaiModuleExports*& out_exports,
                     std::filesystem::path& out_shadow_path,
                     std::vector<GeaiSystemManifest>& out_manifests,
                     i64& out_mtime_ns,
                     std::string& out_error) {
    out_handle = nullptr;
    out_exports = nullptr;
    out_shadow_path.clear();
    out_manifests.clear();
    out_mtime_ns = 0;

    std::error_code ec;
    if (!std::filesystem::exists(src_fs_path, ec) || ec) {
        out_error = "Module DLL not found: " + display_path;
        return false;
    }
    if (!std::filesystem::is_regular_file(src_fs_path, ec) || ec) {
        out_error = "Module DLL path is not a regular file: " + display_path;
        return false;
    }

    i64 mtime_ns = 0;
    if (!get_file_mtime_ns(src_fs_path, mtime_ns)) {
        out_error = "Failed to query modification time for: " + display_path;
        return false;
    }

    const std::filesystem::path temp_root = std::filesystem::temp_directory_path(ec);
    if (ec) {
        out_error = "Failed to resolve OS temp directory: " + ec.message();
        return false;
    }

    const std::filesystem::path shadow_dir = temp_root / "geai_shadows";
    std::filesystem::create_directories(shadow_dir, ec);
    if (ec) {
        out_error = "Failed to create shadow directory '" + shadow_dir.string() +
                    "': " + ec.message();
        return false;
    }

    const u64 counter = g_shadow_counter.fetch_add(1ULL, std::memory_order_relaxed);
#if GEAI_PLATFORM_WINDOWS
    const DWORD pid = GetCurrentProcessId();
    const std::wstring shadow_filename =
        src_fs_path.stem().wstring() + L"_pid" + std::to_wstring(pid) + L"_" +
        std::to_wstring(counter) + L".dll";
#elif defined(__APPLE__)
    const auto pid = static_cast<u64>(getpid());
    const std::string shadow_filename =
        src_fs_path.stem().string() + "_pid" + std::to_string(pid) + "_" +
        std::to_string(counter) + ".dylib";
#else
    const auto pid = static_cast<u64>(getpid());
    const std::string shadow_filename =
        src_fs_path.stem().string() + "_pid" + std::to_string(pid) + "_" +
        std::to_string(counter) + ".so";
#endif
    // Copy to a unique temp path before loading so the original DLL stays
    // unlocked and can be overwritten by a live rebuild.
    const std::filesystem::path shadow_dll_path = shadow_dir / shadow_filename;

    std::filesystem::copy_file(
        src_fs_path, shadow_dll_path, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        out_error = "Failed to copy shadow DLL: " + ec.message();
        return false;
    }

#if GEAI_PLATFORM_WINDOWS
    const std::wstring shadow_w = shadow_dll_path.wstring();
    DWORD prev_err_mode = 0u;
    const BOOL changed_err_mode = SetThreadErrorMode(
        SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &prev_err_mode);
    HMODULE library_handle = LoadLibraryExW(
        shadow_w.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (library_handle == nullptr && GetLastError() == ERROR_INVALID_PARAMETER) {
        library_handle = LoadLibraryW(shadow_w.c_str());
    }
    const DWORD load_err = (library_handle == nullptr) ? GetLastError() : ERROR_SUCCESS;
    if (changed_err_mode != 0) {
        (void)SetThreadErrorMode(prev_err_mode, nullptr);
    }
    if (library_handle == nullptr) {
        std::error_code rm_ec;
        (void)std::filesystem::remove(shadow_dll_path, rm_ec);
        out_error = "LoadLibraryExW failed for '" + wide_to_utf8(shadow_w) + "': " + format_win32_error(load_err);
        return false;
    }

    const FARPROC raw_sym = GetProcAddress(library_handle, GEAI_MODULE_ENTRY_SYMBOL);
    void* raw_handle = static_cast<void*>(library_handle);
    void* raw_entry = reinterpret_cast<void*>(raw_sym);
#else
    const std::string shadow_s = shadow_dll_path.string();
    (void)dlerror();
    void* library_handle = dlopen(shadow_s.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library_handle == nullptr) {
        const char* dlerr = dlerror();
        std::error_code rm_ec;
        (void)std::filesystem::remove(shadow_dll_path, rm_ec);
        out_error = "dlopen failed for '" + shadow_s + "': " +
                    (dlerr != nullptr ? dlerr : "unknown error");
        return false;
    }

    (void)dlerror();
    void* raw_entry = dlsym(library_handle, GEAI_MODULE_ENTRY_SYMBOL);
    void* raw_handle = library_handle;
#endif
    if (raw_entry == nullptr) {
#if !GEAI_PLATFORM_WINDOWS
        const char* dlerr = dlerror();
        std::string extra = (dlerr != nullptr) ? (": " + std::string(dlerr)) : std::string();
#else
        std::string extra;
#endif
        release_shadow_library(raw_handle, shadow_dll_path);
        out_error = "Missing entry point symbol '" GEAI_MODULE_ENTRY_SYMBOL "' in: " +
                    display_path + extra;
        return false;
    }

    const auto entry_fn = reinterpret_cast<GeaiModuleEntryFn>(raw_entry);
    unsigned long entry_exc = 0UL;
    const GeaiModuleExports* exports_ptr = invoke_entry_seh(entry_fn, &entry_exc);
    if (entry_exc != 0UL) {
        release_shadow_library(raw_handle, shadow_dll_path);
        const CrashDiagnostic diag =
            make_crash_diagnostic(entry_exc, 0u, display_path, GEAI_MODULE_ENTRY_SYMBOL);
        out_error = diag.summary;
        return false;
    }
    if (exports_ptr == nullptr) {
        release_shadow_library(raw_handle, shadow_dll_path);
        out_error = "Entry point returned null GeaiModuleExports for: " + display_path;
        return false;
    }

    if (exports_ptr->api_version != GEAI_MODULE_API_VERSION) {
        release_shadow_library(raw_handle, shadow_dll_path);
        out_error = "API version mismatch in '" + display_path + "': expected " +
                    std::to_string(GEAI_MODULE_API_VERSION) + ", got " +
                    std::to_string(exports_ptr->api_version);
        return false;
    }

    constexpr u32 kMaxSystemsPerModule = 4096u;
    if (exports_ptr->system_count > kMaxSystemsPerModule) {
        release_shadow_library(raw_handle, shadow_dll_path);
        out_error = "Module '" + display_path + "' exceeds maximum system count (" +
                    std::to_string(exports_ptr->system_count) + " > " +
                    std::to_string(kMaxSystemsPerModule) + ")";
        return false;
    }

    std::vector<GeaiSystemManifest> collected_manifests;
    if (exports_ptr->system_count > 0 && exports_ptr->get_manifest != nullptr) {
        collected_manifests.reserve(exports_ptr->system_count);
        for (u32 system_index = 0; system_index < exports_ptr->system_count; ++system_index) {
            unsigned long manifest_exc_code = 0UL;
            const GeaiSystemManifest* manifest_ptr =
                invoke_get_manifest_seh(exports_ptr->get_manifest, system_index, &manifest_exc_code);
            if (manifest_exc_code != 0UL) {
                const std::string mod_name = resolve_module_name(exports_ptr, display_path);
                release_shadow_library(raw_handle, shadow_dll_path);
                const CrashDiagnostic diag =
                    make_crash_diagnostic(manifest_exc_code, 0u, mod_name, "get_manifest:" + std::to_string(system_index));
                out_error = diag.summary;
                return false;
            }
            if (manifest_ptr != nullptr) {
                collected_manifests.push_back(*manifest_ptr);
            }
        }
    }

    if (!collected_manifests.empty()) {
        const conflict::ConflictReport report = conflict::analyze_manifests(
            collected_manifests.data(), static_cast<u32>(collected_manifests.size()));
        if (!report.ok) {
            release_shadow_library(raw_handle, shadow_dll_path);
            out_error = "Manifest validation failed for '" + display_path + "': ";
            if (!report.hazards.empty()) {
                out_error += conflict::hazard_kind_name(report.hazards[0].kind);
                out_error += " - ";
                out_error += report.hazards[0].detail;
            }
            return false;
        }
    }

    out_handle = raw_handle;
    out_exports = exports_ptr;
    out_shadow_path = shadow_dll_path;
    out_manifests = std::move(collected_manifests);
    out_mtime_ns = mtime_ns;
    return true;
}

std::string json_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 4);
    for (unsigned char c : sv) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

void record_timing_sample(SystemTiming& timing, f64 elapsed_us) noexcept {
    timing.calls += 1u;
    timing.total_us += elapsed_us;
    if (elapsed_us > timing.max_us) {
        timing.max_us = elapsed_us;
    }
}

struct ParallelEventSink {
    std::vector<GeaiEvent>* bucket = nullptr;
    const std::vector<GeaiEvent>* read_events = nullptr;
    usize existing_count = 0u;
};

int cb_parallel_publish_event(void* user, const GeaiEvent* ev) noexcept {
    if (user == nullptr || ev == nullptr) {
        return -1;
    }
    auto* sink = static_cast<ParallelEventSink*>(user);
    if (sink->bucket == nullptr) {
        return -1;
    }
    if (sink->existing_count >= MultiModuleOrchestrator::kMaxEventsPerTick ||
        sink->bucket->size() >= MultiModuleOrchestrator::kMaxEventsPerTick - sink->existing_count) {
        return -2;
    }
    sink->bucket->push_back(*ev);
    return 0;
}

uint32_t cb_parallel_poll_events(void* user, const GeaiEvent** out_events) noexcept {
    if (out_events != nullptr) {
        *out_events = nullptr;
    }
    if (user == nullptr) {
        return 0u;
    }
    const auto* sink = static_cast<const ParallelEventSink*>(user);
    if (sink->read_events == nullptr) {
        return 0u;
    }
    const u32 count = static_cast<u32>(sink->read_events->size());
    if (out_events != nullptr && count > 0u) {
        *out_events = sink->read_events->data();
    }
    return count;
}

struct ParallelRenderProxy {
    std::mutex* mutex = nullptr;
    const GeaiHostContext* base = nullptr;
};

template <typename Fn, typename... Args>
auto invoke_render_locked(void* user, Fn GeaiHostContext::*member, Args... args) noexcept {
    auto* proxy = static_cast<ParallelRenderProxy*>(user);
    std::lock_guard<std::mutex> lock(*proxy->mutex);
    const auto fn = proxy->base->*member;
    return fn(proxy->base->render_user, args...);
}

void install_locked_render_callbacks(GeaiHostContext& ctx,
                                     const GeaiHostContext& base,
                                     ParallelRenderProxy& proxy) noexcept {
    ctx.render_user = &proxy;
#define GEAI_WRAP_RENDER_CB(name, ret, params, args)                                        \
    if (base.name != nullptr) {                                                             \
        ctx.name = [](void* u, GEAI_UNWRAP params) noexcept -> ret {                        \
            return invoke_render_locked(u, &GeaiHostContext::name, GEAI_UNWRAP args);       \
        };                                                                                  \
    }
#define GEAI_UNWRAP(...) __VA_ARGS__
    GEAI_WRAP_RENDER_CB(set_camera_2d, void, (float cx, float cy, float vw, float vh, float amb), (cx, cy, vw, vh, amb))
    GEAI_WRAP_RENDER_CB(emit_quad, void, (const GeaiDrawQuad* q), (q))
    GEAI_WRAP_RENDER_CB(emit_light, void, (const GeaiPointLight* l), (l))
    GEAI_WRAP_RENDER_CB(emit_debug_box, void, (const GeaiDebugBox* b), (b))
    GEAI_WRAP_RENDER_CB(emit_text, void, (const GeaiDrawText* t), (t))
    GEAI_WRAP_RENDER_CB(emit_sfx, void, (GeaiSfxId s, float v, float p), (s, v, p))
    GEAI_WRAP_RENDER_CB(log_msg, void, (const char* m), (m))
    GEAI_WRAP_RENDER_CB(set_camera_3d, void, (const GeaiCamera3D* c), (c))
    GEAI_WRAP_RENDER_CB(emit_mesh_3d, void, (const GeaiMesh3DInstance* m), (m))
    GEAI_WRAP_RENDER_CB(emit_light_3d, void, (const GeaiPointLight3D* l), (l))
    GEAI_WRAP_RENDER_CB(emit_sfx_spatial, void, (GeaiSfxId s, float wx, float wy, float v, float p), (s, wx, wy, v, p))
    GEAI_WRAP_RENDER_CB(set_music_state, void, (uint32_t tr, float inten), (tr, inten))
    GEAI_WRAP_RENDER_CB(emit_ui_rect, void, (float x, float y, float w, float h, float r, float g, float b, float a), (x, y, w, h, r, g, b, a))
    GEAI_WRAP_RENDER_CB(create_texture_rgba8, uint32_t, (uint32_t w, uint32_t h, const uint8_t* rgba, uint32_t pa), (w, h, rgba, pa))
    GEAI_WRAP_RENDER_CB(load_texture_png, uint32_t, (const char* p, uint32_t pa), (p, pa))
    GEAI_WRAP_RENDER_CB(load_mesh_obj, uint32_t, (const char* p, float r, float g, float b), (p, r, g, b))
    GEAI_WRAP_RENDER_CB(emit_occluder_2d, void, (float x0, float y0, float x1, float y1), (x0, y0, x1, y1))
    GEAI_WRAP_RENDER_CB(set_post_process, void, (const GeaiPostProcess* pp), (pp))
    GEAI_WRAP_RENDER_CB(set_fog_3d, void, (const GeaiFog3D* fog), (fog))
    GEAI_WRAP_RENDER_CB(set_skybox_3d, void, (const GeaiSkybox3D* sky), (sky))
    GEAI_WRAP_RENDER_CB(emit_mesh_3d_pbr, void, (const GeaiMesh3DPbrInstance* m), (m))
    GEAI_WRAP_RENDER_CB(emit_billboard_3d, void, (const GeaiBillboard3D* bb), (bb))
    GEAI_WRAP_RENDER_CB(create_mesh_3d, uint32_t, (const float* pos, const float* nrm, const float* uv, const float* col, uint32_t vc, const uint32_t* idx, uint32_t ic), (pos, nrm, uv, col, vc, idx, ic))
    GEAI_WRAP_RENDER_CB(load_mesh_glb, uint32_t, (const char* p), (p))
    GEAI_WRAP_RENDER_CB(load_wav_clip, uint32_t, (const char* p), (p))
    GEAI_WRAP_RENDER_CB(play_wav_clip, void, (uint32_t id, float v, float pan), (id, v, pan))
    GEAI_WRAP_RENDER_CB(set_post_process_v2, void, (const GeaiPostProcessV2* pp), (pp))
    GEAI_WRAP_RENDER_CB(set_shadow_config_3d, void, (const GeaiShadowConfig3D* sc), (sc))
    GEAI_WRAP_RENDER_CB(create_skinned_mesh_3d, uint32_t, (const float* pos, const float* nrm, const float* uv, const float* col, const uint32_t* bi, const float* bw, uint32_t vc, const uint32_t* idx, uint32_t ic), (pos, nrm, uv, col, bi, bw, vc, idx, ic))
    GEAI_WRAP_RENDER_CB(emit_mesh_3d_skinned, void, (const GeaiSkinnedMesh3DInstance* inst), (inst))
    GEAI_WRAP_RENDER_CB(emit_debug_box_3d, void, (float x0, float y0, float z0, float x1, float y1, float z1, float r, float g, float b), (x0, y0, z0, x1, y1, z1, r, g, b))
    GEAI_WRAP_RENDER_CB(destroy_texture, void, (uint32_t id), (id))
    GEAI_WRAP_RENDER_CB(mount_pak, int, (const char* p), (p))
    GEAI_WRAP_RENDER_CB(set_audio_listener_3d, void, (const GeaiAudioListener3D* l), (l))
    GEAI_WRAP_RENDER_CB(play_wav_clip_ex, void, (uint32_t id, float v, float pan, float pitch, uint32_t loop), (id, v, pan, pitch, loop))
    GEAI_WRAP_RENDER_CB(play_wav_clip_3d, void, (uint32_t id, float x, float y, float z, float min_d, float max_d, float v, uint32_t loop), (id, x, y, z, min_d, max_d, v, loop))
    GEAI_WRAP_RENDER_CB(set_audio_reverb, void, (float rs, float damp, float wet), (rs, damp, wet))
    GEAI_WRAP_RENDER_CB(emit_decal_3d, void, (const GeaiDecal3D* d), (d))
    GEAI_WRAP_RENDER_CB(emit_water_3d, void, (const GeaiWaterPlane3D* w), (w))
    GEAI_WRAP_RENDER_CB(load_glb_scene, uint32_t, (const char* p, GeaiGlbSceneInfo* out), (p, out))
    GEAI_WRAP_RENDER_CB(sample_glb_animation, uint32_t, (uint32_t sid, uint32_t ai, float t, uint32_t loop, float* out_m, uint32_t mb), (sid, ai, t, loop, out_m, mb))
    GEAI_WRAP_RENDER_CB(set_cursor_locked, void, (uint32_t lk), (lk))
    GEAI_WRAP_RENDER_CB(set_window_title, void, (const char* t), (t))
    GEAI_WRAP_RENDER_CB(set_fullscreen, void, (uint32_t fs), (fs))
    GEAI_WRAP_RENDER_CB(set_vsync, void, (uint32_t vs), (vs))
    if (base.request_quit != nullptr) {
        ctx.request_quit = [](void* u) noexcept {
            auto* pr = static_cast<ParallelRenderProxy*>(u);
            std::lock_guard<std::mutex> lock(*pr->mutex);
            pr->base->request_quit(pr->base->render_user);
        };
    }
    GEAI_WRAP_RENDER_CB(play_wav_voice, uint32_t, (uint32_t cid, float v, float pan, float pitch, uint32_t loop, uint32_t bus), (cid, v, pan, pitch, loop, bus))
    GEAI_WRAP_RENDER_CB(stop_wav_voice, void, (uint32_t vid), (vid))
    GEAI_WRAP_RENDER_CB(update_wav_voice_3d, void, (uint32_t vid, float x, float y, float z, float min_d, float max_d, float v), (vid, x, y, z, min_d, max_d, v))
    GEAI_WRAP_RENDER_CB(set_audio_bus_volume, void, (uint32_t bus, float v), (bus, v))
    GEAI_WRAP_RENDER_CB(save_write, int, (const char* slot, const void* d, size_t sz), (slot, d, sz))
    GEAI_WRAP_RENDER_CB(save_read, int, (const char* slot, void* buf, size_t cap, size_t* out_sz), (slot, buf, cap, out_sz))
    GEAI_WRAP_RENDER_CB(report_entity_meta, void, (const GeaiEntityMeta* m), (m))
    if (base.physics_3d_clear != nullptr) {
        ctx.physics_3d_clear = [](void* u) noexcept {
            auto* pr = static_cast<ParallelRenderProxy*>(u);
            std::lock_guard<std::mutex> lock(*pr->mutex);
            pr->base->physics_3d_clear(pr->base->render_user);
        };
    }
    GEAI_WRAP_RENDER_CB(physics_3d_add_box, uint32_t, (float x0, float y0, float z0, float x1, float y1, float z1, uint32_t lm), (x0, y0, z0, x1, y1, z1, lm))
    GEAI_WRAP_RENDER_CB(physics_3d_raycast, int, (float ox, float oy, float oz, float dx, float dy, float dz, float md, uint32_t lm, GeaiRaycastHit3D* oh), (ox, oy, oz, dx, dy, dz, md, lm, oh))
    GEAI_WRAP_RENDER_CB(physics_3d_sphere_overlap, int, (float cx, float cy, float cz, float r, uint32_t lm, uint32_t* ob), (cx, cy, cz, r, lm, ob))
    GEAI_WRAP_RENDER_CB(ui_button, int, (uint32_t id, float x, float y, float w, float h, const char* lbl, float r, float g, float b), (id, x, y, w, h, lbl, r, g, b))
    GEAI_WRAP_RENDER_CB(ui_slider, int, (uint32_t id, float x, float y, float w, float h, const char* lbl, float* val, float mn, float mx), (id, x, y, w, h, lbl, val, mn, mx))
    GEAI_WRAP_RENDER_CB(emit_line_3d, void, (float ax, float ay, float az, float bx, float by, float bz, float r, float g, float b), (ax, ay, az, bx, by, bz, r, g, b))
    GEAI_WRAP_RENDER_CB(emit_sphere_wire_3d, void, (float cx, float cy, float cz, float rad, float r, float g, float b), (cx, cy, cz, rad, r, g, b))
    GEAI_WRAP_RENDER_CB(emit_line_2d, void, (float x0, float y0, float x1, float y1, float r, float g, float b), (x0, y0, x1, y1, r, g, b))
    GEAI_WRAP_RENDER_CB(emit_mesh_3d_pbr_v2, void, (const GeaiMesh3DPbrV2Instance* m), (m))
    GEAI_WRAP_RENDER_CB(load_input_map, int, (const char* p), (p))
    GEAI_WRAP_RENDER_CB(is_action_down, int, (const char* act), (act))
    GEAI_WRAP_RENDER_CB(physics_3d_add_dynamic_box, uint32_t, (float cx, float cy, float cz, float hx, float hy, float hz, float m, uint32_t lm), (cx, cy, cz, hx, hy, hz, m, lm))
    GEAI_WRAP_RENDER_CB(physics_3d_step, void, (float dt, float gy), (dt, gy))
    GEAI_WRAP_RENDER_CB(physics_3d_get_body_pos, int, (uint32_t id, float* ox, float* oy, float* oz), (id, ox, oy, oz))
    GEAI_WRAP_RENDER_CB(physics_3d_set_body_vel, int, (uint32_t id, float vx, float vy, float vz), (id, vx, vy, vz))
    GEAI_WRAP_RENDER_CB(emit_mesh_3d_skinned_pbr_v2, void, (const GeaiSkinnedMesh3DPbrV2Instance* inst), (inst))
    GEAI_WRAP_RENDER_CB(physics_3d_add_sphere, uint32_t, (float cx, float cy, float cz, float r, float m, uint32_t lm), (cx, cy, cz, r, m, lm))
    GEAI_WRAP_RENDER_CB(physics_3d_remove_body, int, (uint32_t id), (id))
    GEAI_WRAP_RENDER_CB(camera_screen_to_ray_3d, int, (float sx, float sy, float* ox, float* oy, float* oz, float* dx, float* dy, float* dz), (sx, sy, ox, oy, oz, dx, dy, dz))
    if (base.nav_3d_clear != nullptr) {
        ctx.nav_3d_clear = [](void* u) noexcept {
            auto* pr = static_cast<ParallelRenderProxy*>(u);
            std::lock_guard<std::mutex> lock(*pr->mutex);
            pr->base->nav_3d_clear(pr->base->render_user);
        };
    }
    GEAI_WRAP_RENDER_CB(nav_3d_add_poly, uint32_t, (const float* xyz, uint32_t vc), (xyz, vc))
    GEAI_WRAP_RENDER_CB(nav_3d_find_path, uint32_t, (float sx, float sy, float sz, float gx, float gy, float gz, float* out, uint32_t mp), (sx, sy, sz, gx, gy, gz, out, mp))
    if (base.get_last_error != nullptr) {
        ctx.get_last_error = [](void* u) noexcept -> const char* {
            auto* pr = static_cast<ParallelRenderProxy*>(u);
            std::lock_guard<std::mutex> lock(*pr->mutex);
            return pr->base->get_last_error(pr->base->render_user);
        };
    }
    GEAI_WRAP_RENDER_CB(emit_spot_light_3d, void, (const GeaiSpotLight3D* s), (s))
    GEAI_WRAP_RENDER_CB(physics_3d_add_capsule, uint32_t, (float cx, float cy, float cz, float r, float hh, float m, uint32_t lm), (cx, cy, cz, r, hh, m, lm))
    GEAI_WRAP_RENDER_CB(character_3d_move_and_slide, int, (float x, float y, float z, float vx, float vy, float vz, float r, float hh, float dt, float gy, float sh, uint32_t lm, GeaiCharMoveResult3D* out), (x, y, z, vx, vy, vz, r, hh, dt, gy, sh, lm, out))
    GEAI_WRAP_RENDER_CB(blend_glb_animations, uint32_t, (uint32_t sid, uint32_t aa, float ta, uint32_t ab, float tb, float ba, uint32_t loop, float* out_m, uint32_t mb), (sid, aa, ta, ab, tb, ba, loop, out_m, mb))
    GEAI_WRAP_RENDER_CB(physics_3d_get_body_rot, int, (uint32_t id, float* ox, float* oy, float* oz, float* ow), (id, ox, oy, oz, ow))
    GEAI_WRAP_RENDER_CB(physics_3d_apply_impulse_at_point, int, (uint32_t id, float ix, float iy, float iz, float px, float py, float pz), (id, ix, iy, iz, px, py, pz))
    GEAI_WRAP_RENDER_CB(physics_3d_poll_contacts, uint32_t, (GeaiPhysicsContact3D* oc, uint32_t mc), (oc, mc))
    GEAI_WRAP_RENDER_CB(world_to_screen_3d, int, (float wx, float wy, float wz, float* osx, float* osy, float* ondc_z), (wx, wy, wz, osx, osy, ondc_z))
    GEAI_WRAP_RENDER_CB(emit_mesh_3d_pbr_v3, void, (const GeaiMesh3DMaterialExt* m), (m))
    GEAI_WRAP_RENDER_CB(emit_billboard_3d_ex, void, (const GeaiBillboard3DEx* bb), (bb))
    GEAI_WRAP_RENDER_CB(set_directional_light_3d, void, (const GeaiDirectionalLight3D* l), (l))
    GEAI_WRAP_RENDER_CB(measure_text, void, (const char* txt, float sc, float* ow, float* oh), (txt, sc, ow, oh))
    GEAI_WRAP_RENDER_CB(emit_ui_image, void, (float x, float y, float w, float h, uint32_t tid, float u0, float v0, float u1, float v1, float r, float g, float b, float a), (x, y, w, h, tid, u0, v0, u1, v1, r, g, b, a))
    GEAI_WRAP_RENDER_CB(emit_text_ex, void, (const GeaiTextStyle* st, const char* txt), (st, txt))
#undef GEAI_UNWRAP
#undef GEAI_WRAP_RENDER_CB
}

}  // namespace

// ============================================================================
// ModuleHost
// ============================================================================

ModuleHost::~ModuleHost() noexcept {
    unload(nullptr);
}

ModuleHost::ModuleHost(ModuleHost&& other) noexcept
    : lib_handle_(other.lib_handle_),
      exports_(other.exports_),
      source_path_(std::move(other.source_path_)),
      source_fs_path_(std::move(other.source_fs_path_)),
      shadow_path_(std::move(other.shadow_path_)),
      manifests_(std::move(other.manifests_)),
      loaded_mtime_ns_(other.loaded_mtime_ns_),
      reload_count_(other.reload_count_),
      last_crash_(std::move(other.last_crash_)) {
    other.lib_handle_ = nullptr;
    other.exports_ = nullptr;
    other.loaded_mtime_ns_ = 0;
    other.reload_count_ = 0;
    other.last_crash_ = CrashDiagnostic{};
}

ModuleHost& ModuleHost::operator=(ModuleHost&& other) noexcept {
    if (this != &other) {
        unload(nullptr);
        lib_handle_ = other.lib_handle_;
        exports_ = other.exports_;
        source_path_ = std::move(other.source_path_);
        source_fs_path_ = std::move(other.source_fs_path_);
        shadow_path_ = std::move(other.shadow_path_);
        manifests_ = std::move(other.manifests_);
        loaded_mtime_ns_ = other.loaded_mtime_ns_;
        reload_count_ = other.reload_count_;
        last_crash_ = std::move(other.last_crash_);

        other.lib_handle_ = nullptr;
        other.exports_ = nullptr;
        other.loaded_mtime_ns_ = 0;
        other.reload_count_ = 0;
        other.last_crash_ = CrashDiagnostic{};
    }
    return *this;
}

bool ModuleHost::load(const std::string& dll_path, std::string& out_error) {
    out_error.clear();
    unload(nullptr);

    if (dll_path.empty()) {
        out_error = "DLL path is empty";
        return false;
    }
    if (dll_path.find('\0') != std::string::npos) {
        out_error = "DLL path contains embedded null byte";
        return false;
    }
#if GEAI_PLATFORM_WINDOWS
    if (dll_path.size() >= 2 &&
        ((dll_path[0] == '\\' && dll_path[1] == '\\') ||
         (dll_path[0] == '/' && dll_path[1] == '/'))) {
        out_error = "UNC DLL paths are not permitted";
        return false;
    }
    const std::filesystem::path src_fs_path(utf8_to_wide(dll_path));
#else
    const std::filesystem::path src_fs_path(dll_path);
#endif

    void* new_handle = nullptr;
    const GeaiModuleExports* new_exports = nullptr;
    std::filesystem::path new_shadow_path;
    std::vector<GeaiSystemManifest> new_manifests;
    i64 new_mtime_ns = 0;

    if (!shadow_load_dll(src_fs_path,
                         dll_path,
                         new_handle,
                         new_exports,
                         new_shadow_path,
                         new_manifests,
                         new_mtime_ns,
                         out_error)) {
        return false;
    }

    lib_handle_ = new_handle;
    exports_ = new_exports;
    source_path_ = dll_path;
    source_fs_path_ = src_fs_path;
    shadow_path_ = std::move(new_shadow_path);
    manifests_ = std::move(new_manifests);
    loaded_mtime_ns_ = new_mtime_ns;
    return true;
}

bool ModuleHost::check_and_reload(GeaiHostContext* ctx, std::string& out_error) {
    out_error.clear();

    if (!is_loaded() || source_fs_path_.empty()) {
        return false;
    }

    i64 current_mtime_ns = 0;
    if (!get_file_mtime_ns(source_fs_path_, current_mtime_ns)) {
        // File might be mid-write by the compiler; wait for next poll.
        return false;
    }

    if (current_mtime_ns <= loaded_mtime_ns_) {
        return false;
    }

    // Atomic reload: shadow-copy, load, verify API version, and validate
    // manifests into temporary handles WITHOUT unloading the live DLL.
    void* new_handle = nullptr;
    const GeaiModuleExports* new_exports = nullptr;
    std::filesystem::path new_shadow_path;
    std::vector<GeaiSystemManifest> new_manifests;
    i64 new_mtime_ns = 0;

    if (!shadow_load_dll(source_fs_path_,
                         source_path_,
                         new_handle,
                         new_exports,
                         new_shadow_path,
                         new_manifests,
                         new_mtime_ns,
                         out_error)) {
        // Keep the existing live DLL running untouched.
        return false;
    }

    // Transactional on_hot_reload: back up persistent_state before calling
    // the new module's migration hook. On failure, restore the exact bytes,
    // unload the new library, and keep the old live module running untouched.
    if (new_exports != nullptr && new_exports->on_hot_reload != nullptr) {
        std::vector<u8> state_backup;
        const bool has_state_buf =
            (ctx != nullptr && ctx->persistent_state != nullptr && ctx->persistent_capacity > 0);
        if (has_state_buf) {
            state_backup.resize(ctx->persistent_capacity);
            std::memcpy(state_backup.data(), ctx->persistent_state, ctx->persistent_capacity);
        }

        unsigned long exc_code = 0UL;
        const int rc = invoke_init_seh(new_exports->on_hot_reload, ctx, &exc_code);
        if (exc_code != 0UL || rc != 0) {
            if (has_state_buf) {
                std::memcpy(ctx->persistent_state, state_backup.data(), state_backup.size());
            }
            const std::string mod_name = resolve_module_name(new_exports, source_path_);
            release_shadow_library(new_handle, new_shadow_path);
            if (exc_code != 0UL) {
                const u64 tick = (ctx != nullptr) ? ctx->tick : 0u;
                last_crash_ = make_crash_diagnostic(exc_code, tick, mod_name, "on_hot_reload");
                out_error = last_crash_.summary +
                            " (restored persistent state and kept previous live module)";
            } else {
                out_error = "on_hot_reload failed with code " + std::to_string(rc) +
                            " (restored persistent state and kept previous live module)";
            }
            return false;
        }
    }

    // Commit swap: save old handle/path, install new ones, then free old.
    void* old_handle = lib_handle_;
    std::filesystem::path old_shadow_path = std::move(shadow_path_);

    lib_handle_ = new_handle;
    exports_ = new_exports;
    shadow_path_ = std::move(new_shadow_path);
    manifests_ = std::move(new_manifests);
    loaded_mtime_ns_ = new_mtime_ns;
    reload_count_ += 1u;

    release_shadow_library(old_handle, old_shadow_path);
    return true;
}

void ModuleHost::unload(GeaiHostContext* ctx) {
    if (ctx != nullptr && exports_ != nullptr && exports_->on_shutdown != nullptr) {
        const std::string mod_name = resolve_module_name(exports_, source_path_);
        unsigned long exc_code = 0UL;
        invoke_shutdown_seh(exports_->on_shutdown, ctx, &exc_code);
        if (exc_code != 0UL) {
            last_crash_ = make_crash_diagnostic(exc_code, ctx->tick, mod_name, "on_shutdown");
        }
    }

    release_shadow_library(lib_handle_, shadow_path_);
    lib_handle_ = nullptr;
    shadow_path_.clear();

    exports_ = nullptr;
    manifests_.clear();
    source_path_.clear();
    source_fs_path_.clear();
    loaded_mtime_ns_ = 0;
}

// ============================================================================
// MultiModuleOrchestrator
// ============================================================================

MultiModuleOrchestrator::~MultiModuleOrchestrator() noexcept {
    unload_all(nullptr);
}

int MultiModuleOrchestrator::cb_publish_event(void* user, const GeaiEvent* ev) noexcept {
    if (user == nullptr || ev == nullptr) {
        return -1;
    }
    auto* self = static_cast<MultiModuleOrchestrator*>(user);
    return self->publish_event(*ev);
}

uint32_t MultiModuleOrchestrator::cb_poll_events(void* user, const GeaiEvent** out_events) noexcept {
    if (out_events != nullptr) {
        *out_events = nullptr;
    }
    if (user == nullptr) {
        return 0u;
    }
    const auto* self = static_cast<const MultiModuleOrchestrator*>(user);
    const u32 count = static_cast<u32>(self->events_.size());
    if (out_events != nullptr && count > 0u) {
        *out_events = self->events_.data();
    }
    return count;
}

int MultiModuleOrchestrator::publish_event(const GeaiEvent& ev) noexcept {
    if (events_.size() >= kMaxEventsPerTick) {
        return -2;
    }
    events_.push_back(ev);
    return 0;
}

GeaiHostContext MultiModuleOrchestrator::make_module_ctx(
    const GeaiHostContext& base_ctx, const ModuleSlot& slot) noexcept {
    GeaiHostContext mod_ctx = base_ctx;
    mod_ctx.api_version = GEAI_MODULE_API_VERSION;
    mod_ctx.struct_size = static_cast<uint32_t>(sizeof(GeaiHostContext));
    mod_ctx.abi_minor = GEAI_MODULE_ABI_MINOR;
    mod_ctx.persistent_state = slot.state_ptr;
    mod_ctx.persistent_capacity = slot.state_capacity;
    if (mod_ctx.publish_event == nullptr) {
        mod_ctx.publish_event = &MultiModuleOrchestrator::cb_publish_event;
    }
    if (mod_ctx.poll_events == nullptr) {
        mod_ctx.poll_events = &MultiModuleOrchestrator::cb_poll_events;
    }
    if (mod_ctx.event_user == nullptr) {
        mod_ctx.event_user = this;
    }
    return mod_ctx;
}

GeaiHostContext MultiModuleOrchestrator::make_module_ctx_const(
    const GeaiHostContext& base_ctx, const ModuleSlot& slot) const noexcept {
    GeaiHostContext mod_ctx = base_ctx;
    mod_ctx.api_version = GEAI_MODULE_API_VERSION;
    mod_ctx.struct_size = static_cast<uint32_t>(sizeof(GeaiHostContext));
    mod_ctx.abi_minor = GEAI_MODULE_ABI_MINOR;
    mod_ctx.persistent_state = slot.state_ptr;
    mod_ctx.persistent_capacity = slot.state_capacity;
    if (mod_ctx.poll_events == nullptr) {
        mod_ctx.poll_events = &MultiModuleOrchestrator::cb_poll_events;
    }
    if (mod_ctx.event_user == nullptr) {
        mod_ctx.event_user = const_cast<MultiModuleOrchestrator*>(this);
    }
    return mod_ctx;
}

bool MultiModuleOrchestrator::load_module(const std::string& dll_path,
                                          usize persistent_bytes,
                                          std::string& out_error) {
    out_error.clear();
    ModuleSlot slot;
    slot.persistent_bytes = persistent_bytes;
    if (!slot.host.load(dll_path, out_error)) {
        return false;
    }
    modules_.push_back(std::move(slot));
    return true;
}

bool MultiModuleOrchestrator::finalize_schedule(std::string& out_error) {
    out_error.clear();
    schedule_.clear();
    system_timings_.clear();
    report_ = conflict::ConflictReport{};
    schedule_valid_ = false;

    struct SystemOrigin {
        usize module_index = 0;
        u32 system_index = 0;
        GeaiSystemPhase phase = GEAI_PHASE_SIMULATION;
        u64 reads_mask = 0;
        u64 writes_mask = 0;
        std::vector<std::string> after;
        std::vector<std::string> events_published;
        std::vector<std::string> events_subscribed;
        GeaiSystemTickFn tick_fn = nullptr;
    };

    std::vector<conflict::AgentSystemSpec> all_specs;
    std::unordered_map<std::string, SystemOrigin> origins;

    for (usize module_index = 0; module_index < modules_.size(); ++module_index) {
        ModuleSlot& module_slot = modules_[module_index];
        module_slot.has_per_system_tick = false;
        const auto& manifests = module_slot.host.manifests();
        for (u32 system_index = 0; system_index < static_cast<u32>(manifests.size()); ++system_index) {
            const GeaiSystemManifest& manifest = manifests[system_index];
            conflict::AgentSystemSpec spec;
            spec.name = (manifest.name != nullptr) ? manifest.name : "";
            spec.owner_agent = (manifest.owner_agent != nullptr) ? manifest.owner_agent : "";
            spec.phase = manifest.phase;
            spec.reads_mask = manifest.reads_mask;
            spec.writes_mask = manifest.writes_mask;
            spec.after = split_csv(manifest.after_systems);
            spec.owned_files = split_csv(manifest.owned_files);
            spec.events_published = split_csv(manifest.events_published);
            spec.events_subscribed = split_csv(manifest.events_subscribed);

            if (manifest.tick_fn != nullptr) {
                module_slot.has_per_system_tick = true;
            }

            if (origins.find(spec.name) == origins.end()) {
                origins.emplace(spec.name, SystemOrigin{
                    module_index, system_index, manifest.phase, manifest.reads_mask, manifest.writes_mask,
                    spec.after, spec.events_published, spec.events_subscribed, manifest.tick_fn
                });
            }
            all_specs.push_back(std::move(spec));
        }
    }

    report_ = conflict::analyze_systems(all_specs);
    if (!report_.ok) {
        out_error = "Multi-module schedule conflict detected (" +
                    std::to_string(report_.hazards.size()) + " hazard(s))";
        if (!report_.hazards.empty()) {
            out_error += ": ";
            out_error += conflict::hazard_kind_name(report_.hazards[0].kind);
            out_error += " - ";
            out_error += report_.hazards[0].detail;
        }
        return false;
    }

    schedule_.reserve(report_.execution_order.size());
    system_timings_.reserve(report_.execution_order.size());
    for (const auto& name : report_.execution_order) {
        auto origin_it = origins.find(name);
        if (origin_it == origins.end()) {
            continue;
        }
        ScheduledSystem system_entry;
        system_entry.module_index = origin_it->second.module_index;
        system_entry.system_index = origin_it->second.system_index;
        system_entry.name = name;
        system_entry.phase = origin_it->second.phase;
        system_entry.reads_mask = origin_it->second.reads_mask;
        system_entry.writes_mask = origin_it->second.writes_mask;
        system_entry.after = origin_it->second.after;
        system_entry.events_published = origin_it->second.events_published;
        system_entry.events_subscribed = origin_it->second.events_subscribed;
        system_entry.tick_fn = origin_it->second.tick_fn;
        schedule_.push_back(std::move(system_entry));

        SystemTiming timing;
        timing.name = name;
        system_timings_.push_back(std::move(timing));
    }

    schedule_valid_ = true;
    return true;
}

int MultiModuleOrchestrator::init_all(GeaiHostContext& base_ctx) {
    events_.clear();
    events_.reserve(kMaxEventsPerTick);

    bool need_slices = false;
    usize total_bytes = 0;
    for (const auto& slot : modules_) {
        if (slot.persistent_bytes > 0) {
            if (slot.state_ptr == nullptr || slot.state_capacity < slot.persistent_bytes) {
                need_slices = true;
            }
            usize aligned = 0;
            if (!checked_align_up(slot.persistent_bytes, kCacheLineSize, aligned) ||
                aligned > (std::numeric_limits<usize>::max)() - total_bytes) {
                return -1;
            }
            total_bytes += aligned;
        }
    }

    if (need_slices && total_bytes > 0) {
        if (!state_arena_.is_initialized()) {
            usize reserve_bytes = 0;
            if (!checked_align_up(total_bytes, kCacheLineSize, reserve_bytes)) {
                return -1;
            }
            if (!state_arena_.init(reserve_bytes, reserve_bytes, memory::MEM_GENERAL)) {
                return -1;
            }
            for (auto& slot : modules_) {
                if (slot.persistent_bytes > 0) {
                    slot.state_ptr = state_arena_.alloc(slot.persistent_bytes, kCacheLineSize);
                    if (slot.state_ptr == nullptr) {
                        return -1;
                    }
                    std::memset(slot.state_ptr, 0, slot.persistent_bytes);
                    slot.state_capacity = slot.persistent_bytes;
                }
            }
        } else {
            // Try allocating missing slices directly from remaining arena capacity first.
            bool need_grow = false;
            for (usize module_index = 0; module_index < modules_.size(); ++module_index) {
                auto& module_slot = modules_[module_index];
                if (module_slot.persistent_bytes > 0 && module_slot.state_ptr == nullptr) {
                    void* slice_ptr = state_arena_.alloc(module_slot.persistent_bytes, kCacheLineSize);
                    if (slice_ptr == nullptr) {
                        need_grow = true;
                        break;
                    }
                    std::memset(slice_ptr, 0, module_slot.persistent_bytes);
                    module_slot.state_ptr = slice_ptr;
                    module_slot.state_capacity = module_slot.persistent_bytes;
                }
            }
            if (need_grow) {
                usize reserve_bytes = 0;
                if (!checked_align_up(total_bytes, kCacheLineSize, reserve_bytes)) {
                    return -1;
                }
                memory::LinearArena next_arena;
                if (!next_arena.init(reserve_bytes, reserve_bytes, memory::MEM_GENERAL)) {
                    return -1;
                }
                std::vector<void*> new_slice_ptrs(modules_.size(), nullptr);
                for (usize module_index = 0; module_index < modules_.size(); ++module_index) {
                    const auto& module_slot = modules_[module_index];
                    if (module_slot.persistent_bytes == 0) {
                        continue;
                    }
                    void* slice_ptr = next_arena.alloc(module_slot.persistent_bytes, kCacheLineSize);
                    if (slice_ptr == nullptr) {
                        return -1;
                    }
                    std::memset(slice_ptr, 0, module_slot.persistent_bytes);
                    if (module_slot.state_ptr != nullptr && module_slot.state_capacity > 0) {
                        const usize copy_len = (module_slot.state_capacity < module_slot.persistent_bytes)
                                                   ? module_slot.state_capacity
                                                   : module_slot.persistent_bytes;
                        std::memcpy(slice_ptr, module_slot.state_ptr, copy_len);
                    }
                    new_slice_ptrs[module_index] = slice_ptr;
                }
                state_arena_ = std::move(next_arena);
                for (usize module_index = 0; module_index < modules_.size(); ++module_index) {
                    if (modules_[module_index].persistent_bytes > 0) {
                        modules_[module_index].state_ptr = new_slice_ptrs[module_index];
                        modules_[module_index].state_capacity = modules_[module_index].persistent_bytes;
                    }
                }
            }
        }
    }

    std::vector<u8> initialized(modules_.size(), 0u);
    for (usize module_index = 0; module_index < modules_.size(); ++module_index) {
        ModuleSlot& module_slot = modules_[module_index];
        const GeaiModuleExports* exports_ptr = module_slot.host.exports();
        if (exports_ptr == nullptr || exports_ptr->on_init == nullptr) {
            continue;
        }
        GeaiHostContext mod_ctx = make_module_ctx(base_ctx, module_slot);
        unsigned long exc_code = 0UL;
        const int init_result = invoke_init_seh(exports_ptr->on_init, &mod_ctx, &exc_code);
        if (exc_code != 0UL || init_result != 0) {
            if (exc_code != 0UL) {
                const std::string mod_name = resolve_module_name(exports_ptr, module_slot.host.source_path());
                last_crash_ = make_crash_diagnostic(exc_code, base_ctx.tick, mod_name, "on_init");
            }
            // Roll back already-initialized modules in reverse order.
            for (usize rollback_index = module_index; rollback_index > 0; --rollback_index) {
                if (initialized[rollback_index - 1] == 0u) {
                    continue;
                }
                ModuleSlot& prev_slot = modules_[rollback_index - 1];
                const GeaiModuleExports* prev_exports = prev_slot.host.exports();
                if (prev_exports != nullptr && prev_exports->on_shutdown != nullptr) {
                    GeaiHostContext prev_ctx = make_module_ctx(base_ctx, prev_slot);
                    unsigned long shut_exc = 0UL;
                    invoke_shutdown_seh(prev_exports->on_shutdown, &prev_ctx, &shut_exc);
                    if (shut_exc != 0UL && !last_crash_.crashed) {
                        const std::string prev_name =
                            resolve_module_name(prev_exports, prev_slot.host.source_path());
                        last_crash_ = make_crash_diagnostic(shut_exc, base_ctx.tick, prev_name, "on_shutdown");
                    }
                }
            }
            return (init_result != 0) ? init_result : -1;
        }
        initialized[module_index] = 1u;
    }

    return 0;
}

int MultiModuleOrchestrator::tick_all(GeaiHostContext& base_ctx) {
    if (!schedule_valid_) {
        return -1;
    }

    events_.clear();

    if (schedule_.empty()) {
        // Fallback when no manifests exist: tick loaded modules in load order.
        for (auto& slot : modules_) {
            const GeaiModuleExports* exp = slot.host.exports();
            if (exp == nullptr || exp->on_tick == nullptr) {
                continue;
            }
            GeaiHostContext mod_ctx = make_module_ctx(base_ctx, slot);
            unsigned long exc_code = 0UL;
            const int rc = invoke_tick_seh(exp->on_tick, &mod_ctx, &exc_code);
            if (exc_code != 0UL) {
                const std::string mod_name = resolve_module_name(exp, slot.host.source_path());
                last_crash_ = make_crash_diagnostic(exc_code, base_ctx.tick, mod_name, "on_tick");
                return (rc != 0) ? rc : -1;
            }
            if (rc != 0) {
                return rc;
            }
        }
        return 0;
    }

    using Clock = std::chrono::steady_clock;
    std::vector<u8> module_fallback_ticked(modules_.size(), 0);
    for (usize schedule_index = 0; schedule_index < schedule_.size(); ++schedule_index) {
        const auto& system_entry = schedule_[schedule_index];
        ModuleSlot& module_slot = modules_[system_entry.module_index];
        GeaiHostContext mod_ctx = make_module_ctx(base_ctx, module_slot);

        if (module_slot.has_per_system_tick) {
            if (system_entry.tick_fn != nullptr) {
                unsigned long exc_code = 0UL;
                const auto start_time = Clock::now();
                const int tick_result = invoke_tick_seh(system_entry.tick_fn, &mod_ctx, &exc_code);
                const auto end_time = Clock::now();
                if (schedule_index < system_timings_.size()) {
                    const f64 elapsed_us =
                        std::chrono::duration<f64, std::micro>(end_time - start_time).count();
                    record_timing_sample(system_timings_[schedule_index], elapsed_us);
                }
                if (exc_code != 0UL) {
                    const std::string mod_name =
                        resolve_module_name(module_slot.host.exports(), module_slot.host.source_path());
                    last_crash_ = make_crash_diagnostic(
                        exc_code, base_ctx.tick, mod_name, "on_tick:" + system_entry.name);
                    return (tick_result != 0) ? tick_result : -1;
                }
                if (tick_result != 0) {
                    return tick_result;
                }
            }
        } else {
            if (module_fallback_ticked[system_entry.module_index] == 0) {
                module_fallback_ticked[system_entry.module_index] = 1;
                const GeaiModuleExports* exports_ptr = module_slot.host.exports();
                if (exports_ptr != nullptr && exports_ptr->on_tick != nullptr) {
                    unsigned long exc_code = 0UL;
                    const auto start_time = Clock::now();
                    const int tick_result = invoke_tick_seh(exports_ptr->on_tick, &mod_ctx, &exc_code);
                    const auto end_time = Clock::now();
                    if (schedule_index < system_timings_.size()) {
                        const f64 elapsed_us =
                            std::chrono::duration<f64, std::micro>(end_time - start_time).count();
                        record_timing_sample(system_timings_[schedule_index], elapsed_us);
                    }
                    if (exc_code != 0UL) {
                        const std::string mod_name =
                            resolve_module_name(exports_ptr, module_slot.host.source_path());
                        last_crash_ = make_crash_diagnostic(exc_code, base_ctx.tick, mod_name, "on_tick");
                        return (tick_result != 0) ? tick_result : -1;
                    }
                    if (tick_result != 0) {
                        return tick_result;
                    }
                }
            }
        }
    }

    return 0;
}

int MultiModuleOrchestrator::tick_all_parallel(GeaiHostContext& base_ctx,
                                               geai::jobs::JobSystem& jobs) {
    if (!schedule_valid_) {
        return -1;
    }
    if (!jobs.is_initialized() || schedule_.empty()) {
        return tick_all(base_ctx);
    }

    events_.clear();

    using Clock = std::chrono::steady_clock;
    const auto batches = compute_parallel_batches();
    std::vector<u8> module_fallback_ticked(modules_.size(), 0);

    for (const auto& batch : batches) {
        // Filter out already-ticked fallback modules before dispatch so
        // parallel workers never race on module_fallback_ticked.
        std::vector<usize> runnable;
        runnable.reserve(batch.schedule_indices.size());
        for (usize sched_idx : batch.schedule_indices) {
            const ScheduledSystem& entry = schedule_[sched_idx];
            ModuleSlot& slot = modules_[entry.module_index];
            if (slot.has_per_system_tick) {
                if (entry.tick_fn != nullptr) {
                    runnable.push_back(sched_idx);
                }
            } else {
                if (module_fallback_ticked[entry.module_index] == 0) {
                    module_fallback_ticked[entry.module_index] = 1;
                    const GeaiModuleExports* exp = slot.host.exports();
                    if (exp != nullptr && exp->on_tick != nullptr) {
                        runnable.push_back(sched_idx);
                    }
                }
            }
        }

        if (runnable.empty()) {
            continue;
        }

        if (runnable.size() == 1u) {
            const usize sched_idx = runnable[0];
            const ScheduledSystem& entry = schedule_[sched_idx];
            ModuleSlot& slot = modules_[entry.module_index];
            GeaiHostContext mod_ctx = make_module_ctx(base_ctx, slot);

            unsigned long exc_code = 0UL;
            const auto t0 = Clock::now();
            const int rc = slot.has_per_system_tick
                               ? invoke_tick_seh(entry.tick_fn, &mod_ctx, &exc_code)
                               : invoke_tick_seh(slot.host.exports()->on_tick, &mod_ctx, &exc_code);
            const auto t1 = Clock::now();
            if (sched_idx < system_timings_.size()) {
                const f64 elapsed_us = std::chrono::duration<f64, std::micro>(t1 - t0).count();
                record_timing_sample(system_timings_[sched_idx], elapsed_us);
            }
            if (exc_code != 0UL) {
                const std::string mod_name =
                    resolve_module_name(slot.host.exports(), slot.host.source_path());
                const std::string phase_str =
                    slot.has_per_system_tick ? ("on_tick:" + entry.name) : std::string("on_tick");
                last_crash_ = make_crash_diagnostic(exc_code, base_ctx.tick, mod_name, phase_str);
                return (rc != 0) ? rc : -1;
            }
            if (rc != 0) {
                return rc;
            }
            continue;
        }

        struct ParallelBatchContext {
            MultiModuleOrchestrator* self = nullptr;
            const GeaiHostContext* base_ctx = nullptr;
            ParallelRenderProxy* render_proxy = nullptr;
            const std::vector<usize>* runnable = nullptr;
            const std::vector<GeaiEvent>* read_events = nullptr;
            std::vector<std::vector<GeaiEvent>>* event_buckets = nullptr;
            std::vector<ParallelEventSink>* sinks = nullptr;
            std::vector<int>* return_codes = nullptr;
            std::vector<unsigned long>* exc_codes = nullptr;
            std::vector<f64>* elapsed_us = nullptr;
        };

        const usize count = runnable.size();
        std::vector<GeaiEvent> read_snapshot = events_;
        if (base_ctx.poll_events != nullptr) {
            const GeaiEvent* ext_events = nullptr;
            const u32 ext_count = base_ctx.poll_events(base_ctx.event_user, &ext_events);
            if (ext_events != nullptr && ext_count > 0u) {
                read_snapshot.assign(ext_events, ext_events + ext_count);
            }
        }
        const usize existing_event_count =
            (events_.size() > read_snapshot.size()) ? events_.size() : read_snapshot.size();
        std::vector<std::vector<GeaiEvent>> event_buckets(count);
        std::vector<ParallelEventSink> sinks(count);
        std::vector<int> return_codes(count, 0);
        std::vector<unsigned long> exc_codes(count, 0UL);
        std::vector<f64> elapsed_us(count, 0.0);

        for (usize k = 0; k < count; ++k) {
            sinks[k].bucket = &event_buckets[k];
            sinks[k].read_events = &read_snapshot;
            sinks[k].existing_count = existing_event_count;
        }

        std::mutex render_mutex;
        ParallelRenderProxy render_proxy{&render_mutex, &base_ctx};

        ParallelBatchContext pctx{
            this,
            &base_ctx,
            &render_proxy,
            &runnable,
            &read_snapshot,
            &event_buckets,
            &sinks,
            &return_codes,
            &exc_codes,
            &elapsed_us,
        };

        auto job_fn = [](void* user_data, u32 start_index, u32 end_index) noexcept {
            auto* ctx = static_cast<ParallelBatchContext*>(user_data);
            for (u32 k = start_index; k < end_index; ++k) {
                const usize sched_idx = (*ctx->runnable)[k];
                const ScheduledSystem& entry = ctx->self->schedule_[sched_idx];
                ModuleSlot& slot = ctx->self->modules_[entry.module_index];

                GeaiHostContext mod_ctx = ctx->self->make_module_ctx(*ctx->base_ctx, slot);
                // Always buffer events per system during parallel execution so external
                // event buses never race and global kMaxEventsPerTick stays deterministic.
                mod_ctx.publish_event = &cb_parallel_publish_event;
                mod_ctx.poll_events = &cb_parallel_poll_events;
                mod_ctx.event_user = &(*ctx->sinks)[k];
                // Serialize access to shared render_user capture/state callbacks.
                install_locked_render_callbacks(mod_ctx, *ctx->base_ctx, *ctx->render_proxy);

                unsigned long exc_code = 0UL;
                const auto t0 = Clock::now();
                const int rc = slot.has_per_system_tick
                                   ? invoke_tick_seh(entry.tick_fn, &mod_ctx, &exc_code)
                                   : invoke_tick_seh(slot.host.exports()->on_tick, &mod_ctx, &exc_code);
                const auto t1 = Clock::now();

                (*ctx->return_codes)[k] = rc;
                (*ctx->exc_codes)[k] = exc_code;
                (*ctx->elapsed_us)[k] = std::chrono::duration<f64, std::micro>(t1 - t0).count();
            }
        };

        geai::jobs::JobCounter counter;
        if (!jobs.parallel_for(static_cast<u32>(count), 1u, job_fn, &pctx, &counter)) {
            job_fn(&pctx, 0u, static_cast<u32>(count));
        } else {
            jobs.wait(counter);
        }

        // Deterministically commit buffered events and timings in exact schedule order.
        for (usize k = 0; k < count; ++k) {
            const usize sched_idx = runnable[k];
            if (sched_idx < system_timings_.size()) {
                record_timing_sample(system_timings_[sched_idx], elapsed_us[k]);
            }
            for (const auto& event_item : event_buckets[k]) {
                if (events_.size() >= kMaxEventsPerTick) {
                    break;
                }
                events_.push_back(event_item);
                if (base_ctx.publish_event != nullptr) {
                    (void)base_ctx.publish_event(base_ctx.event_user, &event_item);
                }
            }
        }
        for (usize k = 0; k < count; ++k) {
            if (exc_codes[k] != 0UL) {
                const usize sched_idx = runnable[k];
                const ScheduledSystem& system_entry = schedule_[sched_idx];
                const ModuleSlot& module_slot = modules_[system_entry.module_index];
                const std::string mod_name =
                    resolve_module_name(module_slot.host.exports(), module_slot.host.source_path());
                const std::string phase_str = module_slot.has_per_system_tick
                                                  ? ("on_tick:" + system_entry.name)
                                                  : std::string("on_tick");
                last_crash_ = make_crash_diagnostic(exc_codes[k], base_ctx.tick, mod_name, phase_str);
                return (return_codes[k] != 0) ? return_codes[k] : -1;
            }
            if (return_codes[k] != 0) {
                return return_codes[k];
            }
        }
    }

    return 0;
}

std::string MultiModuleOrchestrator::export_chrome_trace_json() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"traceEvents\":[";

    f64 cursor_us = 0.0;
    for (usize i = 0; i < system_timings_.size(); ++i) {
        const SystemTiming& t = system_timings_[i];
        const f64 avg_us = (t.calls > 0u) ? (t.total_us / static_cast<f64>(t.calls)) : 0.0;
        if (i > 0) {
            oss << ",";
        }
        oss << "{\"name\":\"" << json_escape(t.name)
            << "\",\"cat\":\"system\",\"ph\":\"X\",\"ts\":" << cursor_us
            << ",\"dur\":" << avg_us
            << ",\"pid\":1,\"tid\":1,\"args\":{\"calls\":" << t.calls
            << ",\"total_us\":" << t.total_us
            << ",\"max_us\":" << t.max_us << "}}";
        cursor_us += avg_us;
    }

    oss << "]}";
    return oss.str();
}

u32 MultiModuleOrchestrator::check_and_reload_all(GeaiHostContext& base_ctx, std::string& out_errors) {
    out_errors.clear();
    u32 reloaded = 0;

    for (auto& module_slot : modules_) {
        GeaiHostContext mod_ctx = make_module_ctx(base_ctx, module_slot);
        std::string reload_error;
        if (module_slot.host.check_and_reload(&mod_ctx, reload_error)) {
            ++reloaded;
        } else if (!reload_error.empty()) {
            if (module_slot.host.last_crash().crashed) {
                last_crash_ = module_slot.host.last_crash();
            }
            if (!out_errors.empty()) {
                out_errors += "\n";
            }
            out_errors += module_slot.host.source_path() + ": " + reload_error;
        }
    }

    if (reloaded > 0) {
        // Preserve previous valid schedule metadata before attempting rebuild.
        const std::vector<ScheduledSystem> prev_schedule = schedule_;
        const std::vector<SystemTiming> prev_timings = system_timings_;
        const conflict::ConflictReport prev_report = report_;
        std::string schedule_error;
        if (!finalize_schedule(schedule_error)) {
            // Restore previous snapshot metadata but keep schedule_valid_ = false
            // (and report_.ok = false) so tick_all() refuses to execute dangling
            // pointers or silently fall back to unscheduled raw on_tick.
            const conflict::ConflictReport failed_report = report_;
            schedule_ = prev_schedule;
            system_timings_ = prev_timings;
            report_ = failed_report.ok ? prev_report : failed_report;
            report_.ok = false;
            schedule_valid_ = false;
            if (!out_errors.empty()) {
                out_errors += "\n";
            }
            out_errors += schedule_error;
        }
    }

    return reloaded;
}

u64 MultiModuleOrchestrator::combined_state_hash(const GeaiHostContext& base_ctx) const {
    constexpr u64 kFnvOffset = 14695981039346656037ULL;
    constexpr u64 kFnvPrime = 1099511628211ULL;

    u64 hash = kFnvOffset;
    for (const auto& slot : modules_) {
        const GeaiModuleExports* exp = slot.host.exports();
        u64 mod_hash = 0ULL;
        if (exp != nullptr && exp->state_hash != nullptr) {
            GeaiHostContext mod_ctx = make_module_ctx_const(base_ctx, slot);
            unsigned long exc_code = 0UL;
            mod_hash = invoke_state_hash_seh(exp->state_hash, &mod_ctx, &exc_code);
            if (exc_code != 0UL) {
                mod_hash = static_cast<u64>(exc_code);
            }
        }
        for (u32 b = 0; b < 8u; ++b) {
            const u64 byte_val = (mod_hash >> (b * 8u)) & 0xFFULL;
            hash ^= byte_val;
            hash *= kFnvPrime;
        }
    }
    return hash;
}

bool MultiModuleOrchestrator::save_all_snapshots(MultiModuleSnapshot& out) const {
    out.modules.clear();
    out.events.clear();
    out.modules.reserve(modules_.size());

    for (const auto& module_slot : modules_) {
        if (module_slot.persistent_bytes > 0 && module_slot.state_ptr == nullptr) {
            out.modules.clear();
            return false;
        }
        MultiModuleSnapshot::ModuleState module_state;
        const GeaiModuleExports* exports_ptr = module_slot.host.exports();
        module_state.module_name =
            (exports_ptr != nullptr && exports_ptr->module_name != nullptr)
                ? exports_ptr->module_name
                : "";
        module_state.capacity = module_slot.state_capacity;
        if (module_slot.state_capacity > 0 && module_slot.state_ptr != nullptr) {
            module_state.bytes.resize(module_slot.state_capacity);
            std::memcpy(module_state.bytes.data(), module_slot.state_ptr, module_slot.state_capacity);
        }
        out.modules.push_back(std::move(module_state));
    }

    out.events = events_;
    return true;
}

bool MultiModuleOrchestrator::restore_all_snapshots(const MultiModuleSnapshot& snap) {
    if (snap.modules.size() != modules_.size()) {
        return false;
    }
    if (snap.events.size() > kMaxEventsPerTick) {
        return false;
    }

    for (usize module_index = 0; module_index < modules_.size(); ++module_index) {
        const auto& module_slot = modules_[module_index];
        const auto& module_state = snap.modules[module_index];
        if (module_state.capacity != module_slot.state_capacity ||
            module_state.bytes.size() != module_slot.state_capacity) {
            return false;
        }
        if (module_slot.state_capacity > 0 && module_slot.state_ptr == nullptr) {
            return false;
        }
    }

    for (usize module_index = 0; module_index < modules_.size(); ++module_index) {
        auto& module_slot = modules_[module_index];
        const auto& module_state = snap.modules[module_index];
        if (module_slot.state_capacity > 0 && module_slot.state_ptr != nullptr) {
            std::memcpy(module_slot.state_ptr, module_state.bytes.data(), module_slot.state_capacity);
        }
    }

    events_ = snap.events;
    return true;
}

std::vector<ParallelBatch> MultiModuleOrchestrator::compute_parallel_batches() const {
    std::vector<ParallelBatch> batches;
    if (schedule_.empty()) {
        return batches;
    }

    auto shares_event = [](const std::vector<std::string>& published_events,
                           const std::vector<std::string>& subscribed_events) -> bool {
        for (const auto& pub_event : published_events) {
            if (pub_event.empty()) {
                continue;
            }
            for (const auto& sub_event : subscribed_events) {
                if (pub_event == sub_event) {
                    return true;
                }
            }
        }
        return false;
    };

    for (usize schedule_index = 0; schedule_index < schedule_.size(); ++schedule_index) {
        const ScheduledSystem& current_system = schedule_[schedule_index];
        bool can_join = false;

        if (!batches.empty() && batches.back().phase == current_system.phase) {
            can_join = true;
            for (usize prev_schedule_index : batches.back().schedule_indices) {
                const ScheduledSystem& previous_system = schedule_[prev_schedule_index];

                // Systems from the same module share persistent_state and must not run concurrently.
                if (current_system.module_index == previous_system.module_index) {
                    can_join = false;
                    break;
                }

                // Explicit dependency on a system in the same batch forbids parallel execution.
                for (const auto& dep_name : current_system.after) {
                    if (dep_name == previous_system.name) {
                        can_join = false;
                        break;
                    }
                }
                if (!can_join) {
                    break;
                }

                // Any W-W, W-R, or R-W component overlap forbids parallel execution.
                const bool has_write_write_conflict =
                    (current_system.writes_mask & previous_system.writes_mask) != 0ULL;
                const bool has_write_read_conflict =
                    (current_system.writes_mask & previous_system.reads_mask) != 0ULL;
                const bool has_read_write_conflict =
                    (current_system.reads_mask & previous_system.writes_mask) != 0ULL;
                if (has_write_write_conflict || has_write_read_conflict || has_read_write_conflict) {
                    can_join = false;
                    break;
                }

                // Any publisher->subscriber or subscriber->publisher event overlap forbids
                // parallel execution so tick_all_parallel() preserves bit-exact parity with tick_all().
                if (shares_event(previous_system.events_published, current_system.events_subscribed) ||
                    shares_event(current_system.events_published, previous_system.events_subscribed)) {
                    can_join = false;
                    break;
                }
            }
        }

        if (can_join) {
            batches.back().schedule_indices.push_back(schedule_index);
        } else {
            ParallelBatch batch;
            batch.phase = current_system.phase;
            batch.schedule_indices.push_back(schedule_index);
            batches.push_back(std::move(batch));
        }
    }

    return batches;
}

void MultiModuleOrchestrator::unload_all(GeaiHostContext* base_ctx) {
    for (usize i = modules_.size(); i > 0; --i) {
        ModuleSlot& slot = modules_[i - 1];
        if (base_ctx != nullptr) {
            GeaiHostContext mod_ctx = make_module_ctx(*base_ctx, slot);
            slot.host.unload(&mod_ctx);
            if (slot.host.last_crash().crashed && !last_crash_.crashed) {
                last_crash_ = slot.host.last_crash();
            }
        } else {
            slot.host.unload(nullptr);
        }
    }
    modules_.clear();
    schedule_.clear();
    system_timings_.clear();
    events_.clear();
    report_ = conflict::ConflictReport{};
    schedule_valid_ = false;
    state_arena_.shutdown();
}

}  // namespace geai::module
