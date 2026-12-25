#include "geai/module_host.hpp"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <limits>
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
#endif

namespace geai::module {

namespace {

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

void release_shadow_library(void* handle, const std::filesystem::path& shadow_path) noexcept {
    if (handle != nullptr) {
        FreeLibrary(static_cast<HMODULE>(handle));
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

    const std::filesystem::path shadow_dir = temp_root / L"geai_shadows";
    std::filesystem::create_directories(shadow_dir, ec);
    if (ec) {
        out_error = "Failed to create shadow directory '" + wide_to_utf8(shadow_dir.wstring()) +
                    "': " + ec.message();
        return false;
    }

    const u64 counter = g_shadow_counter.fetch_add(1ULL, std::memory_order_relaxed);
    const DWORD pid = GetCurrentProcessId();
    const std::wstring shadow_filename =
        src_fs_path.stem().wstring() + L"_pid" + std::to_wstring(pid) + L"_" +
        std::to_wstring(counter) + L".dll";
    const std::filesystem::path shadow_fs_path = shadow_dir / shadow_filename;

    std::filesystem::copy_file(
        src_fs_path, shadow_fs_path, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        out_error = "Failed to copy shadow DLL: " + ec.message();
        return false;
    }

    const std::wstring shadow_w = shadow_fs_path.wstring();
    HMODULE mod = LoadLibraryExW(
        shadow_w.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (mod == nullptr && GetLastError() == ERROR_INVALID_PARAMETER) {
        mod = LoadLibraryW(shadow_w.c_str());
    }
    if (mod == nullptr) {
        const DWORD err = GetLastError();
        std::error_code rm_ec;
        (void)std::filesystem::remove(shadow_fs_path, rm_ec);
        out_error = "LoadLibraryExW failed for '" + wide_to_utf8(shadow_w) + "': " + format_win32_error(err);
        return false;
    }

    const FARPROC raw_sym = GetProcAddress(mod, GEAI_MODULE_ENTRY_SYMBOL);
    if (raw_sym == nullptr) {
        release_shadow_library(static_cast<void*>(mod), shadow_fs_path);
        out_error = "Missing entry point symbol '" GEAI_MODULE_ENTRY_SYMBOL "' in: " + display_path;
        return false;
    }

    const auto entry_fn = reinterpret_cast<GeaiModuleEntryFn>(reinterpret_cast<void*>(raw_sym));
    const GeaiModuleExports* exp = entry_fn();
    if (exp == nullptr) {
        release_shadow_library(static_cast<void*>(mod), shadow_fs_path);
        out_error = "Entry point returned null GeaiModuleExports for: " + display_path;
        return false;
    }

    if (exp->api_version != GEAI_MODULE_API_VERSION) {
        release_shadow_library(static_cast<void*>(mod), shadow_fs_path);
        out_error = "API version mismatch in '" + display_path + "': expected " +
                    std::to_string(GEAI_MODULE_API_VERSION) + ", got " +
                    std::to_string(exp->api_version);
        return false;
    }

    constexpr u32 kMaxSystemsPerModule = 4096u;
    if (exp->system_count > kMaxSystemsPerModule) {
        release_shadow_library(static_cast<void*>(mod), shadow_fs_path);
        out_error = "Module '" + display_path + "' exceeds maximum system count (" +
                    std::to_string(exp->system_count) + " > " +
                    std::to_string(kMaxSystemsPerModule) + ")";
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

    if (!collected.empty()) {
        const conflict::ConflictReport report = conflict::analyze_manifests(
            collected.data(), static_cast<u32>(collected.size()));
        if (!report.ok) {
            release_shadow_library(static_cast<void*>(mod), shadow_fs_path);
            out_error = "Manifest validation failed for '" + display_path + "': ";
            if (!report.hazards.empty()) {
                out_error += conflict::hazard_kind_name(report.hazards[0].kind);
                out_error += " - ";
                out_error += report.hazards[0].detail;
            }
            return false;
        }
    }

    out_handle = static_cast<void*>(mod);
    out_exports = exp;
    out_shadow_path = shadow_fs_path;
    out_manifests = std::move(collected);
    out_mtime_ns = mtime_ns;
    return true;
}

#endif  // GEAI_PLATFORM_WINDOWS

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
        source_fs_path_ = std::move(other.source_fs_path_);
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
    if (dll_path.find('\0') != std::string::npos) {
        out_error = "DLL path contains embedded null byte";
        return false;
    }
    if (dll_path.size() >= 2 &&
        ((dll_path[0] == '\\' && dll_path[1] == '\\') ||
         (dll_path[0] == '/' && dll_path[1] == '/'))) {
        out_error = "UNC DLL paths are not permitted";
        return false;
    }

    const std::filesystem::path src_fs_path(utf8_to_wide(dll_path));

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
#endif
}

bool ModuleHost::check_and_reload(GeaiHostContext* ctx, std::string& out_error) {
    out_error.clear();

#if !GEAI_PLATFORM_WINDOWS
    (void)ctx;
    return false;
#else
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

    // Run on_hot_reload on the NEW DLL while preserving persistent_state.
    if (new_exports != nullptr && new_exports->on_hot_reload != nullptr) {
        const int rc = new_exports->on_hot_reload(ctx);
        if (rc != 0) {
            release_shadow_library(new_handle, new_shadow_path);
            out_error = "on_hot_reload failed with code " + std::to_string(rc) +
                        " (kept previous live module)";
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
#endif
}

void ModuleHost::unload(GeaiHostContext* ctx) {
    if (ctx != nullptr && exports_ != nullptr && exports_->on_shutdown != nullptr) {
        exports_->on_shutdown(ctx);
    }

#if GEAI_PLATFORM_WINDOWS
    release_shadow_library(lib_handle_, shadow_path_);
    lib_handle_ = nullptr;
    shadow_path_.clear();
#else
    lib_handle_ = nullptr;
    shadow_path_.clear();
#endif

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
    report_ = conflict::ConflictReport{};

    struct SystemOrigin {
        usize module_index = 0;
        u32 system_index = 0;
        GeaiSystemPhase phase = GEAI_PHASE_SIMULATION;
        u64 reads_mask = 0;
        u64 writes_mask = 0;
        std::vector<std::string> after;
        GeaiSystemTickFn tick_fn = nullptr;
    };

    std::vector<conflict::AgentSystemSpec> all_specs;
    std::unordered_map<std::string, SystemOrigin> origins;

    for (usize m_idx = 0; m_idx < modules_.size(); ++m_idx) {
        ModuleSlot& slot = modules_[m_idx];
        slot.has_per_system_tick = false;
        const auto& manifests = slot.host.manifests();
        for (u32 s_idx = 0; s_idx < static_cast<u32>(manifests.size()); ++s_idx) {
            const GeaiSystemManifest& m = manifests[s_idx];
            conflict::AgentSystemSpec spec;
            spec.name = (m.name != nullptr) ? m.name : "";
            spec.owner_agent = (m.owner_agent != nullptr) ? m.owner_agent : "";
            spec.phase = m.phase;
            spec.reads_mask = m.reads_mask;
            spec.writes_mask = m.writes_mask;
            spec.after = split_csv(m.after_systems);
            spec.owned_files = split_csv(m.owned_files);
            spec.events_published = split_csv(m.events_published);
            spec.events_subscribed = split_csv(m.events_subscribed);

            if (m.tick_fn != nullptr) {
                slot.has_per_system_tick = true;
            }

            if (origins.find(spec.name) == origins.end()) {
                origins.emplace(spec.name, SystemOrigin{
                    m_idx, s_idx, m.phase, m.reads_mask, m.writes_mask, spec.after, m.tick_fn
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
    for (const auto& name : report_.execution_order) {
        auto it = origins.find(name);
        if (it == origins.end()) {
            continue;
        }
        ScheduledSystem entry;
        entry.module_index = it->second.module_index;
        entry.system_index = it->second.system_index;
        entry.name = name;
        entry.phase = it->second.phase;
        entry.reads_mask = it->second.reads_mask;
        entry.writes_mask = it->second.writes_mask;
        entry.after = it->second.after;
        entry.tick_fn = it->second.tick_fn;
        schedule_.push_back(std::move(entry));
    }

    return true;
}

int MultiModuleOrchestrator::init_all(GeaiHostContext& base_ctx) {
    events_.clear();
    events_.reserve(kMaxEventsPerTick);

    usize total_bytes = 0;
    for (const auto& slot : modules_) {
        if (slot.persistent_bytes > 0) {
            usize aligned = 0;
            if (!checked_align_up(slot.persistent_bytes, kCacheLineSize, aligned) ||
                aligned > (std::numeric_limits<usize>::max)() - total_bytes) {
                return -1;
            }
            total_bytes += aligned;
        }
    }

    if (!state_arena_.is_initialized() && total_bytes > 0) {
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
    }

    for (auto& slot : modules_) {
        const GeaiModuleExports* exp = slot.host.exports();
        if (exp == nullptr || exp->on_init == nullptr) {
            continue;
        }
        GeaiHostContext mod_ctx = make_module_ctx(base_ctx, slot);
        const int rc = exp->on_init(&mod_ctx);
        if (rc != 0) {
            return rc;
        }
    }

    return 0;
}

int MultiModuleOrchestrator::tick_all(GeaiHostContext& base_ctx) {
    events_.clear();

    if (schedule_.empty()) {
        // Fallback when no manifests exist: tick loaded modules in load order.
        for (auto& slot : modules_) {
            const GeaiModuleExports* exp = slot.host.exports();
            if (exp == nullptr || exp->on_tick == nullptr) {
                continue;
            }
            GeaiHostContext mod_ctx = make_module_ctx(base_ctx, slot);
            const int rc = exp->on_tick(&mod_ctx);
            if (rc != 0) {
                return rc;
            }
        }
        return 0;
    }

    std::vector<u8> module_fallback_ticked(modules_.size(), 0);
    for (const auto& entry : schedule_) {
        ModuleSlot& slot = modules_[entry.module_index];
        GeaiHostContext mod_ctx = make_module_ctx(base_ctx, slot);

        if (slot.has_per_system_tick) {
            if (entry.tick_fn != nullptr) {
                const int rc = entry.tick_fn(&mod_ctx);
                if (rc != 0) {
                    return rc;
                }
            }
        } else {
            if (module_fallback_ticked[entry.module_index] == 0) {
                module_fallback_ticked[entry.module_index] = 1;
                const GeaiModuleExports* exp = slot.host.exports();
                if (exp != nullptr && exp->on_tick != nullptr) {
                    const int rc = exp->on_tick(&mod_ctx);
                    if (rc != 0) {
                        return rc;
                    }
                }
            }
        }
    }

    return 0;
}

u32 MultiModuleOrchestrator::check_and_reload_all(GeaiHostContext& base_ctx, std::string& out_errors) {
    out_errors.clear();
    u32 reloaded = 0;

    for (auto& slot : modules_) {
        GeaiHostContext mod_ctx = make_module_ctx(base_ctx, slot);
        std::string err;
        if (slot.host.check_and_reload(&mod_ctx, err)) {
            ++reloaded;
        } else if (!err.empty()) {
            if (!out_errors.empty()) {
                out_errors += "\n";
            }
            out_errors += slot.host.source_path() + ": " + err;
        }
    }

    if (reloaded > 0) {
        std::string sched_err;
        if (!finalize_schedule(sched_err)) {
            if (!out_errors.empty()) {
                out_errors += "\n";
            }
            out_errors += sched_err;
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
            mod_hash = exp->state_hash(&mod_ctx);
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

    for (const auto& slot : modules_) {
        if (slot.persistent_bytes > 0 && slot.state_ptr == nullptr) {
            out.modules.clear();
            return false;
        }
        MultiModuleSnapshot::ModuleState ms;
        const GeaiModuleExports* exp = slot.host.exports();
        ms.module_name = (exp != nullptr && exp->module_name != nullptr) ? exp->module_name : "";
        ms.capacity = slot.state_capacity;
        if (slot.state_capacity > 0 && slot.state_ptr != nullptr) {
            ms.bytes.resize(slot.state_capacity);
            std::memcpy(ms.bytes.data(), slot.state_ptr, slot.state_capacity);
        }
        out.modules.push_back(std::move(ms));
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

    for (usize i = 0; i < modules_.size(); ++i) {
        const auto& slot = modules_[i];
        const auto& ms = snap.modules[i];
        if (ms.capacity != slot.state_capacity || ms.bytes.size() != slot.state_capacity) {
            return false;
        }
        if (slot.state_capacity > 0 && slot.state_ptr == nullptr) {
            return false;
        }
    }

    for (usize i = 0; i < modules_.size(); ++i) {
        auto& slot = modules_[i];
        const auto& ms = snap.modules[i];
        if (slot.state_capacity > 0 && slot.state_ptr != nullptr) {
            std::memcpy(slot.state_ptr, ms.bytes.data(), slot.state_capacity);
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

    for (usize idx = 0; idx < schedule_.size(); ++idx) {
        const ScheduledSystem& cur = schedule_[idx];
        bool can_join = false;

        if (!batches.empty() && batches.back().phase == cur.phase) {
            can_join = true;
            for (usize prev_idx : batches.back().schedule_indices) {
                const ScheduledSystem& prev = schedule_[prev_idx];

                // Explicit dependency on a system in the same batch forbids parallel execution.
                for (const auto& dep_name : cur.after) {
                    if (dep_name == prev.name) {
                        can_join = false;
                        break;
                    }
                }
                if (!can_join) {
                    break;
                }

                // Any W-W, W-R, or R-W component overlap forbids parallel execution.
                const bool ww = (cur.writes_mask & prev.writes_mask) != 0ULL;
                const bool wr = (cur.writes_mask & prev.reads_mask) != 0ULL;
                const bool rw = (cur.reads_mask & prev.writes_mask) != 0ULL;
                if (ww || wr || rw) {
                    can_join = false;
                    break;
                }
            }
        }

        if (can_join) {
            batches.back().schedule_indices.push_back(idx);
        } else {
            ParallelBatch batch;
            batch.phase = cur.phase;
            batch.schedule_indices.push_back(idx);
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
        } else {
            slot.host.unload(nullptr);
        }
    }
    modules_.clear();
    schedule_.clear();
    events_.clear();
    report_ = conflict::ConflictReport{};
    state_arena_.shutdown();
}

}  // namespace geai::module
