#pragma once

#include "geai/conflict_checker.hpp"
#include "geai/jobs.hpp"
#include "geai/memory.hpp"
#include "geai/module_api.h"
#include "geai/types.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace geai::module {

#ifdef exception_code
#undef exception_code
#endif

struct CrashDiagnostic {
    bool crashed = false;
    u32 exception_code = 0u;
    u64 tick = 0u;
    std::string module_name;
    std::string phase;
    std::string summary;
};

// ============================================================================
// Hot-Reloadable C++20 System DLL Host
//
// Copies the source DLL to a PID-isolated shadow file inside the OS temp
// directory (<temp>/geai_shadows/<stem>_pid<PID>_<counter>.dll) before loading
// so the compiler can overwrite the original DLL in-place while the engine is
// running and concurrent processes never collide.
// ============================================================================

class ModuleHost {
public:
    ModuleHost() noexcept = default;
    ~ModuleHost() noexcept;

    ModuleHost(const ModuleHost&) = delete;
    ModuleHost& operator=(const ModuleHost&) = delete;

    ModuleHost(ModuleHost&& other) noexcept;
    ModuleHost& operator=(ModuleHost&& other) noexcept;

    // Shadow-copies `dll_path` and loads it, verifying GEAI_MODULE_API_VERSION
    // and validating its exported manifests via conflict::analyze_manifests().
    // Returns false and populates `out_error` on failure.
    bool load(const std::string& dll_path, std::string& out_error);

    // Checks the source DLL modification time. If newer than the loaded version,
    // atomically shadow-copies & loads the NEW DLL without unloading the live
    // one first, verifies api_version, validates manifests via
    // conflict::analyze_manifests(), and calls new_exports->on_hot_reload(ctx)
    // while preserving persistent_state.
    // Only if ALL checks and on_hot_reload() return 0 are the live handles
    // swapped and the old shadow DLL unloaded and removed.
    // Returns true if a reload succeeded. If no change was detected, returns
    // false with `out_error` empty. If a reload failed, the old live module
    // remains active untouched and `out_error` describes the failure.
    bool check_and_reload(GeaiHostContext* ctx, std::string& out_error);

    // Calls on_shutdown(ctx) if ctx != nullptr and the export exists, unloads
    // the dynamic library, and removes the shadow temp file.
    void unload(GeaiHostContext* ctx = nullptr);

    bool is_loaded() const noexcept { return exports_ != nullptr; }
    const GeaiModuleExports* exports() const noexcept { return exports_; }
    u32 reload_count() const noexcept { return reload_count_; }
    const std::vector<GeaiSystemManifest>& manifests() const noexcept { return manifests_; }
    const std::string& source_path() const noexcept { return source_path_; }
    const std::filesystem::path& shadow_path() const noexcept { return shadow_path_; }
    const CrashDiagnostic& last_crash() const noexcept { return last_crash_; }

private:
    void* lib_handle_ = nullptr;
    const GeaiModuleExports* exports_ = nullptr;
    std::string source_path_;
    std::filesystem::path source_fs_path_;
    std::filesystem::path shadow_path_;
    std::vector<GeaiSystemManifest> manifests_;
    i64 loaded_mtime_ns_ = 0;
    u32 reload_count_ = 0;
    CrashDiagnostic last_crash_;
};

// ============================================================================
// Multi-DLL Gameplay Orchestrator
//
// Loads multiple hot-reloadable DLLs, assigns each module an isolated slice of
// a geai::memory::LinearArena for persistent_state, validates all manifests
// globally via conflict::analyze_systems(), and dispatches systems in exact
// deterministic topological (phase, name) order across DLL boundaries.
// ============================================================================

struct ScheduledSystem {
    usize module_index = 0;
    u32 system_index = 0;
    std::string name;
    GeaiSystemPhase phase = GEAI_PHASE_SIMULATION;
    u64 reads_mask = 0;
    u64 writes_mask = 0;
    std::vector<std::string> after;
    std::vector<std::string> events_published;
    std::vector<std::string> events_subscribed;
    GeaiSystemTickFn tick_fn = nullptr;
};

struct ParallelBatch {
    GeaiSystemPhase phase = GEAI_PHASE_SIMULATION;
    std::vector<usize> schedule_indices;
};

struct SystemTiming {
    std::string name;
    u64 calls = 0u;
    f64 total_us = 0.0;
    f64 max_us = 0.0;
};

struct MultiModuleSnapshot {
    struct ModuleState {
        std::string module_name;
        usize capacity = 0;
        std::vector<u8> bytes;
    };

    std::vector<ModuleState> modules;
    std::vector<GeaiEvent> events;
};

class MultiModuleOrchestrator {
public:
    static constexpr usize kMaxEventsPerTick = 1024u;

    MultiModuleOrchestrator() noexcept = default;
    ~MultiModuleOrchestrator() noexcept;

    MultiModuleOrchestrator(const MultiModuleOrchestrator&) = delete;
    MultiModuleOrchestrator& operator=(const MultiModuleOrchestrator&) = delete;

    // Loads a module DLL and reserves `persistent_bytes` for its isolated state
    // slice (allocated from the internal LinearArena when init_all() runs).
    bool load_module(const std::string& dll_path, usize persistent_bytes, std::string& out_error);

    // Gathers all manifests across all loaded DLLs, validates them via
    // conflict::analyze_systems(), and builds the global deterministic
    // execution schedule. Fails if ANY conflict or hazard exists.
    bool finalize_schedule(std::string& out_error);

    // Allocates isolated LinearArena slices for every loaded module and invokes
    // each module's on_init(mod_ctx). Returns 0 on success or first non-zero
    // module error code.
    int init_all(GeaiHostContext& base_ctx);

    // Executes one tick across all loaded modules. If a module's systems
    // provide tick_fn, invokes them in exact global topological (phase, name)
    // order across DLLs; otherwise falls back to calling on_tick once per
    // module in its first scheduled phase order.
    int tick_all(GeaiHostContext& base_ctx);

    // Executes one tick using compute_parallel_batches() and the provided
    // JobSystem. Independent batches with size > 1 execute in parallel while
    // buffering events and timings per item so the resulting state hash and
    // event order are bit-exact identical to tick_all().
    int tick_all_parallel(GeaiHostContext& base_ctx, geai::jobs::JobSystem& jobs);

    // Checks every loaded module for newer DLLs and performs atomic hot-reload.
    // If any module reloaded, re-runs finalize_schedule(). Returns the number
    // of modules successfully reloaded.
    u32 check_and_reload_all(GeaiHostContext& base_ctx, std::string& out_errors);

    // Combines state_hash() across all loaded modules using FNV-1a (64-bit).
    u64 combined_state_hash(const GeaiHostContext& base_ctx) const;

    // Copies every loaded module's persistent_state arena bytes and the
    // deterministic event bus state into `out`.
    bool save_all_snapshots(MultiModuleSnapshot& out) const;

    // Restores every loaded module's persistent_state arena bytes and the
    // deterministic event bus state from `snap`. Fails without partial writes
    // if module count or capacities do not match.
    bool restore_all_snapshots(const MultiModuleSnapshot& snap);

    // Analyzes schedule() and groups independent systems in the same phase with
    // disjoint read/write masks (and no intra-batch dependency) into
    // parallel-safe execution batches.
    std::vector<ParallelBatch> compute_parallel_batches() const;

    // Deterministic per-tick event bus helpers (cleared at start of tick_all,
    // capped at kMaxEventsPerTick).
    int publish_event(const GeaiEvent& ev) noexcept;
    const std::vector<GeaiEvent>& events() const noexcept { return events_; }
    void clear_events() noexcept { events_.clear(); }

    // Shuts down and unloads all modules (in reverse load order) and resets
    // the LinearArena, event bus, and schedule.
    void unload_all(GeaiHostContext* base_ctx = nullptr);

    const conflict::ConflictReport& schedule_report() const noexcept { return report_; }
    usize module_count() const noexcept { return modules_.size(); }
    const std::vector<ScheduledSystem>& schedule() const noexcept { return schedule_; }
    bool schedule_valid() const noexcept { return schedule_valid_; }
    const std::vector<SystemTiming>& system_timings() const noexcept { return system_timings_; }
    const CrashDiagnostic& last_crash() const noexcept { return last_crash_; }
    std::string export_chrome_trace_json() const;

private:
    struct ModuleSlot {
        ModuleHost host;
        usize persistent_bytes = 0;
        void* state_ptr = nullptr;
        usize state_capacity = 0;
        bool has_per_system_tick = false;
    };

    static int cb_publish_event(void* user, const GeaiEvent* ev) noexcept;
    static uint32_t cb_poll_events(void* user, const GeaiEvent** out_events) noexcept;

    GeaiHostContext make_module_ctx(const GeaiHostContext& base_ctx, const ModuleSlot& slot) noexcept;
    GeaiHostContext make_module_ctx_const(const GeaiHostContext& base_ctx, const ModuleSlot& slot) const noexcept;

    std::vector<ModuleSlot> modules_;
    std::vector<ScheduledSystem> schedule_;
    std::vector<SystemTiming> system_timings_;
    std::vector<GeaiEvent> events_;
    conflict::ConflictReport report_;
    bool schedule_valid_ = false;
    memory::LinearArena state_arena_;
    CrashDiagnostic last_crash_;
};

}  // namespace geai::module
