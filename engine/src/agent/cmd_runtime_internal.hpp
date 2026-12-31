#pragma once

#include "agent/agent_common.hpp"
#include "agent/host_bridge.hpp"

#include "geai/audio.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/module_api.h"
#include "geai/module_host.hpp"
#include "geai/style.hpp"
#include "geai/types.hpp"

#include <string>
#include <vector>

namespace geai::agent {

// ============================================================================
// Shared Internal Types for cmd_runtime*.cpp
// ============================================================================

struct ProfileStats {
    double min_us = 0.0;
    double p50_us = 0.0;
    double avg_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
    double total_ms = 0.0;
};

struct ModuleRunOptions {
    std::vector<std::string> dll_paths;
    u32 ticks = 180u;
    bool explicit_ticks = false;
    u32 frames = 4u;
    u32 width = 640u;
    u32 height = 360u;
    bool explicit_width = false;
    bool explicit_height = false;
    bool debug = false;
    bool window_mode = false;
    bool context_window = false;
    bool som_overlay = false;
    bool multi_cam = false;
    geai::gpu::DebugViewMode debug_view_mode = geai::gpu::DebugViewMode::Lit;
    bool verify_determinism = false;
    bool verify_snapshot = false;
    bool fuzz_mode = false;
    u64 fuzz_seed = 0x1337C0DEULL;
    bool profile = false;
    std::string out_path = "strip.png";
    std::string som_json_path;
    std::string shader_path;
    std::string style_spec;
    std::string record_inputs_path;
    std::string replay_inputs_path;
    std::string export_wav_path;
    std::string trace_path;
    std::string trace_out_path;
    std::vector<std::string> pak_paths;
};

struct ModuleHotReloadState {
    std::string shader_path;
    std::string shader_source;
    fs::file_time_type shader_mtime{};
    geai::style::StyleProfile loaded_style{};
    std::string style_file_path;
    fs::file_time_type style_mtime{};
    std::string input_map_path;
    fs::file_time_type input_map_mtime{};
};

// ============================================================================
// Shared Runtime Helpers (defined in cmd_runtime.cpp)
// ============================================================================

std::vector<geai::audio::Sound> build_agent_sfx_bank();
ProfileStats compute_profile_stats(std::vector<double>& samples_us);
std::vector<std::string> build_context_entity_lines(const FrameCaptureBuffer& capture);
void apply_style_profile_to_capture(const geai::style::StyleProfile& style_prof,
                                    FrameCaptureBuffer& capture) noexcept;

// ============================================================================
// Interactive Window Runner (defined in cmd_runtime_window.cpp)
// ============================================================================

int run_module_window(const ModuleRunOptions& opts,
                      geai::module::MultiModuleOrchestrator& orchestrator,
                      GeaiHostContext& ctx,
                      FrameCaptureBuffer& capture,
                      ModuleHotReloadState& reload_state,
                      u32 systems_scheduled);

}  // namespace geai::agent
