#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/module_host.hpp"
#include "geai/types.hpp"
#include "geai/ui.hpp"

#include <string>
#include <vector>

namespace geai::agent {

struct ContextWindowParams {
    u64 tick = 0u;
    u64 state_hash = 0u;
    double fps = 60.0;
    double cpu_ms = 0.0;
    double gpu_ms = 0.0;
    u32 quads = 0u;
    u32 meshes_3d = 0u;
    u32 lights = 0u;
    u32 events = 0u;
    u64 anomalies = 0u;
    u32 reloads = 0u;
    u32 entity_count = 0u;
    std::vector<std::string> entity_lines;
    const std::vector<geai::module::ScheduledSystem>* schedule = nullptr;
    bool interactive = false;
    geai::ui::UiInput ui_input{};
};

struct ContextWindowActions {
    bool toggle_pause = false;
    bool step_once = false;
    bool save_snap = false;
    bool restore_snap = false;
    bool hot_reload = false;
    bool screenshot = false;
    bool debug_toggled = false;
    bool bloom_toggled = false;
    bool volume_changed = false;
};


void compute_context_panel_rect(u32 screen_w,
                                u32 screen_h,
                                f32& out_x,
                                f32& out_y,
                                f32& out_w,
                                f32& out_h) noexcept;

ContextWindowActions draw_context_window(geai::gpu::Dx11Renderer& renderer,
                                         geai::ui::UiContext& ui_ctx,
                                         const ContextWindowParams& params,
                                         bool& paused,
                                         bool& debug,
                                         bool& bloom_enabled,
                                         f32& master_volume);

}  // namespace geai::agent
