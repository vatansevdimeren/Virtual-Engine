#include "agent/context_window.hpp"
#include "agent/agent_common.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace geai::agent {

void compute_context_panel_rect(u32 screen_w,
                                u32 screen_h,
                                f32& out_x,
                                f32& out_y,
                                f32& out_w,
                                f32& out_h) noexcept {
    const f32 sw = static_cast<f32>(screen_w);
    const f32 sh = static_cast<f32>(screen_h);
    out_w = std::min(std::max(228.0f, sw * 0.24f), std::min(300.0f, sw * 0.42f));
    out_x = sw - out_w - 8.0f;
    out_y = (sh >= 480.0f) ? 88.0f : std::max(8.0f, sh * 0.11f);
    const f32 desired_h = 440.0f;
    const f32 avail_h = (sh > out_y + 8.0f) ? (sh - out_y - 8.0f) : sh;
    out_h = std::min(desired_h, avail_h);
}

ContextWindowActions draw_context_window(geai::gpu::Dx11Renderer& renderer,
                                         geai::ui::UiContext& ui_ctx,
                                         const ContextWindowParams& params,
                                         bool& paused,
                                         bool& debug,
                                         bool& bloom_enabled,
                                         f32& master_volume) {
    ContextWindowActions actions{};
    f32 panel_x = 0.0f;
    f32 panel_y = 0.0f;
    f32 panel_w = 0.0f;
    f32 panel_h = 0.0f;
    compute_context_panel_rect(renderer.width(), renderer.height(), panel_x, panel_y, panel_w, panel_h);

    geai::ui::UiDrawCmd cmd_buf[256];
    geai::ui::UiTheme theme{};
    theme.panel[0] = 0.05f;
    theme.panel[1] = 0.08f;
    theme.panel[2] = 0.14f;
    theme.panel[3] = 0.90f;
    theme.border[0] = 0.22f;
    theme.border[1] = 0.72f;
    theme.border[2] = 0.90f;
    theme.border[3] = 0.95f;
    theme.padding = (panel_h < 360.0f) ? 2.0f : 3.0f;
    theme.font_scale = 1.0f;

    geai::ui::UiInput in = params.ui_input;
    in.screen_w = static_cast<f32>(renderer.width());
    in.screen_h = static_cast<f32>(renderer.height());
    ui_ctx.begin(in, cmd_buf, 256u, theme);
    ui_ctx.begin_panel(panel_x, panel_y, panel_w, panel_h, "ENGINE CONTEXT [F2]");

    char line[64];
    const u32 hash32 = static_cast<u32>(params.state_hash & 0xFFFFFFFFULL);
    std::snprintf(line, sizeof(line), "TICK: %llu  HASH: 0x%08x",
                  static_cast<unsigned long long>(params.tick),
                  static_cast<unsigned int>(hash32));
    ui_ctx.label(line);

    std::snprintf(line, sizeof(line), "FPS:%.1f CPU:%.2fms GPU:%.2fms",
                  params.fps, params.cpu_ms, params.gpu_ms);
    ui_ctx.label(line);

    std::snprintf(line, sizeof(line), "Q:%u 3D:%u L:%u EV:%u",
                  static_cast<unsigned int>(params.quads),
                  static_cast<unsigned int>(params.meshes_3d),
                  static_cast<unsigned int>(params.lights),
                  static_cast<unsigned int>(params.events));
    ui_ctx.label(line);

    const auto mem = geai::memory::MemoryTracker::instance().get_total_stats();
    const u64 cur_kb = static_cast<u64>(mem.current_bytes / 1024u);
    const u64 peak_kb = static_cast<u64>(mem.peak_bytes / 1024u);
    std::snprintf(line, sizeof(line), "MEM: %lluKB / PEAK %lluKB",
                  static_cast<unsigned long long>(cur_kb),
                  static_cast<unsigned long long>(peak_kb));
    ui_ctx.label(line);

    std::snprintf(line, sizeof(line), "ANOM: %llu  RELOADS: %u",
                  static_cast<unsigned long long>(params.anomalies),
                  static_cast<unsigned int>(params.reloads));
    ui_ctx.label(line);

    const usize sys_count = params.schedule ? params.schedule->size() : 0u;
    std::snprintf(line, sizeof(line), "SYSTEMS (%u):", static_cast<unsigned int>(sys_count));
    ui_ctx.label(line);

    if (params.schedule && !params.schedule->empty()) {
        char sys_buf[64]{};
        usize pos = 0u;
        const usize max_sys_chars = (panel_w <= 232.0f) ? 32u : 34u;
        auto append_str = [&](std::string_view sv) noexcept {
            for (char ch : sv) {
                if (pos >= max_sys_chars) {
                    break;
                }
                sys_buf[pos++] = ch;
            }
        };
        append_str("> ");
        const usize show_n = std::min<usize>(params.schedule->size(), 5u);
        for (usize i = 0u; i < show_n && pos < max_sys_chars; ++i) {
            if (i > 0u) {
                append_str(", ");
            }
            append_str((*params.schedule)[i].name);
        }
        if (params.schedule->size() > 5u || pos >= max_sys_chars) {
            if (pos > max_sys_chars - 3u) {
                pos = max_sys_chars - 3u;
            }
            sys_buf[pos++] = '.';
            sys_buf[pos++] = '.';
            sys_buf[pos++] = '.';
        }
        sys_buf[pos] = '\0';
        ui_ctx.label(sys_buf);
    }

    const f32 btn_h = (panel_h >= 360.0f) ? 18.0f : 12.0f;
    bool tmp_debug = debug;
    bool tmp_bloom = bloom_enabled;
    f32 tmp_vol = master_volume;

    if (ui_ctx.button(1u, paused ? "RESUME" : "PAUSE", 0.0f, btn_h) && params.interactive) {
        paused = !paused;
        actions.toggle_pause = true;
    }
    if (ui_ctx.button(2u, "STEP +1", 0.0f, btn_h) && params.interactive) {
        if (paused) {
            actions.step_once = true;
        }
    }
    if (ui_ctx.button(3u, "SAVE SNAP", 0.0f, btn_h) && params.interactive) {
        actions.save_snap = true;
    }
    if (ui_ctx.button(4u, "RESTORE SNAP", 0.0f, btn_h) && params.interactive) {
        actions.restore_snap = true;
    }
    if (ui_ctx.button(5u, "HOT-RELOAD", 0.0f, btn_h) && params.interactive) {
        actions.hot_reload = true;
    }
    if (ui_ctx.button(6u, "SCREENSHOT", 0.0f, btn_h) && params.interactive) {
        actions.screenshot = true;
    }
    if (ui_ctx.checkbox(7u, "DEBUG HITBOX", tmp_debug) && params.interactive) {
        debug = tmp_debug;
        actions.debug_toggled = true;
    }
    if (ui_ctx.checkbox(8u, "HDR BLOOM", tmp_bloom) && params.interactive) {
        bloom_enabled = tmp_bloom;
        actions.bloom_toggled = true;
    }
    if (ui_ctx.slider(9u, "VOLUME", tmp_vol, 0.0f, 1.0f, 0.0f) && params.interactive) {
        master_volume = tmp_vol;
        actions.volume_changed = true;
    }

    const usize max_ent_rows = (panel_h >= 380.0f) ? 6u : (panel_h >= 320.0f ? 5u : 4u);
    const u32 shown_count = static_cast<u32>(std::min<usize>(params.entity_lines.size(), max_ent_rows));
    const u32 total_entities = (params.entity_count > 0u) ? params.entity_count
                                                          : static_cast<u32>(params.entity_lines.size());
    std::snprintf(line, sizeof(line), "ENTITIES (%u):", static_cast<unsigned int>(total_entities));
    ui_ctx.label(line);

    if (shown_count == 0u) {
        ui_ctx.label("  (none)");
    } else {
        const usize max_ent_chars = (panel_w <= 232.0f) ? 34u : 36u;
        for (u32 i = 0u; i < shown_count; ++i) {
            const std::string& eline = params.entity_lines[i];
            char ent_buf[64]{};
            const usize copy_len = std::min<usize>(eline.size(), max_ent_chars);
            if (eline.size() > max_ent_chars && copy_len >= 3u) {
                usize trunc_len = copy_len - 3u;
                while (trunc_len > 0u &&
                       (static_cast<unsigned char>(eline[trunc_len]) & 0xC0u) == 0x80u) {
                    --trunc_len;
                }
                if (trunc_len < eline.size()) {
                    const unsigned char lead = static_cast<unsigned char>(eline[trunc_len]);
                    usize seq_len = 1u;
                    if ((lead & 0xE0u) == 0xC0u) {
                        seq_len = 2u;
                    } else if ((lead & 0xF0u) == 0xE0u) {
                        seq_len = 3u;
                    } else if ((lead & 0xF8u) == 0xF0u) {
                        seq_len = 4u;
                    }
                    if (seq_len > 1u && trunc_len + seq_len <= copy_len - 3u) {
                        trunc_len += seq_len;
                    }
                }
                std::memcpy(ent_buf, eline.data(), trunc_len);
                ent_buf[trunc_len] = '.';
                ent_buf[trunc_len + 1u] = '.';
                ent_buf[trunc_len + 2u] = '.';
                ent_buf[trunc_len + 3u] = '\0';
            } else {
                std::memcpy(ent_buf, eline.data(), copy_len);
                ent_buf[copy_len] = '\0';
            }
            ui_ctx.label(ent_buf);
        }
    }

    ui_ctx.end_panel();
    ui_ctx.flush_to_renderer(renderer);
    return actions;
}


}  // namespace geai::agent
