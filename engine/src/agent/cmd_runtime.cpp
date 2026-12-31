#include "agent/cmd_runtime_internal.hpp"
#include "agent/context_window.hpp"

#include "geai/trace_export.hpp"
#include "geai/ui.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

// ============================================================================
// Shared Runtime Helpers
// ============================================================================

std::vector<geai::audio::Sound> build_agent_sfx_bank() {
    using geai::audio::Sound;
    using geai::audio::Wave;

    auto make_sound = [](const char* name,
                         Wave wave,
                         f32 volume,
                         f32 step_sec,
                         f32 slide,
                         f32 vibrato,
                         f32 fade,
                         const char* notes_str) -> Sound {
        Sound s{};
        s.name = name;
        s.wave = wave;
        s.volume = volume;
        s.step_seconds = step_sec;
        s.slide = slide;
        s.vibrato = vibrato;
        s.fade = fade;
        std::string parse_err;
        geai::audio::parse_notes(notes_str, s.notes, parse_err);
        return s;
    };

    std::vector<Sound> bank;
    bank.reserve(9u);
    // Index matches GeaiSfxId directly (0 = NONE).
    bank.push_back(make_sound("none", Wave::Sine, 0.0f, 0.01f, 0.0f, 0.0f, 1.0f, "-"));
    bank.push_back(make_sound("shoot", Wave::Pulse, 0.40f, 0.045f, -12.0f, 0.0f, 0.9f, "C6 G5"));
    bank.push_back(make_sound("hit", Wave::Noise, 0.48f, 0.05f, -8.0f, 0.0f, 1.0f, "E4 C3"));
    bank.push_back(make_sound("explosion", Wave::Noise, 0.60f, 0.09f, -16.0f, 0.0f, 1.0f, "G3:2 D3:2 A2:3"));
    bank.push_back(make_sound("pickup", Wave::Square, 0.42f, 0.055f, 4.0f, 0.0f, 0.7f, "E5 G5 B5 E6"));
    bank.push_back(make_sound("dash", Wave::Saw, 0.36f, 0.04f, 10.0f, 0.0f, 0.95f, "A4 D5 G5"));
    bank.push_back(make_sound("boss_roar", Wave::Saw, 0.58f, 0.11f, -10.0f, 2.5f, 0.85f, "C3:2 B2:2 A2:3 G2:3"));
    bank.push_back(make_sound("level_up", Wave::Triangle, 0.50f, 0.07f, 0.0f, 0.5f, 0.5f, "C5 E5 G5 C6:2 E6:2"));
    bank.push_back(make_sound("game_over", Wave::Square, 0.48f, 0.12f, -3.0f, 1.0f, 0.8f, "E4 D#4 D4 C#4:3"));
    return bank;
}

ProfileStats compute_profile_stats(std::vector<double>& samples_us) {
    ProfileStats s{};
    if (samples_us.empty()) {
        return s;
    }
    std::sort(samples_us.begin(), samples_us.end());
    s.min_us = samples_us.front();
    s.max_us = samples_us.back();
    s.p50_us = samples_us[samples_us.size() / 2u];
    double sum = 0.0;
    for (double v : samples_us) {
        sum += v;
    }
    s.total_ms = sum * 0.001;
    s.avg_us = sum / static_cast<double>(samples_us.size());
    const usize p99_idx = std::min<usize>(
        samples_us.size() - 1u,
        static_cast<usize>(static_cast<double>(samples_us.size()) * 0.99));
    s.p99_us = samples_us[p99_idx];
    return s;
}

std::vector<std::string> build_context_entity_lines(const FrameCaptureBuffer& capture) {
    std::vector<std::string> lines;
    const usize count = std::min<usize>(capture.entities_meta.size(), 6u);
    lines.reserve(count);
    for (usize i = 0u; i < count; ++i) {
        const auto& m = capture.entities_meta[i];
        char buf[128]{};
        if (!m.name.empty() && !m.tag.empty()) {
            std::snprintf(buf, sizeof(buf), "[%u] %s (%s) %.1f,%.1f,%.1f",
                          static_cast<unsigned int>(m.entity_id),
                          m.name.c_str(), m.tag.c_str(),
                          m.x, m.y, m.z);
        } else if (!m.name.empty()) {
            std::snprintf(buf, sizeof(buf), "[%u] %s %.1f,%.1f,%.1f",
                          static_cast<unsigned int>(m.entity_id),
                          m.name.c_str(),
                          m.x, m.y, m.z);
        } else if (!m.tag.empty()) {
            std::snprintf(buf, sizeof(buf), "[%u] (%s) %.1f,%.1f,%.1f",
                          static_cast<unsigned int>(m.entity_id),
                          m.tag.c_str(),
                          m.x, m.y, m.z);
        } else {
            std::snprintf(buf, sizeof(buf), "[%u] %.1f,%.1f,%.1f",
                          static_cast<unsigned int>(m.entity_id),
                          m.x, m.y, m.z);
        }
        lines.emplace_back(buf);
    }
    return lines;
}

void apply_style_profile_to_capture(const geai::style::StyleProfile& style_prof,
                                    FrameCaptureBuffer& capture) noexcept {
    capture.art_style = geai::style::to_c_art_style(style_prof);
    capture.has_art_style = true;
    capture.ambient_intensity = style_prof.ambient;
    capture.clear_r = style_prof.bg.r;
    capture.clear_g = style_prof.bg.g;
    capture.clear_b = style_prof.bg.b;
    capture.has_post_process_override = true;
    capture.post_process_override.enable_bloom = style_prof.enable_bloom;
    capture.post_process_override.bloom_threshold = style_prof.bloom_threshold;
    capture.post_process_override.bloom_intensity = style_prof.bloom_intensity;
    capture.post_process_override.exposure = style_prof.exposure;
    capture.post_process_override.vignette = style_prof.vignette;
    capture.has_fog_3d_override = style_prof.fog_enabled;
    capture.fog_3d_override.enabled = style_prof.fog_enabled;
    capture.fog_3d_override.start = style_prof.fog_start;
    capture.fog_3d_override.end = style_prof.fog_end;
    capture.fog_3d_override.r = style_prof.bg.r;
    capture.fog_3d_override.g = style_prof.bg.g;
    capture.fog_3d_override.b = style_prof.bg.b;
}

namespace {

// ============================================================================
// CLI Argument Parsing & Module Setup
// ============================================================================

bool parse_module_run_args(int argc, char** argv, ModuleRunOptions& opts) {
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.ticks) || opts.ticks == 0u || opts.ticks > kMaxTicks) {
                print_json_error("Invalid --ticks value (must be 1..10000000)");
                return false;
            }
            opts.explicit_ticks = true;
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.frames) || opts.frames == 0u || opts.frames > kMaxFrames) {
                print_json_error("Invalid --frames value (must be 1..256)");
                return false;
            }
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.width) || opts.width == 0u || opts.width > kMaxDimension) {
                print_json_error("Invalid --width value (must be 1..8192)");
                return false;
            }
            opts.explicit_width = true;
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.height) || opts.height == 0u || opts.height > kMaxDimension) {
                print_json_error("Invalid --height value (must be 1..8192)");
                return false;
            }
            opts.explicit_height = true;
        } else if (arg == "--fuzz-ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.ticks) || opts.ticks == 0u || opts.ticks > kMaxTicks) {
                print_json_error("Invalid --fuzz-ticks value (must be 1..10000000)");
                return false;
            }
            opts.fuzz_mode = true;
        } else if (arg == "--seed" && i + 1 < argc) {
            if (!parse_u64_arg(argv[++i], opts.fuzz_seed)) {
                print_json_error("Invalid --seed value");
                return false;
            }
        } else if (arg == "--out" && i + 1 < argc) {
            opts.out_path = argv[++i];
        } else if (arg == "--som-json" && i + 1 < argc) {
            opts.som_json_path = argv[++i];
            opts.som_overlay = true;
        } else if (arg == "--shader" && i + 1 < argc) {
            opts.shader_path = argv[++i];
        } else if (arg == "--style" && i + 1 < argc) {
            opts.style_spec = argv[++i];
        } else if (arg == "--record-inputs" && i + 1 < argc) {
            opts.record_inputs_path = argv[++i];
        } else if (arg == "--replay-inputs" && i + 1 < argc) {
            opts.replay_inputs_path = argv[++i];
        } else if (arg == "--export-wav" && i + 1 < argc) {
            opts.export_wav_path = argv[++i];
        } else if (arg == "--trace" && i + 1 < argc) {
            opts.trace_path = argv[++i];
        } else if (arg == "--trace-out" && i + 1 < argc) {
            opts.trace_out_path = argv[++i];
        } else if (arg == "--pak" && i + 1 < argc) {
            opts.pak_paths.emplace_back(argv[++i]);
        } else if (arg == "--debug") {
            opts.debug = true;
        } else if (arg == "--window") {
            opts.window_mode = true;
        } else if (arg == "--context-window") {
            opts.context_window = true;
        } else if (arg == "--som") {
            opts.som_overlay = true;
        } else if (arg == "--multi-cam") {
            opts.multi_cam = true;
        } else if (arg == "--debug-view" && i + 1 < argc) {
            const std::string_view dv = argv[++i];
            if (dv == "lit") {
                opts.debug_view_mode = geai::gpu::DebugViewMode::Lit;
            } else if (dv == "depth") {
                opts.debug_view_mode = geai::gpu::DebugViewMode::Depth;
            } else if (dv == "normal") {
                opts.debug_view_mode = geai::gpu::DebugViewMode::WorldNormal;
            } else if (dv == "wireframe") {
                opts.debug_view_mode = geai::gpu::DebugViewMode::Wireframe;
            } else {
                print_json_error("Invalid --debug-view value (valid: lit, depth, normal, wireframe)");
                return false;
            }
        } else if (arg == "--verify-determinism") {
            opts.verify_determinism = true;
        } else if (arg == "--verify-snapshot") {
            opts.verify_snapshot = true;
        } else if (arg == "--profile") {
            opts.profile = true;
        } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return false;
        } else {
            opts.dll_paths.emplace_back(arg);
        }
    }

    if (opts.window_mode && !opts.explicit_width && !opts.explicit_height) {
        opts.width = 1280u;
        opts.height = 720u;
    }

    if (opts.dll_paths.empty()) {
        print_json_error("Missing required argument: <dll_path>");
        return false;
    }

    if (!opts.replay_inputs_path.empty() && opts.fuzz_mode) {
        print_json_error("--replay-inputs and --fuzz-ticks are mutually exclusive");
        return false;
    }

    if (!opts.export_wav_path.empty() && opts.ticks > kMaxWavTicks) {
        print_json_error("Invalid --ticks with --export-wav (must be <= 36000 / 10 min)");
        return false;
    }

    return true;
}

void discover_input_map(const std::vector<std::string>& dll_paths,
                        std::string& out_path,
                        fs::file_time_type& out_mtime) {
    std::error_code ec;
    const fs::path cwd_map = fs::path("input_map.json");
    if (fs::exists(cwd_map, ec) && !ec && fs::is_regular_file(cwd_map, ec) && !ec) {
        out_path = cwd_map.string();
        out_mtime = fs::last_write_time(cwd_map, ec);
    } else if (!dll_paths.empty()) {
        const fs::path dll_map = fs::path(dll_paths.front()).parent_path() / "input_map.json";
        ec.clear();
        if (fs::exists(dll_map, ec) && !ec && fs::is_regular_file(dll_map, ec) && !ec) {
            out_path = dll_map.string();
            out_mtime = fs::last_write_time(dll_map, ec);
        }
    }
}

bool mount_module_paks(const ModuleRunOptions& opts, FrameCaptureBuffer& capture) {
    if (!opts.pak_paths.empty()) {
        for (const auto& pak_path : opts.pak_paths) {
            if (host_mount_pak(capture, pak_path) != 0) {
                print_json_error("Failed to mount .gpak archive: " + pak_path);
                return false;
            }
        }
        return true;
    }

    if (!opts.dll_paths.empty()) {
        const fs::path auto_pak = fs::path(opts.dll_paths.front()).parent_path() / "assets.gpak";
        std::error_code pak_ec;
        if (fs::exists(auto_pak, pak_ec) && !pak_ec) {
            (void)host_mount_pak(capture, auto_pak.string());
        }
    }
    return true;
}

// ============================================================================
// Headless Simulation Helpers (replay / fuzz / capture / snapshot / JSON)
// ============================================================================

bool prepare_scripted_inputs(ModuleRunOptions& opts,
                             std::vector<GeaiInputRecord>& scripted_inputs,
                             std::string& err) {
    if (!opts.replay_inputs_path.empty()) {
        if (!read_input_records(opts.replay_inputs_path, scripted_inputs, err)) {
            return false;
        }
        if (!opts.explicit_ticks && !scripted_inputs.empty()) {
            const usize clamped = std::min<usize>(scripted_inputs.size(), static_cast<usize>(kMaxTicks));
            opts.ticks = static_cast<u32>(std::max<usize>(1u, clamped));
            if (!opts.export_wav_path.empty() && opts.ticks > kMaxWavTicks) {
                err = "Invalid --ticks with --export-wav (must be <= 36000 / 10 min)";
                return false;
            }
        }
    } else if (opts.fuzz_mode) {
        geai::PCG32 rng(opts.fuzz_seed);
        scripted_inputs.reserve(opts.ticks);
        for (u32 t = 0u; t < opts.ticks; ++t) {
            GeaiInputRecord rec{};
            rec.tick = t;
            rec.buttons = rng.next_u32() & 0x3Fu;
            rec.mouse_buttons = rng.next_u32() & 0x3u;
            rec.mouse_world_x = rng.range_f32(-16.0f, 16.0f);
            rec.mouse_world_y = rng.range_f32(-9.0f, 9.0f);
            scripted_inputs.push_back(rec);
        }
    }
    return true;
}

std::vector<u32> compute_capture_ticks(u32 ticks, u32 frames, bool multi_cam, u32& out_capture_count) {
    out_capture_count = multi_cam ? 3u : (frames < ticks ? frames : ticks);
    std::vector<u32> capture_ticks;
    capture_ticks.reserve(out_capture_count);
    if (multi_cam || out_capture_count == 1u || ticks == 1u) {
        capture_ticks.push_back(ticks - 1u);
    } else {
        for (u32 i = 0u; i < out_capture_count; ++i) {
            const u64 idx =
                (static_cast<u64>(i) * static_cast<u64>(ticks - 1u)) / static_cast<u64>(out_capture_count - 1u);
            capture_ticks.push_back(static_cast<u32>(idx));
        }
    }
    return capture_ticks;
}

void apply_headless_tick_input(GeaiHostContext& ctx,
                               FrameCaptureBuffer& capture,
                               const std::vector<GeaiInputRecord>& scripted_inputs,
                               u32 tick,
                               u32 width,
                               u32 height) {
    ctx.prev_buttons = ctx.buttons;
    if (tick < scripted_inputs.size()) {
        ctx.buttons = scripted_inputs[tick].buttons;
        ctx.mouse_buttons = scripted_inputs[tick].mouse_buttons;
        ctx.mouse_world_x = scripted_inputs[tick].mouse_world_x;
        ctx.mouse_world_y = scripted_inputs[tick].mouse_world_y;
    } else {
        ctx.buttons = 0u;
        ctx.mouse_buttons = 0u;
        ctx.mouse_world_x = 0.0f;
        ctx.mouse_world_y = 0.0f;
    }
    ctx.tick = tick;
    ctx.dt = 1.0f / 60.0f;
    capture.clear_frame();
    clear_host_error(&capture);
    sync_input_state_from_buttons(capture, ctx.buttons, ctx.prev_buttons);
    capture.ui_prev_mouse_buttons = capture.ui_mouse_buttons;
    capture.ui_mouse_x = ctx.mouse_x * 640.0f / static_cast<f32>(width);
    capture.ui_mouse_y = ctx.mouse_y * 360.0f / static_cast<f32>(height);
    capture.ui_mouse_buttons = ctx.mouse_buttons;
    capture.ui_buttons_mask = ctx.buttons;
    if ((capture.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
        capture.ui_active_slider_id = 0u;
    }
}

bool verify_mid_run_snapshot(geai::module::MultiModuleOrchestrator& orchestrator,
                             GeaiHostContext& ctx,
                             FrameCaptureBuffer& capture,
                             const std::vector<GeaiInputRecord>& scripted_inputs,
                             const geai::module::MultiModuleSnapshot& mid_snapshot,
                             bool mid_snapshot_saved,
                             u32 snap_tick,
                             u32 ticks,
                             u32 width,
                             u32 height,
                             u32 snap_prev_buttons,
                             u32 snap_ui_mouse_buttons,
                             u32 snap_ui_prev_mouse_buttons,
                             u32 snap_ui_active_slider_id,
                             u64 expected_hash,
                             std::string& out_error) {
    if (!mid_snapshot_saved || !orchestrator.restore_all_snapshots(mid_snapshot)) {
        out_error = "Failed to save or restore mid-run snapshot";
        return false;
    }
    ctx.buttons = snap_prev_buttons;
    capture.ui_mouse_buttons = snap_ui_mouse_buttons;
    capture.ui_prev_mouse_buttons = snap_ui_prev_mouse_buttons;
    capture.ui_active_slider_id = snap_ui_active_slider_id;

    for (u32 t = snap_tick; t < ticks; ++t) {
        apply_headless_tick_input(ctx, capture, scripted_inputs, t, width, height);
        capture.current_tick = t;
        const int rc = orchestrator.tick_all(ctx);
        if (rc != 0) {
            out_error = "Snapshot replay tick_all failed with status " + std::to_string(rc);
            return false;
        }
    }

    const u64 hash2 = orchestrator.combined_state_hash(ctx);
    if (hash2 != expected_hash) {
        out_error = "Snapshot hash mismatch: hash1=" + format_hex_u64(expected_hash) +
                    " hash2=" + format_hex_u64(hash2);
        return false;
    }
    return true;
}

void print_headless_result_json(const ModuleRunOptions& opts,
                                u32 systems_scheduled,
                                u32 frame_count,
                                const FrameCaptureBuffer& capture,
                                u64 state_hash,
                                bool deterministic,
                                const std::string& det_error,
                                bool snapshot_verified,
                                const std::string& snapshot_error,
                                bool export_wav,
                                usize wav_frames,
                                usize som_marks_count,
                                const ProfileStats& prof,
                                f32 gpu_frame_ms,
                                bool used_warp,
                                usize trace_events,
                                bool overall_ok) {
    std::cout << "{\"ok\":" << (overall_ok ? "true" : "false")
              << ",\"modules\":[";
    for (usize i = 0; i < opts.dll_paths.size(); ++i) {
        if (i > 0) std::cout << ',';
        std::cout << '"' << json_escape(opts.dll_paths[i]) << '"';
    }
    std::cout << "]"
              << ",\"systems_scheduled\":" << systems_scheduled
              << ",\"ticks\":" << opts.ticks
              << ",\"frames\":" << frame_count
              << ",\"sfx_events\":" << capture.sfx_events
              << ",\"anomalies\":" << capture.anomalies;
    if (!capture.anomaly_log.empty()) {
        std::cout << ",\"anomaly_details\":[";
        for (usize i = 0u; i < capture.anomaly_log.size(); ++i) {
            if (i > 0u) std::cout << ',';
            const auto& ae = capture.anomaly_log[i];
            std::cout << "{\"tick\":" << ae.tick
                      << ",\"callback\":\"" << json_escape(ae.callback) << "\""
                      << ",\"reason\":\"" << json_escape(ae.reason) << "\"}";
        }
        std::cout << "]";
    }
    std::cout << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\"";
    if (opts.verify_determinism) {
        std::cout << ",\"deterministic\":" << (deterministic ? "true" : "false");
        if (!deterministic && !det_error.empty()) {
            std::cout << ",\"determinism_error\":\"" << json_escape(det_error) << "\"";
        }
    }
    if (opts.verify_snapshot) {
        std::cout << ",\"snapshot_verified\":" << (snapshot_verified ? "true" : "false");
        if (!snapshot_verified && !snapshot_error.empty()) {
            std::cout << ",\"snapshot_error\":\"" << json_escape(snapshot_error) << "\"";
        }
    }
    if (opts.fuzz_mode) {
        std::cout << ",\"fuzz_seed\":" << opts.fuzz_seed;
    }
    if (export_wav) {
        std::cout << ",\"wav_out\":\"" << json_escape(opts.export_wav_path) << "\""
                  << ",\"wav_frames\":" << wav_frames;
    }
    if (!opts.record_inputs_path.empty()) {
        std::cout << ",\"recorded_inputs\":\"" << json_escape(opts.record_inputs_path) << "\"";
    }
    if (!opts.replay_inputs_path.empty()) {
        std::cout << ",\"replayed_inputs\":\"" << json_escape(opts.replay_inputs_path) << "\"";
    }
    if (opts.som_overlay) {
        std::cout << ",\"som_marks_count\":" << som_marks_count;
        if (!opts.som_json_path.empty()) {
            std::cout << ",\"som_json\":\"" << json_escape(opts.som_json_path) << "\"";
        }
    }
    if (opts.multi_cam) {
        std::cout << ",\"multi_cam\":true";
    }
    std::cout << ",\"profile_us\":{\"min\":" << format_double(prof.min_us)
              << ",\"avg\":" << format_double(prof.avg_us)
              << ",\"p99\":" << format_double(prof.p99_us) << "}";
    if (opts.profile) {
        std::cout << ",\"profile_enabled\":true"
                  << ",\"profile_detail\":{\"ticks\":" << opts.ticks
                  << ",\"total_ms\":" << format_double(prof.total_ms)
                  << ",\"min_us\":" << format_double(prof.min_us)
                  << ",\"p50_us\":" << format_double(prof.p50_us)
                  << ",\"avg_us\":" << format_double(prof.avg_us)
                  << ",\"p99_us\":" << format_double(prof.p99_us)
                  << ",\"max_us\":" << format_double(prof.max_us)
                  << ",\"gpu_frame_ms\":" << format_double(static_cast<double>(gpu_frame_ms))
                  << "}";
    }
    std::cout << ",\"gpu_frame_ms\":" << format_double(static_cast<double>(gpu_frame_ms))
              << ",\"used_warp\":" << (used_warp ? "true" : "false");
    if (!opts.trace_out_path.empty()) {
        std::cout << ",\"trace_out\":\"" << json_escape(opts.trace_out_path) << "\""
                  << ",\"trace_events\":" << trace_events;
    }
    std::cout << ",\"out\":\"" << json_escape(opts.out_path) << "\""
              << "}\n";
}

// ============================================================================
// Headless Simulation & Contact-Strip Runner
// ============================================================================

int run_module_headless(ModuleRunOptions& opts,
                        geai::module::MultiModuleOrchestrator& orchestrator,
                        GeaiHostContext& ctx,
                        FrameCaptureBuffer& capture,
                        const std::string& shader_source,
                        u32 systems_scheduled) {
    std::string err;
    std::vector<GeaiInputRecord> scripted_inputs;
    if (!prepare_scripted_inputs(opts, scripted_inputs, err)) {
        orchestrator.unload_all(&ctx);
        print_json_error(err);
        return 1;
    }

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = opts.width;
    cfg.height = opts.height;
    cfg.headless = true;
    cfg.native_hwnd = nullptr;
    cfg.prefer_warp = false;
    if (!renderer.init(cfg, err)) {
        orchestrator.unload_all(&ctx);
        print_json_error(err);
        return 1;
    }
    renderer.set_debug_view_mode(opts.debug_view_mode);

    if (!shader_source.empty()) {
        std::string shader_err;
        if (!renderer.compile_custom_post_shader(shader_source, shader_err)) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Custom post shader failed: " + shader_err);
            return 1;
        }
    }

    // Optional deterministic offline WAV audio mixer (--export-wav)
    constexpr u32 kAudioFramesPerTick = geai::audio::kSampleRate / 60u;  // 735 stereo frames/tick
    geai::audio::Mixer wav_mixer;
    std::vector<geai::i16> wav_pcm;
    std::vector<geai::i16> tick_pcm;
    const bool export_wav = !opts.export_wav_path.empty();
    if (export_wav) {
        const auto sfx_bank = build_agent_sfx_bank();
        wav_mixer.load(sfx_bank, geai::audio::builtin_music());
        wav_mixer.set_volume(0.85f);
        capture.master_volume.store(0.85f, std::memory_order_relaxed);
        capture.mixer = &wav_mixer;
        wav_pcm.reserve(static_cast<usize>(opts.ticks) * kAudioFramesPerTick * 2u);
        tick_pcm.resize(static_cast<usize>(kAudioFramesPerTick) * 2u);
    }

    u32 capture_count = 0u;
    const std::vector<u32> capture_ticks =
        compute_capture_ticks(opts.ticks, opts.frames, opts.multi_cam, capture_count);

    geai::gpu::KeyframeStrip strip;
    strip.init(opts.width, opts.height, capture_count);
    BuiltinMeshCache mesh_cache;
    std::vector<u8> rgb24;
    std::vector<SomMark> last_som_marks;
    std::vector<double> tick_times_us;
    tick_times_us.reserve(opts.ticks);
    geai::trace::ChromeTraceWriter trace_writer;
    const auto trace_origin = std::chrono::steady_clock::now();
    if (!opts.trace_out_path.empty()) {
        trace_writer.reserve(static_cast<usize>(opts.ticks) + static_cast<usize>(capture_count) * 4u + 4u);
        trace_writer.add_metadata(1u, 1u, "process_name", "VirtualEngine");
        trace_writer.add_metadata(1u, 1u, "thread_name", "Simulation");
        trace_writer.add_metadata(1u, 2u, "thread_name", "RenderGPU");
    }
    std::vector<GeaiInputRecord> recorded_inputs;
    if (!opts.record_inputs_path.empty()) {
        recorded_inputs.reserve(opts.ticks);
    }

    const u32 snap_tick = opts.ticks / 2u;
    geai::module::MultiModuleSnapshot mid_snapshot;
    u32 snap_prev_buttons = 0u;
    u32 snap_ui_mouse_buttons = 0u;
    u32 snap_ui_prev_mouse_buttons = 0u;
    u32 snap_ui_active_slider_id = 0u;
    bool mid_snapshot_saved = false;
    usize next_capture = 0u;

    for (u32 t = 0u; t < opts.ticks; ++t) {
        if (opts.verify_snapshot && t == snap_tick) {
            mid_snapshot_saved = orchestrator.save_all_snapshots(mid_snapshot);
            snap_prev_buttons = ctx.buttons;
            snap_ui_mouse_buttons = capture.ui_mouse_buttons;
            snap_ui_prev_mouse_buttons = capture.ui_prev_mouse_buttons;
            snap_ui_active_slider_id = capture.ui_active_slider_id;
        }

        apply_headless_tick_input(ctx, capture, scripted_inputs, t, opts.width, opts.height);

        if (!opts.record_inputs_path.empty()) {
            recorded_inputs.push_back(GeaiInputRecord{
                ctx.tick,
                ctx.buttons,
                ctx.mouse_buttons,
                ctx.mouse_world_x,
                ctx.mouse_world_y,
            });
        }

        const auto t0 = std::chrono::steady_clock::now();
        capture.current_tick = t;
        const int rc = orchestrator.tick_all(ctx);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        tick_times_us.push_back(us);
        if (!opts.trace_out_path.empty()) {
            const u64 start_us = static_cast<u64>(
                std::chrono::duration<double, std::micro>(t0 - trace_origin).count());
            trace_writer.add_complete("sim_tick", "sim", start_us, static_cast<u64>(us), 1u, 1u);
        }

        if (rc != 0) {
            capture.mixer = nullptr;
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Module tick_all returned non-zero status: " + std::to_string(rc));
            return 1;
        }

        if (export_wav) {
            wav_mixer.render(tick_pcm);
            mix_wav_clips_into_pcm(capture, tick_pcm);
            wav_pcm.insert(wav_pcm.end(), tick_pcm.begin(), tick_pcm.end());
        }

        if (next_capture < capture_ticks.size() && t == capture_ticks[next_capture]) {
            auto capture_panel = [&](bool collect_som) -> bool {
                const auto r0 = std::chrono::steady_clock::now();
                render_captured_frame(
                    renderer,
                    capture,
                    mesh_cache,
                    opts.debug,
                    static_cast<f32>(t) * (1.0f / 60.0f),
                    !opts.context_window,
                    true,
                    opts.som_overlay,
                    collect_som ? &last_som_marks : nullptr);

                if (opts.context_window) {
                    geai::ui::UiContext headless_ui;
                    ContextWindowParams cwp{};
                    cwp.tick = static_cast<u64>(t + 1u);
                    cwp.state_hash = orchestrator.combined_state_hash(ctx);
                    cwp.fps = 60.0;
                    cwp.cpu_ms = us * 0.001;
                    cwp.gpu_ms = static_cast<double>(renderer.stats().gpu_frame_ms);
                    cwp.quads = static_cast<u32>(capture.quads.size() + capture.billboards_3d.size());
                    cwp.meshes_3d = static_cast<u32>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() +
                                                     capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size());
                    cwp.lights = static_cast<u32>(capture.lights.size() + capture.lights_3d.size());
                    cwp.events = static_cast<u32>(orchestrator.events().size());
                    cwp.anomalies = capture.anomalies;
                    cwp.reloads = 0u;
                    cwp.entity_count = static_cast<u32>(capture.entities_meta.size());
                    cwp.entity_lines = build_context_entity_lines(capture);
                    cwp.schedule = &orchestrator.schedule();
                    cwp.interactive = false;
                    bool dummy_paused = false;
                    bool dummy_debug = opts.debug;
                    bool dummy_bloom = renderer.post_process().enable_bloom;
                    f32 dummy_vol = 0.8f;
                    draw_context_window(
                        renderer, headless_ui, cwp, dummy_paused, dummy_debug, dummy_bloom, dummy_vol);
                    renderer.end_frame();
                }

                if (!renderer.readback_rgb24(rgb24)) {
                    return false;
                }
                const auto r1 = std::chrono::steady_clock::now();
                if (!opts.trace_out_path.empty()) {
                    const u64 r_start_us = static_cast<u64>(
                        std::chrono::duration<double, std::micro>(r0 - trace_origin).count());
                    const u64 r_dur_us = static_cast<u64>(
                        std::chrono::duration<double, std::micro>(r1 - r0).count());
                    const u64 r_end_us = r_start_us + r_dur_us;
                    trace_writer.add_complete("render_frame", "gpu", r_start_us, r_dur_us, 1u, 2u);
                    trace_writer.add_counter("gpu_frame_ms", "gpu", r_end_us, "ms",
                                             static_cast<double>(renderer.last_gpu_frame_ms()), 1u, 2u);
                    const double meshes_3d = static_cast<double>(
                        capture.meshes_3d.size() + capture.meshes_3d_pbr.size() +
                        capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size());
                    trace_writer.add_counter("meshes_3d", "render", r_end_us, "count", meshes_3d, 1u, 2u);
                    const double lights_3d = static_cast<double>(
                        capture.lights_3d.size() + capture.spot_lights_3d.size());
                    trace_writer.add_counter("lights_3d", "render", r_end_us, "count", lights_3d, 1u, 2u);
                }
                strip.push_frame(rgb24.data());
                return true;
            };

            if (opts.multi_cam) {
                const geai::gpu::Camera3D orig_cam = capture.camera_3d;
                const bool orig_has_3d = capture.has_camera_3d;
                const geai::gpu::Camera3D base_cam = orig_has_3d ? orig_cam : geai::gpu::Camera3D{};

                geai::gpu::Camera3D overhead_cam = base_cam;
                overhead_cam.pos = {base_cam.target.x, base_cam.target.y + 28.0f, base_cam.target.z - 0.5f};
                overhead_cam.up = {0.0f, 1.0f, 0.0f};

                geai::gpu::Camera3D iso_cam = base_cam;
                iso_cam.pos = {base_cam.target.x + 16.0f, base_cam.target.y + 16.0f, base_cam.target.z - 16.0f};
                iso_cam.up = {0.0f, 1.0f, 0.0f};

                const geai::gpu::Camera3D cams[3] = {base_cam, overhead_cam, iso_cam};
                const bool has_any_3d_scene =
                    orig_has_3d || !capture.meshes_3d.empty() || !capture.meshes_3d_pbr.empty() ||
                    !capture.meshes_3d_pbr_v2.empty() || !capture.skinned_meshes_3d.empty() ||
                    !capture.billboards_3d.empty() || !capture.decals_3d.empty() ||
                    !capture.waters_3d.empty() || !capture.debug_boxes_3d.empty() ||
                    !capture.lines_3d.empty() || !capture.spheres_wire_3d.empty();

                for (u32 cam_idx = 0u; cam_idx < 3u; ++cam_idx) {
                    if (has_any_3d_scene) {
                        capture.camera_3d = cams[cam_idx];
                        capture.has_camera_3d = true;
                    }
                    if (!capture_panel(cam_idx == 0u)) {
                        capture.camera_3d = orig_cam;
                        capture.has_camera_3d = orig_has_3d;
                        capture.mixer = nullptr;
                        renderer.shutdown();
                        orchestrator.unload_all(&ctx);
                        print_json_error("Failed to read back GPU frame");
                        return 1;
                    }
                }
                capture.camera_3d = orig_cam;
                capture.has_camera_3d = orig_has_3d;
            } else if (!capture_panel(true)) {
                capture.mixer = nullptr;
                renderer.shutdown();
                orchestrator.unload_all(&ctx);
                print_json_error("Failed to read back GPU frame");
                return 1;
            }
            ++next_capture;
        }
    }

    capture.mixer = nullptr;

    if (!strip.save_png(opts.out_path)) {
        renderer.shutdown();
        orchestrator.unload_all(&ctx);
        print_json_error("Failed to save PNG strip to: " + opts.out_path);
        return 1;
    }

    if (export_wav && !geai::audio::write_wav(opts.export_wav_path.c_str(), wav_pcm)) {
        renderer.shutdown();
        orchestrator.unload_all(&ctx);
        print_json_error("Failed to export WAV audio to: " + opts.export_wav_path);
        return 1;
    }

    if (!opts.record_inputs_path.empty()) {
        std::string rec_err;
        if (!write_input_records(opts.record_inputs_path, recorded_inputs, rec_err)) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error(rec_err);
            return 1;
        }
    }

    if (!opts.trace_path.empty()) {
        std::ofstream tf(opts.trace_path, std::ios::binary | std::ios::trunc);
        if (!tf) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Failed to write Chrome trace JSON to: " + opts.trace_path);
            return 1;
        }
        tf << orchestrator.export_chrome_trace_json();
    }

    if (!opts.trace_out_path.empty()) {
        std::string trace_err;
        if (!trace_writer.write_file(opts.trace_out_path, trace_err)) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error(trace_err);
            return 1;
        }
    }

    if (!opts.som_json_path.empty()) {
        std::ofstream sf(opts.som_json_path, std::ios::binary | std::ios::trunc);
        if (!sf) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Failed to write Set-of-Mark JSON to: " + opts.som_json_path);
            return 1;
        }
        sf << serialize_som_marks_json(last_som_marks);
    }

    const bool used_warp = renderer.stats().used_warp;
    const f32 gpu_frame_ms = renderer.last_gpu_frame_ms();
    const u64 state_hash = orchestrator.combined_state_hash(ctx);
    const ProfileStats prof = compute_profile_stats(tick_times_us);

    bool snapshot_verified = true;
    std::string snapshot_error;
    if (opts.verify_snapshot) {
        snapshot_verified = verify_mid_run_snapshot(
            orchestrator, ctx, capture, scripted_inputs,
            mid_snapshot, mid_snapshot_saved, snap_tick, opts.ticks,
            opts.width, opts.height, snap_prev_buttons,
            snap_ui_mouse_buttons, snap_ui_prev_mouse_buttons,
            snap_ui_active_slider_id, state_hash, snapshot_error);
    }

    renderer.shutdown();
    orchestrator.unload_all(&ctx);

    bool deterministic = true;
    std::string det_error;
    if (opts.verify_determinism) {
        deterministic = run_determinism_check(
            opts.dll_paths,
            opts.ticks,
            scripted_inputs,
            capture.has_art_style ? &capture.art_style : nullptr,
            state_hash,
            det_error);
    }

    const bool anomalies_ok = (capture.anomalies == 0u);
    const bool overall_ok = (!opts.verify_determinism || deterministic) &&
                            (!opts.verify_snapshot || snapshot_verified) &&
                            anomalies_ok;

    print_headless_result_json(
        opts, systems_scheduled, strip.frame_count(), capture, state_hash,
        deterministic, det_error, snapshot_verified, snapshot_error,
        export_wav, wav_pcm.size() / 2u, last_som_marks.size(),
        prof, gpu_frame_ms, used_warp, trace_writer.event_count(), overall_ok);

    return overall_ok ? 0 : 1;
}

}  // namespace

// ============================================================================
// Command: module-run (Multi-DLL v3 Orchestrator)
// ============================================================================

int cmd_module_run(int argc, char** argv) {
    ModuleRunOptions opts{};
    if (!parse_module_run_args(argc, argv, opts)) {
        return 1;
    }

    geai::module::MultiModuleOrchestrator orchestrator;
    std::string err;
    for (const auto& path : opts.dll_paths) {
        if (!orchestrator.load_module(path, kModulePersistentBytes, err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(err);
            return 1;
        }
    }

    if (!orchestrator.finalize_schedule(err)) {
        const auto& rep = orchestrator.schedule_report();
        if (!rep.ok) {
            std::cout << rep.to_json() << '\n';
        } else {
            print_json_error(err);
        }
        orchestrator.unload_all(nullptr);
        return 1;
    }

    FrameCaptureBuffer capture;
    capture.camera.center_x = 0.0f;
    capture.camera.center_y = 0.0f;
    capture.camera.view_height = 18.0f;
    capture.camera.view_width = capture.camera.view_height *
                                (static_cast<f32>(opts.width) / static_cast<f32>(opts.height));
    capture.ambient_intensity = 0.18f;

    ModuleHotReloadState reload_state{};
    if (!opts.style_spec.empty()) {
        std::string style_err;
        if (!load_style_arg(opts.style_spec, reload_state.loaded_style, style_err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(style_err);
            return 1;
        }
        apply_style_profile_to_capture(reload_state.loaded_style, capture);
        std::error_code ec;
        if (fs::exists(opts.style_spec, ec) && !ec && fs::is_regular_file(opts.style_spec, ec) && !ec) {
            reload_state.style_file_path = opts.style_spec;
            reload_state.style_mtime = fs::last_write_time(reload_state.style_file_path, ec);
        }
    }

    discover_input_map(opts.dll_paths, reload_state.input_map_path, reload_state.input_map_mtime);
    if (!reload_state.input_map_path.empty()) {
        if (host_load_input_map(capture, reload_state.input_map_path) != 0) {
            std::cerr << "[geai_agent] warning: failed to load discovered input map '"
                      << reload_state.input_map_path << "': " << capture.last_error << '\n';
        }
    }

    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    capture.window_info.framebuffer_w = opts.width;
    capture.window_info.framebuffer_h = opts.height;
    capture.window_info.is_fullscreen = 0u;
    capture.window_info.cursor_locked = 0u;
    capture.window_info.vsync = opts.window_mode ? 1u : 0u;
    capture.window_info.render_alpha = 1.0f;

    if (!mount_module_paks(opts, capture)) {
        orchestrator.unload_all(&ctx);
        return 1;
    }

    const int init_rc = orchestrator.init_all(ctx);
    if (init_rc != 0) {
        orchestrator.unload_all(&ctx);
        print_json_error("Module init_all returned non-zero status: " + std::to_string(init_rc));
        return 1;
    }

    reload_state.shader_path = opts.shader_path;
    if (!opts.shader_path.empty()) {
        if (!read_text_file(opts.shader_path, reload_state.shader_source, err)) {
            orchestrator.unload_all(&ctx);
            print_json_error(err);
            return 1;
        }
        std::error_code ec;
        reload_state.shader_mtime = fs::last_write_time(opts.shader_path, ec);
    }

    capture.target_aspect = static_cast<f32>(opts.width) / static_cast<f32>(opts.height);
    const u32 systems_scheduled = static_cast<u32>(orchestrator.schedule().size());

    if (opts.window_mode) {
        return run_module_window(opts, orchestrator, ctx, capture, reload_state, systems_scheduled);
    }

    return run_module_headless(opts, orchestrator, ctx, capture, reload_state.shader_source, systems_scheduled);
}

}  // namespace geai::agent
