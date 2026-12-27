#include "agent/agent_common.hpp"
#include "agent/host_bridge.hpp"

#include "geai/gpu_renderer.hpp"
#include "geai/json.hpp"
#include "geai/module_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

constexpr u32 kMaxSessionStepTicks = 3600u;

struct DaemonSession {
    bool active = false;
    geai::module::MultiModuleOrchestrator orch;
    FrameCaptureBuffer capture;
    BuiltinMeshCache mesh_cache;
    geai::gpu::Dx11Renderer renderer;
    bool renderer_ready = false;
    u64 tick = 0u;
    std::string dll_path;
    u32 width = 640u;
    u32 height = 360u;

    GeaiHostContext ctx{};
    geai::module::MultiModuleSnapshot snapshot;
    u64 snapshot_tick = 0u;
    u32 snapshot_buttons = 0u;
    u32 snapshot_ui_mouse_buttons = 0u;
    u32 snapshot_ui_prev_mouse_buttons = 0u;
    u32 snapshot_ui_active_slider_id = 0u;
    bool has_snapshot = false;

    ~DaemonSession() noexcept {
        try {
            close();
        } catch (...) {
        }
    }

    void reset_capture() noexcept {
        capture.clear_frame();
        capture.textures.clear();
        capture.free_texture_slots.clear();
        capture.pending_destroy_gpu_textures.clear();
        capture.custom_meshes.clear();
        capture.skinned_meshes.clear();
        capture.glb_scenes.clear();
        capture.mounted_paks.clear();
        capture.master_volume.store(1.0f, std::memory_order_relaxed);
        capture.camera = geai::gpu::Camera2D{};
        capture.camera_3d = geai::gpu::Camera3D{};
        capture.target_aspect = 16.0f / 9.0f;
        capture.ambient_intensity = 0.18f;
        capture.clear_r = 0.03f;
        capture.clear_g = 0.04f;
        capture.clear_b = 0.07f;
        capture.has_post_process_override = false;
        capture.post_process_override = geai::gpu::PostProcessConfig{};
        capture.has_shadow_config_override = false;
        capture.shadow_config_override = geai::gpu::ShadowConfig3D{};
        capture.has_fog_3d_override = false;
        capture.fog_3d_override = geai::gpu::Fog3D{};
        capture.has_skybox_3d_override = false;
        capture.skybox_3d_override = geai::gpu::Skybox3D{};
        capture.art_style = GeaiArtStyle{};
        capture.has_art_style = false;
        capture.music_track_id = geai::audio::Mixer::kNoMusic;
        capture.music_intensity = 0.0f;
        capture.sfx_events = 0u;
        capture.anomalies = 0u;
        capture.mixer = nullptr;
        capture.input_state = GeaiInputState{};
        capture.window_info = GeaiWindowInfo{};
        capture.want_cursor_lock_change = false;
        capture.req_cursor_locked = false;
        capture.want_fullscreen_change = false;
        capture.req_fullscreen = false;
        capture.want_title_change = false;
        capture.req_window_title.clear();
        capture.req_vsync = true;
        capture.req_quit = false;
        capture.physics_3d = geai::physics3d::PhysicsWorld3D{};
        capture.physics_3d_arena.shutdown();
        capture.physics_3d_layers.clear();
        capture.input_map = geai::input::InputMap{};
        capture.has_input_map = false;
        capture.ui_prev_mouse_buttons = 0u;
        capture.ui_active_slider_id = 0u;
        capture.ui_mouse_x = 0.0f;
        capture.ui_mouse_y = 0.0f;
        capture.ui_mouse_buttons = 0u;
        capture.ui_buttons_mask = 0u;
        {
            std::scoped_lock lock(capture.audio_mutex);
            capture.wav_mixer = geai::audio::wav::SampleMixer{};
            capture.live_reverb_enabled = false;
            capture.audio_listener_3d = geai::audio3d::Listener3D{};
        }
    }

    void close() {
        if (active) {
            orch.unload_all(&ctx);
            active = false;
        } else if (orch.module_count() > 0u) {
            orch.unload_all(nullptr);
        }
        if (renderer_ready) {
            renderer.shutdown();
            renderer_ready = false;
        }
        reset_capture();
        ctx = GeaiHostContext{};
        snapshot = geai::module::MultiModuleSnapshot{};
        snapshot_tick = 0u;
        snapshot_buttons = 0u;
        snapshot_ui_mouse_buttons = 0u;
        snapshot_ui_prev_mouse_buttons = 0u;
        snapshot_ui_active_slider_id = 0u;
        has_snapshot = false;
        tick = 0u;
        dll_path.clear();
        width = 640u;
        height = 360u;
    }
};

std::string format_req_id(const geai::json::Value& req) {
    if (const geai::json::Value* id_val = req.find("id"); id_val != nullptr) {
        return geai::json::dump(*id_val);
    }
    return "null";
}

void emit_session_error(const std::string& id_json, std::string_view cmd, std::string_view message) {
    std::cout << "{\"id\":" << id_json
              << ",\"ok\":false,\"cmd\":\"" << json_escape(cmd)
              << "\",\"error\":\"" << json_escape(message) << "\"}\n"
              << std::flush;
}

bool read_opt_u32(const geai::json::Value& obj, std::string_view key, u32 default_val, u32& out_val) noexcept {
    const geai::json::Value* v = obj.find(key);
    if (v == nullptr) {
        out_val = default_val;
        return true;
    }
    if (!v->is_number()) {
        return false;
    }
    const f64 n = v->as_number();
    if (!std::isfinite(n) || n < 0.0 || n > static_cast<f64>(UINT32_MAX)) {
        return false;
    }
    out_val = static_cast<u32>(n);
    return true;
}

bool read_opt_f32(const geai::json::Value& obj, std::string_view key, f32 default_val, f32& out_val) noexcept {
    const geai::json::Value* v = obj.find(key);
    if (v == nullptr) {
        out_val = default_val;
        return true;
    }
    if (!v->is_number()) {
        return false;
    }
    const f64 n = v->as_number();
    if (!std::isfinite(n)) {
        return false;
    }
    out_val = static_cast<f32>(n);
    return true;
}

bool read_opt_bool(const geai::json::Value& obj, std::string_view key, bool default_val, bool& out_val) noexcept {
    const geai::json::Value* v = obj.find(key);
    if (v == nullptr) {
        out_val = default_val;
        return true;
    }
    if (!v->is_bool()) {
        return false;
    }
    out_val = v->as_bool();
    return true;
}

int dispatch_daemon_subcommand(int argc, char** argv) {
    if (argc < 2) {
        print_json_error("daemon exec requires at least one subcommand argument");
        return 1;
    }
    const std::string_view sub = argv[1];
    if (sub == "capabilities") return cmd_capabilities();
    if (sub == "style-init") return cmd_style_init(argc, argv);
    if (sub == "asset-gen") return cmd_asset_gen(argc, argv);
    if (sub == "asset-gen-3d") return cmd_asset_gen_3d(argc, argv);
    if (sub == "sfx-gen") return cmd_sfx_gen(argc, argv);
    if (sub == "audit-visual") return cmd_audit_visual(argc, argv);
    if (sub == "new-game") return cmd_new_game(argc, argv);
    if (sub == "scene-validate") return cmd_scene_validate(argc, argv);
    if (sub == "scene-patch") return cmd_scene_patch(argc, argv);
    if (sub == "asset-verify") return cmd_asset_verify(argc, argv);
    if (sub == "asset-cook") return cmd_asset_cook(argc, argv);
    if (sub == "asset-cook-3d") return cmd_asset_cook_3d(argc, argv);
    if (sub == "qa-gate") return cmd_qa_gate(argc, argv);
    if (sub == "package") return cmd_package(argc, argv);
    if (sub == "input-validate") return cmd_input_validate(argc, argv);
    if (sub == "level-validate") return cmd_level_validate(argc, argv);
    if (sub == "test-scenario") return cmd_test_scenario(argc, argv);
    if (sub == "playtest-bot") return cmd_playtest_bot(argc, argv);
    if (sub == "verify-conflicts") return cmd_verify_conflicts(argc, argv);
    if (sub == "module-run") return cmd_module_run(argc, argv);
    if (sub == "render-3d-demo") return cmd_render_3d_demo(argc, argv);
    if (sub == "check-shader") return cmd_check_shader(argc, argv);
    if (sub == "diff-png") return cmd_diff_png(argc, argv);
    if (sub == "inspect-dll") return cmd_inspect_dll(argc, argv);
    if (sub == "benchmark") return cmd_benchmark(argc, argv);
    if (sub == "scaffold") return cmd_scaffold(argc, argv);
    if (sub == "context-dump") return cmd_context_dump(argc, argv);
    print_json_error("Unknown daemon subcommand: " + std::string(sub));
    return 1;
}

}  // namespace

// ============================================================================
// Command: daemon (Persistent Newline-Delimited JSON-RPC over stdin/stdout)
// ============================================================================

int cmd_daemon(int /*argc*/, char** argv) {
    std::string line;
    const std::string prog_name = (argv != nullptr && argv[0] != nullptr) ? std::string(argv[0]) : "geai_agent";
    DaemonSession session;

    while (std::getline(std::cin, line)) {
        // Trim whitespace
        usize start = 0u;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t' || line[start] == '\r')) {
            ++start;
        }
        usize end = line.size();
        while (end > start && (line[end - 1u] == ' ' || line[end - 1u] == '\t' || line[end - 1u] == '\r')) {
            --end;
        }
        if (start == end) {
            continue;
        }
        const std::string_view trimmed(line.data() + start, end - start);

        geai::json::Value req;
        geai::json::ParseError perr{};
        if (!geai::json::parse(trimmed, req, perr) || !req.is_object()) {
            std::cout << "{\"ok\":false,\"error\":\"Invalid JSON request: "
                      << json_escape(perr.message) << "\"}\n" << std::flush;
            continue;
        }

        const geai::json::Value* cmd_val = req.find("cmd");
        if (cmd_val == nullptr || !cmd_val->is_string() || cmd_val->as_string().empty()) {
            std::cout << "{\"ok\":false,\"error\":\"Missing or invalid 'cmd' string\"}\n" << std::flush;
            continue;
        }
        const std::string_view cmd = cmd_val->as_string();
        if (cmd == "ping") {
            std::cout << "{\"ok\":true,\"pong\":true,\"version\":\"7.0.0\"}\n" << std::flush;
            continue;
        }
        if (cmd == "quit" || cmd == "exit") {
            session.close();
            std::cout << "{\"ok\":true,\"bye\":true}\n" << std::flush;
            return 0;
        }
        if (cmd == "capabilities") {
            (void)cmd_capabilities();
            std::cout << std::flush;
            continue;
        }

        // Stateful Interactive Session REPL commands
        if (cmd == "session_open") {
            const std::string id_json = format_req_id(req);
            const geai::json::Value* dll_val = req.find("dll");
            if (dll_val == nullptr || !dll_val->is_string() || dll_val->as_string().empty()) {
                emit_session_error(id_json, cmd, "Missing or invalid required 'dll' string");
                continue;
            }
            u32 w = 640u;
            u32 h = 360u;
            if (!read_opt_u32(req, "width", 640u, w) || w == 0u || w > kMaxDimension) {
                emit_session_error(id_json, cmd, "Invalid 'width' (must be 1..8192)");
                continue;
            }
            if (!read_opt_u32(req, "height", 360u, h) || h == 0u || h > kMaxDimension) {
                emit_session_error(id_json, cmd, "Invalid 'height' (must be 1..8192)");
                continue;
            }
            std::string pak_path;
            if (const geai::json::Value* pak_val = req.find("pak"); pak_val != nullptr && !pak_val->is_null()) {
                if (!pak_val->is_string()) {
                    emit_session_error(id_json, cmd, "Invalid 'pak' (must be a string)");
                    continue;
                }
                pak_path = pak_val->as_string();
            }

            session.close();

            std::string err;
            if (!session.orch.load_module(dll_val->as_string(), kModulePersistentBytes, err)) {
                session.close();
                emit_session_error(id_json, cmd, "Failed to load DLL: " + err);
                continue;
            }
            if (!session.orch.finalize_schedule(err)) {
                session.close();
                emit_session_error(id_json, cmd, "Failed to finalize schedule: " + err);
                continue;
            }

            session.width = w;
            session.height = h;
            session.dll_path = dll_val->as_string();
            session.capture.target_aspect = static_cast<f32>(w) / static_cast<f32>(h);
            session.capture.window_info.framebuffer_w = w;
            session.capture.window_info.framebuffer_h = h;

            if (!pak_path.empty()) {
                if (cb_mount_pak(&session.capture, pak_path.c_str()) != 0) {
                    session.close();
                    emit_session_error(id_json, cmd, "Failed to mount pak: " + pak_path);
                    continue;
                }
            }

            geai::gpu::GpuConfig cfg{};
            cfg.width = w;
            cfg.height = h;
            cfg.headless = true;
            cfg.native_hwnd = nullptr;
            cfg.prefer_warp = false;
            if (!session.renderer.init(cfg, err)) {
                session.close();
                emit_session_error(id_json, cmd, "Failed to initialize headless renderer: " + err);
                continue;
            }
            session.renderer_ready = true;

            init_host_context(session.ctx, session.capture);
            const int init_rc = session.orch.init_all(session.ctx);
            if (init_rc != 0) {
                session.close();
                emit_session_error(id_json, cmd, "Module init_all returned non-zero status: " + std::to_string(init_rc));
                continue;
            }

            session.active = true;
            session.tick = 0u;

            std::cout << "{\"id\":" << id_json
                      << ",\"ok\":true,\"cmd\":\"session_open\""
                      << ",\"systems\":" << session.orch.schedule().size()
                      << ",\"width\":" << session.width
                      << ",\"height\":" << session.height
                      << "}\n" << std::flush;
            continue;
        }

        if (cmd == "session_step") {
            const std::string id_json = format_req_id(req);
            if (!session.active) {
                emit_session_error(id_json, cmd, "No active session");
                continue;
            }
            u32 ticks = 1u;
            u32 buttons = 0u;
            u32 mouse_buttons = 0u;
            f32 mouse_x = 0.0f;
            f32 mouse_y = 0.0f;
            if (!read_opt_u32(req, "ticks", 1u, ticks) || ticks == 0u) {
                emit_session_error(id_json, cmd, "Invalid 'ticks' (must be >= 1)");
                continue;
            }
            ticks = std::min<u32>(ticks, kMaxSessionStepTicks);
            if (!read_opt_u32(req, "buttons", 0u, buttons)) {
                emit_session_error(id_json, cmd, "Invalid 'buttons'");
                continue;
            }
            if (!read_opt_u32(req, "mouse_buttons", 0u, mouse_buttons)) {
                emit_session_error(id_json, cmd, "Invalid 'mouse_buttons'");
                continue;
            }
            if (!read_opt_f32(req, "mouse_x", 0.0f, mouse_x)) {
                emit_session_error(id_json, cmd, "Invalid 'mouse_x'");
                continue;
            }
            if (!read_opt_f32(req, "mouse_y", 0.0f, mouse_y)) {
                emit_session_error(id_json, cmd, "Invalid 'mouse_y'");
                continue;
            }

            bool step_failed = false;
            for (u32 i = 0u; i < ticks; ++i) {
                session.ctx.prev_buttons = session.ctx.buttons;
                session.ctx.buttons = buttons;
                session.ctx.mouse_buttons = mouse_buttons;
                session.ctx.mouse_x = mouse_x;
                session.ctx.mouse_y = mouse_y;
                session.ctx.mouse_world_x = mouse_x;
                session.ctx.mouse_world_y = mouse_y;
                session.ctx.tick = session.tick;
                session.ctx.dt = 1.0f / 60.0f;
                session.capture.clear_frame();
                session.capture.ui_prev_mouse_buttons = session.capture.ui_mouse_buttons;
                session.capture.ui_mouse_x = (session.width > 0u)
                                                 ? (mouse_x * 640.0f / static_cast<f32>(session.width))
                                                 : mouse_x;
                session.capture.ui_mouse_y = (session.height > 0u)
                                                 ? (mouse_y * 360.0f / static_cast<f32>(session.height))
                                                 : mouse_y;
                session.capture.ui_mouse_buttons = mouse_buttons;
                session.capture.ui_buttons_mask = buttons;
                if ((session.capture.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
                    session.capture.ui_active_slider_id = 0u;
                }

                const int rc = session.orch.tick_all(session.ctx);
                if (rc != 0) {
                    emit_session_error(id_json, cmd, "Module tick_all returned non-zero status: " + std::to_string(rc));
                    step_failed = true;
                    break;
                }
                ++session.tick;
            }
            if (step_failed) {
                continue;
            }

            const u64 state_hash = session.orch.combined_state_hash(session.ctx);
            const usize quads = session.capture.quads.size() + session.capture.billboards_3d.size();
            const usize meshes_3d = session.capture.meshes_3d.size() +
                                    session.capture.meshes_3d_pbr.size() +
                                    session.capture.meshes_3d_pbr_v2.size() +
                                    session.capture.skinned_meshes_3d.size();
            const usize entities = session.capture.entities_meta.size();

            std::cout << "{\"id\":" << id_json
                      << ",\"ok\":true,\"cmd\":\"session_step\""
                      << ",\"tick\":" << session.tick
                      << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
                      << ",\"anomalies\":" << session.capture.anomalies
                      << ",\"quads\":" << quads
                      << ",\"meshes_3d\":" << meshes_3d
                      << ",\"entities\":" << entities
                      << "}\n" << std::flush;
            continue;
        }

        if (cmd == "session_inspect") {
            const std::string id_json = format_req_id(req);
            if (!session.active) {
                emit_session_error(id_json, cmd, "No active session");
                continue;
            }
            const u64 state_hash = session.orch.combined_state_hash(session.ctx);
            const usize quads = session.capture.quads.size() + session.capture.billboards_3d.size();
            const usize meshes_3d = session.capture.meshes_3d.size() +
                                    session.capture.meshes_3d_pbr.size() +
                                    session.capture.meshes_3d_pbr_v2.size() +
                                    session.capture.skinned_meshes_3d.size();

            std::cout << "{\"id\":" << id_json
                      << ",\"ok\":true,\"cmd\":\"session_inspect\""
                      << ",\"tick\":" << session.tick
                      << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
                      << ",\"anomalies\":" << session.capture.anomalies
                      << ",\"culled_3d\":" << session.capture.culled_3d_count
                      << ",\"quads\":" << quads
                      << ",\"meshes_3d\":" << meshes_3d
                      << ",\"lights_3d\":" << session.capture.lights_3d.size()
                      << ",\"sfx_events\":" << session.capture.sfx_events
                      << ",\"entities\":" << serialize_entities_meta_json(session.capture)
                      << "}\n" << std::flush;
            continue;
        }

        if (cmd == "session_screenshot") {
            const std::string id_json = format_req_id(req);
            if (!session.active || !session.renderer_ready) {
                emit_session_error(id_json, cmd, "No active session");
                continue;
            }
            const geai::json::Value* out_val = req.find("out");
            if (out_val == nullptr || !out_val->is_string() || out_val->as_string().empty()) {
                emit_session_error(id_json, cmd, "Missing or invalid required 'out' string");
                continue;
            }
            bool som = false;
            bool debug = false;
            if (!read_opt_bool(req, "som", false, som)) {
                emit_session_error(id_json, cmd, "Invalid 'som' (must be boolean)");
                continue;
            }
            if (!read_opt_bool(req, "debug", false, debug)) {
                emit_session_error(id_json, cmd, "Invalid 'debug' (must be boolean)");
                continue;
            }

            std::vector<SomMark> marks;
            render_captured_frame(
                session.renderer,
                session.capture,
                session.mesh_cache,
                debug,
                static_cast<f32>(session.tick) / 60.0f,
                true,
                true,
                som,
                &marks);

            const std::string& out_path = out_val->as_string();
            if (!session.renderer.save_png(out_path)) {
                emit_session_error(id_json, cmd, "Failed to save PNG: " + out_path);
                continue;
            }

            std::cout << "{\"id\":" << id_json
                      << ",\"ok\":true,\"cmd\":\"session_screenshot\""
                      << ",\"out\":\"" << json_escape(out_path) << "\""
                      << ",\"som_marks\":" << serialize_som_marks_json(marks)
                      << "}\n" << std::flush;
            continue;
        }

        if (cmd == "session_snapshot_save") {
            const std::string id_json = format_req_id(req);
            if (!session.active) {
                emit_session_error(id_json, cmd, "No active session");
                continue;
            }
            if (!session.orch.save_all_snapshots(session.snapshot)) {
                emit_session_error(id_json, cmd, "Failed to save module snapshots");
                continue;
            }
            session.snapshot_tick = session.tick;
            session.snapshot_buttons = session.ctx.buttons;
            session.snapshot_ui_mouse_buttons = session.capture.ui_mouse_buttons;
            session.snapshot_ui_prev_mouse_buttons = session.capture.ui_prev_mouse_buttons;
            session.snapshot_ui_active_slider_id = session.capture.ui_active_slider_id;
            session.has_snapshot = true;

            std::cout << "{\"id\":" << id_json
                      << ",\"ok\":true,\"cmd\":\"session_snapshot_save\""
                      << ",\"tick\":" << session.tick
                      << "}\n" << std::flush;
            continue;
        }

        if (cmd == "session_snapshot_restore") {
            const std::string id_json = format_req_id(req);
            if (!session.active) {
                emit_session_error(id_json, cmd, "No active session");
                continue;
            }
            if (!session.has_snapshot) {
                emit_session_error(id_json, cmd, "No saved snapshot to restore");
                continue;
            }
            if (!session.orch.restore_all_snapshots(session.snapshot)) {
                emit_session_error(id_json, cmd, "Failed to restore module snapshots");
                continue;
            }
            session.tick = session.snapshot_tick;
            session.ctx.tick = session.tick;
            session.ctx.buttons = session.snapshot_buttons;
            session.ctx.prev_buttons = session.snapshot_buttons;
            session.capture.ui_mouse_buttons = session.snapshot_ui_mouse_buttons;
            session.capture.ui_prev_mouse_buttons = session.snapshot_ui_prev_mouse_buttons;
            session.capture.ui_active_slider_id = session.snapshot_ui_active_slider_id;

            const u64 state_hash = session.orch.combined_state_hash(session.ctx);
            std::cout << "{\"id\":" << id_json
                      << ",\"ok\":true,\"cmd\":\"session_snapshot_restore\""
                      << ",\"tick\":" << session.tick
                      << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
                      << "}\n" << std::flush;
            continue;
        }

        if (cmd == "session_close") {
            const std::string id_json = format_req_id(req);
            session.close();
            std::cout << "{\"id\":" << id_json
                      << ",\"ok\":true,\"cmd\":\"session_close\"}\n" << std::flush;
            continue;
        }

        // Support either {"cmd":"exec","args":["verify-conflicts",...]} or {"cmd":"verify-conflicts","args":[...]}
        std::vector<std::string> storage;
        storage.push_back(prog_name);
        if (cmd != "exec") {
            storage.emplace_back(cmd);
        }
        bool args_ok = true;
        if (const geai::json::Value* args = req.find("args"); args != nullptr) {
            if (!args->is_array()) {
                std::cout << "{\"ok\":false,\"error\":\"Field 'args' must be an array\"}\n" << std::flush;
                continue;
            }
            for (usize i = 0u; i < args->size(); ++i) {
                const auto& item = (*args)[i];
                if (item.is_string()) {
                    storage.emplace_back(item.as_string());
                } else if (item.is_number()) {
                    std::string num_str;
                    geai::json::append_number(num_str, item.as_number());
                    storage.emplace_back(std::move(num_str));
                } else if (item.is_bool()) {
                    storage.emplace_back(item.as_bool() ? "true" : "false");
                } else {
                    std::cout << "{\"ok\":false,\"error\":\"Invalid argument type in 'args' at index "
                              << i << " (must be string, number, or bool)\"}\n" << std::flush;
                    args_ok = false;
                    break;
                }
            }
        }
        if (!args_ok) {
            continue;
        }

        std::vector<char*> c_argv;
        c_argv.reserve(storage.size() + 1u);
        for (auto& s : storage) {
            c_argv.push_back(s.data());
        }
        c_argv.push_back(nullptr);
        (void)dispatch_daemon_subcommand(static_cast<int>(c_argv.size() - 1u), c_argv.data());
        std::cout << std::flush;
    }

    session.close();
    return 0;
}

}  // namespace geai::agent
