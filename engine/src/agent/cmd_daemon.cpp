#include "agent/agent_common.hpp"
#include "agent/cmd_runtime_internal.hpp"
#include "agent/host_bridge.hpp"

#include "geai/gpu_renderer.hpp"
#include "geai/json.hpp"
#include "geai/module_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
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
        capture.texture_path_cache.clear();
        capture.last_error.clear();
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
        capture.has_bloom_user_override = false;
        capture.bloom_user_value = true;
        capture.has_shadow_config_override = false;
        capture.shadow_config_override = geai::gpu::ShadowConfig3D{};
        capture.has_fog_3d_override = false;
        capture.fog_3d_override = geai::gpu::Fog3D{};
        capture.has_skybox_3d_override = false;
        capture.skybox_3d_override = geai::gpu::Skybox3D{};
        capture.has_dir_light_3d_override = false;
        capture.dir_light_3d_override = geai::gpu::DirectionalLight3D{};
        capture.art_style = GeaiArtStyle{};
        capture.has_art_style = false;
        capture.music_track_id = geai::audio::Mixer::kNoMusic;
        capture.music_intensity = 0.0f;
        capture.sfx_events = 0u;
        capture.anomalies = 0u;
        capture.anomaly_log.clear();
        capture.current_tick = 0u;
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
        capture.physics_3d_bodies.clear();
        capture.nav_3d.clear();
        capture.nav_3d_dirty = false;
        capture.input_map = geai::input::InputMap{};
        capture.has_input_map = false;
        capture.ui_prev_mouse_buttons = 0u;
        capture.ui_active_button_id = 0u;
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
        mesh_cache = BuiltinMeshCache{};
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

struct CoutCaptureGuard {
    std::ostringstream buffer;
    std::streambuf* prev = nullptr;

    CoutCaptureGuard() : prev(std::cout.rdbuf(buffer.rdbuf())) {}
    ~CoutCaptureGuard() noexcept {
        if (prev != nullptr) {
            std::cout.rdbuf(prev);
            prev = nullptr;
        }
    }

    CoutCaptureGuard(const CoutCaptureGuard&) = delete;
    CoutCaptureGuard& operator=(const CoutCaptureGuard&) = delete;

    std::string take_trimmed() const {
        std::string s = buffer.str();
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
            s.pop_back();
        }
        return s;
    }
};

u32 decode_utf8_to_utf32(std::string_view text, u32 (&out_buf)[16]) noexcept {
    u32 count = 0u;
    usize i = 0u;
    while (i < text.size() && count < 16u) {
        const u8 c0 = static_cast<u8>(text[i]);
        u32 cp = 0u;
        if ((c0 & 0x80u) == 0u) {
            cp = c0;
            i += 1u;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1u < text.size()) {
            const u8 c1 = static_cast<u8>(text[i + 1u]);
            if ((c1 & 0xC0u) == 0x80u) {
                cp = (static_cast<u32>(c0 & 0x1Fu) << 6u) | static_cast<u32>(c1 & 0x3Fu);
                i += 2u;
                if (cp < 0x80u) {
                    continue;
                }
            } else {
                i += 1u;
                continue;
            }
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2u < text.size()) {
            const u8 c1 = static_cast<u8>(text[i + 1u]);
            const u8 c2 = static_cast<u8>(text[i + 2u]);
            if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
                cp = (static_cast<u32>(c0 & 0x0Fu) << 12u) |
                     (static_cast<u32>(c1 & 0x3Fu) << 6u) |
                     static_cast<u32>(c2 & 0x3Fu);
                i += 3u;
                if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) {
                    continue;
                }
            } else {
                i += 1u;
                continue;
            }
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3u < text.size()) {
            const u8 c1 = static_cast<u8>(text[i + 1u]);
            const u8 c2 = static_cast<u8>(text[i + 2u]);
            const u8 c3 = static_cast<u8>(text[i + 3u]);
            if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
                cp = (static_cast<u32>(c0 & 0x07u) << 18u) |
                     (static_cast<u32>(c1 & 0x3Fu) << 12u) |
                     (static_cast<u32>(c2 & 0x3Fu) << 6u) |
                     static_cast<u32>(c3 & 0x3Fu);
                i += 4u;
                if (cp < 0x10000u || cp > 0x10FFFFu) {
                    continue;
                }
            } else {
                i += 1u;
                continue;
            }
        } else {
            i += 1u;
            continue;
        }
        out_buf[count++] = cp;
    }
    return count;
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
    if (sub == "build-game") return cmd_build_game(argc, argv);
    if (sub == "scene-validate") return cmd_scene_validate(argc, argv);
    if (sub == "scene-patch") return cmd_scene_patch(argc, argv);
    if (sub == "asset-verify") return cmd_asset_verify(argc, argv);
    if (sub == "asset-cook") return cmd_asset_cook(argc, argv);
    if (sub == "asset-cook-3d") return cmd_asset_cook_3d(argc, argv);
    if (sub == "qa-gate") return cmd_qa_gate(argc, argv);
    if (sub == "package") return cmd_package(argc, argv);
    if (sub == "input-validate") return cmd_input_validate(argc, argv);
    if (sub == "level-validate") return cmd_level_validate(argc, argv);
    if (sub == "level3d-validate") return cmd_level3d_validate(argc, argv);
    if (sub == "level3d-preview") return cmd_level3d_preview(argc, argv);
    if (sub == "level3d-patch") return cmd_level3d_patch(argc, argv);
    if (sub == "vfx-init") return cmd_vfx_init(argc, argv);
    if (sub == "vfx-validate") return cmd_vfx_validate(argc, argv);
    if (sub == "vfx-preview") return cmd_vfx_preview(argc, argv);
    if (sub == "mat-init") return cmd_mat_init(argc, argv);
    if (sub == "mat-validate") return cmd_mat_validate(argc, argv);
    if (sub == "mat-preview") return cmd_mat_preview(argc, argv);
    if (sub == "fx-init") return cmd_fx_init(argc, argv);
    if (sub == "fx-validate") return cmd_fx_validate(argc, argv);
    if (sub == "fx-preview") return cmd_fx_preview(argc, argv);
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
            std::cout << "{\"id\":null,\"ok\":false,\"error\":\"Invalid JSON request: "
                      << json_escape(perr.message) << "\"}\n" << std::flush;
            continue;
        }

        const std::string req_id_json = format_req_id(req);
        const geai::json::Value* cmd_val = req.find("cmd");
        if (cmd_val == nullptr || !cmd_val->is_string() || cmd_val->as_string().empty()) {
            std::cout << "{\"id\":" << req_id_json
                      << ",\"ok\":false,\"error\":\"Missing or invalid 'cmd' string\"}\n" << std::flush;
            continue;
        }
        const std::string_view cmd = cmd_val->as_string();
        if (cmd == "ping") {
            std::cout << "{\"id\":" << req_id_json
                      << ",\"ok\":true,\"pong\":true,\"version\":\"10.1.0\"}\n" << std::flush;
            continue;
        }
        if (cmd == "quit" || cmd == "exit") {
            session.close();
            std::cout << "{\"id\":" << req_id_json
                      << ",\"ok\":true,\"bye\":true}\n" << std::flush;
            return 0;
        }
        if (cmd == "capabilities") {
            std::string cap_json;
            {
                CoutCaptureGuard guard;
                (void)cmd_capabilities();
                cap_json = guard.take_trimmed();
            }
            if (!cap_json.empty() && cap_json.front() == '{') {
                std::cout << "{\"id\":" << req_id_json << ',' << cap_json.substr(1u) << '\n' << std::flush;
            } else {
                std::cout << "{\"id\":" << req_id_json << ",\"ok\":true,\"result\":null}\n" << std::flush;
            }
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
            std::string style_spec;
            if (const geai::json::Value* style_val = req.find("style"); style_val != nullptr && !style_val->is_null()) {
                if (!style_val->is_string()) {
                    emit_session_error(id_json, cmd, "Invalid 'style' (must be a string)");
                    continue;
                }
                style_spec = style_val->as_string();
            }
            std::string shader_path;
            if (const geai::json::Value* shader_val = req.find("shader"); shader_val != nullptr && !shader_val->is_null()) {
                if (!shader_val->is_string()) {
                    emit_session_error(id_json, cmd, "Invalid 'shader' (must be a string)");
                    continue;
                }
                shader_path = shader_val->as_string();
            }

            session.close();

            std::string err;
            if (!style_spec.empty()) {
                geai::style::StyleProfile loaded_style{};
                if (!load_style_arg(style_spec, loaded_style, err)) {
                    session.close();
                    emit_session_error(id_json, cmd, "Failed to load style: " + err);
                    continue;
                }
                apply_style_profile_to_capture(loaded_style, session.capture);
            }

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
                if (host_mount_pak(session.capture, pak_path) != 0) {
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

            if (!shader_path.empty()) {
                std::string shader_source;
                if (!read_text_file(shader_path, shader_source, err)) {
                    session.close();
                    emit_session_error(id_json, cmd, "Failed to read shader: " + err);
                    continue;
                }
                if (!session.renderer.compile_custom_post_shader(shader_source, err)) {
                    session.close();
                    emit_session_error(id_json, cmd, "Failed to compile custom post shader: " + err);
                    continue;
                }
            }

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

            f32 mouse_dx = 0.0f;
            f32 mouse_dy = 0.0f;
            u32 gamepad_buttons = 0u;
            f32 gamepad_lx = 0.0f;
            f32 gamepad_ly = 0.0f;
            f32 gamepad_rx = 0.0f;
            f32 gamepad_ry = 0.0f;
            f32 gamepad_lt = 0.0f;
            f32 gamepad_rt = 0.0f;
            if (!read_opt_f32(req, "mouse_dx", 0.0f, mouse_dx)) {
                emit_session_error(id_json, cmd, "Invalid 'mouse_dx'");
                continue;
            }
            if (!read_opt_f32(req, "mouse_dy", 0.0f, mouse_dy)) {
                emit_session_error(id_json, cmd, "Invalid 'mouse_dy'");
                continue;
            }
            if (!read_opt_u32(req, "gamepad_buttons", 0u, gamepad_buttons)) {
                emit_session_error(id_json, cmd, "Invalid 'gamepad_buttons'");
                continue;
            }
            if (!read_opt_f32(req, "gamepad_lx", 0.0f, gamepad_lx) ||
                !read_opt_f32(req, "gamepad_ly", 0.0f, gamepad_ly) ||
                !read_opt_f32(req, "gamepad_rx", 0.0f, gamepad_rx) ||
                !read_opt_f32(req, "gamepad_ry", 0.0f, gamepad_ry) ||
                !read_opt_f32(req, "gamepad_lt", 0.0f, gamepad_lt) ||
                !read_opt_f32(req, "gamepad_rt", 0.0f, gamepad_rt)) {
                emit_session_error(id_json, cmd, "Invalid gamepad analog field");
                continue;
            }

            bool has_keys_field = false;
            u8 next_keys[256]{};
            if (const geai::json::Value* keys_val = req.find("keys"); keys_val != nullptr && !keys_val->is_null()) {
                if (!keys_val->is_array()) {
                    emit_session_error(id_json, cmd, "Invalid 'keys' (must be an array of VK integers)");
                    continue;
                }
                has_keys_field = true;
                for (usize ki = 0u; ki < keys_val->size(); ++ki) {
                    const geai::json::Value& kv = (*keys_val)[ki];
                    if (!kv.is_number()) {
                        emit_session_error(id_json, cmd, "Invalid entry in 'keys' (must be integer 0..255)");
                        has_keys_field = false;
                        break;
                    }
                    const f64 kn = kv.as_number();
                    if (!std::isfinite(kn) || std::floor(kn) != kn || kn < 0.0 || kn > 255.0) {
                        emit_session_error(id_json, cmd, "Key code in 'keys' must be an integer in range 0..255");
                        has_keys_field = false;
                        break;
                    }
                    next_keys[static_cast<usize>(kn)] = 1u;
                }
                if (!has_keys_field) {
                    continue;
                }
            }

            u32 text_utf32[16]{};
            u32 text_len = 0u;
            if (const geai::json::Value* text_val = req.find("text"); text_val != nullptr && !text_val->is_null()) {
                if (!text_val->is_string()) {
                    emit_session_error(id_json, cmd, "Invalid 'text' (must be a string)");
                    continue;
                }
                text_len = decode_utf8_to_utf32(text_val->as_string(), text_utf32);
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
                session.capture.current_tick = static_cast<u32>(session.tick);

                if (has_keys_field && i == 0u) {
                    for (usize vk = 0u; vk < 256u; ++vk) {
                        const u8 prev = session.capture.input_state.keys[vk];
                        const u8 now = next_keys[vk];
                        session.capture.input_state.keys_pressed[vk] = (now != 0u && prev == 0u) ? 1u : 0u;
                        session.capture.input_state.keys[vk] = now;
                    }
                } else if (!has_keys_field && i == 0u) {
                    std::memset(session.capture.input_state.keys, 0, sizeof(session.capture.input_state.keys));
                    std::memset(session.capture.input_state.keys_pressed, 0, sizeof(session.capture.input_state.keys_pressed));
                } else {
                    std::memset(session.capture.input_state.keys_pressed, 0, sizeof(session.capture.input_state.keys_pressed));
                }
                session.capture.input_state.mouse_dx = (i == 0u) ? mouse_dx : 0.0f;
                session.capture.input_state.mouse_dy = (i == 0u) ? mouse_dy : 0.0f;
                session.capture.input_state.gamepad_buttons = gamepad_buttons;
                session.capture.input_state.gamepad_lx = gamepad_lx;
                session.capture.input_state.gamepad_ly = gamepad_ly;
                session.capture.input_state.gamepad_rx = gamepad_rx;
                session.capture.input_state.gamepad_ry = gamepad_ry;
                session.capture.input_state.gamepad_lt = gamepad_lt;
                session.capture.input_state.gamepad_rt = gamepad_rt;
                if (i == 0u && text_len > 0u) {
                    std::memcpy(session.capture.input_state.text_utf32, text_utf32, sizeof(text_utf32));
                    session.capture.input_state.text_len = text_len;
                } else {
                    session.capture.input_state.text_len = 0u;
                }

                session.capture.clear_frame();
                clear_host_error(&session.capture);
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
            bool multi_cam = false;
            geai::gpu::DebugViewMode debug_view_mode = geai::gpu::DebugViewMode::Lit;
            if (!read_opt_bool(req, "som", false, som)) {
                emit_session_error(id_json, cmd, "Invalid 'som' (must be boolean)");
                continue;
            }
            if (!read_opt_bool(req, "debug", false, debug)) {
                emit_session_error(id_json, cmd, "Invalid 'debug' (must be boolean)");
                continue;
            }
            if (!read_opt_bool(req, "multi_cam", false, multi_cam)) {
                emit_session_error(id_json, cmd, "Invalid 'multi_cam' (must be boolean)");
                continue;
            }
            if (const geai::json::Value* dv_val = req.find("debug_view"); dv_val != nullptr && !dv_val->is_null()) {
                if (!dv_val->is_string()) {
                    emit_session_error(id_json, cmd, "Invalid 'debug_view' (must be string)");
                    continue;
                }
                const std::string_view dv = dv_val->as_string();
                if (dv == "lit") {
                    debug_view_mode = geai::gpu::DebugViewMode::Lit;
                } else if (dv == "depth") {
                    debug_view_mode = geai::gpu::DebugViewMode::Depth;
                } else if (dv == "normal") {
                    debug_view_mode = geai::gpu::DebugViewMode::WorldNormal;
                } else if (dv == "wireframe") {
                    debug_view_mode = geai::gpu::DebugViewMode::Wireframe;
                } else {
                    emit_session_error(id_json, cmd, "Invalid 'debug_view' (expected lit|depth|normal|wireframe)");
                    continue;
                }
            }

            session.renderer.set_debug_view_mode(debug_view_mode);
            std::vector<SomMark> marks;
            const std::string& out_path = out_val->as_string();

            if (multi_cam) {
                geai::gpu::KeyframeStrip strip;
                strip.init(session.width, session.height, 3u);

                const geai::gpu::Camera3D orig_cam = session.capture.camera_3d;
                const bool orig_has_3d = session.capture.has_camera_3d;
                const geai::gpu::Camera3D base_cam = orig_has_3d ? orig_cam : geai::gpu::Camera3D{};

                geai::gpu::Camera3D overhead_cam = base_cam;
                overhead_cam.pos = {base_cam.target.x, base_cam.target.y + 28.0f, base_cam.target.z - 0.5f};
                overhead_cam.up = {0.0f, 1.0f, 0.0f};

                geai::gpu::Camera3D iso_cam = base_cam;
                iso_cam.pos = {base_cam.target.x + 16.0f, base_cam.target.y + 16.0f, base_cam.target.z - 16.0f};
                iso_cam.up = {0.0f, 1.0f, 0.0f};

                const geai::gpu::Camera3D cams[3] = {base_cam, overhead_cam, iso_cam};
                const bool has_any_3d_scene =
                    orig_has_3d || !session.capture.meshes_3d.empty() || !session.capture.meshes_3d_pbr.empty() ||
                    !session.capture.meshes_3d_pbr_v2.empty() || !session.capture.skinned_meshes_3d.empty() ||
                    !session.capture.billboards_3d.empty() || !session.capture.decals_3d.empty() ||
                    !session.capture.waters_3d.empty() || !session.capture.debug_boxes_3d.empty() ||
                    !session.capture.lines_3d.empty() || !session.capture.spheres_wire_3d.empty();

                std::vector<u8> rgb24;
                bool readback_ok = true;
                for (u32 cam_idx = 0u; cam_idx < 3u; ++cam_idx) {
                    if (has_any_3d_scene) {
                        session.capture.camera_3d = cams[cam_idx];
                        session.capture.has_camera_3d = true;
                    }
                    render_captured_frame(
                        session.renderer,
                        session.capture,
                        session.mesh_cache,
                        debug,
                        static_cast<f32>(session.tick) / 60.0f,
                        true,
                        true,
                        som && (cam_idx == 0u),
                        (cam_idx == 0u) ? &marks : nullptr);
                    if (!session.renderer.readback_rgb24(rgb24)) {
                        readback_ok = false;
                        break;
                    }
                    strip.push_frame(rgb24.data());
                }

                session.capture.camera_3d = orig_cam;
                session.capture.has_camera_3d = orig_has_3d;
                session.renderer.set_debug_view_mode(geai::gpu::DebugViewMode::Lit);

                if (!readback_ok) {
                    emit_session_error(id_json, cmd, "Failed to read back GPU frame for multi_cam");
                    continue;
                }
                if (!strip.save_png(out_path)) {
                    emit_session_error(id_json, cmd, "Failed to save PNG: " + out_path);
                    continue;
                }
            } else {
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
                session.renderer.set_debug_view_mode(geai::gpu::DebugViewMode::Lit);

                if (!session.renderer.save_png(out_path)) {
                    emit_session_error(id_json, cmd, "Failed to save PNG: " + out_path);
                    continue;
                }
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
        const std::string id_json = format_req_id(req);
        std::vector<std::string> storage;
        storage.push_back(prog_name);
        if (cmd != "exec") {
            storage.emplace_back(cmd);
        }
        bool args_ok = true;
        if (const geai::json::Value* args = req.find("args"); args != nullptr) {
            if (!args->is_array()) {
                emit_session_error(id_json, cmd, "Field 'args' must be an array");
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
                    emit_session_error(id_json, cmd,
                                       "Invalid argument type in 'args' at index " +
                                           std::to_string(i) + " (must be string, number, or bool)");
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

        int rc = 1;
        std::string captured;
        {
            CoutCaptureGuard guard;
            rc = dispatch_daemon_subcommand(static_cast<int>(c_argv.size() - 1u), c_argv.data());
            captured = guard.take_trimmed();
        }

        std::cout << "{\"id\":" << id_json
                  << ",\"ok\":" << (rc == 0 ? "true" : "false")
                  << ",\"cmd\":\"exec\""
                  << ",\"exit_code\":" << rc;
        geai::json::Value parsed_val;
        geai::json::ParseError exec_perr{};
        const bool is_single_line_json =
            !captured.empty() &&
            (captured.front() == '{' || captured.front() == '[') &&
            captured.find('\n') == std::string::npos &&
            captured.find('\r') == std::string::npos &&
            geai::json::parse(captured, parsed_val, exec_perr) &&
            (parsed_val.is_object() || parsed_val.is_array());
        if (is_single_line_json) {
            std::cout << ",\"result\":" << captured;
        } else {
            std::cout << ",\"result\":null,\"output\":\"" << json_escape(captured) << "\"";
        }
        std::cout << "}\n" << std::flush;
    }

    session.close();
    return 0;
}

}  // namespace geai::agent
