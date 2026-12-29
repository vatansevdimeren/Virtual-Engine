#include "test_support.hpp"

#include "agent/host_bridge.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "geai_v70_runtime_abi_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    {
        geai::agent::FrameCaptureBuffer capture{};
        capture.save_dir = (tmp_dir / "saves").string();
        capture.asset_root = tmp_dir.string();

        GeaiHostContext ctx{};
        geai::agent::init_host_context(ctx, capture);

        // Verify all ABI v4.5 / v4.6 callbacks are wired
        CHECK(ctx.save_write != nullptr);
        CHECK(ctx.save_read != nullptr);
        CHECK(ctx.set_audio_bus_volume != nullptr);
        CHECK(ctx.play_wav_voice != nullptr);
        CHECK(ctx.stop_wav_voice != nullptr);
        CHECK(ctx.set_cursor_locked != nullptr);
        CHECK(ctx.set_window_title != nullptr);
        CHECK(ctx.set_fullscreen != nullptr);
        CHECK(ctx.set_vsync != nullptr);
        CHECK(ctx.request_quit != nullptr);
        CHECK(ctx.physics_3d_clear != nullptr);
        CHECK(ctx.physics_3d_add_box != nullptr);
        CHECK(ctx.physics_3d_raycast != nullptr);
        CHECK(ctx.physics_3d_sphere_overlap != nullptr);
        CHECK(ctx.ui_button != nullptr);
        CHECK(ctx.ui_slider != nullptr);
        CHECK(ctx.report_entity_meta != nullptr);
        CHECK(ctx.load_input_map != nullptr);
        CHECK(ctx.is_action_down != nullptr);

        // 1. Sandboxed Save/Load (ABI v4.5)
        {
            const char payload[] = "GEAI_V70_SAVE_PAYLOAD_42";
            const size_t payload_len = sizeof(payload) - 1u;
            CHECK(ctx.save_write(ctx.render_user, "slot_01", payload, payload_len) == 0);

            char read_buf[64]{};
            size_t read_size = 0u;
            CHECK(ctx.save_read(ctx.render_user, "slot_01", read_buf, sizeof(read_buf), &read_size) == 0);
            CHECK(read_size == payload_len);
            CHECK(std::memcmp(read_buf, payload, payload_len) == 0);

            // Strict path-traversal and invalid slot rejection
            CHECK(ctx.save_write(ctx.render_user, "../escape", payload, payload_len) == -1);
            CHECK(ctx.save_write(ctx.render_user, "a/b", payload, payload_len) == -1);
            CHECK(ctx.save_write(ctx.render_user, "", payload, payload_len) == -1);
            CHECK(ctx.save_read(ctx.render_user, "../escape", read_buf, sizeof(read_buf), &read_size) == -1);
            CHECK(ctx.save_read(ctx.render_user, "a/b", read_buf, sizeof(read_buf), &read_size) == -1);
            CHECK(ctx.save_read(ctx.render_user, "", read_buf, sizeof(read_buf), &read_size) == -1);
        }

        // 2. Audio Voice & Bus (ABI v4.5)
        {
            ctx.set_audio_bus_volume(ctx.render_user, 0u, 0.8f);
            ctx.set_audio_bus_volume(ctx.render_user, 1u, 0.5f);
            const geai::u32 invalid_voice0 = ctx.play_wav_voice(ctx.render_user, 0u, 1.0f, 0.0f, 1.0f, 0u, 0u);
            const geai::u32 invalid_voice1 = ctx.play_wav_voice(ctx.render_user, 999u, 1.0f, 0.0f, 1.0f, 0u, 1u);
            CHECK(invalid_voice0 == 0u);
            CHECK(invalid_voice1 == 0u);
            ctx.stop_wav_voice(ctx.render_user, 0u);
            ctx.stop_wav_voice(ctx.render_user, 42u);
        }

        // 3. Window Control (ABI v4.5)
        {
            ctx.set_cursor_locked(ctx.render_user, 1u);
            CHECK(capture.want_cursor_lock_change);
            CHECK(capture.req_cursor_locked);

            ctx.set_window_title(ctx.render_user, "Virtual Engine v7.0 Test");
            CHECK(capture.want_title_change);
            CHECK(capture.req_window_title == "Virtual Engine v7.0 Test");

            ctx.set_fullscreen(ctx.render_user, 1u);
            CHECK(capture.want_fullscreen_change);
            CHECK(capture.req_fullscreen);

            ctx.set_vsync(ctx.render_user, 0u);
            CHECK(!capture.req_vsync);

            ctx.request_quit(ctx.render_user);
            CHECK(capture.req_quit);
        }

        // 4. Live 3D Physics Raycast & Overlap (ABI v4.6)
        {
            ctx.physics_3d_clear(ctx.render_user);
            const geai::u32 box_id = ctx.physics_3d_add_box(
                ctx.render_user, -1.0f, -1.0f, 4.0f, 1.0f, 1.0f, 6.0f, 1u);
            CHECK(box_id != geai::physics3d::kInvalidBody);

            GeaiRaycastHit3D hit{};
            const int hit_res = ctx.physics_3d_raycast(
                ctx.render_user, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 50.0f, 1u, &hit);
            CHECK(hit_res == 1);
            CHECK(hit.hit == 1u);
            CHECK(hit.body_id == box_id);
            CHECK(std::fabs(hit.t - 4.0f) < 1e-3f);

            geai::u32 overlap_body = geai::physics3d::kInvalidBody;
            CHECK(ctx.physics_3d_sphere_overlap(ctx.render_user, 0.0f, 0.0f, 5.0f, 0.5f, 1u, &overlap_body) == 1);
            CHECK(overlap_body == box_id);

            geai::u32 miss_body = 0u;
            CHECK(ctx.physics_3d_sphere_overlap(ctx.render_user, 20.0f, 0.0f, 5.0f, 0.5f, 1u, &miss_body) == 0);
        }

        // 5. Immediate UI Widgets (ABI v4.6)
        {
            capture.ui_mouse_x = 50.0f;
            capture.ui_mouse_y = 30.0f;
            capture.ui_mouse_buttons = 1u;
            capture.ui_prev_mouse_buttons = 0u;

            const int clicked = ctx.ui_button(
                ctx.render_user, 1u, 20.0f, 10.0f, 100.0f, 40.0f, "PLAY", 0.2f, 0.5f, 0.8f);
            CHECK(clicked == 1);
            CHECK(!capture.ui_rects.empty());
            CHECK(!capture.texts.empty());
            CHECK(capture.texts.back().text == "PLAY");

            float slider_val = 0.2f;
            capture.ui_mouse_x = 70.0f;  // Midpoint of [20..120]
            capture.ui_mouse_y = 80.0f;
            capture.ui_mouse_buttons = 1u;
            capture.ui_prev_mouse_buttons = 0u;
            const int changed_mid = ctx.ui_slider(
                ctx.render_user, 2u, 20.0f, 70.0f, 100.0f, 20.0f, "VOL", &slider_val, 0.0f, 10.0f);
            CHECK(changed_mid == 1);
            CHECK(slider_val >= 0.0f && slider_val <= 10.0f);
            CHECK(std::fabs(slider_val - 5.0f) < 1e-3f);

            // Drag past right bound: clamps cleanly to max_val
            capture.ui_mouse_x = 200.0f;
            capture.ui_prev_mouse_buttons = 1u;
            const int changed_max = ctx.ui_slider(
                ctx.render_user, 2u, 20.0f, 70.0f, 100.0f, 20.0f, "VOL", &slider_val, 0.0f, 10.0f);
            CHECK(changed_max == 1);
            CHECK(std::fabs(slider_val - 10.0f) < 1e-3f);
        }

        // 6. Semantic Entity Telemetry & Set-of-Mark (ABI v4.6)
        {
            GeaiEntityMeta meta{};
            meta.entity_id = 77u;
            meta.name = "ApexRover";
            meta.tag = "player";
            meta.x = 12.5f;
            meta.y = 1.0f;
            meta.z = -4.25f;
            meta.radius = 1.5f;
            meta.health = 95.0f;
            meta.flags = 3u;
            ctx.report_entity_meta(ctx.render_user, &meta);

            CHECK(capture.entities_meta.size() == 1u);
            const std::string meta_json = geai::agent::serialize_entities_meta_json(capture);
            CHECK(meta_json.find("ApexRover") != std::string::npos);
            CHECK(meta_json.find("player") != std::string::npos);
            CHECK(meta_json.find("12.5") != std::string::npos);
            CHECK(meta_json.find("95") != std::string::npos);
        }

        // 7. InputMap Runtime (ABI v4.6)
        {
            const fs::path map_path = tmp_dir / "input_map.json";
            {
                std::ofstream ofs(map_path, std::ios::binary | std::ios::trunc);
                CHECK(static_cast<bool>(ofs));
                ofs << "{\n"
                    << "  \"name\": \"v70_test_controls\",\n"
                    << "  \"actions\": {\n"
                    << "    \"jump\": [\"Space\", \"W\"],\n"
                    << "    \"fire\": [\"F\"]\n"
                    << "  }\n"
                    << "}\n";
            }

            CHECK(ctx.load_input_map(ctx.render_user, map_path.string().c_str()) == 0);
            CHECK(ctx.is_action_down(ctx.render_user, "jump") == 0);
            CHECK(ctx.is_action_down(ctx.render_user, "fire") == 0);

            capture.input_state.keys[0x20] = 1u;  // Space
            CHECK(ctx.is_action_down(ctx.render_user, "jump") == 1);
            capture.input_state.keys[0x20] = 0u;
            CHECK(ctx.is_action_down(ctx.render_user, "jump") == 0);

            capture.input_state.keys[static_cast<unsigned char>('F')] = 1u;
            CHECK(ctx.is_action_down(ctx.render_user, "fire") == 1);
            capture.input_state.keys[static_cast<unsigned char>('F')] = 0u;
            CHECK(ctx.is_action_down(ctx.render_user, "fire") == 0);
        }

        // 8. Dynamic 3D Physics Step & Velocity (ABI v4.7)
        {
            CHECK(ctx.physics_3d_add_dynamic_box != nullptr);
            CHECK(ctx.physics_3d_step != nullptr);
            CHECK(ctx.physics_3d_get_body_pos != nullptr);
            CHECK(ctx.physics_3d_set_body_vel != nullptr);

            ctx.physics_3d_clear(ctx.render_user);
            // Static floor at y in [-1, 0]
            (void)ctx.physics_3d_add_box(ctx.render_user, -10.0f, -1.0f, -10.0f, 10.0f, 0.0f, 10.0f, 1u);
            // Dynamic box starting at y = 5.0
            const geai::u32 dyn_id = ctx.physics_3d_add_dynamic_box(
                ctx.render_user, 0.0f, 5.0f, 0.0f, 0.5f, 0.5f, 0.5f, 2.0f, 1u);
            CHECK(dyn_id != 0xFFFFFFFFu);

            CHECK(ctx.physics_3d_set_body_vel(ctx.render_user, dyn_id, 2.0f, 0.0f, 0.0f) == 1);
            for (int step_i = 0; step_i < 30; ++step_i) {
                ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, -9.81f);
            }
            float px = 0.0f, py = 0.0f, pz = 0.0f;
            CHECK(ctx.physics_3d_get_body_pos(ctx.render_user, dyn_id, &px, &py, &pz) == 1);
            CHECK(px > 0.5f);   // moved right under +X velocity
            CHECK(py < 4.5f);   // fell under gravity
        }

        // 9. Skinned PBR v2 Callback (ABI v4.8)
        {
            CHECK(ctx.emit_mesh_3d_skinned_pbr_v2 != nullptr);
            capture.skinned_meshes.emplace_back();
            float bone_id[16]{};
            bone_id[0] = 1.0f; bone_id[5] = 1.0f; bone_id[10] = 1.0f; bone_id[15] = 1.0f;
            GeaiSkinnedMesh3DPbrV2Instance sk{};
            sk.skinned_mesh_id = 1u;
            sk.model_mat4[0] = 1.0f; sk.model_mat4[5] = 1.0f; sk.model_mat4[10] = 1.0f; sk.model_mat4[15] = 1.0f;
            sk.bone_matrices_16 = bone_id;
            sk.bone_count = 1u;
            sk.roughness = 0.4f; sk.metallic = 0.2f; sk.emissive = 0.5f; sk.normal_scale = 1.0f;
            sk.emissive_tex_id = 0u;
            sk.alpha_mode = 1u;
            sk.alpha_cutoff = 0.45f;
            sk.double_sided = 1u;
            ctx.emit_mesh_3d_skinned_pbr_v2(ctx.render_user, &sk);
            CHECK(capture.skinned_meshes_3d.size() == 1u);
            if (capture.skinned_meshes_3d.size() == 1u) {
                CHECK(capture.skinned_meshes_3d[0].alpha_mode == 1u);
                CHECK(capture.skinned_meshes_3d[0].double_sided == 1u);
            }
        }

        CHECK(capture.anomalies == 0u);
    }

    fs::remove_all(tmp_dir, ec);
    return ::test::finish("test_v70_runtime_abi");
}
