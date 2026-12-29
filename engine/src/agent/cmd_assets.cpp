#include "agent/agent_common.hpp"

#include "geai/anti_slop.hpp"
#include "geai/asset_cook.hpp"
#include "geai/audio.hpp"
#include "geai/audio_dsp.hpp"
#include "geai/conflict_checker.hpp"
#include "geai/game_templates.hpp"
#include "geai/gltf.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/image.hpp"
#include "geai/json.hpp"
#include "geai/materials_assets.hpp"
#include "geai/pak_archive.hpp"
#include "geai/picture.hpp"
#include "geai/style.hpp"
#include "geai/vector_art.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace geai::agent {

// Command 8: scaffold
// ============================================================================

int cmd_scaffold(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: scaffold <game_dir> <system_name> --phase <phase> --owner <agent> [--3d] [--with-shader]");
        return 1;
    }

    const std::string game_dir = argv[2];
    const std::string system_name = argv[3];
    std::string phase_str = "simulation";
    std::string owner = "agent-" + system_name;
    bool mode_3d = false;
    bool with_shader = false;

    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--phase" && i + 1 < argc) {
            phase_str = argv[++i];
        } else if (arg == "--owner" && i + 1 < argc) {
            owner = argv[++i];
        } else if (arg == "--3d") {
            mode_3d = true;
        } else if (arg == "--with-shader") {
            with_shader = true;
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    if (!is_safe_relative_path(game_dir)) {
        print_json_error("Invalid <game_dir>: must be a safe relative path without '..', ':', or leading '/'");
        return 1;
    }
    if (!is_safe_identifier(system_name)) {
        print_json_error("Invalid <system_name>: use 1..64 chars [A-Za-z0-9_-] and avoid reserved device names");
        return 1;
    }
    if (!is_safe_identifier(owner)) {
        print_json_error("Invalid --owner: use 1..64 chars [A-Za-z0-9_-] and avoid reserved device names");
        return 1;
    }

    GeaiSystemPhase phase = GEAI_PHASE_SIMULATION;
    if (!geai::conflict::parse_phase(phase_str, phase)) {
        print_json_error("Invalid --phase: " + phase_str);
        return 1;
    }
    const char* canonical_phase = geai::conflict::phase_name(phase);

    const fs::path base_dir(game_dir);
    const fs::path systems_dir = base_dir / "systems";
    const fs::path manifests_dir = base_dir / "manifests";
    const fs::path shaders_dir = base_dir / "shaders";
    const fs::path cpp_path = systems_dir / (system_name + ".cpp");
    const fs::path manifest_path = manifests_dir / (system_name + ".manifest.json");
    const fs::path shader_path = shaders_dir / (system_name + ".hlsl");

    std::error_code ec;
    if (fs::exists(cpp_path, ec)) {
        print_json_error("System file already exists (refusing to overwrite): " + cpp_path.string());
        return 1;
    }
    if (fs::exists(manifest_path, ec)) {
        print_json_error("Manifest file already exists (refusing to overwrite): " + manifest_path.string());
        return 1;
    }
    if (with_shader && fs::exists(shader_path, ec)) {
        print_json_error("Shader file already exists (refusing to overwrite): " + shader_path.string());
        return 1;
    }

    fs::create_directories(systems_dir, ec);
    if (ec) {
        print_json_error("Failed to create systems directory: " + ec.message());
        return 1;
    }
    fs::create_directories(manifests_dir, ec);
    if (ec) {
        print_json_error("Failed to create manifests directory: " + ec.message());
        return 1;
    }
    if (with_shader) {
        fs::create_directories(shaders_dir, ec);
        if (ec) {
            print_json_error("Failed to create shaders directory: " + ec.message());
            return 1;
        }
    }

    const std::string owned_rel = normalize_slashes(cpp_path.string());
    const std::string shader_rel = normalize_slashes(shader_path.string());
    const std::string owned_csv = with_shader ? (owned_rel + "," + shader_rel) : owned_rel;

    std::string phase_enum_name = "GEAI_PHASE_SIMULATION";
    switch (phase) {
        case GEAI_PHASE_INPUT:        phase_enum_name = "GEAI_PHASE_INPUT"; break;
        case GEAI_PHASE_AI:           phase_enum_name = "GEAI_PHASE_AI"; break;
        case GEAI_PHASE_SIMULATION:   phase_enum_name = "GEAI_PHASE_SIMULATION"; break;
        case GEAI_PHASE_PHYSICS:      phase_enum_name = "GEAI_PHASE_PHYSICS"; break;
        case GEAI_PHASE_POST_PHYSICS: phase_enum_name = "GEAI_PHASE_POST_PHYSICS"; break;
        case GEAI_PHASE_RENDER:       phase_enum_name = "GEAI_PHASE_RENDER"; break;
        case GEAI_PHASE_UI:           phase_enum_name = "GEAI_PHASE_UI"; break;
    }

    std::ostringstream cpp;
    cpp << "#include \"geai/module_api.h\"\n"
        << "\n"
        << "#include <cmath>\n"
        << "#include <cstdint>\n"
        << "\n"
        << "namespace {\n"
        << "\n"
        << "struct SystemState {\n"
        << "    uint64_t ticks = 0u;\n"
        << "    float angle = 0.0f;\n"
        << "};\n"
        << "\n"
        << "SystemState* get_state(GeaiHostContext* ctx) noexcept {\n"
        << "    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(SystemState)) {\n"
        << "        return nullptr;\n"
        << "    }\n"
        << "    return static_cast<SystemState*>(ctx->persistent_state);\n"
        << "}\n"
        << "\n"
        << "int sys_tick(GeaiHostContext* ctx) {\n"
        << "    auto* state = get_state(ctx);\n"
        << "    if (!state) {\n"
        << "        return -1;\n"
        << "    }\n"
        << "    ++state->ticks;\n"
        << "    state->angle += ctx->dt;\n";
    if (mode_3d) {
        cpp << "    if (ctx->set_camera_3d) {\n"
            << "        const GeaiCamera3D cam{0.0f, 3.5f, -7.0f, 0.0f, 0.5f, 0.0f, 0.0f, 1.0f, 0.0f, 55.0f, 0.1f, 120.0f};\n"
            << "        ctx->set_camera_3d(ctx->render_user, &cam);\n"
            << "    }\n"
            << "    if (ctx->emit_light_3d) {\n"
            << "        const GeaiPointLight3D light{2.5f, 3.5f, -2.5f, 12.0f, 0.3f, 0.9f, 1.0f, 2.8f};\n"
            << "        ctx->emit_light_3d(ctx->render_user, &light);\n"
            << "    }\n"
            << "    if (ctx->emit_mesh_3d) {\n"
            << "        const float c = std::cos(state->angle);\n"
            << "        const float s = std::sin(state->angle);\n"
            << "        GeaiMesh3DInstance inst{};\n"
            << "        inst.mesh_id = GEAI_MESH_CUBE;\n"
            << "        inst.model_mat4[0] = c;  inst.model_mat4[2] = s;\n"
            << "        inst.model_mat4[5] = 1.0f;\n"
            << "        inst.model_mat4[8] = -s; inst.model_mat4[10] = c;\n"
            << "        inst.model_mat4[13] = 0.5f;\n"
            << "        inst.model_mat4[15] = 1.0f;\n"
            << "        inst.r = 0.25f; inst.g = 0.85f; inst.b = 0.95f; inst.a = 1.0f;\n"
            << "        ctx->emit_mesh_3d(ctx->render_user, &inst);\n"
            << "    }\n";
    }
    cpp << "    return 0;\n"
        << "}\n"
        << "\n"
        << "int mod_init(GeaiHostContext* ctx) {\n"
        << "    auto* state = get_state(ctx);\n"
        << "    if (!state) {\n"
        << "        return -1;\n"
        << "    }\n"
        << "    *state = SystemState{};\n"
        << "    return 0;\n"
        << "}\n"
        << "\n"
        << "int mod_hot_reload(GeaiHostContext* /*ctx*/) {\n"
        << "    return 0;\n"
        << "}\n"
        << "\n"
        << "void mod_shutdown(GeaiHostContext* /*ctx*/) {}\n"
        << "\n"
        << "uint64_t mod_state_hash(const GeaiHostContext* ctx) {\n"
        << "    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(SystemState)) {\n"
        << "        return 0ULL;\n"
        << "    }\n"
        << "    const auto* state = static_cast<const SystemState*>(ctx->persistent_state);\n"
        << "    return state->ticks * 1099511628211ULL;\n"
        << "}\n"
        << "\n"
        << "const GeaiSystemManifest kManifest = {\n"
        << "    \"" << cpp_string_escape(system_name) << "\",\n"
        << "    \"" << cpp_string_escape(owner) << "\",\n"
        << "    " << phase_enum_name << ",\n"
        << "    GEAI_COMP_TRANSFORM,\n"
        << "    GEAI_COMP_NONE,\n"
        << "    nullptr,\n"
        << "    \"" << cpp_string_escape(owned_csv) << "\",\n"
        << "    &sys_tick,\n"
        << "    nullptr,\n"
        << "    nullptr\n"
        << "};\n"
        << "\n"
        << "const GeaiSystemManifest* get_manifest(uint32_t index) {\n"
        << "    return index == 0u ? &kManifest : nullptr;\n"
        << "}\n"
        << "\n"
        << "const GeaiModuleExports kExports = {\n"
        << "    GEAI_MODULE_API_VERSION,\n"
        << "    \"" << cpp_string_escape(system_name) << "\",\n"
        << "    1u,\n"
        << "    &get_manifest,\n"
        << "    &mod_init,\n"
        << "    &sys_tick,\n"
        << "    &mod_hot_reload,\n"
        << "    &mod_shutdown,\n"
        << "    &mod_state_hash\n"
        << "};\n"
        << "\n"
        << "}  // namespace\n"
        << "\n"
        << "extern \"C\" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {\n"
        << "    return &kExports;\n"
        << "}\n";

    std::ostringstream manifest;
    manifest << "{\n"
             << "  \"name\": \"" << json_escape(system_name) << "\",\n"
             << "  \"owner_agent\": \"" << json_escape(owner) << "\",\n"
             << "  \"phase\": \"" << canonical_phase << "\",\n"
             << "  \"reads\": [\"transform\"],\n"
             << "  \"writes\": [],\n"
             << "  \"after\": [],\n"
             << "  \"owned_files\": [\"" << json_escape(owned_rel) << "\"";
    if (with_shader) {
        manifest << ", \"" << json_escape(shader_rel) << "\"";
    }
    manifest << "]\n"
             << "}\n";

    std::string io_err;
    if (!write_text_file_exclusive(cpp_path, cpp.str(), io_err)) {
        print_json_error(io_err);
        return 1;
    }
    if (!write_text_file_exclusive(manifest_path, manifest.str(), io_err)) {
        std::error_code rm_ec;
        fs::remove(cpp_path, rm_ec);
        print_json_error(io_err);
        return 1;
    }

    if (with_shader) {
        std::ostringstream hlsl;
        hlsl << "// " << system_name << " HDR Post-Process Pixel Shader (ps_5_0)\n"
             << "cbuffer PostCB : register(b0)\n"
             << "{\n"
             << "    float4 params0; // x = time_sec, y = exposure, z = bloom_intensity, w = vignette\n"
             << "    float4 params1; // x = inv_width, y = inv_height, z = bloom_threshold, w = enable_bloom\n"
             << "};\n"
             << "Texture2D g_scene_tex : register(t0);\n"
             << "Texture2D g_bloom_tex : register(t1);\n"
             << "SamplerState g_linear_clamp : register(s0);\n"
             << "struct PSIn { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
             << "float4 main(PSIn input) : SV_TARGET\n"
             << "{\n"
             << "    float3 hdr = g_scene_tex.Sample(g_linear_clamp, input.uv).rgb;\n"
             << "    float3 bloom = g_bloom_tex.Sample(g_linear_clamp, input.uv).rgb;\n"
             << "    float3 color = (hdr + bloom * params0.z * params1.w) * max(params0.y, 0.001f);\n"
             << "    float2 d = input.uv - float2(0.5f, 0.5f);\n"
             << "    color *= saturate(1.0f - dot(d, d) * params0.w * 2.0f);\n"
             << "    color = color / (1.0f + max(color, 0.0f));\n"
             << "    color = pow(max(color, 0.0f), float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));\n"
             << "    return float4(saturate(color), 1.0f);\n"
             << "}\n";
        if (!write_text_file_exclusive(shader_path, hlsl.str(), io_err)) {
            std::error_code rm_ec;
            fs::remove(cpp_path, rm_ec);
            fs::remove(manifest_path, rm_ec);
            print_json_error(io_err);
            return 1;
        }
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"scaffold\""
              << ",\"system\":\"" << json_escape(system_name) << "\""
              << ",\"phase\":\"" << canonical_phase << "\""
              << ",\"owner\":\"" << json_escape(owner) << "\""
              << ",\"mode_3d\":" << (mode_3d ? "true" : "false")
              << ",\"source\":\"" << json_escape(owned_rel) << "\""
              << ",\"manifest\":\"" << json_escape(normalize_slashes(manifest_path.string())) << "\"";
    if (with_shader) {
        std::cout << ",\"shader\":\"" << json_escape(shader_rel) << "\"";
    }
    std::cout << "}\n";
    return 0;
}


// Command 10: capabilities (Compact Machine-Readable Engine Toolset Discovery)
// ============================================================================

int cmd_capabilities() {
    std::cout
        << "{"
        << "\"ok\":true,"
        << "\"engine\":\"Virtual Engine (GameEngineForAI)\","
        << "\"version\":\"10.0.0\","
        << "\"abi_version\":\"4.11\","
        << "\"module_abi_version\":" << GEAI_MODULE_API_VERSION << ","
        << "\"zero_mcp\":true,"
        << "\"zero_third_party_deps\":true,"
        << "\"cli_commands\":["
        << "\"capabilities\",\"daemon\",\"style-init\",\"asset-gen\",\"asset-gen-3d\",\"sfx-gen\",\"asset-cook\",\"asset-cook-3d\",\"asset-verify\",\"audit-visual\",\"new-game\",\"build-game\",\"qa-gate\",\"playtest-bot\",\"package\","
        << "\"scene-validate\",\"scene-patch\",\"input-validate\",\"level-validate\",\"test-scenario\","
        << "\"verify-conflicts\",\"module-run\",\"context-dump\",\"render-3d-demo\","
        << "\"check-shader\",\"diff-png\",\"inspect-dll\",\"benchmark\",\"scaffold\""
        << "],"
        << "\"game_templates\":[\"topdown\",\"platformer\",\"fps3d\",\"racing3d\"],"
        << "\"style_presets\":[\"tactical_clean\",\"pixel_art\",\"noir\",\"cozy_pastel\",\"retro_crt\",\"cyberpunk\",\"custom\"],"
        << "\"asset_generators\":[\"hd_hero\",\"hd_enemy\",\"hd_orb\",\"hd_tile\",\"hd_crate\",\"vector_json\",\"brick\",\"metal\",\"wood\",\"grass\",\"water\",\"grid\",\"hero_sheet\",\"enemy_sheet\"],"
        << "\"host_callbacks\":["
        << "\"set_camera_2d\",\"emit_quad\",\"emit_light\",\"emit_occluder_2d\",\"emit_debug_box\",\"emit_text\",\"emit_ui_rect\","
        << "\"set_camera_3d\",\"emit_mesh_3d\",\"emit_mesh_3d_pbr\",\"emit_mesh_3d_pbr_v2\",\"emit_billboard_3d\","
        << "\"emit_light_3d\",\"emit_spot_light_3d\",\"set_skybox_3d\",\"set_post_process\",\"set_fog_3d\","
        << "\"create_texture_rgba8\",\"load_texture_png\",\"load_mesh_obj\",\"load_mesh_glb\","
        << "\"create_mesh_3d\",\"load_wav_clip\",\"play_wav_clip\","
        << "\"set_post_process_v2\",\"set_shadow_config_3d\",\"create_skinned_mesh_3d\",\"emit_mesh_3d_skinned\",\"emit_mesh_3d_skinned_pbr_v2\","
        << "\"emit_debug_box_3d\",\"destroy_texture\",\"mount_pak\",\"set_audio_listener_3d\","
        << "\"play_wav_clip_ex\",\"play_wav_clip_3d\",\"set_audio_reverb\",\"emit_decal_3d\",\"emit_water_3d\","
        << "\"load_glb_scene\",\"sample_glb_animation\",\"blend_glb_animations\","
        << "\"set_cursor_locked\",\"set_window_title\",\"set_fullscreen\",\"set_vsync\",\"request_quit\","
        << "\"play_wav_voice\",\"stop_wav_voice\",\"update_wav_voice_3d\",\"set_audio_bus_volume\","
        << "\"save_write\",\"save_read\",\"report_entity_meta\","
        << "\"physics_3d_clear\",\"physics_3d_add_box\",\"physics_3d_add_dynamic_box\",\"physics_3d_add_sphere\",\"physics_3d_add_capsule\",\"physics_3d_remove_body\",\"physics_3d_step\",\"physics_3d_get_body_pos\",\"physics_3d_set_body_vel\",\"physics_3d_raycast\",\"physics_3d_sphere_overlap\",\"character_3d_move_and_slide\","
        << "\"camera_screen_to_ray_3d\",\"nav_3d_clear\",\"nav_3d_add_poly\",\"nav_3d_find_path\","
        << "\"ui_button\",\"ui_slider\","
        << "\"emit_line_3d\",\"emit_sphere_wire_3d\",\"emit_line_2d\","
        << "\"load_input_map\",\"is_action_down\","
        << "\"emit_sfx\",\"emit_sfx_spatial\",\"set_music_state\","
        << "\"publish_event\",\"poll_events\",\"art_style\",\"get_last_error\""
        << "],"
        << "\"render_features\":[\"dx11_2d\",\"dx11_3d\",\"fxaa\",\"hd_truetype_font\",\"cook_torrance_ggx_pbr\",\"directional_3d_shadow_map_pcf\",\"procedural_3d_skybox\",\"pbr_normal_orm_maps\",\"gpu_instancing_3d\",\"billboards_3d\",\"dynamic_2d_shadows\",\"hdr_bloom\",\"custom_hlsl\",\"hd_vector_sdf_4x_ssaa\",\"sprite_atlas\",\"obj_meshes\",\"gltf_2_0_glb\",\"skeletal_animation_lbs\",\"fog_3d\",\"headless_png_strip\",\"live_context_window\",\"ssao\",\"color_grading\",\"decals_3d\",\"water_3d\",\"gpu_skinning_3d\",\"skinned_shadows_3d\",\"frustum_culling_3d\",\"emissive_map\",\"mipmaps_aniso_16x\",\"alpha_sort_3d\",\"gpu_frame_timing\",\"gerstner_water\",\"height_fog\",\"normal_ssao\",\"bloom_9tap\",\"spot_lights_3d\",\"bloom_pyramid_2lvl\"],"
        << "\"wired_runtime_systems\":[\"dx11_2d_3d\",\"pbr_cutout_blend_double_sided\",\"shadows_2048_pcf\",\"hdri_equirectangular_skybox\",\"gpu_skinning_hierarchy_blending\",\"gltf_2_0_multi_mesh\",\"obj_mtl_loader\",\"physics_3d_raycast_overlap\",\"immediate_ui_widgets\",\"input_map_runtime\",\"full_keyboard_raw_mouse_lock_gamepad\",\"audio_voices_buses_3d_reverb\",\"sandboxed_save_load\",\"gpak_vfs\",\"utf8_ttf_font_atlas\",\"rgba_png_pipeline\",\"seh_crash_guard\",\"stateful_daemon_session\",\"set_of_mark_som\",\"multi_cam_and_debug_buffers\",\"proc_3d_and_sfx_cli\",\"mipmaps_aniso_16x\",\"alpha_sort_3d\",\"gpu_frame_timing\",\"navmesh_3d_runtime\",\"camera_picking_3d\",\"get_last_error\",\"heatmap\",\"entity_inspector\",\"texture_dedup\",\"character_controller_3d_runtime\",\"animation_crossfade_runtime\"],"
        << "\"header_only_libraries\":[\"behavior_tree_utility_ai\",\"navmesh_3d_rvo\",\"tactical_goap_eqs\",\"ik_two_bone_fabrik\",\"motion_matching_active_ragdoll\",\"heightmap_terrain\",\"vehicle_4wheel_physics\",\"character_controller_3d\",\"obb_mesh_ccd_physics\",\"rollback_netcode_udp\",\"rpg_dialogue_quest_crafting\",\"combat_frame_data\",\"world_streaming_frustum\",\"render_graph\",\"reflection\",\"destruction_acoustics\",\"splines_triggers\",\"atmosphere_weather\",\"cinemachine_i18n\"],"
        << "\"anti_slop_gates\":[\"BLACK_SCREEN\",\"LOW_COLOR_VARIETY\",\"MONOCHROME_SLOP\",\"LOW_CONTRAST\",\"LOW_DETAIL_PRIMITIVES\",\"FROZEN_FRAMES\"]"
        << "}\n";
    return 0;
}

// ============================================================================
// Command 11: style-init (Generate User-Editable Art Direction & QA Contract)
// ============================================================================

int cmd_style_init(int argc, char** argv) {
    std::string out_path;
    std::string preset = "tactical_clean";
    bool overwrite = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--preset" && i + 1 < argc) {
            preset = argv[++i];
        } else if (arg == "--overwrite") {
            overwrite = true;
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (out_path.empty()) {
            out_path = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (out_path.empty()) {
        print_json_error("Missing required argument: <out.style.json>");
        return 1;
    }
    if (!geai::style::is_valid_preset(preset)) {
        print_json_error("Invalid --preset: " + preset +
                         " (valid: tactical_clean, pixel_art, noir, cozy_pastel, retro_crt, cyberpunk, custom)");
        return 1;
    }

    const geai::style::StyleProfile profile = geai::style::make_preset(preset);
    const std::string json_text = geai::style::serialize_style_json(profile);

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }

    if (overwrite) {
        std::ofstream f(dst, std::ios::binary | std::ios::trunc);
        if (!f || !(f << json_text)) {
            print_json_error("Failed to write style file: " + out_path);
            return 1;
        }
    } else {
        std::string io_err;
        if (!write_text_file_exclusive(dst, json_text, io_err)) {
            print_json_error(io_err);
            return 1;
        }
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"style-init\""
              << ",\"preset\":\"" << json_escape(preset) << "\""
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

// ============================================================================
// Command 12: asset-gen (Zero-Dep Procedural Texture & Sprite Sheet Generator)
// ============================================================================

int cmd_asset_gen(int argc, char** argv) {
    std::string out_path;
    std::string kind = "hd_hero";
    std::string vector_json_path;
    std::string style_spec;
    u32 size = 0u;
    u32 seed = 1337u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--kind" && i + 1 < argc) {
            kind = argv[++i];
        } else if (arg == "--vector-json" && i + 1 < argc) {
            vector_json_path = argv[++i];
        } else if (arg == "--size" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], size) || size < 16u || size > 1024u) {
                print_json_error("Invalid --size value (must be 16..1024)");
                return 1;
            }
        } else if (arg == "--seed" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], seed)) {
                print_json_error("Invalid --seed value");
                return 1;
            }
        } else if (arg == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (out_path.empty()) {
            out_path = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (out_path.empty()) {
        print_json_error("Missing required argument: <out.png>");
        return 1;
    }

    geai::style::StyleProfile profile{};
    std::string style_err;
    if (!load_style_arg(style_spec, profile, style_err)) {
        print_json_error(style_err);
        return 1;
    }

    u32 out_w = 0u;
    u32 out_h = 0u;
    std::vector<u8> rgba;

    if (!vector_json_path.empty()) {
        std::string vtext;
        std::string verr;
        if (!read_text_file(vector_json_path, vtext, verr)) {
            print_json_error(verr);
            return 1;
        }
        const u32 target_size = (size > 0u) ? size : 256u;
        if (!geai::art::rasterize_vector_json(vtext, target_size, out_w, out_h, rgba, verr)) {
            print_json_error(verr);
            return 1;
        }
        kind = "vector_json";
    } else if (geai::art::is_valid_hd_kind(kind)) {
        const u32 target_size = (size > 0u) ? size : 256u;
        if (!geai::art::generate_hd_vector_rgba8(kind, target_size, profile, out_w, out_h, rgba)) {
            print_json_error("Failed to generate HD vector asset");
            return 1;
        }
    } else if (geai::assets::is_valid_asset_kind(kind)) {
        const u32 target_size = (size > 0u) ? size : 64u;
        if (!geai::assets::generate_procedural_rgba8(kind, target_size, seed, profile, out_w, out_h, rgba)) {
            print_json_error("Failed to generate procedural asset");
            return 1;
        }
    } else {
        print_json_error("Invalid --kind: " + kind +
                         " (valid: hd_hero, hd_enemy, hd_orb, hd_tile, hd_crate, brick, metal, wood, grass, water, grid, hero_sheet, enemy_sheet)");
        return 1;
    }

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }

    if (rgba.size() < static_cast<usize>(out_w) * static_cast<usize>(out_h) * 4u ||
        !geai::observer::write_png_rgba(out_path.c_str(), rgba.data(), out_w, out_h)) {
        print_json_error("Failed to write PNG file: " + out_path);
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"asset-gen\""
              << ",\"kind\":\"" << json_escape(kind) << "\""
              << ",\"preset\":\"" << json_escape(profile.preset) << "\""
              << ",\"width\":" << out_w
              << ",\"height\":" << out_h
              << ",\"seed\":" << seed
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}


// Command 14: new-game (Non-Slop Multi-Agent Starter Game Generator)
// ============================================================================

int cmd_new_game(int argc, char** argv) {
    std::string game_dir;
    std::string game_name;
    std::string preset = "tactical_clean";
    std::string tmpl_name;
    bool mode_3d = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--name" && i + 1 < argc) {
            game_name = argv[++i];
        } else if (arg == "--style" && i + 1 < argc) {
            preset = argv[++i];
        } else if (arg == "--template" && i + 1 < argc) {
            tmpl_name = argv[++i];
        } else if (arg == "--3d") {
            mode_3d = true;
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (game_dir.empty()) {
            game_dir = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (game_dir.empty() || game_name.empty()) {
        print_json_error("Usage: geai_agent new-game <game_dir> --name <game_name> [--template topdown|platformer|fps3d|racing3d] [--style <preset>] [--3d]");
        return 1;
    }
    if (!is_safe_identifier(game_name)) {
        print_json_error("Invalid --name identifier (allowed: [A-Za-z0-9_-], max 64 chars)");
        return 1;
    }
    if (!geai::style::is_valid_preset(preset)) {
        print_json_error("Invalid --style preset: " + preset);
        return 1;
    }
    if (tmpl_name.empty()) {
        tmpl_name = mode_3d ? "fps3d" : "topdown";
    }
    if (!geai::templates::is_valid_template(tmpl_name)) {
        print_json_error("Invalid --template: " + tmpl_name + " (valid: topdown, platformer, fps3d, racing3d)");
        return 1;
    }

    const fs::path root(game_dir);
    std::error_code ec;
    fs::create_directories(root / "manifests", ec);
    fs::create_directories(root / "systems", ec);
    fs::create_directories(root / "assets", ec);
    if (ec) {
        print_json_error("Failed to create game directories: " + ec.message());
        return 1;
    }

    const std::string ident = geai::templates::detail::sanitize_ident(game_name);
    const fs::path style_path = root / "style.json";
    const fs::path state_path = root / (ident + "_state.hpp");
    const fs::path module_path = root / (ident + "_module.cpp");
    const fs::path manifest_path = root / "manifests" / "core_loop.manifest.json";
    const fs::path scenario_path = root / "smoke.scenario.json";
    const fs::path cmake_path = root / "CMakeLists.txt";
    const fs::path input_map_path = root / "input_map.json";
    const std::string module_rel = normalize_slashes(module_path.string());

    const geai::templates::GenreTemplate genre = geai::templates::parse_template_name(tmpl_name);
    const geai::templates::GeneratedGameFiles gen =
        geai::templates::generate_game_template(game_name, genre, preset, module_rel);

    std::string io_err;
    if (!write_text_file_exclusive(style_path, gen.style_json, io_err) ||
        !write_text_file_exclusive(state_path, gen.state_hpp, io_err) ||
        !write_text_file_exclusive(module_path, gen.module_cpp, io_err) ||
        !write_text_file_exclusive(manifest_path, gen.manifest_json, io_err) ||
        !write_text_file_exclusive(scenario_path, gen.scenario_json, io_err) ||
        !write_text_file_exclusive(cmake_path, gen.cmake_lists, io_err) ||
        !write_text_file_exclusive(input_map_path, gen.input_map_json, io_err)) {
        print_json_error(io_err);
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"new-game\""
              << ",\"name\":\"" << json_escape(game_name) << "\""
              << ",\"template\":\"" << json_escape(tmpl_name) << "\""
              << ",\"style_preset\":\"" << json_escape(preset) << "\""
              << ",\"style_file\":\"" << json_escape(normalize_slashes(style_path.string())) << "\""
              << ",\"module\":\"" << json_escape(module_rel) << "\""
              << ",\"manifest\":\"" << json_escape(normalize_slashes(manifest_path.string())) << "\""
              << ",\"scenario\":\"" << json_escape(normalize_slashes(scenario_path.string())) << "\""
              << ",\"cmake\":\"" << json_escape(normalize_slashes(cmake_path.string())) << "\""
              << ",\"input_map\":\"" << json_escape(normalize_slashes(input_map_path.string())) << "\"}\n";
    return 0;
}

// ============================================================================
// Command: build-game (Standalone CMake Build Wrapper for Scaffolded Games)
// ============================================================================

int cmd_build_game(int argc, char** argv) {
    std::string game_dir;
    std::string config = "Debug";
    std::string engine_include;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config = argv[++i];
        } else if (arg == "--engine-include" && i + 1 < argc) {
            engine_include = argv[++i];
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (game_dir.empty()) {
            game_dir = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (game_dir.empty()) {
        print_json_error("Usage: geai_agent build-game <game_dir> [--config Debug|Release] [--engine-include <path>]");
        return 1;
    }
    if (config != "Debug" && config != "Release") {
        print_json_error("Invalid --config value (expected Debug or Release): " + config);
        return 1;
    }

    auto strip_trailing_seps = [](std::string& p) {
        while (p.size() > 1u && (p.back() == '/' || p.back() == '\\')) {
            if (p.size() == 3u && p[1] == ':') break;
            p.pop_back();
        }
    };
    auto has_shell_meta = [](std::string_view s) {
        for (char c : s) {
            if (c == '"' || c == '&' || c == '|' || c == ';' || c == '`' ||
                c == '$' || c == '^' || c == '%' || c == '<' || c == '>' ||
                c == '\n' || c == '\r') {
                return true;
            }
        }
        return false;
    };

    strip_trailing_seps(game_dir);
    strip_trailing_seps(engine_include);

    if (has_shell_meta(game_dir)) {
        print_json_error("Invalid characters in game directory path: " + game_dir);
        return 1;
    }
    if (has_shell_meta(engine_include)) {
        print_json_error("Invalid characters in --engine-include path: " + engine_include);
        return 1;
    }

    std::error_code ec;
    const fs::path root = fs::path(game_dir);
    const fs::path cmake_file = root / "CMakeLists.txt";
    if (!fs::exists(cmake_file, ec) || !fs::is_regular_file(cmake_file, ec)) {
        print_json_error("Missing CMakeLists.txt in game directory: " + normalize_slashes(cmake_file.string()));
        return 1;
    }

    if (engine_include.empty()) {
        const fs::path candidates[] = {
            fs::path("engine") / "include",
            fs::path("..") / "engine" / "include",
            fs::path("..") / ".." / "engine" / "include"
        };
        for (const fs::path& cand : candidates) {
            ec.clear();
            if (fs::exists(cand / "geai" / "module_api.h", ec)) {
                ec.clear();
                engine_include = fs::weakly_canonical(cand, ec).generic_string();
                if (engine_include.empty()) {
                    engine_include = cand.generic_string();
                }
                break;
            }
        }
    }
    if (engine_include.empty()) {
        print_json_error("Could not auto-detect engine/include; pass --engine-include <path>");
        return 1;
    }
    strip_trailing_seps(engine_include);
    if (has_shell_meta(engine_include)) {
        print_json_error("Invalid characters in resolved engine include path: " + engine_include);
        return 1;
    }

    const std::string root_gen = root.generic_string();
    const fs::path build_dir = root / "build";
    const std::string build_gen = build_dir.generic_string();
    const std::string inc_gen = fs::path(engine_include).generic_string();
    const auto t0 = std::chrono::steady_clock::now();

    const std::string cfg_cmd = "cmake -S \"" + root_gen + "\" -B \"" + build_gen +
                                "\" -DGEAI_ENGINE_INCLUDE=\"" + inc_gen + "\" 1>&2";
    int rc = std::system(cfg_cmd.c_str());
    if (rc == 0) {
        const std::string bld_cmd = "cmake --build \"" + build_gen + "\" --config " + config + " 1>&2";
        rc = std::system(bld_cmd.c_str());
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::string dll_path;
    ec.clear();
    if (rc == 0 && fs::exists(build_dir, ec)) {
        const fs::path cfg_dir = build_dir / config;
        ec.clear();
        const fs::path scan_dir = fs::exists(cfg_dir, ec) ? cfg_dir : build_dir;
        const std::string expected_stem = geai::templates::detail::sanitize_ident(root.filename().string());
        std::vector<fs::path> found_dlls;
        ec.clear();
        for (const auto& entry : fs::directory_iterator(scan_dir, ec)) {
            if (ec) break;
            std::error_code file_ec;
            if (!entry.is_regular_file(file_ec)) continue;
            const std::string ext = entry.path().extension().string();
            if (ext == ".dll" || ext == ".so" || ext == ".dylib") {
                found_dlls.push_back(entry.path());
            }
        }
        std::sort(found_dlls.begin(), found_dlls.end());
        for (const fs::path& p : found_dlls) {
            const std::string stem = p.stem().string();
            if (stem == expected_stem || stem == ("lib" + expected_stem)) {
                dll_path = normalize_slashes(p.string());
                break;
            }
        }
        if (dll_path.empty() && !found_dlls.empty()) {
            dll_path = normalize_slashes(found_dlls.front().string());
        }
    }

    const bool ok = (rc == 0);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"game_dir\":\"" << json_escape(normalize_slashes(root.string())) << "\""
              << ",\"config\":\"" << json_escape(config) << "\""
              << ",\"build_dir\":\"" << json_escape(normalize_slashes(build_dir.string())) << "\""
              << ",\"dll\":\"" << json_escape(dll_path) << "\""
              << ",\"elapsed_ms\":" << format_double(elapsed_ms) << "}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Command 21: asset-cook (Auto Background Removal, Crop & Resize Pipeline)
// ============================================================================

int cmd_asset_cook(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: geai_agent asset-cook <in.png> <out.png> [--tolerance N] [--no-remove-bg] [--no-crop] [--width W] [--height H] [--pixel-art]");
        return 1;
    }
    const std::string in_path = argv[2];
    const std::string out_path = argv[3];
    geai::cook::CookOptions opts{};

    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--tolerance" && i + 1 < argc) {
            u32 tol = 28u;
            if (!parse_u32_arg(argv[++i], tol) || tol > 255u) {
                print_json_error("Invalid --tolerance (0..255)");
                return 1;
            }
            opts.bg_tolerance = static_cast<u8>(tol);
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.target_w) || opts.target_w > 4096u) {
                print_json_error("Invalid --width (0..4096)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.target_h) || opts.target_h > 4096u) {
                print_json_error("Invalid --height (0..4096)");
                return 1;
            }
        } else if (arg == "--no-remove-bg") {
            opts.remove_bg = false;
        } else if (arg == "--no-crop") {
            opts.auto_crop = false;
        } else if (arg == "--pixel-art") {
            opts.pixel_art = true;
        } else {
            print_json_error("Unknown argument: " + std::string(arg));
            return 1;
        }
    }

    geai::platform::Picture src{};
    if (!geai::platform::load_picture(in_path, src)) {
        print_json_error("Failed to load input image: " + in_path);
        return 1;
    }

    geai::platform::Picture dst{};
    const geai::cook::CookReport rep = geai::cook::cook_picture(src, opts, dst);
    if (dst.width == 0u || dst.height == 0u) {
        print_json_error("Cooked image is empty");
        return 1;
    }

    const fs::path dst_path(out_path);
    std::error_code ec;
    if (dst_path.has_parent_path()) {
        fs::create_directories(dst_path.parent_path(), ec);
    }

    if (dst.rgba.size() < static_cast<usize>(dst.width) * static_cast<usize>(dst.height) * 4u ||
        !geai::observer::write_png_rgba(out_path.c_str(), dst.rgba.data(), dst.width, dst.height)) {
        print_json_error("Failed to write cooked PNG: " + out_path);
        return 1;
    }

    std::cout << "{\"ok\":true,\"command\":\"asset-cook\""
              << ",\"src_w\":" << rep.src_w << ",\"src_h\":" << rep.src_h
              << ",\"out_w\":" << rep.out_w << ",\"out_h\":" << rep.out_h
              << ",\"bg_pixels_removed\":" << rep.bg_pixels_removed
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}


// Command 17: asset-verify (Central Asset Manifest & Integrity Gate)
// ============================================================================

int cmd_asset_verify(int argc, char** argv) {
    std::string manifest_path;
    std::string repo_root = ".";
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else if (manifest_path.empty()) {
            manifest_path = std::string(arg);
        } else {
            print_json_error("Unexpected argument: " + std::string(arg));
            return 1;
        }
    }
    if (manifest_path.empty()) {
        print_json_error("Usage: geai_agent asset-verify <assets.manifest.json> [--repo-root <dir>]");
        return 1;
    }
    std::string text, io_err;
    if (!read_text_file(manifest_path, text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::assets::AssetVerifyReport rep{};
    const bool ok = geai::assets::verify_asset_manifest_json(text, fs::path(repo_root), rep);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"asset-verify\""
              << ",\"assets_checked\":" << rep.assets_checked
              << ",\"errors\":[";
    for (usize i = 0u; i < rep.errors.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.errors[i]) << '"';
    }
    std::cout << "]}\n";
    return ok ? 0 : 1;
}


// ============================================================================
// Command: package (Bundle DLL, host runner, assets.gpak, and play.bat)
// ============================================================================

int cmd_package(int argc, char** argv) {
    // Usage: geai_agent package <dll_path> --out <dir> [--assets <dir>] [--name <game_name>]
    if (argc < 4) {
        print_json_error("Usage: geai_agent package <dll_path> --out <dir> [--assets <dir>] [--name <game_name>]");
        return 1;
    }
    const std::filesystem::path dll_path = argv[2];
    std::filesystem::path out_dir;
    std::filesystem::path assets_dir;
    std::string game_name = dll_path.stem().string();
    for (int i = 3; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (a == "--assets" && i + 1 < argc) {
            assets_dir = argv[++i];
        } else if (a == "--name" && i + 1 < argc) {
            game_name = argv[++i];
        } else {
            print_json_error("Unknown or incomplete flag for package: " + std::string(a));
            return 1;
        }
    }
    if (out_dir.empty() || !std::filesystem::exists(dll_path)) {
        print_json_error("Missing --out <dir> or DLL does not exist.");
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        print_json_error("Failed to create output directory: " + ec.message());
        return 1;
    }
    const std::filesystem::path dst_dll = out_dir / dll_path.filename();
    std::filesystem::copy_file(dll_path, dst_dll, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        print_json_error("Failed to copy DLL: " + ec.message());
        return 1;
    }
    // Resolve host runner executable reliably (GetModuleFileNameA on Windows, fallback argv[0])
    std::filesystem::path exe_path = argv[0];
#if defined(_WIN32)
    char mod_buf[MAX_PATH]{};
    const DWORD mod_len = GetModuleFileNameA(nullptr, mod_buf, MAX_PATH);
    if (mod_len > 0u && mod_len < MAX_PATH) {
        exe_path = std::string(mod_buf, mod_len);
    }
#endif
    std::string runner_name = "geai_agent.exe";
    if (std::filesystem::exists(exe_path)) {
        runner_name = exe_path.filename().string();
        ec.clear();
        std::filesystem::copy_file(exe_path, out_dir / exe_path.filename(),
                                   std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
            print_json_error("Failed to copy host runner: " + ec.message());
            return 1;
        }
    }
    // Pack assets into assets.gpak if --assets provided
    size_t packed_entries = 0u;
    if (!assets_dir.empty()) {
        std::error_code assets_ec;
        if (!std::filesystem::exists(assets_dir, assets_ec) || assets_ec ||
            !std::filesystem::is_directory(assets_dir, assets_ec) || assets_ec) {
            print_json_error("Assets directory does not exist: " + assets_dir.generic_string());
            return 1;
        }
        geai::pak::PakWriter writer;
        std::string pak_err;
        if (!writer.add_directory(assets_dir.string(), "assets", pak_err) ||
            !writer.write_to_file((out_dir / "assets.gpak").string(), pak_err)) {
            print_json_error("Failed to pack assets.gpak: " + pak_err);
            return 1;
        }
        packed_entries = writer.entry_count();
    }
    std::filesystem::create_directories(out_dir / "saves", ec);
    if (ec) {
        print_json_error("Failed to create saves directory: " + ec.message());
        return 1;
    }
    // Write one-click play.bat launcher
    {
        std::ofstream bat(out_dir / "play.bat", std::ios::binary | std::ios::trunc);
        bat << "@echo off\r\n"
            << "cd /d \"%~dp0\"\r\n"
            << "\"" << runner_name << "\" module-run \"" << dll_path.filename().string() << "\" --window\r\n";
        bat.flush();
        if (!bat.good()) {
            print_json_error("Failed to write play.bat");
            return 1;
        }
    }
    // Write zero-console Windows VBScript launcher
    auto vbs_escape = [](std::string_view s, std::string& out) -> bool {
        out.clear();
        out.reserve(s.size() + 8u);
        for (char c : s) {
            if (c == '\r' || c == '\n') {
                return false;
            }
            if (c == '"') {
                out += "\"\"";
            } else {
                out.push_back(c);
            }
        }
        return true;
    };
    const std::string dll_filename = dll_path.filename().string();
    std::string vbs_dll;
    std::string vbs_runner;
    if (!vbs_escape(dll_filename, vbs_dll) || !vbs_escape(runner_name, vbs_runner)) {
        print_json_error("Invalid control character in DLL or runner filename for play_silent.vbs");
        return 1;
    }
    const std::filesystem::path silent_launcher_path = out_dir / "play_silent.vbs";
    {
        std::ofstream vbs(silent_launcher_path, std::ios::binary | std::ios::trunc);
        vbs << "Dim sh, dll\r\n"
            << "Set sh = CreateObject(\"WScript.Shell\")\r\n"
            << "sh.CurrentDirectory = CreateObject(\"Scripting.FileSystemObject\").GetParentFolderName(WScript.ScriptFullName)\r\n"
            << "dll = \"" << vbs_dll << "\"\r\n"
            << "sh.Run \"\"\"" << vbs_runner << "\"\" module-run \"\"\" & dll & \"\"\" --window\", 0, False\r\n";
        vbs.flush();
        if (!vbs.good()) {
            print_json_error("Failed to write play_silent.vbs");
            return 1;
        }
    }
    std::cout << "{\"ok\":true,\"game\":\"" << json_escape(game_name)
              << "\",\"out_dir\":\"" << json_escape(out_dir.generic_string())
              << "\",\"dll\":\"" << json_escape(dll_path.filename().string())
              << "\",\"silent_launcher\":\"" << json_escape(silent_launcher_path.generic_string())
              << "\",\"pak_entries\":" << packed_entries << "}\n";
    return 0;
}

// ============================================================================
// Command: asset-cook-3d (Inspect .glb, extract embedded images, write model.asset.json)
// ============================================================================

int cmd_asset_cook_3d(int argc, char** argv) {
    if (argc < 5) {
        print_json_error("Usage: geai_agent asset-cook-3d <in.glb> --out <dir>");
        return 1;
    }
    const std::filesystem::path in_path = argv[2];
    std::filesystem::path out_dir;
    for (int i = 3; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else {
            print_json_error("Unknown or incomplete flag for asset-cook-3d: " + std::string(a));
            return 1;
        }
    }
    if (out_dir.empty() || !std::filesystem::exists(in_path)) {
        print_json_error("Missing --out <dir> or input .glb does not exist.");
        return 1;
    }
    geai::gltf::GltfScene scene{};
    std::string err;
    if (!geai::gltf::load_glb_scene_file(in_path.string(), scene, err)) {
        print_json_error("Failed to parse .glb: " + err);
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        print_json_error("Failed to create output dir: " + ec.message());
        return 1;
    }
    u32 extracted_images = 0u;
    for (usize i = 0u; i < scene.images.size(); ++i) {
        const auto& img = scene.images[i];
        if (img.bytes.empty()) continue;
        const std::string ext = (img.mime_type.find("jpeg") != std::string::npos || img.mime_type.find("jpg") != std::string::npos) ? ".jpg" : ".png";
        const std::filesystem::path img_out = out_dir / ("tex_" + std::to_string(i) + ext);
        std::ofstream f(img_out, std::ios::binary | std::ios::trunc);
        if (!f) {
            print_json_error("Failed to open extracted image for writing: " + img_out.string());
            return 1;
        }
        f.write(reinterpret_cast<const char*>(img.bytes.data()), static_cast<std::streamsize>(img.bytes.size()));
        f.flush();
        if (!f.good()) {
            print_json_error("Failed to write extracted image: " + img_out.string());
            return 1;
        }
        ++extracted_images;
    }
    auto safe_f32 = [](f32 v) noexcept -> f32 { return std::isfinite(v) ? v : 0.0f; };
    const std::filesystem::path manifest_path = out_dir / "model.asset.json";
    {
        std::ofstream mf(manifest_path, std::ios::binary | std::ios::trunc);
        mf << "{\n"
           << "  \"source\": \"" << json_escape(in_path.filename().string()) << "\",\n"
           << "  \"vertices\": " << scene.verts.size() << ",\n"
           << "  \"triangles\": " << (scene.indices.size() / 3u) << ",\n"
           << "  \"materials\": " << scene.materials.size() << ",\n"
           << "  \"embedded_images\": " << extracted_images << ",\n"
           << "  \"skins\": " << scene.skins.size() << ",\n"
           << "  \"animations\": " << scene.animations.size() << ",\n"
           << "  \"bounds_min\": [" << safe_f32(scene.bounds_min.x) << ", "
           << safe_f32(scene.bounds_min.y) << ", " << safe_f32(scene.bounds_min.z) << "],\n"
           << "  \"bounds_max\": [" << safe_f32(scene.bounds_max.x) << ", "
           << safe_f32(scene.bounds_max.y) << ", " << safe_f32(scene.bounds_max.z) << "]\n"
           << "}\n";
        mf.flush();
        if (!mf.good()) {
            print_json_error("Failed to write model.asset.json: " + manifest_path.string());
            return 1;
        }
    }
    std::cout << "{\"ok\":true,\"command\":\"asset-cook-3d\""
              << ",\"vertices\":" << scene.verts.size()
              << ",\"triangles\":" << (scene.indices.size() / 3u)
              << ",\"materials\":" << scene.materials.size()
              << ",\"images\":" << extracted_images
              << ",\"skins\":" << scene.skins.size()
              << ",\"animations\":" << scene.animations.size()
              << ",\"manifest\":\"" << json_escape(manifest_path.generic_string()) << "\"}\n";
    return 0;
}

// ============================================================================
// Procedural 3D Mesh (.glb) & SFX (.wav) Helpers
// ============================================================================

namespace {

struct RgbColor {
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
};

RgbColor shade_rgb(RgbColor c, f32 factor) noexcept {
    return RgbColor{
        std::clamp(c.r * factor, 0.0f, 1.0f),
        std::clamp(c.g * factor, 0.0f, 1.0f),
        std::clamp(c.b * factor, 0.0f, 1.0f),
    };
}

bool parse_hex_color(std::string_view text, RgbColor& out) noexcept {
    if (!text.empty() && text[0] == '#') {
        text.remove_prefix(1u);
    }
    if (text.size() != 6u) {
        return false;
    }
    auto hex_nibble = [](char c, u32& val) noexcept -> bool {
        if (c >= '0' && c <= '9') {
            val = static_cast<u32>(c - '0');
            return true;
        }
        if (c >= 'a' && c <= 'f') {
            val = static_cast<u32>(10 + (c - 'a'));
            return true;
        }
        if (c >= 'A' && c <= 'F') {
            val = static_cast<u32>(10 + (c - 'A'));
            return true;
        }
        return false;
    };
    u32 nib[6]{};
    for (usize i = 0u; i < 6u; ++i) {
        if (!hex_nibble(text[i], nib[i])) {
            return false;
        }
    }
    out.r = static_cast<f32>((nib[0] << 4u) | nib[1]) / 255.0f;
    out.g = static_cast<f32>((nib[2] << 4u) | nib[3]) / 255.0f;
    out.b = static_cast<f32>((nib[4] << 4u) | nib[5]) / 255.0f;
    return true;
}

void append_transformed_mesh(std::vector<geai::gpu::MeshVertex3D>& dst_v,
                             std::vector<u32>& dst_i,
                             const std::vector<geai::gpu::MeshVertex3D>& src_v,
                             const std::vector<u32>& src_i,
                             f32 tx, f32 ty, f32 tz,
                             f32 sx, f32 sy, f32 sz,
                             f32 rx, f32 ry, f32 rz) {
    const f32 cx = std::cos(rx), sx_r = std::sin(rx);
    const f32 cy = std::cos(ry), sy_r = std::sin(ry);
    const f32 cz = std::cos(rz), sz_r = std::sin(rz);

    auto rotate_xyz = [&](f32 x, f32 y, f32 z, f32& ox, f32& oy, f32& oz) noexcept {
        // Rotate X
        const f32 y1 = y * cx - z * sx_r;
        const f32 z1 = y * sx_r + z * cx;
        // Rotate Y
        const f32 x2 = x * cy + z1 * sy_r;
        const f32 z2 = -x * sy_r + z1 * cy;
        // Rotate Z
        ox = x2 * cz - y1 * sz_r;
        oy = x2 * sz_r + y1 * cz;
        oz = z2;
    };

    const f32 inv_sx = (std::fabs(sx) > 1e-6f) ? (1.0f / sx) : 1.0f;
    const f32 inv_sy = (std::fabs(sy) > 1e-6f) ? (1.0f / sy) : 1.0f;
    const f32 inv_sz = (std::fabs(sz) > 1e-6f) ? (1.0f / sz) : 1.0f;

    const u32 base_v = static_cast<u32>(dst_v.size());
    dst_v.reserve(dst_v.size() + src_v.size());
    for (const auto& sv : src_v) {
        geai::gpu::MeshVertex3D v = sv;
        f32 px = 0.0f, py = 0.0f, pz = 0.0f;
        rotate_xyz(sv.px * sx, sv.py * sy, sv.pz * sz, px, py, pz);
        v.px = px + tx;
        v.py = py + ty;
        v.pz = pz + tz;

        f32 nx = 0.0f, ny = 0.0f, nz = 0.0f;
        rotate_xyz(sv.nx * inv_sx, sv.ny * inv_sy, sv.nz * inv_sz, nx, ny, nz);
        const f32 nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nlen > 1e-6f) {
            v.nx = nx / nlen;
            v.ny = ny / nlen;
            v.nz = nz / nlen;
        } else {
            v.nx = 0.0f;
            v.ny = 1.0f;
            v.nz = 0.0f;
        }
        dst_v.push_back(v);
    }

    dst_i.reserve(dst_i.size() + src_i.size());
    for (u32 idx : src_i) {
        dst_i.push_back(base_v + idx);
    }
}

void add_box_part(std::vector<geai::gpu::MeshVertex3D>& dst_v,
                  std::vector<u32>& dst_i,
                  f32 tx, f32 ty, f32 tz,
                  f32 sx, f32 sy, f32 sz,
                  f32 rx, f32 ry, f32 rz,
                  RgbColor c) {
    std::vector<geai::gpu::MeshVertex3D> tv;
    std::vector<u32> ti;
    geai::gpu::build_cube_mesh(1.0f, c.r, c.g, c.b, tv, ti);
    append_transformed_mesh(dst_v, dst_i, tv, ti, tx, ty, tz, sx, sy, sz, rx, ry, rz);
}

void add_cyl_part(std::vector<geai::gpu::MeshVertex3D>& dst_v,
                  std::vector<u32>& dst_i,
                  f32 radius, f32 height, u32 segments,
                  f32 tx, f32 ty, f32 tz,
                  f32 rx, f32 ry, f32 rz,
                  RgbColor c) {
    std::vector<geai::gpu::MeshVertex3D> tv;
    std::vector<u32> ti;
    geai::gpu::build_cylinder_mesh(radius, height, segments, c.r, c.g, c.b, tv, ti);
    append_transformed_mesh(dst_v, dst_i, tv, ti, tx, ty, tz, 1.0f, 1.0f, 1.0f, rx, ry, rz);
}

void add_sphere_part(std::vector<geai::gpu::MeshVertex3D>& dst_v,
                     std::vector<u32>& dst_i,
                     f32 radius, u32 rings, u32 sectors,
                     f32 tx, f32 ty, f32 tz,
                     f32 sx, f32 sy, f32 sz,
                     RgbColor c) {
    std::vector<geai::gpu::MeshVertex3D> tv;
    std::vector<u32> ti;
    geai::gpu::build_sphere_mesh(radius, rings, sectors, c.r, c.g, c.b, tv, ti);
    append_transformed_mesh(dst_v, dst_i, tv, ti, tx, ty, tz, sx, sy, sz, 0.0f, 0.0f, 0.0f);
}

void add_pyramid_tip(std::vector<geai::gpu::MeshVertex3D>& dst_v,
                     std::vector<u32>& dst_i,
                     f32 base_y, f32 half_w, f32 half_d, f32 tip_h,
                     RgbColor c) {
    const u32 base_v = static_cast<u32>(dst_v.size());
    auto make_v = [&](f32 x, f32 y, f32 z, f32 u, f32 v) {
        geai::gpu::MeshVertex3D mv{};
        mv.px = x; mv.py = y; mv.pz = z;
        mv.nx = 0.0f; mv.ny = 1.0f; mv.nz = 0.0f;
        mv.r = c.r; mv.g = c.g; mv.b = c.b; mv.a = 1.0f;
        mv.u = u; mv.v = v;
        return mv;
    };
    const geai::gpu::MeshVertex3D corners[5] = {
        make_v(-half_w, base_y, -half_d, 0.0f, 0.0f),
        make_v( half_w, base_y, -half_d, 1.0f, 0.0f),
        make_v( half_w, base_y,  half_d, 1.0f, 1.0f),
        make_v(-half_w, base_y,  half_d, 0.0f, 1.0f),
        make_v( 0.0f,   base_y + tip_h, 0.0f, 0.5f, 0.5f),
    };
    const u32 faces[4][3] = {
        {0u, 1u, 4u},
        {1u, 2u, 4u},
        {2u, 3u, 4u},
        {3u, 0u, 4u},
    };
    for (const auto& f : faces) {
        const auto& v0 = corners[f[0]];
        const auto& v1 = corners[f[1]];
        const auto& v2 = corners[f[2]];
        const f32 e1x = v1.px - v0.px, e1y = v1.py - v0.py, e1z = v1.pz - v0.pz;
        const f32 e2x = v2.px - v0.px, e2y = v2.py - v0.py, e2z = v2.pz - v0.pz;
        f32 nx = e1y * e2z - e1z * e2y;
        f32 ny = e1z * e2x - e1x * e2z;
        f32 nz = e1x * e2y - e1y * e2x;
        const f32 len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-6f) {
            nx /= len; ny /= len; nz /= len;
        }
        geai::gpu::MeshVertex3D a = v0, b = v1, d = v2;
        a.nx = b.nx = d.nx = nx;
        a.ny = b.ny = d.ny = ny;
        a.nz = b.nz = d.nz = nz;
        const u32 idx = static_cast<u32>(dst_v.size());
        dst_v.push_back(a);
        dst_v.push_back(b);
        dst_v.push_back(d);
        dst_i.push_back(idx + 0u);
        dst_i.push_back(idx + 1u);
        dst_i.push_back(idx + 2u);
    }
    (void)base_v;
}

bool build_procedural_mesh_3d(std::string_view kind,
                              bool has_color,
                              RgbColor override_color,
                              f32 scale,
                              std::vector<geai::gpu::MeshVertex3D>& out_v,
                              std::vector<u32>& out_i,
                              f32& default_metallic,
                              f32& default_roughness) {
    out_v.clear();
    out_i.clear();
    constexpr f32 kPi = 3.14159265358979323846f;

    if (kind == "pillar") {
        default_metallic = 0.08f;
        default_roughness = 0.72f;
        const RgbColor stone = has_color ? override_color : RgbColor{0.78f, 0.76f, 0.71f};
        const RgbColor trim = shade_rgb(stone, 0.86f);
        const RgbColor flute = shade_rgb(stone, 0.94f);
        // Base plinth + stepped collar
        add_box_part(out_v, out_i, 0.0f, 0.12f, 0.0f, 1.12f, 0.24f, 1.12f, 0.0f, 0.0f, 0.0f, trim);
        add_box_part(out_v, out_i, 0.0f, 0.31f, 0.0f, 0.90f, 0.14f, 0.90f, 0.0f, 0.0f, 0.0f, stone);
        add_cyl_part(out_v, out_i, 0.40f, 0.14f, 16u, 0.0f, 0.45f, 0.0f, 0.0f, 0.0f, 0.0f, trim);
        // Fluted shaft
        add_cyl_part(out_v, out_i, 0.31f, 2.10f, 16u, 0.0f, 1.57f, 0.0f, 0.0f, 0.0f, 0.0f, stone);
        for (u32 k = 0u; k < 8u; ++k) {
            const f32 ang = (static_cast<f32>(k) / 8.0f) * 2.0f * kPi;
            add_cyl_part(out_v, out_i, 0.055f, 2.04f, 8u,
                         std::cos(ang) * 0.30f, 1.57f, std::sin(ang) * 0.30f,
                         0.0f, 0.0f, 0.0f, flute);
        }
        // Capital
        add_cyl_part(out_v, out_i, 0.39f, 0.14f, 16u, 0.0f, 2.69f, 0.0f, 0.0f, 0.0f, 0.0f, trim);
        add_cyl_part(out_v, out_i, 0.46f, 0.16f, 16u, 0.0f, 2.84f, 0.0f, 0.0f, 0.0f, 0.0f, stone);
        add_box_part(out_v, out_i, 0.0f, 3.02f, 0.0f, 1.14f, 0.20f, 1.14f, 0.0f, 0.0f, 0.0f, trim);
    } else if (kind == "crate") {
        default_metallic = 0.08f;
        default_roughness = 0.78f;
        const RgbColor wood = has_color ? override_color : RgbColor{0.62f, 0.43f, 0.24f};
        const RgbColor inner = shade_rgb(wood, 0.76f);
        const RgbColor brace = shade_rgb(wood, 0.88f);
        // Inner recessed body
        add_box_part(out_v, out_i, 0.0f, 0.50f, 0.0f, 0.86f, 0.86f, 0.86f, 0.0f, 0.0f, 0.0f, inner);
        // 4 vertical corner posts
        for (f32 sx : {-0.43f, 0.43f}) {
            for (f32 sz : {-0.43f, 0.43f}) {
                add_box_part(out_v, out_i, sx, 0.50f, sz, 0.14f, 1.00f, 0.14f, 0.0f, 0.0f, 0.0f, wood);
            }
        }
        // 8 horizontal edge rails (top & bottom)
        for (f32 sy : {0.07f, 0.93f}) {
            for (f32 sz : {-0.43f, 0.43f}) {
                add_box_part(out_v, out_i, 0.0f, sy, sz, 0.86f, 0.14f, 0.14f, 0.0f, 0.0f, 0.0f, wood);
            }
            for (f32 sx : {-0.43f, 0.43f}) {
                add_box_part(out_v, out_i, sx, sy, 0.0f, 0.14f, 0.14f, 0.86f, 0.0f, 0.0f, 0.0f, wood);
            }
        }
        // Diagonal cross-braces on front and back
        add_box_part(out_v, out_i, 0.0f, 0.50f,  0.44f, 1.02f, 0.10f, 0.06f, 0.0f, 0.0f,  0.785398f, brace);
        add_box_part(out_v, out_i, 0.0f, 0.50f, -0.44f, 1.02f, 0.10f, 0.06f, 0.0f, 0.0f, -0.785398f, brace);
    } else if (kind == "tree") {
        default_metallic = 0.02f;
        default_roughness = 0.86f;
        const RgbColor foliage = has_color ? override_color : RgbColor{0.20f, 0.56f, 0.24f};
        const RgbColor bark{0.42f, 0.27f, 0.15f};
        const RgbColor bark_dark = shade_rgb(bark, 0.80f);
        // Root flare + main trunk + 2 branches
        add_cyl_part(out_v, out_i, 0.30f, 0.42f, 10u, 0.0f, 0.21f, 0.0f, 0.0f, 0.0f, 0.0f, bark_dark);
        add_cyl_part(out_v, out_i, 0.20f, 1.85f, 12u, 0.0f, 1.12f, 0.0f, 0.0f, 0.0f, 0.0f, bark);
        add_cyl_part(out_v, out_i, 0.09f, 0.85f, 8u, -0.32f, 1.88f, 0.10f, 0.0f, 0.0f,  0.55f, bark);
        add_cyl_part(out_v, out_i, 0.09f, 0.80f, 8u,  0.30f, 1.95f, -0.10f, 0.0f, 0.0f, -0.52f, bark);
        // Layered canopy spheres
        add_sphere_part(out_v, out_i, 1.02f, 10u, 14u,  0.00f, 2.48f,  0.00f, 1.12f, 0.86f, 1.12f, foliage);
        add_sphere_part(out_v, out_i, 0.82f, 10u, 14u,  0.00f, 3.18f,  0.00f, 1.00f, 0.90f, 1.00f, shade_rgb(foliage, 1.12f));
        add_sphere_part(out_v, out_i, 0.72f,  8u, 12u, -0.66f, 2.58f,  0.34f, 1.05f, 0.88f, 1.00f, shade_rgb(foliage, 0.90f));
        add_sphere_part(out_v, out_i, 0.68f,  8u, 12u,  0.64f, 2.66f, -0.32f, 1.00f, 0.88f, 1.05f, shade_rgb(foliage, 0.96f));
    } else if (kind == "rock") {
        default_metallic = 0.05f;
        default_roughness = 0.90f;
        const RgbColor rock_col = has_color ? override_color : RgbColor{0.48f, 0.47f, 0.45f};
        auto add_boulder = [&](f32 radius, f32 tx, f32 ty, f32 tz, f32 phase, RgbColor c) {
            std::vector<geai::gpu::MeshVertex3D> tv;
            std::vector<u32> ti;
            geai::gpu::build_sphere_mesh(radius, 8u, 10u, c.r, c.g, c.b, tv, ti);
            for (auto& v : tv) {
                const f32 disp = 1.0f
                    + 0.17f * std::sin(v.px * 3.7f + v.pz * 2.3f + phase)
                    + 0.13f * std::cos(v.py * 4.5f - v.px * 2.9f + phase * 1.7f)
                    + 0.09f * std::sin(v.pz * 5.3f + v.py * 3.1f - phase);
                v.px *= disp * 1.12f;
                v.py *= disp * 0.82f;
                v.pz *= disp * 1.04f;
                if (v.py < -radius * 0.50f) {
                    v.py = -radius * 0.50f;
                }
            }
            geai::gltf::detail::compute_normals(tv, ti);
            append_transformed_mesh(out_v, out_i, tv, ti, tx, ty, tz, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f);
        };
        add_boulder(0.85f, 0.0f, 0.43f, 0.0f, 0.5f, rock_col);
        add_boulder(0.46f, 0.68f, 0.23f, 0.36f, 2.4f, shade_rgb(rock_col, 0.86f));
    } else if (kind == "building") {
        default_metallic = 0.18f;
        default_roughness = 0.65f;
        const RgbColor wall = has_color ? override_color : RgbColor{0.66f, 0.69f, 0.74f};
        const RgbColor ledge = shade_rgb(wall, 0.78f);
        const RgbColor roof = shade_rgb(wall, 0.62f);
        const RgbColor glass{0.16f, 0.28f, 0.42f};
        // Foundation plinth + main tower
        add_box_part(out_v, out_i, 0.0f, 0.18f, 0.0f, 2.80f, 0.36f, 2.80f, 0.0f, 0.0f, 0.0f, ledge);
        add_box_part(out_v, out_i, 0.0f, 2.46f, 0.0f, 2.40f, 4.20f, 2.40f, 0.0f, 0.0f, 0.0f, wall);
        // Floor ledges & cornice
        add_box_part(out_v, out_i, 0.0f, 1.65f, 0.0f, 2.62f, 0.14f, 2.62f, 0.0f, 0.0f, 0.0f, ledge);
        add_box_part(out_v, out_i, 0.0f, 3.05f, 0.0f, 2.62f, 0.14f, 2.62f, 0.0f, 0.0f, 0.0f, ledge);
        add_box_part(out_v, out_i, 0.0f, 4.62f, 0.0f, 2.72f, 0.22f, 2.72f, 0.0f, 0.0f, 0.0f, ledge);
        // Roof cap + rooftop mechanical room + mast
        add_box_part(out_v, out_i, 0.0f, 4.86f, 0.0f, 2.10f, 0.26f, 2.10f, 0.0f, 0.0f, 0.0f, roof);
        add_box_part(out_v, out_i, 0.35f, 5.24f, -0.25f, 0.84f, 0.50f, 0.84f, 0.0f, 0.0f, 0.0f, ledge);
        add_cyl_part(out_v, out_i, 0.04f, 0.85f, 8u, -0.45f, 5.40f, 0.35f, 0.0f, 0.0f, 0.0f, roof);
        // Window strip bands on all 4 facades
        for (f32 wy : {1.05f, 2.35f, 3.75f}) {
            add_box_part(out_v, out_i, 0.0f, wy,  1.21f, 1.90f, 0.42f, 0.04f, 0.0f, 0.0f, 0.0f, glass);
            add_box_part(out_v, out_i, 0.0f, wy, -1.21f, 1.90f, 0.42f, 0.04f, 0.0f, 0.0f, 0.0f, glass);
            add_box_part(out_v, out_i,  1.21f, wy, 0.0f, 0.04f, 0.42f, 1.90f, 0.0f, 0.0f, 0.0f, glass);
            add_box_part(out_v, out_i, -1.21f, wy, 0.0f, 0.04f, 0.42f, 1.90f, 0.0f, 0.0f, 0.0f, glass);
        }
    } else if (kind == "vehicle") {
        default_metallic = 0.52f;
        default_roughness = 0.34f;
        const RgbColor body = has_color ? override_color : RgbColor{0.82f, 0.18f, 0.16f};
        const RgbColor cabin = shade_rgb(body, 0.84f);
        const RgbColor glass{0.18f, 0.26f, 0.36f};
        const RgbColor tire{0.12f, 0.12f, 0.13f};
        const RgbColor rim{0.78f, 0.80f, 0.84f};
        // Chassis + hood + cabin + windshield
        add_box_part(out_v, out_i, 0.0f, 0.56f, 0.0f, 1.56f, 0.48f, 3.20f, 0.0f, 0.0f, 0.0f, body);
        add_box_part(out_v, out_i, 0.0f, 1.04f, -0.18f, 1.36f, 0.48f, 1.56f, 0.0f, 0.0f, 0.0f, cabin);
        add_box_part(out_v, out_i, 0.0f, 1.03f,  0.61f, 1.24f, 0.36f, 0.05f, -0.25f, 0.0f, 0.0f, glass);
        add_box_part(out_v, out_i, 0.0f, 1.03f, -0.96f, 1.24f, 0.34f, 0.05f,  0.22f, 0.0f, 0.0f, glass);
        // Headlights & taillights
        for (f32 lx : {-0.52f, 0.52f}) {
            add_box_part(out_v, out_i, lx, 0.58f,  1.61f, 0.28f, 0.14f, 0.05f, 0.0f, 0.0f, 0.0f, RgbColor{0.98f, 0.95f, 0.72f});
            add_box_part(out_v, out_i, lx, 0.58f, -1.61f, 0.30f, 0.14f, 0.05f, 0.0f, 0.0f, 0.0f, RgbColor{0.95f, 0.14f, 0.12f});
        }
        // 4 wheels + hubcaps (rotated 90 deg around Z so wheel axle is X)
        const f32 half_pi = kPi * 0.5f;
        for (f32 wx : {-0.82f, 0.82f}) {
            for (f32 wz : {-1.02f, 1.02f}) {
                add_cyl_part(out_v, out_i, 0.34f, 0.24f, 16u, wx, 0.34f, wz, 0.0f, 0.0f, half_pi, tire);
                add_cyl_part(out_v, out_i, 0.18f, 0.26f, 12u, wx, 0.34f, wz, 0.0f, 0.0f, half_pi, rim);
            }
        }
    } else if (kind == "sword") {
        default_metallic = 0.85f;
        default_roughness = 0.24f;
        const RgbColor blade = has_color ? override_color : RgbColor{0.82f, 0.86f, 0.92f};
        const RgbColor fuller = shade_rgb(blade, 0.72f);
        const RgbColor guard{0.82f, 0.66f, 0.26f};
        const RgbColor grip{0.36f, 0.20f, 0.12f};
        // Pommel + grip + crossguard
        add_sphere_part(out_v, out_i, 0.075f, 8u, 12u, 0.0f, 0.075f, 0.0f, 1.0f, 1.0f, 1.0f, guard);
        add_cyl_part(out_v, out_i, 0.042f, 0.28f, 12u, 0.0f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, grip);
        add_box_part(out_v, out_i, 0.0f, 0.42f, 0.0f, 0.48f, 0.065f, 0.085f, 0.0f, 0.0f, 0.0f, guard);
        add_sphere_part(out_v, out_i, 0.052f, 8u, 10u, -0.24f, 0.42f, 0.0f, 1.0f, 1.0f, 1.0f, guard);
        add_sphere_part(out_v, out_i, 0.052f, 8u, 10u,  0.24f, 0.42f, 0.0f, 1.0f, 1.0f, 1.0f, guard);
        // Blade + central fuller + pointed tip
        add_box_part(out_v, out_i, 0.0f, 0.98f, 0.0f, 0.11f, 1.06f, 0.028f, 0.0f, 0.0f, 0.0f, blade);
        add_box_part(out_v, out_i, 0.0f, 0.95f, 0.0f, 0.036f, 0.92f, 0.038f, 0.0f, 0.0f, 0.0f, fuller);
        add_pyramid_tip(out_v, out_i, 1.51f, 0.055f, 0.014f, 0.26f, blade);
    } else if (kind == "character") {
        default_metallic = 0.15f;
        default_roughness = 0.58f;
        const RgbColor torso = has_color ? override_color : RgbColor{0.24f, 0.52f, 0.82f};
        const RgbColor limbs = shade_rgb(torso, 0.72f);
        const RgbColor skin{0.88f, 0.72f, 0.58f};
        const RgbColor boots{0.18f, 0.18f, 0.20f};
        const RgbColor visor{0.16f, 0.90f, 0.96f};
        // Feet & legs
        for (f32 sx : {-0.14f, 0.14f}) {
            add_box_part(out_v, out_i, sx, 0.05f, 0.04f, 0.14f, 0.10f, 0.24f, 0.0f, 0.0f, 0.0f, boots);
            add_cyl_part(out_v, out_i, 0.09f, 0.68f, 12u, sx, 0.44f, 0.0f, 0.0f, 0.0f, 0.0f, limbs);
        }
        // Pelvis & torso
        add_box_part(out_v, out_i, 0.0f, 0.84f, 0.0f, 0.42f, 0.16f, 0.24f, 0.0f, 0.0f, 0.0f, limbs);
        add_box_part(out_v, out_i, 0.0f, 1.18f, 0.0f, 0.48f, 0.52f, 0.26f, 0.0f, 0.0f, 0.0f, torso);
        // Shoulders, arms, hands
        add_sphere_part(out_v, out_i, 0.11f, 8u, 10u, -0.32f, 1.37f, 0.0f, 1.0f, 1.0f, 1.0f, torso);
        add_sphere_part(out_v, out_i, 0.11f, 8u, 10u,  0.32f, 1.37f, 0.0f, 1.0f, 1.0f, 1.0f, torso);
        add_cyl_part(out_v, out_i, 0.072f, 0.50f, 10u, -0.36f, 1.10f, 0.0f, 0.0f, 0.0f, -0.12f, limbs);
        add_cyl_part(out_v, out_i, 0.072f, 0.50f, 10u,  0.36f, 1.10f, 0.0f, 0.0f, 0.0f,  0.12f, limbs);
        add_sphere_part(out_v, out_i, 0.072f, 8u, 10u, -0.39f, 0.82f, 0.0f, 1.0f, 1.0f, 1.0f, skin);
        add_sphere_part(out_v, out_i, 0.072f, 8u, 10u,  0.39f, 0.82f, 0.0f, 1.0f, 1.0f, 1.0f, skin);
        // Neck, head, visor
        add_cyl_part(out_v, out_i, 0.068f, 0.10f, 10u, 0.0f, 1.49f, 0.0f, 0.0f, 0.0f, 0.0f, skin);
        add_sphere_part(out_v, out_i, 0.17f, 10u, 14u, 0.0f, 1.66f, 0.0f, 1.0f, 1.0f, 1.0f, skin);
        add_box_part(out_v, out_i, 0.0f, 1.68f, 0.13f, 0.22f, 0.065f, 0.10f, 0.0f, 0.0f, 0.0f, visor);
    } else {
        return false;
    }

    if (std::fabs(scale - 1.0f) > 1e-6f) {
        for (auto& v : out_v) {
            v.px *= scale;
            v.py *= scale;
            v.pz *= scale;
        }
    }
    return true;
}

std::vector<u8> export_pbr_glb_bytes(std::string_view name,
                                     const std::vector<geai::gpu::MeshVertex3D>& vertices,
                                     const std::vector<u32>& indices,
                                     f32 metallic,
                                     f32 roughness) {
    std::vector<u8> bin;
    geai::json::Value buffer_views = geai::json::Value::make_array();
    geai::json::Value accessors = geai::json::Value::make_array();

    auto add_bv = [&](usize offset, usize len, u32 target) -> usize {
        geai::json::Value bv = geai::json::Value::make_object();
        bv.set("buffer", geai::json::Value::make_number(0.0));
        bv.set("byteOffset", geai::json::Value::make_number(static_cast<f64>(offset)));
        bv.set("byteLength", geai::json::Value::make_number(static_cast<f64>(len)));
        if (target != 0u) {
            bv.set("target", geai::json::Value::make_number(static_cast<f64>(target)));
        }
        const usize idx = buffer_views.size();
        buffer_views.push_back(std::move(bv));
        return idx;
    };

    auto add_acc = [&](usize bv_idx, u32 comp_type, usize count, const char* type_str) -> usize {
        geai::json::Value acc = geai::json::Value::make_object();
        acc.set("bufferView", geai::json::Value::make_number(static_cast<f64>(bv_idx)));
        acc.set("componentType", geai::json::Value::make_number(static_cast<f64>(comp_type)));
        acc.set("count", geai::json::Value::make_number(static_cast<f64>(count)));
        acc.set("type", geai::json::Value::make_string(type_str));
        const usize idx = accessors.size();
        accessors.push_back(std::move(acc));
        return idx;
    };

    constexpr u32 kTargetArrayBuffer = 34962u;
    constexpr u32 kTargetElementArrayBuffer = 34963u;

    // 0: POSITION (VEC3 FLOAT) + min/max bounds
    f32 min_p[3] = {
        std::numeric_limits<f32>::max(),
        std::numeric_limits<f32>::max(),
        std::numeric_limits<f32>::max(),
    };
    f32 max_p[3] = {
        std::numeric_limits<f32>::lowest(),
        std::numeric_limits<f32>::lowest(),
        std::numeric_limits<f32>::lowest(),
    };
    const usize pos_off = bin.size();
    for (const auto& v : vertices) {
        geai::gltf::detail::append_f32_le(bin, v.px);
        geai::gltf::detail::append_f32_le(bin, v.py);
        geai::gltf::detail::append_f32_le(bin, v.pz);
        min_p[0] = std::min(min_p[0], v.px);
        min_p[1] = std::min(min_p[1], v.py);
        min_p[2] = std::min(min_p[2], v.pz);
        max_p[0] = std::max(max_p[0], v.px);
        max_p[1] = std::max(max_p[1], v.py);
        max_p[2] = std::max(max_p[2], v.pz);
    }
    const usize pos_bv = add_bv(pos_off, bin.size() - pos_off, kTargetArrayBuffer);
    const usize pos_acc = add_acc(pos_bv, geai::gltf::kComponentFloat, vertices.size(), "VEC3");
    {
        geai::json::Value jmin = geai::json::Value::make_array();
        geai::json::Value jmax = geai::json::Value::make_array();
        for (int k = 0; k < 3; ++k) {
            jmin.push_back(geai::json::Value::make_number(static_cast<f64>(min_p[k])));
            jmax.push_back(geai::json::Value::make_number(static_cast<f64>(max_p[k])));
        }
        accessors[pos_acc].set("min", std::move(jmin));
        accessors[pos_acc].set("max", std::move(jmax));
    }

    // 1: NORMAL (VEC3 FLOAT)
    const usize norm_off = bin.size();
    for (const auto& v : vertices) {
        geai::gltf::detail::append_f32_le(bin, v.nx);
        geai::gltf::detail::append_f32_le(bin, v.ny);
        geai::gltf::detail::append_f32_le(bin, v.nz);
    }
    const usize norm_bv = add_bv(norm_off, bin.size() - norm_off, kTargetArrayBuffer);
    const usize norm_acc = add_acc(norm_bv, geai::gltf::kComponentFloat, vertices.size(), "VEC3");

    // 2: TEXCOORD_0 (VEC2 FLOAT)
    const usize uv_off = bin.size();
    for (const auto& v : vertices) {
        geai::gltf::detail::append_f32_le(bin, v.u);
        geai::gltf::detail::append_f32_le(bin, v.v);
    }
    const usize uv_bv = add_bv(uv_off, bin.size() - uv_off, kTargetArrayBuffer);
    const usize uv_acc = add_acc(uv_bv, geai::gltf::kComponentFloat, vertices.size(), "VEC2");

    // 3: COLOR_0 (VEC4 FLOAT)
    const usize col_off = bin.size();
    for (const auto& v : vertices) {
        geai::gltf::detail::append_f32_le(bin, v.r);
        geai::gltf::detail::append_f32_le(bin, v.g);
        geai::gltf::detail::append_f32_le(bin, v.b);
        geai::gltf::detail::append_f32_le(bin, v.a);
    }
    const usize col_bv = add_bv(col_off, bin.size() - col_off, kTargetArrayBuffer);
    const usize col_acc = add_acc(col_bv, geai::gltf::kComponentFloat, vertices.size(), "VEC4");

    // 4: Indices (SCALAR UNSIGNED_SHORT or UNSIGNED_INT)
    while ((bin.size() % 4u) != 0u) {
        bin.push_back(0u);
    }
    bool need_u32 = false;
    for (u32 idx : indices) {
        if (idx > 65535u) {
            need_u32 = true;
            break;
        }
    }
    const usize idx_off = bin.size();
    if (need_u32) {
        for (u32 idx : indices) {
            geai::gltf::detail::append_u32_le(bin, idx);
        }
    } else {
        for (u32 idx : indices) {
            geai::gltf::detail::append_u16_le(bin, static_cast<u16>(idx));
        }
    }
    const usize idx_bv = add_bv(idx_off, bin.size() - idx_off, kTargetElementArrayBuffer);
    const usize idx_acc = add_acc(
        idx_bv,
        need_u32 ? geai::gltf::kComponentUnsignedInt : geai::gltf::kComponentUnsignedShort,
        indices.size(),
        "SCALAR");

    while ((bin.size() % 4u) != 0u) {
        bin.push_back(0u);
    }

    geai::json::Value root = geai::json::Value::make_object();
    {
        geai::json::Value asset = geai::json::Value::make_object();
        asset.set("version", geai::json::Value::make_string("2.0"));
        asset.set("generator", geai::json::Value::make_string("geai_agent asset-gen-3d"));
        root.set("asset", std::move(asset));
    }
    root.set("scene", geai::json::Value::make_number(0.0));
    {
        geai::json::Value scenes = geai::json::Value::make_array();
        geai::json::Value scene0 = geai::json::Value::make_object();
        geai::json::Value nodes_arr = geai::json::Value::make_array();
        nodes_arr.push_back(geai::json::Value::make_number(0.0));
        scene0.set("nodes", std::move(nodes_arr));
        scenes.push_back(std::move(scene0));
        root.set("scenes", std::move(scenes));
    }
    {
        geai::json::Value nodes = geai::json::Value::make_array();
        geai::json::Value node0 = geai::json::Value::make_object();
        node0.set("name", geai::json::Value::make_string(std::string(name)));
        node0.set("mesh", geai::json::Value::make_number(0.0));
        nodes.push_back(std::move(node0));
        root.set("nodes", std::move(nodes));
    }
    {
        geai::json::Value materials = geai::json::Value::make_array();
        geai::json::Value mat0 = geai::json::Value::make_object();
        mat0.set("name", geai::json::Value::make_string(std::string(name) + "_pbr"));
        geai::json::Value pbr = geai::json::Value::make_object();
        geai::json::Value bc = geai::json::Value::make_array();
        bc.push_back(geai::json::Value::make_number(1.0));
        bc.push_back(geai::json::Value::make_number(1.0));
        bc.push_back(geai::json::Value::make_number(1.0));
        bc.push_back(geai::json::Value::make_number(1.0));
        pbr.set("baseColorFactor", std::move(bc));
        pbr.set("metallicFactor", geai::json::Value::make_number(static_cast<f64>(metallic)));
        pbr.set("roughnessFactor", geai::json::Value::make_number(static_cast<f64>(roughness)));
        mat0.set("pbrMetallicRoughness", std::move(pbr));
        materials.push_back(std::move(mat0));
        root.set("materials", std::move(materials));
    }
    {
        geai::json::Value attrs = geai::json::Value::make_object();
        attrs.set("POSITION", geai::json::Value::make_number(static_cast<f64>(pos_acc)));
        attrs.set("NORMAL", geai::json::Value::make_number(static_cast<f64>(norm_acc)));
        attrs.set("TEXCOORD_0", geai::json::Value::make_number(static_cast<f64>(uv_acc)));
        attrs.set("COLOR_0", geai::json::Value::make_number(static_cast<f64>(col_acc)));

        geai::json::Value prim = geai::json::Value::make_object();
        prim.set("attributes", std::move(attrs));
        prim.set("indices", geai::json::Value::make_number(static_cast<f64>(idx_acc)));
        prim.set("material", geai::json::Value::make_number(0.0));
        prim.set("mode", geai::json::Value::make_number(static_cast<f64>(geai::gltf::kModeTriangles)));

        geai::json::Value prims = geai::json::Value::make_array();
        prims.push_back(std::move(prim));
        geai::json::Value mesh0 = geai::json::Value::make_object();
        mesh0.set("name", geai::json::Value::make_string(std::string(name)));
        mesh0.set("primitives", std::move(prims));
        geai::json::Value meshes = geai::json::Value::make_array();
        meshes.push_back(std::move(mesh0));
        root.set("meshes", std::move(meshes));
    }
    {
        geai::json::Value buffers = geai::json::Value::make_array();
        geai::json::Value buf0 = geai::json::Value::make_object();
        buf0.set("byteLength", geai::json::Value::make_number(static_cast<f64>(bin.size())));
        buffers.push_back(std::move(buf0));
        root.set("buffers", std::move(buffers));
    }
    root.set("bufferViews", std::move(buffer_views));
    root.set("accessors", std::move(accessors));

    std::string json_str = geai::json::dump(root, -1);
    while ((json_str.size() % 4u) != 0u) {
        json_str.push_back(' ');
    }

    const u32 json_len = static_cast<u32>(json_str.size());
    const u32 bin_len = static_cast<u32>(bin.size());
    const u32 total_len = 12u + 8u + json_len + 8u + bin_len;

    std::vector<u8> glb;
    glb.reserve(static_cast<usize>(total_len));
    geai::gltf::detail::append_u32_le(glb, geai::gltf::kGlbMagic);
    geai::gltf::detail::append_u32_le(glb, geai::gltf::kGlbVersion);
    geai::gltf::detail::append_u32_le(glb, total_len);
    geai::gltf::detail::append_u32_le(glb, json_len);
    geai::gltf::detail::append_u32_le(glb, geai::gltf::kChunkTypeJson);
    glb.insert(glb.end(), json_str.begin(), json_str.end());
    geai::gltf::detail::append_u32_le(glb, bin_len);
    geai::gltf::detail::append_u32_le(glb, geai::gltf::kChunkTypeBin);
    glb.insert(glb.end(), bin.begin(), bin.end());
    return glb;
}

struct SfxRng {
    u32 state = 0x9E3779B9u;

    explicit SfxRng(u32 seed) noexcept : state(seed != 0u ? seed : 0x9E3779B9u) {}

    u32 next_u32() noexcept {
        u32 x = state;
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        state = x;
        return x;
    }

    f32 next_unit() noexcept {
        return static_cast<f32>(next_u32() & 0x00FFFFFFu) / static_cast<f32>(0x01000000u);
    }

    f32 next_bipolar() noexcept {
        return next_unit() * 2.0f - 1.0f;
    }
};

}  // namespace

// ============================================================================
// Command: asset-gen-3d (Procedural Multi-Part 3D Mesh .glb Generator)
// ============================================================================

int cmd_asset_gen_3d(int argc, char** argv) {
    std::string out_path;
    std::string kind = "crate";
    bool has_color = false;
    RgbColor color{};
    f32 scale = 1.0f;
    bool has_metallic = false;
    f32 metallic = 0.15f;
    bool has_roughness = false;
    f32 roughness = 0.65f;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--kind" && i + 1 < argc) {
            kind = argv[++i];
        } else if (arg == "--color" && i + 1 < argc) {
            if (!parse_hex_color(argv[++i], color)) {
                print_json_error("Invalid --color value (expected #RRGGBB)");
                return 1;
            }
            has_color = true;
        } else if (arg == "--scale" && i + 1 < argc) {
            double v = 1.0;
            if (!parse_double_arg(argv[++i], v) || v < 0.01 || v > 1000.0) {
                print_json_error("Invalid --scale value (expected 0.01..1000.0)");
                return 1;
            }
            scale = static_cast<f32>(v);
        } else if (arg == "--metallic" && i + 1 < argc) {
            double v = 0.0;
            if (!parse_double_arg(argv[++i], v) || v < 0.0 || v > 1.0) {
                print_json_error("Invalid --metallic value (expected 0.0..1.0)");
                return 1;
            }
            metallic = static_cast<f32>(v);
            has_metallic = true;
        } else if (arg == "--roughness" && i + 1 < argc) {
            double v = 0.5;
            if (!parse_double_arg(argv[++i], v) || v < 0.0 || v > 1.0) {
                print_json_error("Invalid --roughness value (expected 0.0..1.0)");
                return 1;
            }
            roughness = static_cast<f32>(v);
            has_roughness = true;
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (out_path.empty()) {
            out_path = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (out_path.empty()) {
        print_json_error("Usage: geai_agent asset-gen-3d <out.glb> --kind <pillar|crate|tree|rock|building|vehicle|sword|character> [--color #RRGGBB] [--scale S] [--metallic M] [--roughness R]");
        return 1;
    }

    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
    f32 def_metallic = 0.15f;
    f32 def_roughness = 0.65f;
    if (!build_procedural_mesh_3d(kind, has_color, color, scale, verts, indices, def_metallic, def_roughness)) {
        print_json_error("Invalid --kind: " + kind +
                         " (valid: pillar, crate, tree, rock, building, vehicle, sword, character)");
        return 1;
    }

    const f32 final_metallic = has_metallic ? metallic : def_metallic;
    const f32 final_roughness = has_roughness ? roughness : def_roughness;
    const std::vector<u8> glb = export_pbr_glb_bytes(kind, verts, indices, final_metallic, final_roughness);

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    {
        std::ofstream f(dst, std::ios::binary | std::ios::trunc);
        if (!f) {
            print_json_error("Failed to open output .glb for writing: " + out_path);
            return 1;
        }
        f.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
        f.flush();
        if (!f.good()) {
            print_json_error("Failed to write output .glb: " + out_path);
            return 1;
        }
    }

    // Verify round-trip integrity with geai::gltf::load_glb_scene_file
    geai::gltf::GltfScene verify_scene{};
    std::string verify_err;
    if (!geai::gltf::load_glb_scene_file(out_path, verify_scene, verify_err) ||
        verify_scene.verts.size() != verts.size() ||
        verify_scene.indices.size() != indices.size() ||
        verify_scene.materials.empty()) {
        print_json_error("Generated .glb failed round-trip verification: " + verify_err);
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"asset-gen-3d\""
              << ",\"kind\":\"" << json_escape(kind) << "\""
              << ",\"vertices\":" << verts.size()
              << ",\"triangles\":" << (indices.size() / 3u)
              << ",\"bytes\":" << glb.size()
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

// ============================================================================
// Command: sfx-gen (Procedural 44.1kHz 16-bit Stereo PCM .wav SFX Generator)
// ============================================================================

int cmd_sfx_gen(int argc, char** argv) {
    std::string out_path;
    std::string kind = "laser";
    bool has_duration = false;
    f32 duration_sec = 0.0f;
    u32 seed = 1337u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--kind" && i + 1 < argc) {
            kind = argv[++i];
        } else if (arg == "--duration" && i + 1 < argc) {
            double v = 0.0;
            if (!parse_double_arg(argv[++i], v) || v < 0.02 || v > 30.0) {
                print_json_error("Invalid --duration value (expected 0.02..30.0 seconds)");
                return 1;
            }
            duration_sec = static_cast<f32>(v);
            has_duration = true;
        } else if (arg == "--seed" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], seed)) {
                print_json_error("Invalid --seed value");
                return 1;
            }
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (out_path.empty()) {
            out_path = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (out_path.empty()) {
        print_json_error("Usage: geai_agent sfx-gen <out.wav> --kind <laser|explosion|jump|coin|hit|footstep|engine|ambient> [--duration S] [--seed N]");
        return 1;
    }

    f32 default_dur = 0.0f;
    if (kind == "laser") default_dur = 0.28f;
    else if (kind == "explosion") default_dur = 0.95f;
    else if (kind == "jump") default_dur = 0.24f;
    else if (kind == "coin") default_dur = 0.36f;
    else if (kind == "hit") default_dur = 0.18f;
    else if (kind == "footstep") default_dur = 0.12f;
    else if (kind == "engine") default_dur = 1.20f;
    else if (kind == "ambient") default_dur = 2.00f;
    else {
        print_json_error("Invalid --kind: " + kind +
                         " (valid: laser, explosion, jump, coin, hit, footstep, engine, ambient)");
        return 1;
    }

    const f32 dur = has_duration ? duration_sec : default_dur;
    constexpr u32 kSr = geai::audio::kSampleRate;
    const f64 sr_d = static_cast<f64>(kSr);
    const usize frames = std::max<usize>(1u, static_cast<usize>(std::ceil(static_cast<f64>(dur) * sr_d)));
    constexpr f64 kTwoPi = 6.28318530717958647692;

    SfxRng rng(seed ^ 0xA511E9B3u);
    const f32 pitch_jitter = 0.94f + rng.next_unit() * 0.12f;

    std::vector<f32> stereo(frames * 2u, 0.0f);

    if (kind == "laser") {
        geai::audio::dsp::FmPatch patch = geai::audio::dsp::FmPatch::laser();
        patch.carrier_hz *= pitch_jitter;
        patch.pitch_end_hz *= pitch_jitter;
        patch.adsr.release_s = std::min(0.10f, dur * 0.35f);
        geai::audio::dsp::FmSynthVoice voice;
        std::vector<f32> mono;
        voice.render_mono(patch, dur, mono, static_cast<f32>(kSr));
        for (usize i = 0u; i < frames; ++i) {
            const f32 s = (i < mono.size()) ? mono[i] : 0.0f;
            stereo[i * 2u + 0u] = s;
            stereo[i * 2u + 1u] = s;
        }
        geai::audio::dsp::PingPongDelay delay(22.0f, 0.25f, 0.22f, static_cast<f32>(kSr));
        delay.process_stereo(stereo.data(), frames);
    } else if (kind == "explosion") {
        geai::audio::dsp::BiquadFilter lp;
        lp.configure(geai::audio::dsp::FilterType::LowPass, 2910.0f, 0.9f, static_cast<f32>(kSr));
        f64 sub_phase = 0.0;
        for (usize block_start = 0u; block_start < frames; block_start += 64u) {
            const usize block_len = std::min<usize>(64u, frames - block_start);
            const f64 t_block = static_cast<f64>(block_start) / sr_d;
            const f64 u_block = t_block / static_cast<f64>(dur);
            const f32 cutoff = static_cast<f32>(2800.0 * std::exp(-3.8 * u_block) + 110.0);
            lp.configure(geai::audio::dsp::FilterType::LowPass, cutoff, 0.9f, static_cast<f32>(kSr));
            for (usize k = 0u; k < block_len; ++k) {
                const usize i = block_start + k;
                const f64 t = static_cast<f64>(i) / sr_d;
                const f64 u = t / static_cast<f64>(dur);
                const f32 env = static_cast<f32>(std::exp(-3.2 * u));
                const f32 sub_env = static_cast<f32>(std::exp(-5.5 * u));
                const f64 sub_hz = (95.0 * static_cast<f64>(pitch_jitter)) * std::exp(-2.4 * u) + 26.0;
                sub_phase += kTwoPi * (sub_hz / sr_d);
                const f32 sub = static_cast<f32>(std::sin(sub_phase)) * sub_env * 0.72f;
                const f32 nl = rng.next_bipolar() * env * 0.85f;
                const f32 nr = rng.next_bipolar() * env * 0.85f;
                stereo[i * 2u + 0u] = nl + sub;
                stereo[i * 2u + 1u] = nr + sub;
            }
            lp.process_stereo(&stereo[block_start * 2u], block_len);
        }
        geai::audio::dsp::SchroederReverb rev(0.28f, 0.78f, 0.45f);
        rev.process_stereo(stereo.data(), frames);
    } else if (kind == "jump") {
        f64 phase = 0.0;
        f64 phase2 = 0.0;
        const f64 f0 = 210.0 * static_cast<f64>(pitch_jitter);
        const f64 f1 = 690.0 * static_cast<f64>(pitch_jitter);
        const f64 log_r = std::log(f1 / f0);
        for (usize i = 0u; i < frames; ++i) {
            const f64 u = static_cast<f64>(i) / static_cast<f64>(frames);
            const f64 freq = f0 * std::exp(log_r * std::pow(u, 0.65));
            const f32 env = static_cast<f32>(std::sin(3.14159265358979323846 * std::min(1.0, u)) *
                                             std::exp(-1.2 * u));
            const f32 tri = static_cast<f32>(2.0 / 3.14159265358979323846 * std::asin(std::sin(phase)));
            const f32 over = static_cast<f32>(std::sin(phase2)) * 0.28f;
            const f32 s = (tri * 0.75f + over) * env * 0.85f;
            stereo[i * 2u + 0u] = s;
            stereo[i * 2u + 1u] = s;
            phase += kTwoPi * (freq / sr_d);
            phase2 += kTwoPi * ((freq * 2.0) / sr_d);
        }
    } else if (kind == "coin") {
        const f64 note1 = 987.77 * static_cast<f64>(pitch_jitter);   // B5
        const f64 note2 = 1318.51 * static_cast<f64>(pitch_jitter);  // E6
        const f64 split_t = std::min(0.085, static_cast<f64>(dur) * 0.28);
        f64 p1 = 0.0, p2 = 0.0;
        for (usize i = 0u; i < frames; ++i) {
            const f64 t = static_cast<f64>(i) / sr_d;
            const bool second = (t >= split_t);
            const f64 freq = second ? note2 : note1;
            const f64 local_t = second ? (t - split_t) : t;
            const f64 decay = second ? 6.5 : 10.0;
            const f32 env = static_cast<f32>(std::exp(-decay * local_t));
            const f32 bell = static_cast<f32>(std::sin(p1 + 0.8 * std::exp(-18.0 * local_t) * std::sin(p2)));
            const f32 harm = static_cast<f32>(std::sin(p1 * 2.0)) * 0.22f * env;
            const f32 s = (bell * 0.78f + harm) * env * 0.82f;
            stereo[i * 2u + 0u] = s * 0.96f;
            stereo[i * 2u + 1u] = s * 1.00f;
            p1 += kTwoPi * (freq / sr_d);
            p2 += kTwoPi * ((freq * 2.5) / sr_d);
        }
    } else if (kind == "hit") {
        geai::audio::dsp::FmPatch patch = geai::audio::dsp::FmPatch::impact();
        patch.carrier_hz *= pitch_jitter;
        patch.pitch_end_hz *= pitch_jitter;
        geai::audio::dsp::FmSynthVoice voice;
        std::vector<f32> mono;
        voice.render_mono(patch, dur, mono, static_cast<f32>(kSr));
        geai::audio::dsp::BiquadFilter bp(geai::audio::dsp::FilterType::BandPass, 1400.0f, 1.2f, static_cast<f32>(kSr));
        for (usize i = 0u; i < frames; ++i) {
            const f64 t = static_cast<f64>(i) / sr_d;
            const f32 crunch_env = static_cast<f32>(std::exp(-28.0 * t));
            const f32 nl = bp.process_sample(rng.next_bipolar()) * crunch_env * 0.95f;
            const f32 base = (i < mono.size()) ? mono[i] * 0.78f : 0.0f;
            stereo[i * 2u + 0u] = base + nl;
            stereo[i * 2u + 1u] = base + nl * 0.92f;
        }
    } else if (kind == "footstep") {
        geai::audio::dsp::BiquadFilter lp(geai::audio::dsp::FilterType::LowPass, 620.0f * pitch_jitter, 1.4f, static_cast<f32>(kSr));
        f64 thud_phase = 0.0;
        const f64 thud_hz = 95.0 * static_cast<f64>(pitch_jitter);
        for (usize i = 0u; i < frames; ++i) {
            const f64 t = static_cast<f64>(i) / sr_d;
            const f32 env_n = static_cast<f32>(std::exp(-26.0 * t));
            const f32 env_b = static_cast<f32>(std::exp(-34.0 * t));
            const f32 thud = static_cast<f32>(std::sin(thud_phase)) * env_b * 0.65f;
            const f32 grit_l = rng.next_bipolar() * env_n * 0.75f;
            const f32 grit_r = rng.next_bipolar() * env_n * 0.75f;
            stereo[i * 2u + 0u] = thud + grit_l;
            stereo[i * 2u + 1u] = thud + grit_r;
            thud_phase += kTwoPi * ((thud_hz * std::exp(-8.0 * t) + 35.0) / sr_d);
        }
        lp.process_stereo(stereo.data(), frames);
    } else if (kind == "engine") {
        const f64 base_hz = 62.0 * static_cast<f64>(pitch_jitter);
        f64 p1 = 0.0, p2 = 0.0, p3 = 0.0, lfo = 0.0;
        geai::audio::dsp::BiquadFilter lp(geai::audio::dsp::FilterType::LowPass, 420.0f, 1.1f, static_cast<f32>(kSr));
        for (usize i = 0u; i < frames; ++i) {
            const f64 mod = 1.0 + 0.04 * std::sin(lfo);
            const f64 f = base_hz * mod;
            const f32 saw = static_cast<f32>(std::fmod(p1 / kTwoPi, 1.0) * 2.0 - 1.0);
            const f32 h2 = static_cast<f32>(std::sin(p2)) * 0.45f;
            const f32 h3 = static_cast<f32>(std::sin(p3)) * 0.25f;
            const f32 chug = 0.72f + 0.28f * static_cast<f32>(std::sin(lfo * 2.5));
            const f32 mech = rng.next_bipolar() * 0.08f;
            const f32 s = (saw * 0.45f + h2 + h3 + mech) * chug * 0.78f;
            stereo[i * 2u + 0u] = s;
            stereo[i * 2u + 1u] = s * 0.96f;
            p1 += kTwoPi * (f / sr_d);
            p2 += kTwoPi * ((f * 2.0) / sr_d);
            p3 += kTwoPi * ((f * 3.0) / sr_d);
            lfo += kTwoPi * (9.5 / sr_d);
        }
        lp.process_stereo(stereo.data(), frames);
    } else {
        // ambient: detuned stereo harmonic drone + gentle filtered wind
        const f64 f_root = 110.0 * static_cast<f64>(pitch_jitter);
        f64 pl1 = 0.0, pl2 = 0.0, pr1 = 0.0, pr2 = 0.0, lfo = 0.0;
        geai::audio::dsp::BiquadFilter bp(geai::audio::dsp::FilterType::BandPass, 520.0f, 1.8f, static_cast<f32>(kSr));
        for (usize i = 0u; i < frames; ++i) {
            const f32 swell = 0.65f + 0.35f * static_cast<f32>(std::sin(lfo));
            const f32 pad_l = (static_cast<f32>(std::sin(pl1)) * 0.42f +
                               static_cast<f32>(std::sin(pl2)) * 0.26f) * swell;
            const f32 pad_r = (static_cast<f32>(std::sin(pr1)) * 0.42f +
                               static_cast<f32>(std::sin(pr2)) * 0.26f) * (1.15f - swell * 0.3f);
            const f32 wind_l = rng.next_bipolar() * 0.16f * swell;
            const f32 wind_r = rng.next_bipolar() * 0.16f * swell;
            stereo[i * 2u + 0u] = pad_l + wind_l;
            stereo[i * 2u + 1u] = pad_r + wind_r;
            pl1 += kTwoPi * (f_root / sr_d);
            pl2 += kTwoPi * ((f_root * 1.498) / sr_d);
            pr1 += kTwoPi * ((f_root * 1.004) / sr_d);
            pr2 += kTwoPi * ((f_root * 1.503) / sr_d);
            lfo += kTwoPi * (0.45 / sr_d);
        }
        bp.process_stereo(stereo.data(), frames);
        geai::audio::dsp::SchroederReverb rev(0.45f, 0.85f, 0.40f);
        rev.process_stereo(stereo.data(), frames);
    }

    // Apply click-free fade-in (2 ms) and fade-out (8 ms)
    const usize fade_in = std::min<usize>(frames / 4u, static_cast<usize>(kSr / 500u));
    const usize fade_out = std::min<usize>(frames / 3u, static_cast<usize>(kSr / 125u));
    for (usize i = 0u; i < fade_in; ++i) {
        const f32 g = static_cast<f32>(i) / static_cast<f32>(std::max<usize>(fade_in, 1u));
        stereo[i * 2u + 0u] *= g;
        stereo[i * 2u + 1u] *= g;
    }
    for (usize i = 0u; i < fade_out; ++i) {
        const usize idx = frames - 1u - i;
        const f32 g = static_cast<f32>(i) / static_cast<f32>(std::max<usize>(fade_out, 1u));
        stereo[idx * 2u + 0u] *= g;
        stereo[idx * 2u + 1u] *= g;
    }

    // Soft-limit so output never clips
    geai::audio::dsp::SoftLimiter limiter(0.82f, 0.96f);
    limiter.process_stereo(stereo.data(), frames, static_cast<f32>(kSr));

    // Convert float stereo to 16-bit interleaved PCM
    std::vector<i16> pcm(frames * 2u, 0);
    for (usize i = 0u; i < stereo.size(); ++i) {
        const f32 s = std::isfinite(stereo[i]) ? std::clamp(stereo[i], -1.0f, 1.0f) : 0.0f;
        pcm[i] = static_cast<i16>(std::lround(s * 32767.0f));
    }

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    if (!geai::audio::write_wav(out_path.c_str(), std::span<const i16>(pcm.data(), pcm.size()))) {
        print_json_error("Failed to write output .wav: " + out_path);
        return 1;
    }

    const usize wav_bytes = 44u + pcm.size() * sizeof(i16);
    std::cout << "{\"ok\":true"
              << ",\"command\":\"sfx-gen\""
              << ",\"kind\":\"" << json_escape(kind) << "\""
              << ",\"sample_rate\":" << kSr
              << ",\"duration_sec\":" << format_double(static_cast<double>(dur))
              << ",\"bytes\":" << wav_bytes
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

}  // namespace geai::agent
