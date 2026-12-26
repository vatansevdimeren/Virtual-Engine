#include "agent/agent_common.hpp"

#include "geai/anti_slop.hpp"
#include "geai/asset_cook.hpp"
#include "geai/conflict_checker.hpp"
#include "geai/game_templates.hpp"
#include "geai/gltf.hpp"
#include "geai/image.hpp"
#include "geai/materials_assets.hpp"
#include "geai/pak_archive.hpp"
#include "geai/picture.hpp"
#include "geai/style.hpp"
#include "geai/vector_art.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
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
        << "\"version\":\"6.2.0\","
        << "\"module_abi_version\":" << GEAI_MODULE_API_VERSION << ","
        << "\"zero_mcp\":true,"
        << "\"zero_third_party_deps\":true,"
        << "\"cli_commands\":["
        << "\"capabilities\",\"daemon\",\"style-init\",\"asset-gen\",\"asset-cook\",\"asset-cook-3d\",\"asset-verify\",\"audit-visual\",\"new-game\",\"qa-gate\",\"playtest-bot\",\"package\","
        << "\"scene-validate\",\"scene-patch\",\"input-validate\",\"level-validate\",\"test-scenario\","
        << "\"verify-conflicts\",\"module-run\",\"context-dump\",\"render-3d-demo\","
        << "\"check-shader\",\"diff-png\",\"inspect-dll\",\"benchmark\",\"scaffold\""
        << "],"
        << "\"game_templates\":[\"topdown\",\"platformer\",\"fps3d\",\"racing3d\"],"
        << "\"style_presets\":[\"tactical_clean\",\"pixel_art\",\"noir\",\"cozy_pastel\",\"retro_crt\",\"cyberpunk\",\"custom\"],"
        << "\"asset_generators\":[\"hd_hero\",\"hd_enemy\",\"hd_orb\",\"hd_tile\",\"hd_crate\",\"vector_json\",\"brick\",\"metal\",\"wood\",\"grass\",\"water\",\"grid\",\"hero_sheet\",\"enemy_sheet\"],"
        << "\"host_callbacks\":["
        << "\"set_camera_2d\",\"emit_quad\",\"emit_light\",\"emit_occluder_2d\",\"emit_debug_box\",\"emit_text\",\"emit_ui_rect\","
        << "\"set_camera_3d\",\"emit_mesh_3d\",\"emit_mesh_3d_pbr\",\"emit_billboard_3d\","
        << "\"emit_light_3d\",\"set_skybox_3d\",\"set_post_process\",\"set_fog_3d\","
        << "\"create_texture_rgba8\",\"load_texture_png\",\"load_mesh_obj\",\"load_mesh_glb\","
        << "\"create_mesh_3d\",\"load_wav_clip\",\"play_wav_clip\","
        << "\"set_post_process_v2\",\"set_shadow_config_3d\",\"create_skinned_mesh_3d\",\"emit_mesh_3d_skinned\","
        << "\"emit_debug_box_3d\",\"destroy_texture\",\"mount_pak\",\"set_audio_listener_3d\","
        << "\"play_wav_clip_ex\",\"play_wav_clip_3d\",\"set_audio_reverb\",\"emit_decal_3d\",\"emit_water_3d\","
        << "\"load_glb_scene\",\"sample_glb_animation\","
        << "\"emit_sfx\",\"emit_sfx_spatial\",\"set_music_state\","
        << "\"publish_event\",\"poll_events\",\"art_style\""
        << "],"
        << "\"render_features\":[\"dx11_2d\",\"dx11_3d\",\"fxaa\",\"hd_truetype_font\",\"cook_torrance_ggx_pbr\",\"directional_3d_shadow_map_pcf\",\"procedural_3d_skybox\",\"pbr_normal_orm_maps\",\"gpu_instancing_3d\",\"billboards_3d\",\"dynamic_2d_shadows\",\"hdr_bloom\",\"custom_hlsl\",\"hd_vector_sdf_4x_ssaa\",\"sprite_atlas\",\"obj_meshes\",\"gltf_2_0_glb\",\"skeletal_animation_lbs\",\"fog_3d\",\"headless_png_strip\",\"live_context_window\",\"ssao\",\"color_grading\",\"decals_3d\",\"water_3d\",\"gpu_skinning_3d\",\"skinned_shadows_3d\",\"frustum_culling_3d\",\"emissive_map\"],"
        << "\"engine_pillars\":[\"behavior_tree_utility_ai\",\"boids_steering\",\"skeletal_skinning\",\"ik_two_bone_fabrik\",\"gltf_2_0_glb\",\"audio_dsp_reverb_fm\",\"wav_sample_loader\",\"rpg_dialogue_quest_loot\",\"cinemachine_camera_rig\",\"i18n_localization\",\"chrome_trace_profiler\",\"heightmap_terrain_biomes\",\"splines_3d_triggers\",\"quadtree_2d_bvh_3d\",\"character_controller_3d_verlet_joints\",\"vehicle_4wheel_physics\",\"time_of_day_weather\",\"inventory_crafting_skilltree\",\"combat_frame_data_parry\",\"playtest_telemetry_heatmap\",\"udp_winsock2_transport\",\"rollback_netcode_interpolator\",\"obb_mesh_ccd_physics\",\"hd_ui_flex_grid_layout\",\"gpak_asset_packer\",\"cross_platform_hal\",\"asset_cook_pipeline\",\"zero_slop_genre_templates\"],"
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

    const u8 bg_r = geai::assets::f32_to_u8(profile.bg.r);
    const u8 bg_g = geai::assets::f32_to_u8(profile.bg.g);
    const u8 bg_b = geai::assets::f32_to_u8(profile.bg.b);

    const usize px_count = static_cast<usize>(out_w) * static_cast<usize>(out_h);
    std::vector<u8> rgb24(px_count * 3u);
    for (usize i = 0u; i < px_count; ++i) {
        const u8 a = rgba[i * 4u + 3u];
        if (a == 255u) {
            rgb24[i * 3u + 0u] = rgba[i * 4u + 0u];
            rgb24[i * 3u + 1u] = rgba[i * 4u + 1u];
            rgb24[i * 3u + 2u] = rgba[i * 4u + 2u];
        } else {
            const u32 inv = 255u - static_cast<u32>(a);
            rgb24[i * 3u + 0u] = static_cast<u8>((static_cast<u32>(rgba[i * 4u + 0u]) * a + bg_r * inv) / 255u);
            rgb24[i * 3u + 1u] = static_cast<u8>((static_cast<u32>(rgba[i * 4u + 1u]) * a + bg_g * inv) / 255u);
            rgb24[i * 3u + 2u] = static_cast<u8>((static_cast<u32>(rgba[i * 4u + 2u]) * a + bg_b * inv) / 255u);
        }
    }

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }

    if (!geai::observer::write_png(out_path.c_str(), rgb24.data(), out_w, out_h)) {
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

    const fs::path style_path = root / "style.json";
    const fs::path state_path = root / (game_name + "_state.hpp");
    const fs::path module_path = root / (game_name + "_module.cpp");
    const fs::path manifest_path = root / "manifests" / "core_loop.manifest.json";
    const fs::path scenario_path = root / "smoke.scenario.json";
    const std::string module_rel = normalize_slashes(module_path.string());

    const geai::templates::GenreTemplate genre = geai::templates::parse_template_name(tmpl_name);
    const geai::templates::GeneratedGameFiles gen =
        geai::templates::generate_game_template(game_name, genre, preset, module_rel);

    std::string io_err;
    if (!write_text_file_exclusive(style_path, gen.style_json, io_err) ||
        !write_text_file_exclusive(state_path, gen.state_hpp, io_err) ||
        !write_text_file_exclusive(module_path, gen.module_cpp, io_err) ||
        !write_text_file_exclusive(manifest_path, gen.manifest_json, io_err) ||
        !write_text_file_exclusive(scenario_path, gen.scenario_json, io_err)) {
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
              << ",\"scenario\":\"" << json_escape(normalize_slashes(scenario_path.string())) << "\"}\n";
    return 0;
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

    const usize px = static_cast<usize>(dst.width) * static_cast<usize>(dst.height);
    std::vector<u8> rgb24(px * 3u, 0u);
    for (usize i = 0u; i < px; ++i) {
        const u32 a = dst.rgba[i * 4u + 3u];
        rgb24[i * 3u + 0u] = static_cast<u8>((static_cast<u32>(dst.rgba[i * 4u + 0u]) * a) / 255u);
        rgb24[i * 3u + 1u] = static_cast<u8>((static_cast<u32>(dst.rgba[i * 4u + 1u]) * a) / 255u);
        rgb24[i * 3u + 2u] = static_cast<u8>((static_cast<u32>(dst.rgba[i * 4u + 2u]) * a) / 255u);
    }

    if (!geai::observer::write_png(out_path.c_str(), rgb24.data(), dst.width, dst.height)) {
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
    if (!assets_dir.empty() && std::filesystem::exists(assets_dir)) {
        geai::pak::PakWriter writer;
        std::string pak_err;
        if (!writer.add_directory(assets_dir.string(), "assets", pak_err) ||
            !writer.write_to_file((out_dir / "assets.gpak").string(), pak_err)) {
            print_json_error("Failed to pack assets.gpak: " + pak_err);
            return 1;
        }
        packed_entries = writer.entry_count();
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
    std::cout << "{\"ok\":true,\"game\":\"" << json_escape(game_name)
              << "\",\"out_dir\":\"" << json_escape(out_dir.generic_string())
              << "\",\"dll\":\"" << json_escape(dll_path.filename().string())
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

}  // namespace geai::agent
