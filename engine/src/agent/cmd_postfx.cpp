#include "agent/agent_common.hpp"
#include "agent/lookdev_stage.hpp"

#include "geai/anti_slop.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/postfx_lab.hpp"
#include "geai/style.hpp"

#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

void print_fx_validation_json(std::string_view cmd_name,
                              const std::string& fx_name,
                              const geai::fxlab::ValidationReport& rep) {
    std::cout << "{\"ok\":" << (rep.ok ? "true" : "false")
              << ",\"command\":\"" << json_escape(cmd_name) << "\""
              << ",\"name\":\"" << json_escape(fx_name) << "\""
              << ",\"warnings\":[";
    for (usize i = 0u; i < rep.warnings.size(); ++i) {
        if (i > 0u) std::cout << ",";
        std::cout << "\"" << json_escape(rep.warnings[i]) << "\"";
    }
    std::cout << "],\"errors\":[";
    for (usize i = 0u; i < rep.errors.size(); ++i) {
        if (i > 0u) std::cout << ",";
        std::cout << "\"" << json_escape(rep.errors[i]) << "\"";
    }
    std::cout << "]}\n";
}

}  // namespace

int cmd_fx_init(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent fx-init <out.fx.json> [--preset cinematic_agx|cyberpunk_bloom|noir_contrast|retro_warm|clean_tactical] [--overwrite]");
        return 1;
    }

    std::string out_path;
    std::string preset = "cinematic_agx";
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
            print_json_error("Unexpected extra argument: " + std::string(arg));
            return 1;
        }
    }

    if (out_path.empty()) {
        print_json_error("Missing <out.fx.json> path");
        return 1;
    }

    std::string json_text;
    if (!geai::fxlab::build_preset_json(preset, json_text)) {
        print_json_error("Unknown Post-FX preset '" + preset + "' (cinematic_agx|cyberpunk_bloom|noir_contrast|retro_warm|clean_tactical)");
        return 1;
    }

    std::string write_err;
    if (!write_text_file_with_overwrite(fs::path(out_path), json_text, overwrite, write_err)) {
        print_json_error(write_err);
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"fx-init\""
              << ",\"preset\":\"" << json_escape(preset) << "\""
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

int cmd_fx_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent fx-validate <file.fx.json>");
        return 1;
    }

    const std::string path = argv[2];
    std::string text, read_err;
    if (!read_text_file(path, text, read_err)) {
        print_json_error("Failed to read Post-FX recipe: " + read_err);
        return 1;
    }

    geai::fxlab::PostFxRecipe recipe{};
    std::vector<std::string> parse_errs;
    if (!geai::fxlab::parse_postfx_json(text, recipe, parse_errs)) {
        geai::fxlab::ValidationReport rep{};
        rep.errors = std::move(parse_errs);
        print_fx_validation_json("fx-validate", recipe.name, rep);
        return 1;
    }

    const auto rep = geai::fxlab::validate_postfx(recipe);
    print_fx_validation_json("fx-validate", recipe.name, rep);
    return rep.ok ? 0 : 1;
}

int cmd_fx_preview(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent fx-preview <file.fx.json> --out <strip.png> [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset|file>]");
        return 1;
    }

    std::string fx_path;
    std::string out_path = "fx_preview.png";
    std::string backdrop_override;
    std::string style_spec = "tactical_clean";
    u32 width = 480u;
    u32 height = 300u;
    bool audit_visual = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width < 128u || width > 1920u) {
                print_json_error("Invalid --width (128..1920)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height < 128u || height > 1080u) {
                print_json_error("Invalid --height (128..1080)");
                return 1;
            }
        } else if (arg == "--backdrop" && i + 1 < argc) {
            backdrop_override = argv[++i];
        } else if (arg == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (arg == "--audit-visual") {
            audit_visual = true;
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (fx_path.empty()) {
            fx_path = std::string(arg);
        } else {
            print_json_error("Unexpected extra argument: " + std::string(arg));
            return 1;
        }
    }

    if (fx_path.empty()) {
        print_json_error("Missing <file.fx.json> argument");
        return 1;
    }

    std::string text, read_err;
    if (!read_text_file(fx_path, text, read_err)) {
        print_json_error("Failed to read Post-FX recipe: " + read_err);
        return 1;
    }

    geai::fxlab::PostFxRecipe recipe{};
    std::vector<std::string> parse_errs;
    if (!geai::fxlab::parse_postfx_json(text, recipe, parse_errs)) {
        print_json_error(parse_errs.empty() ? "Invalid Post-FX JSON" : parse_errs[0]);
        return 1;
    }
    if (!backdrop_override.empty()) {
        recipe.backdrop = backdrop_override;
    }

    const auto rep = geai::fxlab::validate_postfx(recipe);
    if (!rep.ok) {
        print_fx_validation_json("fx-preview", recipe.name, rep);
        return 1;
    }

    std::string custom_hlsl_src;
    if (!recipe.custom_hlsl.empty()) {
        const fs::path base = fs::path(fx_path).parent_path();
        const fs::path hlsl_p = fs::path(recipe.custom_hlsl).is_absolute()
                                    ? fs::path(recipe.custom_hlsl)
                                    : (base / recipe.custom_hlsl);
        std::string herr;
        if (!read_text_file(hlsl_p.string(), custom_hlsl_src, herr)) {
            print_json_error("Failed to read custom_hlsl: " + herr);
            return 1;
        }
    }

    geai::style::StyleProfile style_prof{};
    if (audit_visual) {
        std::string style_err;
        if (!load_style_arg(style_spec, style_prof, style_err)) {
            print_json_error("Failed to load --style: " + style_err);
            return 1;
        }
    }

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = width;
    gcfg.height = height;
    gcfg.headless = true;
    std::string rerr;
    if (!renderer.init(gcfg, rerr)) {
        print_json_error("Failed to init headless DX11 renderer: " + rerr);
        return 1;
    }

    const BackdropConfig bd = make_lookdev_backdrop(recipe.backdrop);
    renderer.set_skybox_3d(bd.sky);
    renderer.set_fog_3d(bd.fog);

    geai::gpu::DirectionalLight3D dir_light{};
    dir_light.enabled = true;
    dir_light.dir = bd.sun_dir;
    dir_light.r = bd.sky.sun_r;
    dir_light.g = bd.sky.sun_g;
    dir_light.b = bd.sky.sun_b;
    dir_light.intensity = bd.sky.sun_intensity;
    dir_light.ambient = 0.24f;
    renderer.set_directional_light_3d(dir_light);

    // Rich look-dev test stage: reflective metal sphere, matte stone cube, glowing torus & pillar
    std::vector<geai::gpu::MeshVertex3D> floor_v, cube_v, sphere_v, torus_v, cyl_v;
    std::vector<geai::gpu::MeshVertex3D> metal_v, stone_v, glow_v, pillar_v;
    std::vector<u32> floor_i, cube_i, sphere_i, torus_i, cyl_i;
    geai::gpu::build_plane_mesh(30.0f, 30.0f, bd.floor_color[0], bd.floor_color[1], bd.floor_color[2], floor_v, floor_i);
    geai::gpu::build_cube_mesh(1.0f, 1.0f, 1.0f, 1.0f, cube_v, cube_i);
    geai::gpu::build_sphere_mesh(0.85f, 22u, 32u, 1.0f, 1.0f, 1.0f, sphere_v, sphere_i);
    geai::gpu::build_torus_mesh(0.65f, 0.20f, 28u, 14u, 1.0f, 1.0f, 1.0f, torus_v, torus_i);
    geai::gpu::build_cylinder_mesh(0.32f, 2.2f, 18u, 1.0f, 1.0f, 1.0f, cyl_v, cyl_i);

    tint_vertices(sphere_v, 0.86f, 0.90f, 0.96f, 1.0f, metal_v);
    tint_vertices(cube_v, 0.86f, 0.42f, 0.24f, 1.0f, stone_v);
    tint_vertices(torus_v, 0.20f, 0.94f, 1.0f, 1.0f, glow_v);
    tint_vertices(cyl_v, 0.96f, 0.78f, 0.28f, 1.0f, pillar_v);

    std::vector<geai::gpu::PointLight3D> lights = bd.lights;
    lights.push_back({{1.8f, 1.6f, -1.2f}, 12.0f, 0.20f, 0.92f, 1.0f, 2.6f});
    lights.push_back({{-2.1f, 1.8f, 0.8f}, 12.0f, 1.0f, 0.52f, 0.18f, 2.2f});

    const geai::gpu::Camera3D cam{{0.0f, 2.35f, -5.6f}, {0.0f, 0.95f, 0.0f}, {0.0f, 1.0f, 0.0f}, 46.0f, 0.1f, 100.0f};
    const geai::gpu::Mat4 metal_xf = geai::gpu::Mat4::translation(0.0f, 0.85f, 0.0f);
    const geai::gpu::Mat4 stone_xf = geai::gpu::Mat4::multiply(
        geai::gpu::Mat4::rotation_y(0.45f),
        geai::gpu::Mat4::multiply(geai::gpu::Mat4::scale(1.15f, 1.15f, 1.15f),
                                  geai::gpu::Mat4::translation(-1.9f, 0.575f, 0.2f)));
    const geai::gpu::Mat4 glow_xf = geai::gpu::Mat4::multiply(
        geai::gpu::Mat4::rotation_x(1.05f),
        geai::gpu::Mat4::translation(1.9f, 1.05f, -0.1f));
    const geai::gpu::Mat4 pillar_xf = geai::gpu::Mat4::translation(0.95f, 1.1f, 2.1f);

    geai::gpu::PostProcessConfig pp_before{};
    pp_before.enable_bloom = false;
    pp_before.exposure = 1.0f;
    pp_before.vignette = 0.0f;
    pp_before.ssao_strength = 0.0f;
    pp_before.saturation = 1.0f;
    pp_before.contrast = 1.0f;
    pp_before.sharpen_strength = 0.0f;
    pp_before.tonemap_mode = geai::gpu::TonemapMode::Neutral;

    const geai::gpu::PostProcessConfig pp_after = geai::fxlab::to_gpu_post_process(recipe);

    geai::gpu::KeyframeStrip strip;
    strip.init(width, height, 2u);
    std::vector<u8> rgb24;
    std::vector<u8> strip_rgba;
    if (audit_visual) {
        strip_rgba.resize(static_cast<usize>(width) * static_cast<usize>(height) * 2u * 4u, 255u);
    }

    for (u32 pi = 0u; pi < 2u; ++pi) {
        if (pi == 0u) {
            renderer.reset_default_post_shader();
            renderer.set_post_process(pp_before);
        } else {
            renderer.set_post_process(pp_after);
            if (!custom_hlsl_src.empty()) {
                std::string cerr;
                if (!renderer.compile_custom_post_shader(custom_hlsl_src, cerr)) {
                    renderer.shutdown();
                    print_json_error("custom_hlsl compile error: " + cerr);
                    return 1;
                }
            }
        }

        renderer.begin_frame(bd.clear_r, bd.clear_g, bd.clear_b);
        renderer.draw_skybox_3d(cam);
        draw_lookdev_floor_and_grid(renderer, cam, bd, floor_v, floor_i, lights, 5);

        geai::gpu::Material3D m_metal{}; m_metal.roughness = 0.16f; m_metal.metallic = 0.94f;
        geai::gpu::Material3D m_stone{}; m_stone.roughness = 0.80f; m_stone.metallic = 0.05f;
        geai::gpu::Material3D m_glow{};  m_glow.roughness = 0.22f;  m_glow.metallic = 0.15f; m_glow.emissive = 1.65f;
        geai::gpu::Material3D m_gold{};  m_gold.roughness = 0.26f;  m_gold.metallic = 0.90f; m_gold.emissive = 0.18f;

        renderer.draw_3d_mesh_pbr(cam, metal_v.data(), static_cast<u32>(metal_v.size()),
                                  sphere_i.data(), static_cast<u32>(sphere_i.size()),
                                  m_metal, bd.sun_dir,
                                  lights.empty() ? nullptr : lights.data(),
                                  static_cast<u32>(lights.size()), &metal_xf);
        renderer.draw_3d_mesh_pbr(cam, stone_v.data(), static_cast<u32>(stone_v.size()),
                                  cube_i.data(), static_cast<u32>(cube_i.size()),
                                  m_stone, bd.sun_dir,
                                  lights.empty() ? nullptr : lights.data(),
                                  static_cast<u32>(lights.size()), &stone_xf);
        renderer.draw_3d_mesh_pbr(cam, glow_v.data(), static_cast<u32>(glow_v.size()),
                                  torus_i.data(), static_cast<u32>(torus_i.size()),
                                  m_glow, bd.sun_dir,
                                  lights.empty() ? nullptr : lights.data(),
                                  static_cast<u32>(lights.size()), &glow_xf);
        renderer.draw_3d_mesh_pbr(cam, pillar_v.data(), static_cast<u32>(pillar_v.size()),
                                  cyl_i.data(), static_cast<u32>(cyl_i.size()),
                                  m_gold, bd.sun_dir,
                                  lights.empty() ? nullptr : lights.data(),
                                  static_cast<u32>(lights.size()), &pillar_xf);

        char badge[96]{};
        if (pi == 0u) {
            std::snprintf(badge, sizeof(badge), "BEFORE: NEUTRAL");
            renderer.draw_ui_rect_screen(8.0f, 8.0f, 180.0f, 24.0f, 0.08f, 0.04f, 0.04f, 0.84f);
            renderer.draw_text_screen(15.0f, 13.0f, 1.05f, 1.0f, 0.65f, 0.58f, 1.0f, badge);
        } else {
            std::snprintf(badge, sizeof(badge), "AFTER: %s", recipe.name.c_str());
            renderer.draw_ui_rect_screen(8.0f, 8.0f, 220.0f, 24.0f, 0.03f, 0.08f, 0.12f, 0.84f);
            renderer.draw_text_screen(15.0f, 13.0f, 1.05f, 0.42f, 0.96f, 0.82f, 1.0f, badge);
        }

        renderer.end_frame();
        if (!renderer.readback_rgb24(rgb24)) {
            renderer.shutdown();
            print_json_error("Failed to read back fx-preview frame");
            return 1;
        }
        if (audit_visual) {
            const usize fp = static_cast<usize>(width) * static_cast<usize>(height);
            const usize base = static_cast<usize>(pi) * fp * 4u;
            for (usize px = 0u; px < fp; ++px) {
                strip_rgba[base + px * 4u + 0u] = rgb24[px * 3u + 0u];
                strip_rgba[base + px * 4u + 1u] = rgb24[px * 3u + 1u];
                strip_rgba[base + px * 4u + 2u] = rgb24[px * 3u + 2u];
            }
        }
        strip.push_frame(rgb24.data());
    }

    renderer.shutdown();

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path(), ec);
    if (!strip.save_png(out_path)) {
        print_json_error("Failed to save fx-preview PNG: " + out_path);
        return 1;
    }

    u32 visual_score = 0u;
    bool visual_pass = true;
    if (audit_visual && !strip_rgba.empty()) {
        const auto audit = geai::qa::audit_rgba8_strip(strip_rgba.data(), width, height, 2u, style_prof.qa);
        visual_score = audit.quality_score;
        visual_pass = audit.pass;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"fx-preview\""
              << ",\"name\":\"" << json_escape(recipe.name) << "\""
              << ",\"tonemap_mode\":\"" << json_escape(recipe.tonemap_mode) << "\""
              << ",\"frames\":2";
    if (audit_visual) {
        std::cout << ",\"visual_score\":" << visual_score
                  << ",\"visual_audit_passed\":" << (visual_pass ? "true" : "false");
    }
    std::cout << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

}  // namespace geai::agent
