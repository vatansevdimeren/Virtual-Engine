#include "agent/agent_common.hpp"
#include "agent/lookdev_stage.hpp"

#include "geai/anti_slop.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/material_lab.hpp"
#include "geai/style.hpp"

#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

void print_mat_validation_json(std::string_view cmd_name,
                               const std::string& mat_name,
                               const geai::matlab::ValidationReport& rep) {
    std::cout << "{\"ok\":" << (rep.ok ? "true" : "false")
              << ",\"command\":\"" << json_escape(cmd_name) << "\""
              << ",\"name\":\"" << json_escape(mat_name) << "\""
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

int cmd_mat_init(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent mat-init <out.mat.json> [--preset brushed_steel|obsidian_stone|neon_emissive|toon_hero|gold_alloy|matte_wood] [--overwrite]");
        return 1;
    }

    std::string out_path;
    std::string preset = "brushed_steel";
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
        print_json_error("Missing <out.mat.json> path");
        return 1;
    }

    std::string json_text;
    if (!geai::matlab::build_preset_json(preset, json_text)) {
        print_json_error("Unknown material preset '" + preset + "' (brushed_steel|obsidian_stone|neon_emissive|toon_hero|gold_alloy|matte_wood)");
        return 1;
    }

    std::string write_err;
    if (!write_text_file_with_overwrite(fs::path(out_path), json_text, overwrite, write_err)) {
        print_json_error(write_err);
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"mat-init\""
              << ",\"preset\":\"" << json_escape(preset) << "\""
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

int cmd_mat_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent mat-validate <file.mat.json>");
        return 1;
    }

    const std::string path = argv[2];
    std::string text, read_err;
    if (!read_text_file(path, text, read_err)) {
        print_json_error("Failed to read material recipe: " + read_err);
        return 1;
    }

    geai::matlab::MaterialRecipe recipe{};
    std::vector<std::string> parse_errs;
    if (!geai::matlab::parse_material_json(text, recipe, parse_errs)) {
        geai::matlab::ValidationReport rep{};
        rep.errors = std::move(parse_errs);
        print_mat_validation_json("mat-validate", recipe.name, rep);
        return 1;
    }

    const auto rep = geai::matlab::validate_material(recipe);
    print_mat_validation_json("mat-validate", recipe.name, rep);
    return rep.ok ? 0 : 1;
}

int cmd_mat_preview(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent mat-preview <file.mat.json> --out <strip.png> [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset|file>]");
        return 1;
    }

    std::string mat_path;
    std::string out_path = "mat_preview.png";
    std::string backdrop_override;
    std::string style_spec = "tactical_clean";
    u32 width = 360u;
    u32 height = 270u;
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
        } else if (mat_path.empty()) {
            mat_path = std::string(arg);
        } else {
            print_json_error("Unexpected extra argument: " + std::string(arg));
            return 1;
        }
    }

    if (mat_path.empty()) {
        print_json_error("Missing <file.mat.json> argument");
        return 1;
    }

    std::string text, read_err;
    if (!read_text_file(mat_path, text, read_err)) {
        print_json_error("Failed to read material recipe: " + read_err);
        return 1;
    }

    geai::matlab::MaterialRecipe recipe{};
    std::vector<std::string> parse_errs;
    if (!geai::matlab::parse_material_json(text, recipe, parse_errs)) {
        print_json_error(parse_errs.empty() ? "Invalid material JSON" : parse_errs[0]);
        return 1;
    }
    if (!backdrop_override.empty()) {
        recipe.backdrop = backdrop_override;
    }

    const auto rep = geai::matlab::validate_material(recipe);
    if (!rep.ok) {
        print_mat_validation_json("mat-preview", recipe.name, rep);
        return 1;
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

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = (recipe.emissive > 0.25f);
    pp.bloom_threshold = 0.78f;
    pp.bloom_intensity = 0.60f;
    pp.exposure = 1.12f;
    pp.ssao_strength = 0.36f;
    pp.sharpen_strength = 0.24f;
    pp.toon_outline_r = recipe.outline_color[0];
    pp.toon_outline_g = recipe.outline_color[1];
    pp.toon_outline_b = recipe.outline_color[2];
    renderer.set_post_process(pp);

    u32 albedo_tex_id = 0u;
    if (recipe.pattern != "none") {
        std::vector<u8> pat_rgba;
        if (geai::matlab::generate_pattern_rgba8(recipe.pattern, recipe.pattern_contrast, pat_rgba)) {
            albedo_tex_id = renderer.create_texture_rgba8(
                geai::matlab::kPatternTexSize, geai::matlab::kPatternTexSize, pat_rgba.data(), false);
        }
    }

    const geai::gpu::Material3D mat = geai::matlab::to_gpu_material(recipe, albedo_tex_id);

    std::vector<geai::gpu::MeshVertex3D> floor_v, cube_v, sphere_v, cyl_v, torus_v, ped_v;
    std::vector<geai::gpu::MeshVertex3D> sphere_tv, cube_tv, cyl_tv, torus_tv;
    std::vector<u32> floor_i, cube_i, sphere_i, cyl_i, torus_i;
    geai::gpu::build_plane_mesh(28.0f, 28.0f, bd.floor_color[0], bd.floor_color[1], bd.floor_color[2], floor_v, floor_i);
    geai::gpu::build_cube_mesh(1.0f, 1.0f, 1.0f, 1.0f, cube_v, cube_i);
    geai::gpu::build_sphere_mesh(0.95f, 24u, 36u, 1.0f, 1.0f, 1.0f, sphere_v, sphere_i);
    geai::gpu::build_cylinder_mesh(0.45f, 1.25f, 24u, 1.0f, 1.0f, 1.0f, cyl_v, cyl_i);
    geai::gpu::build_torus_mesh(0.60f, 0.20f, 28u, 14u, 1.0f, 1.0f, 1.0f, torus_v, torus_i);

    tint_vertices(cube_v, bd.pedestal_color[0], bd.pedestal_color[1], bd.pedestal_color[2], 1.0f, ped_v);
    tint_vertices(sphere_v, recipe.base_color[0], recipe.base_color[1], recipe.base_color[2], recipe.base_color[3], sphere_tv);
    tint_vertices(cube_v, recipe.base_color[0], recipe.base_color[1], recipe.base_color[2], recipe.base_color[3], cube_tv);
    tint_vertices(cyl_v, recipe.base_color[0], recipe.base_color[1], recipe.base_color[2], recipe.base_color[3], cyl_tv);
    tint_vertices(torus_v, recipe.base_color[0], recipe.base_color[1], recipe.base_color[2], recipe.base_color[3], torus_tv);

    const geai::gpu::Mat4 ped_mat_xf = geai::gpu::Mat4::multiply(
        geai::gpu::Mat4::scale(1.6f, 0.28f, 1.6f),
        geai::gpu::Mat4::translation(0.0f, 0.14f, 0.0f));
    const geai::gpu::Mat4 ball_xf = geai::gpu::Mat4::translation(0.0f, 1.23f, 0.0f);

    const geai::gpu::Camera3D cam_hero{{0.0f, 1.85f, -3.9f}, {0.0f, 1.15f, 0.0f}, {0.0f, 1.0f, 0.0f}, 42.0f, 0.1f, 80.0f};
    const geai::gpu::Camera3D cam_multi{{0.0f, 2.35f, -5.2f}, {0.0f, 0.95f, 0.0f}, {0.0f, 1.0f, 0.0f}, 46.0f, 0.1f, 80.0f};

    constexpr u32 kPanels = 3u;
    const char* labels[kPanels] = {"SHADERBALL", "LIGHT ROTATED", "MULTI-SHAPE"};

    geai::gpu::KeyframeStrip strip;
    strip.init(width, height, kPanels);
    std::vector<u8> rgb24;
    std::vector<u8> strip_rgba;
    if (audit_visual) {
        strip_rgba.resize(static_cast<usize>(width) * static_cast<usize>(height) * static_cast<usize>(kPanels) * 4u, 255u);
    }

    for (u32 pi = 0u; pi < kPanels; ++pi) {
        std::vector<geai::gpu::PointLight3D> lights = bd.lights;
        geai::gpu::Vec3 sun_dir = bd.sun_dir;
        if (pi == 1u) {
            sun_dir = {-0.62f, 0.56f, 0.54f};
            lights.clear();
            lights.push_back({{-3.2f, 3.6f, 2.6f}, 16.0f, 1.0f, 0.88f, 0.72f, 2.4f});
            lights.push_back({{3.4f, 2.4f, -2.8f}, 14.0f, 0.50f, 0.76f, 1.0f, 1.6f});
        }

        geai::gpu::DirectionalLight3D dir_light{};
        dir_light.enabled = true;
        dir_light.dir = sun_dir;
        dir_light.r = bd.sky.sun_r;
        dir_light.g = bd.sky.sun_g;
        dir_light.b = bd.sky.sun_b;
        dir_light.intensity = bd.sky.sun_intensity;
        dir_light.ambient = 0.24f;
        renderer.set_directional_light_3d(dir_light);

        const auto& cam = (pi == 2u) ? cam_multi : cam_hero;
        renderer.begin_frame(bd.clear_r, bd.clear_g, bd.clear_b);
        renderer.draw_skybox_3d(cam);
        draw_lookdev_floor_and_grid(renderer, cam, bd, floor_v, floor_i, lights, 4);

        geai::gpu::Material3D ped_mat{};
        ped_mat.roughness = 0.65f;
        ped_mat.metallic = 0.18f;

        if (pi < 2u) {
            renderer.draw_3d_mesh_pbr(cam, ped_v.data(), static_cast<u32>(ped_v.size()),
                                      cube_i.data(), static_cast<u32>(cube_i.size()),
                                      ped_mat, sun_dir,
                                      lights.empty() ? nullptr : lights.data(),
                                      static_cast<u32>(lights.size()), &ped_mat_xf);
            renderer.draw_3d_mesh_pbr(cam, sphere_tv.data(), static_cast<u32>(sphere_tv.size()),
                                      sphere_i.data(), static_cast<u32>(sphere_i.size()),
                                      mat, sun_dir,
                                      lights.empty() ? nullptr : lights.data(),
                                      static_cast<u32>(lights.size()), &ball_xf);
        } else {
            const geai::gpu::Mat4 cube_xf = geai::gpu::Mat4::multiply(
                geai::gpu::Mat4::rotation_y(0.45f),
                geai::gpu::Mat4::translation(-1.65f, 0.52f, 0.0f));
            const geai::gpu::Mat4 torus_xf = geai::gpu::Mat4::multiply(
                geai::gpu::Mat4::rotation_x(0.85f),
                geai::gpu::Mat4::translation(0.0f, 0.92f, 0.0f));
            const geai::gpu::Mat4 cyl_xf = geai::gpu::Mat4::translation(1.65f, 0.64f, 0.0f);

            renderer.draw_3d_mesh_pbr(cam, cube_tv.data(), static_cast<u32>(cube_tv.size()),
                                      cube_i.data(), static_cast<u32>(cube_i.size()),
                                      mat, sun_dir,
                                      lights.empty() ? nullptr : lights.data(),
                                      static_cast<u32>(lights.size()), &cube_xf);
            renderer.draw_3d_mesh_pbr(cam, torus_tv.data(), static_cast<u32>(torus_tv.size()),
                                      torus_i.data(), static_cast<u32>(torus_i.size()),
                                      mat, sun_dir,
                                      lights.empty() ? nullptr : lights.data(),
                                      static_cast<u32>(lights.size()), &torus_xf);
            renderer.draw_3d_mesh_pbr(cam, cyl_tv.data(), static_cast<u32>(cyl_tv.size()),
                                      cyl_i.data(), static_cast<u32>(cyl_i.size()),
                                      mat, sun_dir,
                                      lights.empty() ? nullptr : lights.data(),
                                      static_cast<u32>(lights.size()), &cyl_xf);
        }

        renderer.draw_ui_rect_screen(8.0f, 8.0f, 150.0f, 22.0f, 0.02f, 0.03f, 0.06f, 0.84f);
        renderer.draw_text_screen(14.0f, 12.0f, 1.0f, 0.94f, 0.88f, 0.56f, 1.0f, labels[pi]);

        renderer.end_frame();
        if (!renderer.readback_rgb24(rgb24)) {
            if (albedo_tex_id != 0u) renderer.destroy_texture(albedo_tex_id);
            renderer.shutdown();
            print_json_error("Failed to read back mat-preview frame");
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

    if (albedo_tex_id != 0u) renderer.destroy_texture(albedo_tex_id);
    renderer.shutdown();

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path(), ec);
    if (!strip.save_png(out_path)) {
        print_json_error("Failed to save mat-preview PNG: " + out_path);
        return 1;
    }

    u32 visual_score = 0u;
    bool visual_pass = true;
    if (audit_visual && !strip_rgba.empty()) {
        const auto audit = geai::qa::audit_rgba8_strip(strip_rgba.data(), width, height, kPanels, style_prof.qa);
        visual_score = audit.quality_score;
        visual_pass = audit.pass;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"mat-preview\""
              << ",\"name\":\"" << json_escape(recipe.name) << "\""
              << ",\"shading_mode\":\"" << json_escape(recipe.shading_mode) << "\""
              << ",\"pattern\":\"" << json_escape(recipe.pattern) << "\""
              << ",\"frames\":" << kPanels;
    if (audit_visual) {
        std::cout << ",\"visual_score\":" << visual_score
                  << ",\"visual_audit_passed\":" << (visual_pass ? "true" : "false");
    }
    std::cout << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

}  // namespace geai::agent
