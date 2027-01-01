#include "agent/agent_common.hpp"
#include "agent/lookdev_stage.hpp"

#include "geai/anti_slop.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/style.hpp"
#include "geai/vfx_lab.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

void print_vfx_validation_json(std::string_view cmd_name,
                               const std::string& recipe_name,
                               const geai::vfx::ValidationReport& rep) {
    std::cout << "{\"ok\":" << (rep.ok ? "true" : "false")
              << ",\"command\":\"" << json_escape(cmd_name) << "\""
              << ",\"name\":\"" << json_escape(recipe_name) << "\""
              << ",\"emitter_count\":" << rep.emitter_count
              << ",\"estimated_peak_particles\":" << rep.estimated_peak_particles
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

int cmd_vfx_init(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent vfx-init <out.vfx.json> [--preset fire|explosion|magic_portal|sparks|smoke] [--overwrite]");
        return 1;
    }

    std::string out_path;
    std::string preset = "fire";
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
        print_json_error("Missing <out.vfx.json> path");
        return 1;
    }

    std::string json_text;
    if (!geai::vfx::build_preset_json(preset, json_text)) {
        print_json_error("Unknown VFX preset '" + preset + "' (fire|explosion|magic_portal|sparks|smoke)");
        return 1;
    }

    std::string write_err;
    if (!write_text_file_with_overwrite(fs::path(out_path), json_text, overwrite, write_err)) {
        print_json_error(write_err);
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"vfx-init\""
              << ",\"preset\":\"" << json_escape(preset) << "\""
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

int cmd_vfx_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent vfx-validate <file.vfx.json>");
        return 1;
    }

    const std::string path = argv[2];
    std::string text;
    std::string read_err;
    if (!read_text_file(path, text, read_err)) {
        print_json_error("Failed to read VFX recipe: " + read_err);
        return 1;
    }

    geai::vfx::VfxRecipe recipe{};
    std::vector<std::string> parse_errs;
    if (!geai::vfx::parse_vfx_json(text, recipe, parse_errs)) {
        geai::vfx::ValidationReport rep{};
        rep.errors = std::move(parse_errs);
        print_vfx_validation_json("vfx-validate", recipe.name, rep);
        return 1;
    }

    const auto rep = geai::vfx::validate_vfx(recipe);
    print_vfx_validation_json("vfx-validate", recipe.name, rep);
    return rep.ok ? 0 : 1;
}

int cmd_vfx_preview(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent vfx-preview <file.vfx.json> --out <strip.png> [--frames N] [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset|file>]");
        return 1;
    }

    std::string vfx_path;
    std::string out_path = "vfx_preview.png";
    std::string backdrop_override;
    std::string style_spec = "tactical_clean";
    u32 frames = 6u;
    u32 width = 320u;
    u32 height = 240u;
    bool audit_visual = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], frames) || frames < 1u || frames > 16u) {
                print_json_error("Invalid --frames (1..16)");
                return 1;
            }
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
        } else if (vfx_path.empty()) {
            vfx_path = std::string(arg);
        } else {
            print_json_error("Unexpected extra argument: " + std::string(arg));
            return 1;
        }
    }

    if (vfx_path.empty()) {
        print_json_error("Missing <file.vfx.json> argument");
        return 1;
    }

    std::string text;
    std::string read_err;
    if (!read_text_file(vfx_path, text, read_err)) {
        print_json_error("Failed to read VFX recipe: " + read_err);
        return 1;
    }

    geai::vfx::VfxRecipe recipe{};
    std::vector<std::string> parse_errs;
    if (!geai::vfx::parse_vfx_json(text, recipe, parse_errs)) {
        print_json_error(parse_errs.empty() ? "Invalid VFX JSON" : parse_errs[0]);
        return 1;
    }

    if (!backdrop_override.empty()) {
        recipe.backdrop = backdrop_override;
    }

    const auto rep = geai::vfx::validate_vfx(recipe);
    if (!rep.ok) {
        print_vfx_validation_json("vfx-preview", recipe.name, rep);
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

    geai::gpu::DirectionalLight3D dir_light{};
    dir_light.enabled = true;
    dir_light.dir = bd.sun_dir;
    dir_light.r = bd.sky.sun_r;
    dir_light.g = bd.sky.sun_g;
    dir_light.b = bd.sky.sun_b;
    dir_light.intensity = bd.sky.sun_intensity;
    dir_light.ambient = 0.22f;
    renderer.set_directional_light_3d(dir_light);

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = recipe.post_process.enable_bloom;
    pp.bloom_threshold = recipe.post_process.bloom_threshold;
    pp.bloom_intensity = recipe.post_process.bloom_intensity;
    pp.exposure = recipe.post_process.exposure;
    pp.ssao_strength = 0.28f;
    pp.sharpen_strength = 0.22f;
    renderer.set_post_process(pp);

    geai::gpu::Camera3D cam{};
    cam.pos = {recipe.camera.pos[0], recipe.camera.pos[1], recipe.camera.pos[2]};
    cam.target = {recipe.camera.target[0], recipe.camera.target[1], recipe.camera.target[2]};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fov_deg = recipe.camera.fov_deg;
    cam.near_z = 0.1f;
    cam.far_z = 120.0f;

    // Cache reusable unit meshes for studio floor, pedestal, and 3D particle debris.
    std::vector<geai::gpu::MeshVertex3D> floor_v, cube_v, sphere_v, cone_v, torus_v, tinted_v;
    std::vector<u32> floor_i, cube_i, sphere_i, cone_i, torus_i;
    geai::gpu::build_plane_mesh(28.0f, 28.0f, bd.floor_color[0], bd.floor_color[1], bd.floor_color[2], floor_v, floor_i);
    geai::gpu::build_cube_mesh(1.0f, 1.0f, 1.0f, 1.0f, cube_v, cube_i);
    geai::gpu::build_sphere_mesh(0.5f, 8u, 12u, 1.0f, 1.0f, 1.0f, sphere_v, sphere_i);
    geai::gpu::build_cone_mesh(0.5f, 1.0f, 12u, 1.0f, 1.0f, 1.0f, cone_v, cone_i);
    geai::gpu::build_torus_mesh(0.45f, 0.15f, 16u, 8u, 1.0f, 1.0f, 1.0f, torus_v, torus_i);

    std::vector<geai::gpu::MeshVertex3D> pedestal_v;
    tint_vertices(cube_v, bd.pedestal_color[0], bd.pedestal_color[1], bd.pedestal_color[2], 1.0f, pedestal_v);
    const geai::gpu::Mat4 pedestal_mat = geai::gpu::Mat4::multiply(
        geai::gpu::Mat4::scale(1.1f, 0.22f, 1.1f),
        geai::gpu::Mat4::translation(0.0f, 0.11f, 0.0f));

    geai::vfx::VfxSimulation sim;
    sim.init(recipe);

    geai::gpu::KeyframeStrip strip;
    strip.init(width, height, frames);

    std::vector<u8> rgb24;
    std::vector<u8> strip_rgba;
    if (audit_visual) {
        strip_rgba.resize(static_cast<usize>(width) * static_cast<usize>(height) * static_cast<usize>(frames) * 4u, 255u);
    }

    std::vector<geai::gpu::Billboard3D> billboards;
    billboards.reserve(1024u);

    constexpr f32 kDt = 1.0f / 60.0f;
    u32 captured_count = 0u;
    for (u32 fi = 0u; fi < frames; ++fi) {
        // Sample inside (0.05..0.95) * duration_sec so bursts/continuous layers are visible from frame 0.
        const f32 frac = (frames == 1u)
                             ? 0.45f
                             : (0.06f + 0.88f * (static_cast<f32>(fi) / static_cast<f32>(frames - 1u)));
        const f32 target_t = std::max(kDt, recipe.duration_sec * frac);
        while (sim.sim_time() + 1e-4f < target_t) {
            const f32 step_dt = std::min(kDt, target_t - sim.sim_time());
            sim.step(std::max(step_dt, 1e-4f));
        }

        // Pre-pass: compute dynamic emissive particle light so floor, pedestal & debris receive live glow.
        std::vector<geai::gpu::PointLight3D> frame_lights = bd.lights;
        f32 lx = 0.0f, ly = 0.0f, lz = 0.0f, lr = 0.0f, lg = 0.0f, lb = 0.0f, lw = 0.0f;
        for (const auto& p : sim.particles()) {
            const f32 life_t = std::clamp(p.age / std::max(p.max_life, 0.001f), 0.0f, 1.0f);
            const f32 sz = p.size_start + (p.size_end - p.size_start) * life_t;
            if (sz <= 0.0005f || p.emissive <= 0.25f) {
                continue;
            }
            const f32 ca = p.start_rgba[3] + (p.end_rgba[3] - p.start_rgba[3]) * life_t;
            if (ca <= 0.1f) {
                continue;
            }
            const f32 cr = p.start_rgba[0] + (p.end_rgba[0] - p.start_rgba[0]) * life_t;
            const f32 cg = p.start_rgba[1] + (p.end_rgba[1] - p.start_rgba[1]) * life_t;
            const f32 cb = p.start_rgba[2] + (p.end_rgba[2] - p.start_rgba[2]) * life_t;
            const f32 w = ca * p.emissive;
            lx += p.px * w;
            ly += p.py * w;
            lz += p.pz * w;
            lr += cr * w;
            lg += cg * w;
            lb += cb * w;
            lw += w;
        }
        if (lw > 0.01f) {
            geai::gpu::PointLight3D vfx_light{};
            vfx_light.pos = {lx / lw, std::max(0.45f, ly / lw), lz / lw};
            vfx_light.radius = 9.0f;
            vfx_light.r = std::clamp(lr / lw, 0.0f, 1.5f);
            vfx_light.g = std::clamp(lg / lw, 0.0f, 1.5f);
            vfx_light.b = std::clamp(lb / lw, 0.0f, 1.5f);
            vfx_light.intensity = std::min(3.5f, 0.65f + std::sqrt(lw) * 0.25f);
            frame_lights.push_back(vfx_light);
        }

        renderer.begin_frame(bd.clear_r, bd.clear_g, bd.clear_b);
        renderer.draw_skybox_3d(cam);

        // Studio floor, grid & reference pedestal (illuminated by live frame_lights)
        draw_lookdev_floor_and_grid(renderer, cam, bd, floor_v, floor_i, frame_lights, 4);

        geai::gpu::Material3D ped_mat{};
        ped_mat.roughness = 0.58f;
        ped_mat.metallic = 0.28f;
        renderer.draw_3d_mesh_pbr(cam,
                                  pedestal_v.data(), static_cast<u32>(pedestal_v.size()),
                                  cube_i.data(), static_cast<u32>(cube_i.size()),
                                  ped_mat, bd.sun_dir,
                                  frame_lights.empty() ? nullptr : frame_lights.data(),
                                  static_cast<u32>(frame_lights.size()),
                                  &pedestal_mat);

        billboards.clear();
        for (const auto& p : sim.particles()) {
            const f32 life_t = std::clamp(p.age / std::max(p.max_life, 0.001f), 0.0f, 1.0f);
            const f32 sz = p.size_start + (p.size_end - p.size_start) * life_t;
            if (sz <= 0.0005f) {
                continue;
            }
            const f32 cr = p.start_rgba[0] + (p.end_rgba[0] - p.start_rgba[0]) * life_t;
            const f32 cg = p.start_rgba[1] + (p.end_rgba[1] - p.start_rgba[1]) * life_t;
            const f32 cb = p.start_rgba[2] + (p.end_rgba[2] - p.start_rgba[2]) * life_t;
            const f32 ca = p.start_rgba[3] + (p.end_rgba[3] - p.start_rgba[3]) * life_t;

            if (p.mesh_kind_id == static_cast<u8>(geai::vfx::MeshKind::Billboard)) {
                geai::gpu::Billboard3D bb{};
                bb.pos = {p.px, p.py, p.pz};
                bb.size = sz;
                bb.r = cr;
                bb.g = cg;
                bb.b = cb;
                bb.a = ca;
                bb.emissive = p.emissive;
                bb.texture_id = 0u;
                bb.blend = p.additive ? geai::gpu::BlendMode::Additive : geai::gpu::BlendMode::Alpha;
                billboards.push_back(bb);
            } else {
                const auto* vp = &cube_v;
                const auto* ip = &cube_i;
                if (p.mesh_kind_id == static_cast<u8>(geai::vfx::MeshKind::Sphere)) { vp = &sphere_v; ip = &sphere_i; }
                else if (p.mesh_kind_id == static_cast<u8>(geai::vfx::MeshKind::Cone)) { vp = &cone_v; ip = &cone_i; }
                else if (p.mesh_kind_id == static_cast<u8>(geai::vfx::MeshKind::Torus)) { vp = &torus_v; ip = &torus_i; }

                tint_vertices(*vp, cr, cg, cb, ca, tinted_v);
                const geai::gpu::Mat4 rot_xy = geai::gpu::Mat4::multiply(
                    geai::gpu::Mat4::rotation_y(p.ry),
                    geai::gpu::Mat4::rotation_x(p.rx));
                const geai::gpu::Mat4 rot_xyz = geai::gpu::Mat4::multiply(
                    geai::gpu::Mat4::rotation_z(p.rz), rot_xy);
                const geai::gpu::Mat4 rs = geai::gpu::Mat4::multiply(
                    geai::gpu::Mat4::scale(sz, sz, sz), rot_xyz);
                const geai::gpu::Mat4 model = geai::gpu::Mat4::multiply(
                    rs, geai::gpu::Mat4::translation(p.px, p.py, p.pz));

                geai::gpu::Material3D pmat{};
                pmat.roughness = 0.45f;
                pmat.metallic = 0.15f;
                pmat.emissive = p.emissive;
                if (ca < 0.99f || p.additive) {
                    pmat.alpha_mode = geai::gpu::AlphaMode3D::Blend;
                }
                renderer.draw_3d_mesh_pbr(cam,
                                          tinted_v.data(), static_cast<u32>(tinted_v.size()),
                                          ip->data(), static_cast<u32>(ip->size()),
                                          pmat, bd.sun_dir,
                                          frame_lights.empty() ? nullptr : frame_lights.data(),
                                          static_cast<u32>(frame_lights.size()),
                                          &model);
            }
        }

        if (!billboards.empty()) {
            renderer.draw_3d_billboards(cam, billboards.data(), static_cast<u32>(billboards.size()));
        }

        // Frame timestamp & active particle badge for quick visual inspection
        char label[64]{};
        std::snprintf(label, sizeof(label), "t=%.2fs  n=%u", sim.sim_time(), static_cast<u32>(sim.particles().size()));
        renderer.draw_ui_rect_screen(6.0f, 6.0f, 124.0f, 22.0f, 0.02f, 0.03f, 0.06f, 0.82f);
        renderer.draw_text_screen(12.0f, 10.0f, 1.0f, 0.48f, 0.94f, 1.0f, 1.0f, label);

        renderer.end_frame();
        if (!renderer.readback_rgb24(rgb24)) {
            renderer.shutdown();
            print_json_error("Failed to read back vfx-preview frame");
            return 1;
        }
        if (audit_visual) {
            const usize frame_pixels = static_cast<usize>(width) * static_cast<usize>(height);
            const usize base_off = static_cast<usize>(fi) * frame_pixels * 4u;
            for (usize px = 0u; px < frame_pixels; ++px) {
                strip_rgba[base_off + px * 4u + 0u] = rgb24[px * 3u + 0u];
                strip_rgba[base_off + px * 4u + 1u] = rgb24[px * 3u + 1u];
                strip_rgba[base_off + px * 4u + 2u] = rgb24[px * 3u + 2u];
            }
        }
        strip.push_frame(rgb24.data());
        ++captured_count;
    }

    renderer.shutdown();

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    if (!strip.save_png(out_path)) {
        print_json_error("Failed to save vfx-preview PNG: " + out_path);
        return 1;
    }

    u32 visual_score = 0u;
    bool visual_pass = true;
    if (audit_visual && !strip_rgba.empty()) {
        const auto audit = geai::qa::audit_rgba8_strip(strip_rgba.data(), width, height, frames, style_prof.qa);
        visual_score = audit.quality_score;
        visual_pass = audit.pass;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"vfx-preview\""
              << ",\"name\":\"" << json_escape(recipe.name) << "\""
              << ",\"backdrop\":\"" << json_escape(recipe.backdrop) << "\""
              << ",\"frames\":" << captured_count
              << ",\"width\":" << width
              << ",\"height\":" << height
              << ",\"peak_particles\":" << sim.peak_particles()
              << ",\"state_hash\":\"" << format_hex_u64(sim.state_hash()) << "\"";
    if (audit_visual) {
        std::cout << ",\"visual_score\":" << visual_score
                  << ",\"visual_audit_passed\":" << (visual_pass ? "true" : "false");
    }
    std::cout << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

}  // namespace geai::agent
