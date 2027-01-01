#include "agent/agent_common.hpp"

#include "geai/anti_slop.hpp"
#include "geai/gltf.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/level_3d.hpp"
#include "geai/style.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

constexpr f32 kPiL3 = 3.14159265359f;
constexpr f32 kDegToRadL3 = kPiL3 / 180.0f;

geai::gpu::Mat4 make_trs_row_major(const f32 pos[3], const f32 rot_deg[3], const f32 scl[3]) noexcept {
    const f32 rx = rot_deg[0] * kDegToRadL3;
    const f32 ry = rot_deg[1] * kDegToRadL3;
    const f32 rz = rot_deg[2] * kDegToRadL3;
    const f32 cx = std::cos(rx), sx = std::sin(rx);
    const f32 cy = std::cos(ry), sy = std::sin(ry);
    const f32 cz = std::cos(rz), sz = std::sin(rz);

    // Build column-vector R = Rz * Ry * Rx, then transpose into row-major v * M convention
    const f32 r00 = cz * cy;
    const f32 r01 = cz * sy * sx - sz * cx;
    const f32 r02 = cz * sy * cx + sz * sx;
    const f32 r10 = sz * cy;
    const f32 r11 = sz * sy * sx + cz * cx;
    const f32 r12 = sz * sy * cx - cz * sx;
    const f32 r20 = -sy;
    const f32 r21 = cy * sx;
    const f32 r22 = cy * cx;

    geai::gpu::Mat4 out{};
    out.m[0]  = r00 * scl[0]; out.m[1]  = r10 * scl[0]; out.m[2]  = r20 * scl[0]; out.m[3]  = 0.0f;
    out.m[4]  = r01 * scl[1]; out.m[5]  = r11 * scl[1]; out.m[6]  = r21 * scl[1]; out.m[7]  = 0.0f;
    out.m[8]  = r02 * scl[2]; out.m[9]  = r12 * scl[2]; out.m[10] = r22 * scl[2]; out.m[11] = 0.0f;
    out.m[12] = pos[0];       out.m[13] = pos[1];       out.m[14] = pos[2];       out.m[15] = 1.0f;
    return out;
}

void build_ramp_mesh(std::vector<geai::gpu::MeshVertex3D>& v, std::vector<u32>& idx) {
    v.clear();
    idx.clear();
    auto push_v = [&](f32 x, f32 y, f32 z, f32 nx, f32 ny, f32 nz) {
        geai::gpu::MeshVertex3D mv{};
        mv.px = x; mv.py = y; mv.pz = z;
        const f32 l = std::sqrt(nx * nx + ny * ny + nz * nz);
        mv.nx = (l > 1e-5f) ? nx / l : 0.0f;
        mv.ny = (l > 1e-5f) ? ny / l : 1.0f;
        mv.nz = (l > 1e-5f) ? nz / l : 0.0f;
        mv.r = 1.0f; mv.g = 1.0f; mv.b = 1.0f; mv.a = 1.0f;
        v.push_back(mv);
    };
    auto quad = [&](f32 x0, f32 y0, f32 z0, f32 x1, f32 y1, f32 z1,
                    f32 x2, f32 y2, f32 z2, f32 x3, f32 y3, f32 z3,
                    f32 nx, f32 ny, f32 nz) {
        const u32 b = static_cast<u32>(v.size());
        push_v(x0, y0, z0, nx, ny, nz);
        push_v(x1, y1, z1, nx, ny, nz);
        push_v(x2, y2, z2, nx, ny, nz);
        push_v(x3, y3, z3, nx, ny, nz);
        idx.push_back(b + 0u); idx.push_back(b + 2u); idx.push_back(b + 1u);
        idx.push_back(b + 0u); idx.push_back(b + 3u); idx.push_back(b + 2u);
    };
    // Slope (-Z low, +Z high)
    quad(-0.5f, -0.5f, -0.5f,  0.5f, -0.5f, -0.5f,  0.5f,  0.5f,  0.5f, -0.5f,  0.5f,  0.5f,  0.0f,  0.707f, -0.707f);
    // Back vertical face (+Z)
    quad( 0.5f, -0.5f,  0.5f, -0.5f, -0.5f,  0.5f, -0.5f,  0.5f,  0.5f,  0.5f,  0.5f,  0.5f,  0.0f,  0.0f,    1.0f);
    // Bottom
    quad(-0.5f, -0.5f,  0.5f,  0.5f, -0.5f,  0.5f,  0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f,  0.0f, -1.0f,    0.0f);
    // Left & Right triangles
    const u32 lbase = static_cast<u32>(v.size());
    push_v(-0.5f, -0.5f, -0.5f, -1.0f, 0.0f, 0.0f);
    push_v(-0.5f,  0.5f,  0.5f, -1.0f, 0.0f, 0.0f);
    push_v(-0.5f, -0.5f,  0.5f, -1.0f, 0.0f, 0.0f);
    idx.push_back(lbase); idx.push_back(lbase + 2u); idx.push_back(lbase + 1u);

    const u32 rbase = static_cast<u32>(v.size());
    push_v( 0.5f, -0.5f, -0.5f,  1.0f, 0.0f, 0.0f);
    push_v( 0.5f, -0.5f,  0.5f,  1.0f, 0.0f, 0.0f);
    push_v( 0.5f,  0.5f,  0.5f,  1.0f, 0.0f, 0.0f);
    idx.push_back(rbase); idx.push_back(rbase + 2u); idx.push_back(rbase + 1u);
}

bool project_world_to_screen(const geai::gpu::Camera3D& cam,
                             f32 wx, f32 wy, f32 wz,
                             u32 width, u32 height,
                             f32& out_sx, f32& out_sy) noexcept {
    auto sub = [](geai::gpu::Vec3 a, geai::gpu::Vec3 b) {
        return geai::gpu::Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
    };
    auto dot = [](geai::gpu::Vec3 a, geai::gpu::Vec3 b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    };
    auto cross = [](geai::gpu::Vec3 a, geai::gpu::Vec3 b) {
        return geai::gpu::Vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };
    auto norm = [](geai::gpu::Vec3 a) {
        const f32 l = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
        return (l > 1e-6f) ? geai::gpu::Vec3{a.x / l, a.y / l, a.z / l} : geai::gpu::Vec3{0.0f, 0.0f, 1.0f};
    };

    const geai::gpu::Vec3 f = norm(sub(cam.target, cam.pos));
    const geai::gpu::Vec3 r = norm(cross(cam.up, f));
    const geai::gpu::Vec3 u = cross(f, r);
    const geai::gpu::Vec3 d = sub({wx, wy, wz}, cam.pos);
    const f32 vz = dot(d, f);
    if (vz <= cam.near_z) return false;
    const f32 vx = dot(d, r);
    const f32 vy = dot(d, u);
    const f32 aspect = static_cast<f32>(width) / static_cast<f32>(std::max(1u, height));
    const f32 tan_half = std::tan(cam.fov_deg * 0.5f * kDegToRadL3);
    const f32 ndc_x = vx / (vz * tan_half * aspect);
    const f32 ndc_y = vy / (vz * tan_half);
    if (ndc_x < -1.05f || ndc_x > 1.05f || ndc_y < -1.05f || ndc_y > 1.05f) return false;
    out_sx = (ndc_x * 0.5f + 0.5f) * static_cast<f32>(width);
    out_sy = (0.5f - ndc_y * 0.5f) * static_cast<f32>(height);
    return true;
}

void print_validation_json(std::string_view cmd_name,
                           const std::string& level_name,
                           const geai::level3d::ValidationReport& rep,
                           std::string_view extra_kv = {}) {
    std::cout << "{\"ok\":" << (rep.ok ? "true" : "false")
              << ",\"command\":\"" << json_escape(cmd_name) << "\""
              << ",\"name\":\"" << json_escape(level_name) << "\""
              << ",\"geometry_count\":" << rep.geometry_count
              << ",\"prefab_count\":" << rep.prefab_count
              << ",\"light_count\":" << rep.light_count
              << ",\"nav_poly_count\":" << rep.nav_poly_count
              << ",\"spawn_count\":" << rep.spawn_count
              << ",\"estimated_triangles\":" << rep.estimated_triangles
              << ",\"objectives_total\":" << rep.objectives_total
              << ",\"objectives_reachable\":" << rep.objectives_reachable
              << ",\"navmesh_reachable\":" << (rep.navmesh_reachable ? "true" : "false")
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
    std::cout << "]" << extra_kv << "}\n";
}

} // namespace

int cmd_level3d_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent level3d-validate <level3d.json>");
        return 1;
    }
    const std::string path = argv[2];
    std::string text;
    std::string read_err;
    if (!read_text_file(path, text, read_err)) {
        print_json_error("Failed to read level3d.json: " + read_err);
        return 1;
    }

    geai::level3d::Level3D lvl;
    std::vector<std::string> parse_errs;
    if (!geai::level3d::parse_level_json(text, lvl, parse_errs)) {
        geai::level3d::ValidationReport rep{};
        rep.errors = std::move(parse_errs);
        print_validation_json("level3d-validate", lvl.name, rep);
        return 1;
    }

    const fs::path p(path);
    const std::string base_dir = p.has_parent_path() ? p.parent_path().string() : std::string{};
    const auto rep = geai::level3d::validate_level(lvl, base_dir);
    print_validation_json("level3d-validate", lvl.name, rep);
    return rep.ok ? 0 : 1;
}

int cmd_level3d_patch(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: geai_agent level3d-patch <level3d.json> <patch.json> [--out <out.json>]");
        return 1;
    }
    const std::string level_path = argv[2];
    const std::string patch_path = argv[3];
    std::string out_path;
    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    std::string level_text, patch_text, err;
    if (!read_text_file(level_path, level_text, err)) {
        print_json_error("Failed to read level file: " + err);
        return 1;
    }
    if (!read_text_file(patch_path, patch_text, err)) {
        print_json_error("Failed to read patch file: " + err);
        return 1;
    }

    const fs::path lp(level_path);
    const std::string base_dir = lp.has_parent_path() ? lp.parent_path().string() : std::string{};
    std::string patched_json;
    geai::level3d::ValidationReport rep;
    const bool ok = geai::level3d::apply_level_patch_json(level_text, patch_text, base_dir, patched_json, rep);
    if (!ok) {
        print_validation_json("level3d-patch", "", rep);
        return 1;
    }

    if (!out_path.empty()) {
        const fs::path dst(out_path);
        const fs::path tmp_path(out_path + ".tmp");
        std::error_code ec;
        if (dst.has_parent_path()) fs::create_directories(dst.parent_path(), ec);
        {
            std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
            if (!f) {
                print_json_error("Failed to write patched level: " + out_path);
                return 1;
            }
            f.write(patched_json.data(), static_cast<std::streamsize>(patched_json.size()));
            f.flush();
            if (!f.good()) {
                f.close();
                std::error_code rm_ec;
                fs::remove(tmp_path, rm_ec);
                print_json_error("Failed to write patched level: " + out_path);
                return 1;
            }
        }
        fs::rename(tmp_path, dst, ec);
        if (ec) {
            std::error_code rm_ec;
            fs::remove(tmp_path, rm_ec);
            print_json_error("Failed to atomically replace patched level: " + out_path + ": " + ec.message());
            return 1;
        }
    }

    std::string extra;
    if (!out_path.empty()) {
        extra = ",\"out\":\"" + json_escape(normalize_slashes(out_path)) + "\"";
    }
    print_validation_json("level3d-patch", "", rep, extra);
    return 0;
}

int cmd_level3d_preview(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent level3d-preview <level3d.json> --out <preview.png> [--multi-cam] [--som] [--width W] [--height H] [--audit-visual]");
        return 1;
    }
    std::string level_path;
    std::string out_path = "level3d_preview.png";
    bool multi_cam = false;
    bool som_overlay = false;
    bool audit_visual = false;
    u32 width = 640u;
    u32 height = 360u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--multi-cam") {
            multi_cam = true;
        } else if (arg == "--som") {
            som_overlay = true;
        } else if (arg == "--audit-visual") {
            audit_visual = true;
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width < 160u || width > 1920u) {
                print_json_error("Invalid --width (160..1920)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height < 120u || height > 1080u) {
                print_json_error("Invalid --height (120..1080)");
                return 1;
            }
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (level_path.empty()) {
            level_path = std::string(arg);
        }
    }

    if (level_path.empty()) {
        print_json_error("Missing <level3d.json> argument");
        return 1;
    }

    std::string level_text, read_err;
    if (!read_text_file(level_path, level_text, read_err)) {
        print_json_error("Failed to read level3d.json: " + read_err);
        return 1;
    }

    geai::level3d::Level3D lvl;
    std::vector<std::string> parse_errs;
    if (!geai::level3d::parse_level_json(level_text, lvl, parse_errs)) {
        print_json_error(parse_errs.empty() ? "Invalid level3d.json" : parse_errs[0]);
        return 1;
    }

    const fs::path lp(level_path);
    const std::string base_dir = lp.has_parent_path() ? lp.parent_path().string() : std::string{};

    // Load prefabs from GLB
    struct LoadedPrefab {
        geai::level3d::PrefabObj spec;
        geai::gltf::GltfScene scene;
        bool loaded = false;
    };
    std::vector<LoadedPrefab> loaded_prefabs;
    loaded_prefabs.reserve(lvl.prefabs.size());
    for (const auto& p : lvl.prefabs) {
        LoadedPrefab lp_item{};
        lp_item.spec = p;
        std::string resolved;
        if (geai::level3d::detail::resolve_existing_file(p.glb_path, base_dir, resolved)) {
            std::string gerr;
            lp_item.loaded = geai::gltf::load_glb_scene_file(resolved, lp_item.scene, gerr);
        }
        loaded_prefabs.push_back(std::move(lp_item));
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

    // Build primitive caches
    std::vector<geai::gpu::MeshVertex3D> cube_v, cyl_v, sph_v, ramp_v;
    std::vector<u32> cube_i, cyl_i, sph_i, ramp_i;
    geai::gpu::build_cube_mesh(1.0f, 1.0f, 1.0f, 1.0f, cube_v, cube_i);
    geai::gpu::build_cylinder_mesh(0.5f, 1.0f, 16u, 1.0f, 1.0f, 1.0f, cyl_v, cyl_i);
    geai::gpu::build_sphere_mesh(0.5f, 10u, 16u, 1.0f, 1.0f, 1.0f, sph_v, sph_i);
    build_ramp_mesh(ramp_v, ramp_i);

    // Environment
    geai::gpu::Skybox3D sky{};
    sky.enabled = lvl.environment.skybox.enabled;
    sky.zenith_r = lvl.environment.skybox.zenith[0];
    sky.zenith_g = lvl.environment.skybox.zenith[1];
    sky.zenith_b = lvl.environment.skybox.zenith[2];
    sky.horizon_r = lvl.environment.skybox.horizon[0];
    sky.horizon_g = lvl.environment.skybox.horizon[1];
    sky.horizon_b = lvl.environment.skybox.horizon[2];
    sky.ground_r = lvl.environment.skybox.ground[0];
    sky.ground_g = lvl.environment.skybox.ground[1];
    sky.ground_b = lvl.environment.skybox.ground[2];
    sky.sun_dir = {lvl.environment.sun_dir[0], lvl.environment.sun_dir[1], lvl.environment.sun_dir[2]};
    sky.sun_r = lvl.environment.skybox.sun_color[0];
    sky.sun_g = lvl.environment.skybox.sun_color[1];
    sky.sun_b = lvl.environment.skybox.sun_color[2];
    sky.sun_intensity = lvl.environment.skybox.sun_intensity;
    renderer.set_skybox_3d(sky);

    geai::gpu::Fog3D fog{};
    fog.enabled = lvl.environment.fog.enabled;
    fog.start = lvl.environment.fog.start;
    fog.end = lvl.environment.fog.end;
    fog.r = lvl.environment.fog.color[0];
    fog.g = lvl.environment.fog.color[1];
    fog.b = lvl.environment.fog.color[2];
    renderer.set_fog_3d(fog);

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = true;
    pp.bloom_threshold = 0.80f;
    pp.bloom_intensity = 0.52f;
    pp.exposure = 1.16f;
    pp.ssao_strength = 0.40f;
    pp.sharpen_strength = 0.26f;
    renderer.set_post_process(pp);

    std::vector<geai::gpu::PointLight3D> point_lights;
    std::vector<geai::gpu::SpotLight3D> spot_lights;
    for (const auto& l : lvl.lights) {
        if (l.kind == "spot") {
            geai::gpu::SpotLight3D sl{};
            sl.pos = {l.pos[0], l.pos[1], l.pos[2]};
            sl.dir = {l.dir[0], l.dir[1], l.dir[2]};
            sl.range = l.range;
            sl.inner_cos = l.inner_cos;
            sl.outer_cos = l.outer_cos;
            sl.r = l.color[0]; sl.g = l.color[1]; sl.b = l.color[2];
            sl.intensity = l.intensity;
            spot_lights.push_back(sl);
        } else {
            geai::gpu::PointLight3D pl{};
            pl.pos = {l.pos[0], l.pos[1], l.pos[2]};
            pl.radius = l.range;
            pl.r = l.color[0]; pl.g = l.color[1]; pl.b = l.color[2];
            pl.intensity = l.intensity;
            point_lights.push_back(pl);
        }
    }

    const geai::gpu::Vec3 sun_dir{lvl.environment.sun_dir[0], lvl.environment.sun_dir[1], lvl.environment.sun_dir[2]};
    geai::gpu::ShadowConfig3D scfg{};
    scfg.enabled = lvl.environment.shadow_config.enabled;
    scfg.light_dir = sun_dir;
    scfg.focus_pos = {0.0f, 0.0f, 0.0f};
    scfg.ortho_half_size = lvl.environment.shadow_config.ortho_half_size;
    scfg.near_z = lvl.environment.shadow_config.near_z;
    scfg.far_z = lvl.environment.shadow_config.far_z;
    scfg.bias = lvl.environment.shadow_config.bias;
    scfg.strength = lvl.environment.shadow_config.strength;

    const u32 cam_count = multi_cam ? 3u : 1u;
    const geai::gpu::Camera3D cams[3] = {
        {{26.0f, 16.0f, 26.0f},   {0.0f, 1.5f, 0.0f}, {0.0f, 1.0f, 0.0f}, 56.0f, 0.25f, 220.0f},
        {{0.0f,  38.0f, 0.5f},    {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 60.0f, 0.25f, 220.0f},
        {{-26.0f, 14.0f, -24.0f}, {0.0f, 1.5f, 0.0f}, {0.0f, 1.0f, 0.0f}, 56.0f, 0.25f, 220.0f},
    };
    const char* cam_labels[3] = {"HERO 3/4", "OVERHEAD", "OPPOSITE 3/4"};

    geai::gpu::KeyframeStrip strip;
    strip.init(width, height, cam_count);
    std::vector<u8> rgb24;
    std::vector<u8> last_frame_rgba;
    u32 som_marks = 0u;

    for (u32 ci = 0u; ci < cam_count; ++ci) {
        const auto& cam = cams[ci];

        renderer.begin_shadow_pass(scfg);
        for (const auto& g : lvl.geometry) {
            if (!g.cast_shadow) continue;
            const auto mat_m = make_trs_row_major(g.pos, g.rot_deg, g.scale);
            const auto* vp = &cube_v;
            const auto* ip = &cube_i;
            if (g.kind == "cylinder") { vp = &cyl_v; ip = &cyl_i; }
            else if (g.kind == "sphere") { vp = &sph_v; ip = &sph_i; }
            else if (g.kind == "ramp") { vp = &ramp_v; ip = &ramp_i; }
            renderer.draw_shadow_caster(vp->data(), static_cast<u32>(vp->size()),
                                        ip->data(), static_cast<u32>(ip->size()), &mat_m);
        }
        for (const auto& lp_item : loaded_prefabs) {
            if (!lp_item.loaded || lp_item.scene.verts.empty()) continue;
            const auto mat_m = make_trs_row_major(lp_item.spec.pos, lp_item.spec.rot_deg, lp_item.spec.scale);
            renderer.draw_shadow_caster(lp_item.scene.verts.data(), static_cast<u32>(lp_item.scene.verts.size()),
                                        lp_item.scene.indices.data(), static_cast<u32>(lp_item.scene.indices.size()),
                                        &mat_m);
        }
        renderer.end_shadow_pass();

        renderer.begin_frame(0.08f, 0.12f, 0.18f);
        for (const auto& sl : spot_lights) {
            renderer.add_spot_light_3d(sl);
        }
        renderer.draw_skybox_3d(cam);

        if (lvl.environment.water.enabled) {
            geai::gpu::WaterPlane3D w{};
            w.center = {lvl.environment.water.cx, lvl.environment.water.cy, lvl.environment.water.cz};
            w.width = lvl.environment.water.width;
            w.depth = lvl.environment.water.depth;
            w.wave_amp = lvl.environment.water.wave_amp;
            w.wave_freq = lvl.environment.water.wave_freq;
            w.shallow_r = lvl.environment.water.shallow[0];
            w.shallow_g = lvl.environment.water.shallow[1];
            w.shallow_b = lvl.environment.water.shallow[2];
            w.deep_r = lvl.environment.water.deep[0];
            w.deep_g = lvl.environment.water.deep[1];
            w.deep_b = lvl.environment.water.deep[2];
            w.alpha = lvl.environment.water.alpha;
            renderer.draw_3d_water(cam, w, sun_dir);
        }

        // Geometry
        for (const auto& g : lvl.geometry) {
            const auto mat_m = make_trs_row_major(g.pos, g.rot_deg, g.scale);
            const auto* vp = &cube_v;
            const auto* ip = &cube_i;
            if (g.kind == "cylinder") { vp = &cyl_v; ip = &cyl_i; }
            else if (g.kind == "sphere") { vp = &sph_v; ip = &sph_i; }
            else if (g.kind == "ramp") { vp = &ramp_v; ip = &ramp_i; }

            geai::gpu::Material3D mat{};
            mat.roughness = g.roughness;
            mat.metallic = g.metallic;
            mat.emissive = g.emissive;

            // Tinted copy for crisp per-object PBR albedo
            std::vector<geai::gpu::MeshVertex3D> tinted = *vp;
            for (auto& mv : tinted) {
                mv.r = g.color[0]; mv.g = g.color[1]; mv.b = g.color[2]; mv.a = g.color[3];
            }
            renderer.draw_3d_mesh_pbr(cam, tinted.data(), static_cast<u32>(tinted.size()),
                                      ip->data(), static_cast<u32>(ip->size()),
                                      mat, sun_dir,
                                      point_lights.empty() ? nullptr : point_lights.data(),
                                      static_cast<u32>(point_lights.size()),
                                      &mat_m);
        }

        // Prefabs
        for (const auto& lp_item : loaded_prefabs) {
            if (!lp_item.loaded || lp_item.scene.verts.empty()) continue;
            const auto mat_m = make_trs_row_major(lp_item.spec.pos, lp_item.spec.rot_deg, lp_item.spec.scale);
            geai::gpu::Material3D mat{};
            if (!lp_item.scene.materials.empty()) {
                mat.roughness = lp_item.scene.materials[0].roughness;
                mat.metallic = lp_item.scene.materials[0].metallic;
                mat.emissive = 0.15f;
            }
            renderer.draw_3d_mesh_pbr(cam, lp_item.scene.verts.data(), static_cast<u32>(lp_item.scene.verts.size()),
                                      lp_item.scene.indices.data(), static_cast<u32>(lp_item.scene.indices.size()),
                                      mat, sun_dir,
                                      point_lights.empty() ? nullptr : point_lights.data(),
                                      static_cast<u32>(point_lights.size()),
                                      &mat_m);
        }

        // Spawn markers
        for (const auto& s : lvl.spawns) {
            f32 sr = 0.2f, sg = 0.9f, sb = 0.4f;
            if (s.tag == "enemy") { sr = 1.0f; sg = 0.22f; sb = 0.18f; }
            else if (s.tag == "objective") { sr = 0.18f; sg = 0.85f; sb = 1.0f; }
            else if (s.tag == "pickup") { sr = 1.0f; sg = 0.80f; sb = 0.20f; }
            renderer.draw_3d_sphere_wire(cam, {s.pos[0], s.pos[1] + 0.8f, s.pos[2]}, 0.7f, sr, sg, sb, 14u);
        }

        // Labels
        renderer.draw_ui_rect_screen(8.0f, 8.0f, 118.0f, 22.0f, 0.05f, 0.08f, 0.12f, 0.76f);
        renderer.draw_text_screen(15.0f, 13.0f, 0.88f, 0.30f, 0.92f, 1.0f, 1.0f, cam_labels[ci]);

        if (som_overlay) {
            u32 badge = 1u;
            auto draw_badge = [&](f32 wx, f32 wy, f32 wz, const std::string& label, f32 r, f32 g, f32 b) {
                f32 sx = 0.0f, sy = 0.0f;
                if (project_world_to_screen(cam, wx, wy, wz, width, height, sx, sy)) {
                    char txt[64]{};
                    std::snprintf(txt, sizeof(txt), "%u:%s", badge, label.c_str());
                    renderer.draw_ui_rect_screen(sx - 4.0f, sy - 10.0f, 68.0f, 16.0f, 0.04f, 0.06f, 0.10f, 0.82f);
                    renderer.draw_text_screen(sx, sy - 7.0f, 0.70f, r, g, b, 1.0f, txt);
                    if (ci == 0u) ++som_marks;
                }
                ++badge;
            };
            for (const auto& s : lvl.spawns) {
                draw_badge(s.pos[0], s.pos[1] + 1.4f, s.pos[2], s.id, 0.35f, 1.0f, 0.65f);
            }
            for (const auto& p : lvl.prefabs) {
                draw_badge(p.pos[0], p.pos[1] + 2.2f, p.pos[2], p.id, 1.0f, 0.82f, 0.25f);
            }
        }

        renderer.end_frame();
        if (!renderer.readback_rgb24(rgb24)) {
            renderer.shutdown();
            print_json_error("Failed to read back level3d-preview frame");
            return 1;
        }
        if (audit_visual && ci == 0u) {
            last_frame_rgba.assign(static_cast<usize>(width) * static_cast<usize>(height) * 4u, 255u);
            for (usize i = 0u; i < static_cast<usize>(width) * static_cast<usize>(height); ++i) {
                last_frame_rgba[i * 4u + 0u] = rgb24[i * 3u + 0u];
                last_frame_rgba[i * 4u + 1u] = rgb24[i * 3u + 1u];
                last_frame_rgba[i * 4u + 2u] = rgb24[i * 3u + 2u];
            }
        }
        strip.push_frame(rgb24.data());
    }

    renderer.shutdown();

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path(), ec);
    if (!strip.save_png(out_path)) {
        print_json_error("Failed to save level3d-preview PNG: " + out_path);
        return 1;
    }

    u32 visual_score = 0u;
    bool visual_pass = true;
    if (audit_visual && !last_frame_rgba.empty()) {
        const auto style_prof = geai::style::make_preset("tactical_clean");
        const auto audit = geai::qa::audit_rgba8_strip(last_frame_rgba.data(), width, height, 1u, style_prof.qa);
        visual_score = audit.quality_score;
        visual_pass = audit.pass;
    }

    u32 loaded_count = 0u;
    for (const auto& lp_item : loaded_prefabs) {
        if (lp_item.loaded) ++loaded_count;
    }
    const bool ok = !audit_visual || visual_pass;
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"level3d-preview\""
              << ",\"name\":\"" << json_escape(lvl.name) << "\""
              << ",\"frames\":" << cam_count
              << ",\"multi_cam\":" << (multi_cam ? "true" : "false")
              << ",\"som_marks\":" << som_marks
              << ",\"prefabs_loaded\":" << loaded_count;
    if (audit_visual) {
        std::cout << ",\"visual_score\":" << visual_score
                  << ",\"visual_audit_passed\":" << (visual_pass ? "true" : "false");
    }
    std::cout << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return ok ? 0 : 1;
}

} // namespace geai::agent
