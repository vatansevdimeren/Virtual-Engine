#include "agent/agent_common.hpp"

#include "geai/anti_slop.hpp"
#include "geai/audio.hpp"
#include "geai/audio_dsp.hpp"
#include "geai/gltf.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/image.hpp"
#include "geai/json.hpp"
#include "geai/materials_assets.hpp"
#include "geai/procedural_mesh_3d.hpp"
#include "geai/style.hpp"
#include "geai/vector_art.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

// ============================================================================
// Command: asset-gen (Zero-Dep Procedural Texture & Sprite Sheet Generator)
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
        {0u, 4u, 1u},
        {1u, 4u, 2u},
        {2u, 4u, 3u},
        {3u, 4u, 0u},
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

namespace {

bool render_turntable_preview_png(const std::vector<geai::gpu::MeshVertex3D>& verts,
                                  const std::vector<u32>& indices,
                                  f32 metallic,
                                  f32 roughness,
                                  const f32 bmin[3],
                                  const f32 bmax[3],
                                  u32 panel_size,
                                  const std::string& preview_out,
                                  std::string& out_error) {
    if (verts.empty() || indices.empty()) {
        out_error = "Cannot render turntable preview for empty mesh";
        return false;
    }

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = panel_size;
    gcfg.height = panel_size;
    gcfg.headless = true;
    if (!renderer.init(gcfg, out_error)) {
        return false;
    }

    // Studio skybox & lighting
    geai::gpu::Skybox3D sky{};
    sky.enabled = true;
    sky.zenith_r = 0.14f; sky.zenith_g = 0.22f; sky.zenith_b = 0.34f;
    sky.horizon_r = 0.42f; sky.horizon_g = 0.47f; sky.horizon_b = 0.54f;
    sky.ground_r = 0.12f; sky.ground_g = 0.14f; sky.ground_b = 0.18f;
    sky.sun_dir = {0.55f, 0.72f, 0.42f};
    sky.sun_r = 1.0f; sky.sun_g = 0.94f; sky.sun_b = 0.85f;
    sky.sun_intensity = 1.6f;
    renderer.set_skybox_3d(sky);

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = true;
    pp.bloom_threshold = 0.90f;
    pp.bloom_intensity = 0.35f;
    pp.exposure = 1.15f;
    pp.vignette = 0.14f;
    pp.ssao_strength = 0.38f;
    pp.sharpen_strength = 0.28f;
    renderer.set_post_process(pp);

    const f32 cx = (bmin[0] + bmax[0]) * 0.5f;
    const f32 cy = (bmin[1] + bmax[1]) * 0.5f;
    const f32 cz = (bmin[2] + bmax[2]) * 0.5f;
    const f32 dx = bmax[0] - bmin[0];
    const f32 dy = bmax[1] - bmin[1];
    const f32 dz = bmax[2] - bmin[2];
    const f32 radius = std::max(0.5f, 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz));
    const f32 dist = radius * 2.55f;

    // Ground pedestal plane
    std::vector<geai::gpu::MeshVertex3D> floor_v;
    std::vector<u32> floor_i;
    geai::gpu::build_plane_mesh(1.0f, 1.0f, 0.24f, 0.27f, 0.32f, floor_v, floor_i);
    geai::gpu::Mat4 floor_m{};
    const f32 pad_s = std::max(4.0f, radius * 4.5f);
    floor_m.m[0] = pad_s;
    floor_m.m[5] = 1.0f;
    floor_m.m[10] = pad_s;
    floor_m.m[12] = cx;
    floor_m.m[13] = bmin[1] - 0.005f;
    floor_m.m[14] = cz;
    floor_m.m[15] = 1.0f;

    geai::gpu::Material3D mat{};
    mat.roughness = roughness;
    mat.metallic = metallic;
    mat.emissive = 0.0f;

    geai::gpu::Material3D floor_mat{};
    floor_mat.roughness = 0.78f;
    floor_mat.metallic = 0.15f;

    const geai::gpu::Vec3 key_dir{0.55f, 0.78f, 0.45f};
    const geai::gpu::PointLight3D lights[2] = {
        {cx + dist * 0.75f, cy + radius * 1.1f, cz + dist * 0.5f, dist * 4.0f, 1.0f, 0.94f, 0.85f, 1.8f},
        {cx - dist * 0.85f, cy + radius * 0.7f, cz - dist * 0.6f, dist * 4.0f, 0.52f, 0.78f, 1.0f, 1.5f},
    };

    geai::gpu::ShadowConfig3D scfg{};
    scfg.enabled = true;
    scfg.light_dir = key_dir;
    scfg.focus_pos = {cx, cy, cz};
    scfg.ortho_half_size = std::max(2.0f, radius * 1.8f);
    scfg.near_z = 0.2f;
    scfg.far_z = std::max(25.0f, dist * 4.0f);
    scfg.bias = 0.0025f;
    scfg.strength = 0.68f;

    struct ViewAngle {
        const char* label;
        f32 px, py, pz;
    };
    const ViewAngle views[4] = {
        {"FRONT",   cx,                cy + radius * 0.30f, cz + dist},
        {"RIGHT",   cx + dist,         cy + radius * 0.30f, cz},
        {"BACK",    cx,                cy + radius * 0.30f, cz - dist},
        {"ISO 3/4", cx + dist * 0.72f, cy + dist * 0.55f,   cz + dist * 0.72f},
    };

    geai::gpu::KeyframeStrip strip;
    strip.init(panel_size, panel_size, 4u);
    std::vector<u8> rgb24;

    for (u32 vi = 0u; vi < 4u; ++vi) {
        geai::gpu::Camera3D cam{};
        cam.pos = {views[vi].px, views[vi].py, views[vi].pz};
        cam.target = {cx, cy, cz};
        cam.up = {0.0f, 1.0f, 0.0f};
        cam.fov_deg = 42.0f;
        cam.near_z = 0.1f;
        cam.far_z = std::max(80.0f, dist * 10.0f);

        renderer.begin_shadow_pass(scfg);
        renderer.draw_shadow_caster(verts.data(), static_cast<u32>(verts.size()),
                                    indices.data(), static_cast<u32>(indices.size()), nullptr);
        renderer.end_shadow_pass();

        renderer.begin_frame(0.10f, 0.13f, 0.18f);
        renderer.draw_skybox_3d(cam);
        renderer.draw_3d_mesh_pbr(cam, floor_v.data(), static_cast<u32>(floor_v.size()),
                                  floor_i.data(), static_cast<u32>(floor_i.size()),
                                  floor_mat, key_dir, lights, 2u, &floor_m);
        renderer.draw_3d_mesh_pbr(cam, verts.data(), static_cast<u32>(verts.size()),
                                  indices.data(), static_cast<u32>(indices.size()),
                                  mat, key_dir, lights, 2u, nullptr);
        renderer.draw_ui_rect_screen(8.0f, 8.0f, 76.0f, 22.0f, 0.05f, 0.08f, 0.12f, 0.78f);
        renderer.draw_text_screen(16.0f, 13.0f, 0.95f, 0.35f, 0.92f, 1.0f, 1.0f, views[vi].label);
        renderer.end_frame();

        if (!renderer.readback_rgb24(rgb24)) {
            renderer.shutdown();
            out_error = "Failed to read back DX11 turntable frame";
            return false;
        }
        strip.push_frame(rgb24.data());
    }

    renderer.shutdown();

    const fs::path dst(preview_out);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    if (!strip.save_png(preview_out)) {
        out_error = "Failed to save turntable preview PNG: " + preview_out;
        return false;
    }
    return true;
}

} // namespace

int cmd_asset_gen_3d(int argc, char** argv) {
    std::string out_path;
    std::string kind = "crate";
    std::string mesh_json_path;
    std::string preview_out_path;
    u32 preview_size = 512u;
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
        } else if (arg == "--mesh-json" && i + 1 < argc) {
            mesh_json_path = argv[++i];
        } else if (arg == "--preview-out" && i + 1 < argc) {
            preview_out_path = argv[++i];
        } else if (arg == "--size" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], preview_size) || preview_size < 128u || preview_size > 1024u) {
                print_json_error("Invalid --size value (expected 128..1024)");
                return 1;
            }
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
        print_json_error("Usage: geai_agent asset-gen-3d <out.glb> [--kind <pillar|crate|tree|rock|building|vehicle|sword|character> | --mesh-json <recipe.json>] [--preview-out <turntable.png>] [--size 512] [--color #RRGGBB] [--scale S] [--metallic M] [--roughness R]");
        return 1;
    }

    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
    std::vector<u8> glb;
    f32 final_metallic = has_metallic ? metallic : 0.15f;
    f32 final_roughness = has_roughness ? roughness : 0.65f;
    f32 bmin[3] = {0.0f, 0.0f, 0.0f};
    f32 bmax[3] = {0.0f, 0.0f, 0.0f};
    f32 dims[3] = {0.0f, 0.0f, 0.0f};
    std::string source_label = kind;

    if (!mesh_json_path.empty()) {
        std::string recipe_text;
        std::string read_err;
        if (!read_text_file(mesh_json_path, recipe_text, read_err)) {
            print_json_error("Failed to read --mesh-json: " + read_err);
            return 1;
        }
        geai::proc3d::CompiledMesh compiled;
        std::string comp_err;
        if (!geai::proc3d::compile_recipe_json(recipe_text, compiled, comp_err)) {
            print_json_error("Failed to compile --mesh-json: " + comp_err);
            return 1;
        }
        if (!geai::proc3d::export_glb_bytes(compiled, glb, comp_err)) {
            print_json_error("Failed to export GLB: " + comp_err);
            return 1;
        }
        verts = std::move(compiled.verts);
        indices = std::move(compiled.indices);
        for (int i = 0; i < 3; ++i) {
            bmin[i] = compiled.bounds_min[i];
            bmax[i] = compiled.bounds_max[i];
            dims[i] = compiled.dimensions[i];
        }
        if (!compiled.materials.empty()) {
            final_metallic = has_metallic ? metallic : compiled.materials[0].metallic;
            final_roughness = has_roughness ? roughness : compiled.materials[0].roughness;
        }
        source_label = "mesh_json";
    } else {
        f32 def_metallic = 0.15f;
        f32 def_roughness = 0.65f;
        if (!build_procedural_mesh_3d(kind, has_color, color, scale, verts, indices, def_metallic, def_roughness)) {
            print_json_error("Invalid --kind: " + kind +
                             " (valid: pillar, crate, tree, rock, building, vehicle, sword, character)");
            return 1;
        }
        final_metallic = has_metallic ? metallic : def_metallic;
        final_roughness = has_roughness ? roughness : def_roughness;
        glb = export_pbr_glb_bytes(kind, verts, indices, final_metallic, final_roughness);
        if (!verts.empty()) {
            bmin[0] = bmax[0] = verts[0].px;
            bmin[1] = bmax[1] = verts[0].py;
            bmin[2] = bmax[2] = verts[0].pz;
            for (const auto& v : verts) {
                bmin[0] = std::min(bmin[0], v.px); bmax[0] = std::max(bmax[0], v.px);
                bmin[1] = std::min(bmin[1], v.py); bmax[1] = std::max(bmax[1], v.py);
                bmin[2] = std::min(bmin[2], v.pz); bmax[2] = std::max(bmax[2], v.pz);
            }
            for (int i = 0; i < 3; ++i) dims[i] = bmax[i] - bmin[i];
        }
    }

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

    if (!preview_out_path.empty()) {
        std::string prev_err;
        if (!render_turntable_preview_png(verts, indices, final_metallic, final_roughness,
                                          bmin, bmax, preview_size, preview_out_path, prev_err)) {
            print_json_error("Turntable preview failed: " + prev_err);
            return 1;
        }
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"asset-gen-3d\""
              << ",\"kind\":\"" << json_escape(source_label) << "\""
              << ",\"vertices\":" << verts.size()
              << ",\"vertex_count\":" << verts.size()
              << ",\"triangles\":" << (indices.size() / 3u)
              << ",\"triangle_count\":" << (indices.size() / 3u)
              << ",\"bytes\":" << glb.size()
              << ",\"bounds_min\":[" << format_double(bmin[0]) << "," << format_double(bmin[1]) << "," << format_double(bmin[2]) << "]"
              << ",\"bounds_max\":[" << format_double(bmax[0]) << "," << format_double(bmax[1]) << "," << format_double(bmax[2]) << "]"
              << ",\"dimensions\":[" << format_double(dims[0]) << "," << format_double(dims[1]) << "," << format_double(dims[2]) << "]";
    if (!preview_out_path.empty()) {
        std::cout << ",\"preview_out\":\"" << json_escape(normalize_slashes(preview_out_path)) << "\"";
    }
    std::cout << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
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
