#pragma once

#include "geai/gltf.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace geai::proc3d {

// ============================================================================
// Parametric JSON -> Binary glTF 2.0 (.glb) 3D Model Compiler
// ============================================================================
// Pure C++20, zero third-party dependencies, deterministic output.
// Supported shapes: box, cylinder, sphere, cone, prism, torus, lathe.
// Supports hierarchy (children[]), taper, bevel, mirror_x/mirror_z, PBR
// materials (metallic/roughness/emissive), and bottom/center pivot alignment.
// ============================================================================

inline constexpr u32 kMaxHierarchyDepth = 16u;
inline constexpr u32 kMaxParts = 512u;
inline constexpr u32 kMaxVertices = 200000u;
inline constexpr u32 kMaxTriangles = 400000u;
inline constexpr u32 kMinSegments = 3u;
inline constexpr u32 kMaxSegments = 64u;
inline constexpr f32 kPi = 3.14159265359f;
inline constexpr f32 kDegToRad = kPi / 180.0f;

struct MaterialSpec {
    std::string name;
    f32 base_color[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    f32 metallic = 0.2f;
    f32 roughness = 0.55f;
    f32 emissive[3] = {0.0f, 0.0f, 0.0f};
};

struct PartSpec {
    std::string shape = "box";
    f32 pos[3] = {0.0f, 0.0f, 0.0f};
    f32 rot_deg[3] = {0.0f, 0.0f, 0.0f};
    f32 scale[3] = {1.0f, 1.0f, 1.0f};
    u32 segments = 16u;
    f32 taper = 1.0f;
    f32 bevel = 0.0f;
    f32 torus_minor = 0.28f;
    std::vector<std::pair<f32, f32>> profile; // (radius, y) pairs for lathe
    std::string material;
    f32 color[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    bool has_color = false;
    bool mirror_x = false;
    bool mirror_z = false;
    std::vector<PartSpec> children;
};

struct MeshRecipe {
    std::string name = "procedural_mesh";
    f32 scale = 1.0f;
    std::string pivot = "bottom"; // "center" | "bottom"
    std::vector<MaterialSpec> materials;
    std::vector<PartSpec> parts;
};

struct SubMesh {
    u32 material_index = 0u;
    std::vector<gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
};

struct CompiledMesh {
    std::string name;
    std::vector<MaterialSpec> materials;
    std::vector<SubMesh> submeshes;
    std::vector<gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
    f32 bounds_min[3] = {0.0f, 0.0f, 0.0f};
    f32 bounds_max[3] = {0.0f, 0.0f, 0.0f};
    f32 dimensions[3] = {0.0f, 0.0f, 0.0f};
};

namespace detail {

struct Vec3f {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
};

inline Vec3f vadd(Vec3f a, Vec3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f vsub(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f vcross(Vec3f a, Vec3f b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline f32 vlen(Vec3f a) noexcept { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
inline Vec3f vnorm(Vec3f a) noexcept {
    const f32 l = vlen(a);
    return (l > 1e-6f) ? Vec3f{a.x / l, a.y / l, a.z / l} : Vec3f{0.0f, 1.0f, 0.0f};
}

// Row-major 4x4 matrix with column-vector semantics (p' = M * p)
struct Mat4f {
    f32 m[4][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f},
    };
};

inline Mat4f mat_mul(const Mat4f& a, const Mat4f& b) noexcept {
    Mat4f r{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            f32 s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                s += a.m[i][k] * b.m[k][j];
            }
            r.m[i][j] = s;
        }
    }
    return r;
}

inline Mat4f mat_trs(const f32 pos[3], const f32 rot_deg[3], const f32 scl[3]) noexcept {
    const f32 rx = rot_deg[0] * kDegToRad;
    const f32 ry = rot_deg[1] * kDegToRad;
    const f32 rz = rot_deg[2] * kDegToRad;

    const f32 cx = std::cos(rx), sx = std::sin(rx);
    const f32 cy = std::cos(ry), sy = std::sin(ry);
    const f32 cz = std::cos(rz), sz = std::sin(rz);

    Mat4f T{};
    T.m[0][3] = pos[0];
    T.m[1][3] = pos[1];
    T.m[2][3] = pos[2];

    Mat4f Rx{};
    Rx.m[1][1] = cx; Rx.m[1][2] = -sx;
    Rx.m[2][1] = sx; Rx.m[2][2] = cx;

    Mat4f Ry{};
    Ry.m[0][0] = cy;  Ry.m[0][2] = sy;
    Ry.m[2][0] = -sy; Ry.m[2][2] = cy;

    Mat4f Rz{};
    Rz.m[0][0] = cz; Rz.m[0][1] = -sz;
    Rz.m[1][0] = sz; Rz.m[1][1] = cz;

    Mat4f S{};
    S.m[0][0] = scl[0];
    S.m[1][1] = scl[1];
    S.m[2][2] = scl[2];

    return mat_mul(T, mat_mul(Rz, mat_mul(Ry, mat_mul(Rx, S))));
}

inline Vec3f xform_point(const Mat4f& M, Vec3f p) noexcept {
    return {
        M.m[0][0] * p.x + M.m[0][1] * p.y + M.m[0][2] * p.z + M.m[0][3],
        M.m[1][0] * p.x + M.m[1][1] * p.y + M.m[1][2] * p.z + M.m[1][3],
        M.m[2][0] * p.x + M.m[2][1] * p.y + M.m[2][2] * p.z + M.m[2][3],
    };
}

inline Vec3f xform_normal(const Mat4f& M, Vec3f n) noexcept {
    // Cofactor (inverse-transpose * det) of upper-left 3x3
    const f32 a00 = M.m[0][0], a01 = M.m[0][1], a02 = M.m[0][2];
    const f32 a10 = M.m[1][0], a11 = M.m[1][1], a12 = M.m[1][2];
    const f32 a20 = M.m[2][0], a21 = M.m[2][1], a22 = M.m[2][2];

    const f32 c00 =  (a11 * a22 - a12 * a21);
    const f32 c01 = -(a10 * a22 - a12 * a20);
    const f32 c02 =  (a10 * a21 - a11 * a20);
    const f32 c10 = -(a01 * a22 - a02 * a21);
    const f32 c11 =  (a00 * a22 - a02 * a20);
    const f32 c12 = -(a00 * a21 - a01 * a20);
    const f32 c20 =  (a01 * a12 - a02 * a11);
    const f32 c21 = -(a00 * a12 - a02 * a10);
    const f32 c22 =  (a00 * a11 - a01 * a10);

    const f32 det = a00 * c00 + a01 * c01 + a02 * c02;
    const f32 s = (det < 0.0f) ? -1.0f : 1.0f;
    return vnorm({
        (c00 * n.x + c01 * n.y + c02 * n.z) * s,
        (c10 * n.x + c11 * n.y + c12 * n.z) * s,
        (c20 * n.x + c21 * n.y + c22 * n.z) * s,
    });
}

inline bool read_finite_f32(const json::Value& v, f32& out) noexcept {
    if (!v.is_number()) return false;
    const f64 d = v.as_number();
    if (!std::isfinite(d)) return false;
    const f32 f = static_cast<f32>(d);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

template <usize N>
inline bool read_vec_n(const json::Value& obj,
                       std::string_view key,
                       f32 (&out)[N],
                       std::string& out_error,
                       bool required = false) {
    const json::Value* v = obj.find(key);
    if (v == nullptr) {
        if (required) {
            out_error = "Missing required array field '" + std::string(key) + "'";
            return false;
        }
        return true;
    }
    if (!v->is_array() || v->size() != N) {
        out_error = "Field '" + std::string(key) + "' must be an array of " +
                    std::to_string(N) + " finite numbers";
        return false;
    }
    for (usize i = 0u; i < N; ++i) {
        if (!read_finite_f32((*v)[i], out[i])) {
            out_error = "Field '" + std::string(key) + "' contains non-numeric or non-finite value";
            return false;
        }
    }
    return true;
}

inline bool parse_material(const json::Value& obj, MaterialSpec& out, std::string& out_error) {
    if (!obj.is_object()) {
        out_error = "Material entry must be an object";
        return false;
    }
    const json::Value* name_v = obj.find("name");
    if (name_v == nullptr || !name_v->is_string() || name_v->as_string().empty()) {
        out_error = "Material entry missing non-empty string 'name'";
        return false;
    }
    out.name = name_v->as_string();
    if (!read_vec_n(obj, "base_color", out.base_color, out_error)) return false;
    if (!read_vec_n(obj, "emissive", out.emissive, out_error)) return false;
    if (const auto* mv = obj.find("metallic")) {
        if (!read_finite_f32(*mv, out.metallic)) {
            out_error = "Material 'metallic' must be a finite number";
            return false;
        }
        out.metallic = std::clamp(out.metallic, 0.0f, 1.0f);
    }
    if (const auto* rv = obj.find("roughness")) {
        if (!read_finite_f32(*rv, out.roughness)) {
            out_error = "Material 'roughness' must be a finite number";
            return false;
        }
        out.roughness = std::clamp(out.roughness, 0.0f, 1.0f);
    }
    return true;
}

inline bool is_valid_shape(std::string_view s) noexcept {
    return s == "box" || s == "cylinder" || s == "sphere" ||
           s == "cone" || s == "prism" || s == "torus" || s == "lathe";
}

inline bool parse_part(const json::Value& obj,
                       PartSpec& out,
                       u32 depth,
                       u32& part_counter,
                       std::string& out_error) {
    if (depth > kMaxHierarchyDepth) {
        out_error = "Part hierarchy exceeds maximum depth (" + std::to_string(kMaxHierarchyDepth) + ")";
        return false;
    }
    if (++part_counter > kMaxParts) {
        out_error = "Part count exceeds maximum limit (" + std::to_string(kMaxParts) + ")";
        return false;
    }
    if (!obj.is_object()) {
        out_error = "Part entry must be an object";
        return false;
    }

    const json::Value* sv = obj.find("shape");
    if (sv == nullptr || !sv->is_string() || !is_valid_shape(sv->as_string())) {
        out_error = "Part missing valid 'shape' (box, cylinder, sphere, cone, prism, torus, lathe)";
        return false;
    }
    out.shape = sv->as_string();

    if (!read_vec_n(obj, "pos", out.pos, out_error)) return false;
    if (!read_vec_n(obj, "rot_deg", out.rot_deg, out_error)) return false;
    if (!read_vec_n(obj, "scale", out.scale, out_error)) return false;

    if (const auto* col = obj.find("color")) {
        if (!col->is_array() || col->size() != 4u) {
            out_error = "Part 'color' must be an array of 4 finite numbers [r,g,b,a]";
            return false;
        }
        for (usize i = 0u; i < 4u; ++i) {
            if (!read_finite_f32((*col)[i], out.color[i])) {
                out_error = "Part 'color' contains non-finite value";
                return false;
            }
        }
        out.has_color = true;
    }

    if (const auto* mv = obj.find("material")) {
        if (!mv->is_string()) {
            out_error = "Part 'material' must be a string";
            return false;
        }
        out.material = mv->as_string();
    }

    if (const auto* segv = obj.find("segments")) {
        f32 tmp = 16.0f;
        if (!read_finite_f32(*segv, tmp) || tmp < static_cast<f32>(kMinSegments) ||
            tmp > static_cast<f32>(kMaxSegments)) {
            out_error = "Part 'segments' must be in range 3..64";
            return false;
        }
        out.segments = static_cast<u32>(tmp);
    } else if (out.shape == "prism") {
        out.segments = 6u;
    }

    if (const auto* tv = obj.find("taper")) {
        if (!read_finite_f32(*tv, out.taper) || out.taper < 0.0f || out.taper > 4.0f) {
            out_error = "Part 'taper' must be in range 0.0..4.0";
            return false;
        }
    }
    if (const auto* bv = obj.find("bevel")) {
        if (!read_finite_f32(*bv, out.bevel) || out.bevel < 0.0f || out.bevel > 0.45f) {
            out_error = "Part 'bevel' must be in range 0.0..0.45";
            return false;
        }
    }
    if (const auto* tmv = obj.find("torus_minor")) {
        if (!read_finite_f32(*tmv, out.torus_minor) || out.torus_minor < 0.02f || out.torus_minor > 0.49f) {
            out_error = "Part 'torus_minor' must be in range 0.02..0.49";
            return false;
        }
    }
    if (const auto* mx = obj.find("mirror_x")) {
        if (!mx->is_bool()) { out_error = "Part 'mirror_x' must be boolean"; return false; }
        out.mirror_x = mx->as_bool();
    }
    if (const auto* mz = obj.find("mirror_z")) {
        if (!mz->is_bool()) { out_error = "Part 'mirror_z' must be boolean"; return false; }
        out.mirror_z = mz->as_bool();
    }

    if (out.shape == "lathe") {
        const auto* prof = obj.find("profile");
        if (prof == nullptr || !prof->is_array() || prof->size() < 2u || prof->size() > 128u) {
            out_error = "Shape 'lathe' requires 'profile' array with 2..128 [radius, y] pairs";
            return false;
        }
        out.profile.reserve(prof->size());
        for (usize i = 0u; i < prof->size(); ++i) {
            const auto& pt = (*prof)[i];
            if (!pt.is_array() || pt.size() != 2u) {
                out_error = "Lathe profile entry must be [radius, y]";
                return false;
            }
            f32 r = 0.0f, y = 0.0f;
            if (!read_finite_f32(pt[0], r) || !read_finite_f32(pt[1], y) || r < 0.0f) {
                out_error = "Lathe profile entry must have finite radius >= 0 and finite y";
                return false;
            }
            out.profile.emplace_back(r, y);
        }
    }

    if (const auto* ch = obj.find("children")) {
        if (!ch->is_array()) {
            out_error = "Part 'children' must be an array";
            return false;
        }
        if (part_counter + ch->size() > static_cast<usize>(kMaxParts)) {
            out_error = "Part count exceeds maximum limit (" + std::to_string(kMaxParts) + ")";
            return false;
        }
        out.children.resize(ch->size());
        for (usize i = 0u; i < ch->size(); ++i) {
            if (!parse_part((*ch)[i], out.children[i], depth + 1u, part_counter, out_error)) {
                return false;
            }
        }
    }

    return true;
}

struct RawMesh {
    std::vector<gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
};

inline void push_vert(RawMesh& m, Vec3f p, Vec3f n, f32 u, f32 v, const f32 col[4]) {
    gpu::MeshVertex3D vert{};
    vert.px = p.x; vert.py = p.y; vert.pz = p.z;
    const Vec3f nn = vnorm(n);
    vert.nx = nn.x; vert.ny = nn.y; vert.nz = nn.z;
    vert.u = u; vert.v = v;
    vert.r = col[0]; vert.g = col[1]; vert.b = col[2]; vert.a = col[3];
    m.verts.push_back(vert);
}

inline void push_quad(RawMesh& m,
                      Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3,
                      Vec3f n,
                      const f32 col[4],
                      f32 u0 = 0.0f, f32 v0 = 0.0f, f32 u1 = 1.0f, f32 v1 = 1.0f) {
    const u32 base = static_cast<u32>(m.verts.size());
    push_vert(m, p0, n, u0, v0, col);
    push_vert(m, p1, n, u1, v0, col);
    push_vert(m, p2, n, u1, v1, col);
    push_vert(m, p3, n, u0, v1, col);
    m.indices.push_back(base + 0u);
    m.indices.push_back(base + 1u);
    m.indices.push_back(base + 2u);
    m.indices.push_back(base + 0u);
    m.indices.push_back(base + 2u);
    m.indices.push_back(base + 3u);
}

inline void build_box(RawMesh& m, f32 taper, f32 bevel, const f32 col[4]) {
    if (bevel > 0.001f) {
        // 3-tier chamfered box profile revolved as 4-sided square rings
        const f32 b = std::clamp(bevel, 0.01f, 0.38f);
        const f32 hi = 0.5f;
        const f32 lo = -0.5f;
        const f32 top_s = taper;
        const f32 rings_y[4] = {lo, lo + b, hi - b, hi};
        const f32 rings_s[4] = {(1.0f - b) * 1.0f, 1.0f, top_s, std::max(0.02f, top_s * (1.0f - b))};
        auto corner = [&](int ri, int ci) -> Vec3f {
            const f32 h = 0.5f * rings_s[ri];
            const f32 sx = (ci == 0 || ci == 3) ? -h : h;
            const f32 sz = (ci == 0 || ci == 1) ?  h : -h;
            return {sx, rings_y[ri], sz};
        };
        for (int ri = 0; ri < 3; ++ri) {
            for (int f = 0; f < 4; ++f) {
                const int fn = (f + 1) % 4;
                const Vec3f p0 = corner(ri, f);
                const Vec3f p1 = corner(ri, fn);
                const Vec3f p2 = corner(ri + 1, fn);
                const Vec3f p3 = corner(ri + 1, f);
                const Vec3f n = vnorm(vcross(vsub(p1, p0), vsub(p3, p0)));
                push_quad(m, p0, p1, p2, p3, n, col, 0.0f, 0.0f, 1.0f, 1.0f);
            }
        }
        // Bottom cap
        push_quad(m, corner(0, 3), corner(0, 2), corner(0, 1), corner(0, 0), {0.0f, -1.0f, 0.0f}, col);
        // Top cap
        push_quad(m, corner(3, 0), corner(3, 1), corner(3, 2), corner(3, 3), {0.0f, 1.0f, 0.0f}, col);
        return;
    }

    const f32 h = 0.5f;
    const f32 t = std::max(0.01f, 0.5f * taper);
    const Vec3f b0{-h, -h,  h}, b1{ h, -h,  h}, b2{ h, -h, -h}, b3{-h, -h, -h};
    const Vec3f t0{-t,  h,  t}, t1{ t,  h,  t}, t2{ t,  h, -t}, t3{-t,  h, -t};

    auto face = [&](Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3) {
        const Vec3f n = vnorm(vcross(vsub(p1, p0), vsub(p3, p0)));
        push_quad(m, p0, p1, p2, p3, n, col);
    };
    face(b0, b1, t1, t0); // Front +Z
    face(b1, b2, t2, t1); // Right +X
    face(b2, b3, t3, t2); // Back -Z
    face(b3, b0, t0, t3); // Left -X
    face(t0, t1, t2, t3); // Top +Y
    face(b3, b2, b1, b0); // Bottom -Y
}

inline void build_cylinder_or_prism(RawMesh& m, u32 segs, f32 taper, bool smooth, const f32 col[4]) {
    const f32 r0 = 0.5f;
    const f32 r1 = std::max(0.0f, 0.5f * taper);
    const f32 y0 = -0.5f;
    const f32 y1 = 0.5f;
    const f32 slope_y = (r0 - r1);

    if (smooth) {
        const u32 base = static_cast<u32>(m.verts.size());
        for (u32 i = 0u; i <= segs; ++i) {
            const f32 u = static_cast<f32>(i) / static_cast<f32>(segs);
            const f32 a = u * 2.0f * kPi;
            const f32 ca = std::cos(a), sa = std::sin(a);
            const Vec3f n = vnorm({ca, slope_y, sa});
            push_vert(m, {ca * r0, y0, sa * r0}, n, u, 1.0f, col);
            push_vert(m, {ca * r1, y1, sa * r1}, n, u, 0.0f, col);
        }
        for (u32 i = 0u; i < segs; ++i) {
            const u32 k = base + i * 2u;
            m.indices.push_back(k + 0u);
            m.indices.push_back(k + 1u);
            m.indices.push_back(k + 2u);
            m.indices.push_back(k + 2u);
            m.indices.push_back(k + 1u);
            m.indices.push_back(k + 3u);
        }
    } else {
        for (u32 i = 0u; i < segs; ++i) {
            const f32 a0 = (static_cast<f32>(i) / static_cast<f32>(segs)) * 2.0f * kPi;
            const f32 a1 = (static_cast<f32>(i + 1u) / static_cast<f32>(segs)) * 2.0f * kPi;
            const Vec3f p0{std::cos(a0) * r0, y0, std::sin(a0) * r0};
            const Vec3f p1{std::cos(a1) * r0, y0, std::sin(a1) * r0};
            const Vec3f p2{std::cos(a1) * r1, y1, std::sin(a1) * r1};
            const Vec3f p3{std::cos(a0) * r1, y1, std::sin(a0) * r1};
            const Vec3f n = vnorm(vcross(vsub(p3, p0), vsub(p1, p0)));
            push_quad(m, p0, p3, p2, p1, n, col);
        }
    }

    // Bottom cap
    const u32 bot_c = static_cast<u32>(m.verts.size());
    push_vert(m, {0.0f, y0, 0.0f}, {0.0f, -1.0f, 0.0f}, 0.5f, 0.5f, col);
    for (u32 i = 0u; i <= segs; ++i) {
        const f32 a = (static_cast<f32>(i) / static_cast<f32>(segs)) * 2.0f * kPi;
        const f32 ca = std::cos(a), sa = std::sin(a);
        push_vert(m, {ca * r0, y0, sa * r0}, {0.0f, -1.0f, 0.0f}, 0.5f + ca * 0.5f, 0.5f + sa * 0.5f, col);
    }
    for (u32 i = 0u; i < segs; ++i) {
        m.indices.push_back(bot_c);
        m.indices.push_back(bot_c + 1u + i);
        m.indices.push_back(bot_c + 2u + i);
    }

    // Top cap
    if (r1 > 1e-4f) {
        const u32 top_c = static_cast<u32>(m.verts.size());
        push_vert(m, {0.0f, y1, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.5f, 0.5f, col);
        for (u32 i = 0u; i <= segs; ++i) {
            const f32 a = (static_cast<f32>(i) / static_cast<f32>(segs)) * 2.0f * kPi;
            const f32 ca = std::cos(a), sa = std::sin(a);
            push_vert(m, {ca * r1, y1, sa * r1}, {0.0f, 1.0f, 0.0f}, 0.5f + ca * 0.5f, 0.5f + sa * 0.5f, col);
        }
        for (u32 i = 0u; i < segs; ++i) {
            m.indices.push_back(top_c);
            m.indices.push_back(top_c + 2u + i);
            m.indices.push_back(top_c + 1u + i);
        }
    }
}

inline void build_sphere(RawMesh& m, u32 segs, const f32 col[4]) {
    const u32 stacks = std::max(4u, segs / 2u);
    const u32 base = static_cast<u32>(m.verts.size());
    for (u32 st = 0u; st <= stacks; ++st) {
        const f32 v = static_cast<f32>(st) / static_cast<f32>(stacks);
        const f32 phi = v * kPi;
        const f32 sp = std::sin(phi), cp = std::cos(phi);
        for (u32 sl = 0u; sl <= segs; ++sl) {
            const f32 u = static_cast<f32>(sl) / static_cast<f32>(segs);
            const f32 theta = u * 2.0f * kPi;
            const Vec3f n{sp * std::cos(theta), cp, sp * std::sin(theta)};
            push_vert(m, {n.x * 0.5f, n.y * 0.5f, n.z * 0.5f}, n, u, v, col);
        }
    }
    const u32 row = segs + 1u;
    for (u32 st = 0u; st < stacks; ++st) {
        for (u32 sl = 0u; sl < segs; ++sl) {
            const u32 a = base + st * row + sl;
            const u32 b = a + row;
            m.indices.push_back(a);
            m.indices.push_back(a + 1u);
            m.indices.push_back(b);
            m.indices.push_back(b);
            m.indices.push_back(a + 1u);
            m.indices.push_back(b + 1u);
        }
    }
}

inline void build_torus(RawMesh& m, u32 segs, f32 minor_r, const f32 col[4]) {
    const u32 minor_segs = std::max(6u, segs / 2u);
    const f32 R = 0.5f;
    const f32 r = std::clamp(minor_r, 0.02f, 0.49f);
    const u32 base = static_cast<u32>(m.verts.size());
    for (u32 i = 0u; i <= segs; ++i) {
        const f32 u = static_cast<f32>(i) / static_cast<f32>(segs);
        const f32 theta = u * 2.0f * kPi;
        const f32 ct = std::cos(theta), st = std::sin(theta);
        for (u32 j = 0u; j <= minor_segs; ++j) {
            const f32 v = static_cast<f32>(j) / static_cast<f32>(minor_segs);
            const f32 phi = v * 2.0f * kPi;
            const f32 cp = std::cos(phi), sp = std::sin(phi);
            const f32 rad = R + r * cp;
            const Vec3f p{rad * ct, r * sp, rad * st};
            const Vec3f n{cp * ct, sp, cp * st};
            push_vert(m, p, n, u, v, col);
        }
    }
    const u32 row = minor_segs + 1u;
    for (u32 i = 0u; i < segs; ++i) {
        for (u32 j = 0u; j < minor_segs; ++j) {
            const u32 a = base + i * row + j;
            const u32 b = a + row;
            m.indices.push_back(a);
            m.indices.push_back(a + 1u);
            m.indices.push_back(b);
            m.indices.push_back(a + 1u);
            m.indices.push_back(b + 1u);
            m.indices.push_back(b);
        }
    }
}

inline void build_lathe(RawMesh& m,
                        const std::vector<std::pair<f32, f32>>& profile,
                        u32 segs,
                        const f32 col[4]) {
    const usize npts = profile.size();
    if (npts < 2u) return;

    // Precompute 2D profile normals
    std::vector<std::pair<f32, f32>> pn(npts, {1.0f, 0.0f});
    for (usize i = 0u; i < npts; ++i) {
        const usize prev = (i > 0u) ? (i - 1u) : i;
        const usize next = (i + 1u < npts) ? (i + 1u) : i;
        const f32 dr = profile[next].first - profile[prev].first;
        const f32 dy = profile[next].second - profile[prev].second;
        const f32 len = std::sqrt(dr * dr + dy * dy);
        if (len > 1e-6f) {
            pn[i] = {dy / len, -dr / len};
        }
    }

    const u32 base = static_cast<u32>(m.verts.size());
    for (usize pi = 0u; pi < npts; ++pi) {
        const f32 rad = profile[pi].first;
        const f32 y = profile[pi].second;
        const f32 v = static_cast<f32>(pi) / static_cast<f32>(npts - 1u);
        for (u32 si = 0u; si <= segs; ++si) {
            const f32 u = static_cast<f32>(si) / static_cast<f32>(segs);
            const f32 a = u * 2.0f * kPi;
            const f32 ca = std::cos(a), sa = std::sin(a);
            const Vec3f n = vnorm({ca * pn[pi].first, pn[pi].second, sa * pn[pi].first});
            push_vert(m, {ca * rad, y, sa * rad}, n, u, v, col);
        }
    }
    const u32 row = segs + 1u;
    for (usize pi = 0u; pi + 1u < npts; ++pi) {
        for (u32 si = 0u; si < segs; ++si) {
            const u32 a = base + static_cast<u32>(pi) * row + si;
            const u32 b = a + row;
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(a + 1u);
            m.indices.push_back(a + 1u);
            m.indices.push_back(b);
            m.indices.push_back(b + 1u);
        }
    }

    // Cap bottom/top if open
    if (profile.front().first > 1e-4f) {
        const f32 r0 = profile.front().first;
        const f32 y0 = profile.front().second;
        const u32 c = static_cast<u32>(m.verts.size());
        push_vert(m, {0.0f, y0, 0.0f}, {0.0f, -1.0f, 0.0f}, 0.5f, 0.5f, col);
        for (u32 si = 0u; si <= segs; ++si) {
            const f32 a = (static_cast<f32>(si) / static_cast<f32>(segs)) * 2.0f * kPi;
            push_vert(m, {std::cos(a) * r0, y0, std::sin(a) * r0}, {0.0f, -1.0f, 0.0f}, 0.5f, 0.5f, col);
        }
        for (u32 si = 0u; si < segs; ++si) {
            m.indices.push_back(c);
            m.indices.push_back(c + 1u + si);
            m.indices.push_back(c + 2u + si);
        }
    }
    if (profile.back().first > 1e-4f) {
        const f32 r1 = profile.back().first;
        const f32 y1 = profile.back().second;
        const u32 c = static_cast<u32>(m.verts.size());
        push_vert(m, {0.0f, y1, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.5f, 0.5f, col);
        for (u32 si = 0u; si <= segs; ++si) {
            const f32 a = (static_cast<f32>(si) / static_cast<f32>(segs)) * 2.0f * kPi;
            push_vert(m, {std::cos(a) * r1, y1, std::sin(a) * r1}, {0.0f, 1.0f, 0.0f}, 0.5f, 0.5f, col);
        }
        for (u32 si = 0u; si < segs; ++si) {
            m.indices.push_back(c);
            m.indices.push_back(c + 2u + si);
            m.indices.push_back(c + 1u + si);
        }
    }
}

inline u32 find_material_index(const std::vector<MaterialSpec>& mats,
                               const std::string& name,
                               u32 fallback) noexcept {
    if (name.empty()) return fallback;
    for (usize i = 0u; i < mats.size(); ++i) {
        if (mats[i].name == name) return static_cast<u32>(i);
    }
    return fallback;
}

inline bool emit_part_recursive(const PartSpec& part,
                                const Mat4f& parent_world,
                                u32 parent_mat_idx,
                                const std::vector<MaterialSpec>& mats,
                                std::vector<SubMesh>& submeshes,
                                u32& total_verts,
                                u32& total_tris,
                                std::string& out_error) {
    const u32 mat_idx = find_material_index(mats, part.material, parent_mat_idx);
    const MaterialSpec& ms = mats[mat_idx];
    f32 effective_col[4] = {ms.base_color[0], ms.base_color[1], ms.base_color[2], ms.base_color[3]};
    if (part.has_color) {
        effective_col[0] = part.color[0];
        effective_col[1] = part.color[1];
        effective_col[2] = part.color[2];
        effective_col[3] = part.color[3];
    }

    const Mat4f local = mat_trs(part.pos, part.rot_deg, part.scale);
    const Mat4f world = mat_mul(parent_world, local);

    const int mx_count = part.mirror_x ? 2 : 1;
    const int mz_count = part.mirror_z ? 2 : 1;

    RawMesh local_mesh;
    if (part.shape == "box") {
        build_box(local_mesh, part.taper, part.bevel, effective_col);
    } else if (part.shape == "cylinder") {
        build_cylinder_or_prism(local_mesh, part.segments, part.taper, true, effective_col);
    } else if (part.shape == "cone") {
        build_cylinder_or_prism(local_mesh, part.segments, 0.0f, true, effective_col);
    } else if (part.shape == "prism") {
        build_cylinder_or_prism(local_mesh, part.segments, part.taper, false, effective_col);
    } else if (part.shape == "sphere") {
        build_sphere(local_mesh, part.segments, effective_col);
    } else if (part.shape == "torus") {
        build_torus(local_mesh, part.segments, part.torus_minor, effective_col);
    } else if (part.shape == "lathe") {
        build_lathe(local_mesh, part.profile, part.segments, effective_col);
    } else {
        out_error = "Unsupported shape: " + part.shape;
        return false;
    }

    for (int ix = 0; ix < mx_count; ++ix) {
        for (int iz = 0; iz < mz_count; ++iz) {
            const f32 sx = (ix == 1) ? -1.0f : 1.0f;
            const f32 sz = (iz == 1) ? -1.0f : 1.0f;
            Mat4f mir{};
            mir.m[0][0] = sx;
            mir.m[2][2] = sz;
            // Mirror relative to parent_world so child hierarchies mirror symmetrically too
            const Mat4f final_world = mat_mul(parent_world, mat_mul(mir, local));
            const f32 det3 =
                final_world.m[0][0] * (final_world.m[1][1] * final_world.m[2][2] - final_world.m[1][2] * final_world.m[2][1]) -
                final_world.m[0][1] * (final_world.m[1][0] * final_world.m[2][2] - final_world.m[1][2] * final_world.m[2][0]) +
                final_world.m[0][2] * (final_world.m[1][0] * final_world.m[2][1] - final_world.m[1][1] * final_world.m[2][0]);
            const bool flip_winding = (det3 < 0.0f);

            const u32 add_v = static_cast<u32>(local_mesh.verts.size());
            const u32 add_t = static_cast<u32>(local_mesh.indices.size() / 3u);
            if (total_verts + add_v > kMaxVertices) {
                out_error = "Compiled mesh exceeds vertex limit (" + std::to_string(kMaxVertices) + ")";
                return false;
            }
            if (total_tris + add_t > kMaxTriangles) {
                out_error = "Compiled mesh exceeds triangle limit (" + std::to_string(kMaxTriangles) + ")";
                return false;
            }

            SubMesh& sm = submeshes[mat_idx];
            const u32 base = static_cast<u32>(sm.verts.size());
            sm.verts.reserve(sm.verts.size() + local_mesh.verts.size());
            for (const auto& lv : local_mesh.verts) {
                const Vec3f wp = xform_point(final_world, {lv.px, lv.py, lv.pz});
                const Vec3f wn = xform_normal(final_world, {lv.nx, lv.ny, lv.nz});
                gpu::MeshVertex3D wv = lv;
                wv.px = wp.x; wv.py = wp.y; wv.pz = wp.z;
                wv.nx = wn.x; wv.ny = wn.y; wv.nz = wn.z;
                sm.verts.push_back(wv);
            }
            sm.indices.reserve(sm.indices.size() + local_mesh.indices.size());
            for (usize k = 0u; k + 2u < local_mesh.indices.size(); k += 3u) {
                if (flip_winding) {
                    sm.indices.push_back(base + local_mesh.indices[k + 0u]);
                    sm.indices.push_back(base + local_mesh.indices[k + 2u]);
                    sm.indices.push_back(base + local_mesh.indices[k + 1u]);
                } else {
                    sm.indices.push_back(base + local_mesh.indices[k + 0u]);
                    sm.indices.push_back(base + local_mesh.indices[k + 1u]);
                    sm.indices.push_back(base + local_mesh.indices[k + 2u]);
                }
            }
            total_verts += add_v;
            total_tris += add_t;

            for (const auto& child : part.children) {
                if (!emit_part_recursive(child, final_world, mat_idx, mats, submeshes, total_verts, total_tris, out_error)) {
                    return false;
                }
            }
        }
    }
    return true;
}

inline void append_u32_le(std::vector<u8>& buf, u32 v) {
    buf.push_back(static_cast<u8>(v & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

inline void append_f32_le(std::vector<u8>& buf, f32 f) {
    u32 bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    append_u32_le(buf, bits);
}

inline void pad_bin_4(std::vector<u8>& buf) {
    while ((buf.size() & 3u) != 0u) {
        buf.push_back(0u);
    }
}

inline void compute_mesh_bounds(CompiledMesh& mesh) noexcept {
    if (mesh.verts.empty()) {
        for (int i = 0; i < 3; ++i) {
            mesh.bounds_min[i] = 0.0f;
            mesh.bounds_max[i] = 0.0f;
            mesh.dimensions[i] = 0.0f;
        }
        return;
    }
    f32 bmin[3] = {mesh.verts[0].px, mesh.verts[0].py, mesh.verts[0].pz};
    f32 bmax[3] = {mesh.verts[0].px, mesh.verts[0].py, mesh.verts[0].pz};
    for (const auto& v : mesh.verts) {
        bmin[0] = std::min(bmin[0], v.px); bmax[0] = std::max(bmax[0], v.px);
        bmin[1] = std::min(bmin[1], v.py); bmax[1] = std::max(bmax[1], v.py);
        bmin[2] = std::min(bmin[2], v.pz); bmax[2] = std::max(bmax[2], v.pz);
    }
    for (int i = 0; i < 3; ++i) {
        mesh.bounds_min[i] = bmin[i];
        mesh.bounds_max[i] = bmax[i];
        mesh.dimensions[i] = bmax[i] - bmin[i];
    }
}

} // namespace detail

inline bool parse_recipe_json(std::string_view json_text,
                              MeshRecipe& out_recipe,
                              std::string& out_error) {
    out_recipe = MeshRecipe{};
    out_error.clear();

    json::Value root;
    json::ParseError perr{};
    if (!json::parse(json_text, root, perr)) {
        out_error = "JSON parse error at line " + std::to_string(perr.line) +
                    ", col " + std::to_string(perr.column) + ": " + perr.message;
        return false;
    }
    if (!root.is_object()) {
        out_error = "Mesh recipe root must be a JSON object";
        return false;
    }

    if (const auto* nv = root.find("name")) {
        if (!nv->is_string() || nv->as_string().empty()) {
            out_error = "Recipe 'name' must be a non-empty string";
            return false;
        }
        out_recipe.name = nv->as_string();
    }

    if (const auto* sv = root.find("scale")) {
        if (!detail::read_finite_f32(*sv, out_recipe.scale) ||
            out_recipe.scale < 0.001f || out_recipe.scale > 1000.0f) {
            out_error = "Recipe 'scale' must be in range 0.001..1000.0";
            return false;
        }
    }

    if (const auto* pv = root.find("pivot")) {
        if (!pv->is_string() || (pv->as_string() != "center" && pv->as_string() != "bottom")) {
            out_error = "Recipe 'pivot' must be \"center\" or \"bottom\"";
            return false;
        }
        out_recipe.pivot = pv->as_string();
    }

    if (const auto* mats = root.find("materials")) {
        if (!mats->is_array()) {
            out_error = "Recipe 'materials' must be an array";
            return false;
        }
        out_recipe.materials.resize(mats->size());
        for (usize i = 0u; i < mats->size(); ++i) {
            if (!detail::parse_material((*mats)[i], out_recipe.materials[i], out_error)) {
                return false;
            }
        }
    }
    if (out_recipe.materials.empty()) {
        MaterialSpec def{};
        def.name = "default";
        out_recipe.materials.push_back(std::move(def));
    }

    const auto* parts = root.find("parts");
    if (parts == nullptr || !parts->is_array() || parts->size() == 0u) {
        out_error = "Recipe missing non-empty 'parts' array";
        return false;
    }

    u32 part_counter = 0u;
    if (parts->size() > static_cast<usize>(kMaxParts)) {
        out_error = "Part count exceeds maximum limit (" + std::to_string(kMaxParts) + ")";
        return false;
    }
    out_recipe.parts.resize(parts->size());
    for (usize i = 0u; i < parts->size(); ++i) {
        if (!detail::parse_part((*parts)[i], out_recipe.parts[i], 0u, part_counter, out_error)) {
            return false;
        }
    }
    return true;
}

inline bool compile_recipe(const MeshRecipe& recipe,
                           CompiledMesh& out_mesh,
                           std::string& out_error) {
    out_mesh = CompiledMesh{};
    out_error.clear();
    out_mesh.name = recipe.name;
    out_mesh.materials = recipe.materials;
    if (out_mesh.materials.empty()) {
        MaterialSpec def{};
        def.name = "default";
        out_mesh.materials.push_back(std::move(def));
    }

    out_mesh.submeshes.resize(out_mesh.materials.size());
    for (usize i = 0u; i < out_mesh.submeshes.size(); ++i) {
        out_mesh.submeshes[i].material_index = static_cast<u32>(i);
    }

    detail::Mat4f root_xform{};
    root_xform.m[0][0] = recipe.scale;
    root_xform.m[1][1] = recipe.scale;
    root_xform.m[2][2] = recipe.scale;

    u32 total_verts = 0u;
    u32 total_tris = 0u;
    for (const auto& part : recipe.parts) {
        if (!detail::emit_part_recursive(part, root_xform, 0u, out_mesh.materials,
                                         out_mesh.submeshes, total_verts, total_tris, out_error)) {
            return false;
        }
    }

    // Compute initial bounds for pivot alignment
    bool has_any = false;
    f32 bmin[3] = {0.0f, 0.0f, 0.0f};
    f32 bmax[3] = {0.0f, 0.0f, 0.0f};
    for (const auto& sm : out_mesh.submeshes) {
        for (const auto& v : sm.verts) {
            if (!has_any) {
                bmin[0] = bmax[0] = v.px;
                bmin[1] = bmax[1] = v.py;
                bmin[2] = bmax[2] = v.pz;
                has_any = true;
            } else {
                bmin[0] = std::min(bmin[0], v.px); bmax[0] = std::max(bmax[0], v.px);
                bmin[1] = std::min(bmin[1], v.py); bmax[1] = std::max(bmax[1], v.py);
                bmin[2] = std::min(bmin[2], v.pz); bmax[2] = std::max(bmax[2], v.pz);
            }
        }
    }

    f32 shift[3] = {0.0f, 0.0f, 0.0f};
    if (has_any) {
        if (recipe.pivot == "bottom") {
            shift[1] = -bmin[1];
        } else if (recipe.pivot == "center") {
            shift[0] = -(bmin[0] + bmax[0]) * 0.5f;
            shift[1] = -(bmin[1] + bmax[1]) * 0.5f;
            shift[2] = -(bmin[2] + bmax[2]) * 0.5f;
        }
    }

    // Apply shift & flatten merged preview buffers
    out_mesh.verts.reserve(total_verts);
    out_mesh.indices.reserve(static_cast<usize>(total_tris) * 3u);
    for (auto& sm : out_mesh.submeshes) {
        const u32 flat_base = static_cast<u32>(out_mesh.verts.size());
        for (auto& v : sm.verts) {
            v.px += shift[0];
            v.py += shift[1];
            v.pz += shift[2];
            out_mesh.verts.push_back(v);
        }
        for (const u32 idx : sm.indices) {
            out_mesh.indices.push_back(flat_base + idx);
        }
    }

    detail::compute_mesh_bounds(out_mesh);
    return true;
}

inline bool compile_recipe_json(std::string_view json_text,
                                CompiledMesh& out_mesh,
                                std::string& out_error) {
    MeshRecipe recipe;
    if (!parse_recipe_json(json_text, recipe, out_error)) {
        return false;
    }
    return compile_recipe(recipe, out_mesh, out_error);
}

inline bool export_glb_bytes(const CompiledMesh& mesh,
                             std::vector<u8>& out_glb,
                             std::string& out_error) {
    out_glb.clear();
    out_error.clear();

    if (mesh.verts.empty() || mesh.indices.empty()) {
        out_error = "Cannot export empty mesh to GLB";
        return false;
    }

    std::vector<u8> bin;
    json::Value buffer_views = json::Value::make_array();
    json::Value accessors = json::Value::make_array();
    json::Value primitives = json::Value::make_array();

    auto add_bv = [&](usize byte_offset, usize byte_len, u32 target) -> u32 {
        json::Value bv = json::Value::make_object();
        bv.set("buffer", json::Value::make_number(0.0));
        bv.set("byteOffset", json::Value::make_number(static_cast<f64>(byte_offset)));
        bv.set("byteLength", json::Value::make_number(static_cast<f64>(byte_len)));
        if (target != 0u) {
            bv.set("target", json::Value::make_number(static_cast<f64>(target)));
        }
        const u32 id = static_cast<u32>(buffer_views.size());
        buffer_views.push_back(std::move(bv));
        return id;
    };

    auto add_acc = [&](u32 bv_idx, u32 comp_type, usize count, const char* type_str,
                       const f32* mn = nullptr, const f32* mx = nullptr) -> u32 {
        json::Value acc = json::Value::make_object();
        acc.set("bufferView", json::Value::make_number(static_cast<f64>(bv_idx)));
        acc.set("componentType", json::Value::make_number(static_cast<f64>(comp_type)));
        acc.set("count", json::Value::make_number(static_cast<f64>(count)));
        acc.set("type", json::Value::make_string(type_str));
        if (mn != nullptr && mx != nullptr) {
            json::Value vmin = json::Value::make_array();
            json::Value vmax = json::Value::make_array();
            for (int i = 0; i < 3; ++i) {
                vmin.push_back(json::Value::make_number(static_cast<f64>(mn[i])));
                vmax.push_back(json::Value::make_number(static_cast<f64>(mx[i])));
            }
            acc.set("min", std::move(vmin));
            acc.set("max", std::move(vmax));
        }
        const u32 id = static_cast<u32>(accessors.size());
        accessors.push_back(std::move(acc));
        return id;
    };

    for (const auto& sm : mesh.submeshes) {
        if (sm.verts.empty() || sm.indices.empty()) continue;

        f32 pmin[3] = {sm.verts[0].px, sm.verts[0].py, sm.verts[0].pz};
        f32 pmax[3] = {sm.verts[0].px, sm.verts[0].py, sm.verts[0].pz};

        detail::pad_bin_4(bin);
        const usize pos_off = bin.size();
        for (const auto& v : sm.verts) {
            pmin[0] = std::min(pmin[0], v.px); pmax[0] = std::max(pmax[0], v.px);
            pmin[1] = std::min(pmin[1], v.py); pmax[1] = std::max(pmax[1], v.py);
            pmin[2] = std::min(pmin[2], v.pz); pmax[2] = std::max(pmax[2], v.pz);
            detail::append_f32_le(bin, v.px);
            detail::append_f32_le(bin, v.py);
            detail::append_f32_le(bin, v.pz);
        }
        const u32 pos_bv = add_bv(pos_off, sm.verts.size() * 12u, 34962u);
        const u32 pos_acc = add_acc(pos_bv, 5126u, sm.verts.size(), "VEC3", pmin, pmax);

        detail::pad_bin_4(bin);
        const usize nrm_off = bin.size();
        for (const auto& v : sm.verts) {
            detail::append_f32_le(bin, v.nx);
            detail::append_f32_le(bin, v.ny);
            detail::append_f32_le(bin, v.nz);
        }
        const u32 nrm_bv = add_bv(nrm_off, sm.verts.size() * 12u, 34962u);
        const u32 nrm_acc = add_acc(nrm_bv, 5126u, sm.verts.size(), "VEC3");

        detail::pad_bin_4(bin);
        const usize uv_off = bin.size();
        for (const auto& v : sm.verts) {
            detail::append_f32_le(bin, v.u);
            detail::append_f32_le(bin, v.v);
        }
        const u32 uv_bv = add_bv(uv_off, sm.verts.size() * 8u, 34962u);
        const u32 uv_acc = add_acc(uv_bv, 5126u, sm.verts.size(), "VEC2");

        detail::pad_bin_4(bin);
        const usize col_off = bin.size();
        for (const auto& v : sm.verts) {
            detail::append_f32_le(bin, v.r);
            detail::append_f32_le(bin, v.g);
            detail::append_f32_le(bin, v.b);
            detail::append_f32_le(bin, v.a);
        }
        const u32 col_bv = add_bv(col_off, sm.verts.size() * 16u, 34962u);
        const u32 col_acc = add_acc(col_bv, 5126u, sm.verts.size(), "VEC4");

        detail::pad_bin_4(bin);
        const usize idx_off = bin.size();
        for (const u32 idx : sm.indices) {
            detail::append_u32_le(bin, idx);
        }
        const u32 idx_bv = add_bv(idx_off, sm.indices.size() * 4u, 34963u);
        const u32 idx_acc = add_acc(idx_bv, 5125u, sm.indices.size(), "SCALAR");

        json::Value attrs = json::Value::make_object();
        attrs.set("POSITION", json::Value::make_number(static_cast<f64>(pos_acc)));
        attrs.set("NORMAL", json::Value::make_number(static_cast<f64>(nrm_acc)));
        attrs.set("TEXCOORD_0", json::Value::make_number(static_cast<f64>(uv_acc)));
        attrs.set("COLOR_0", json::Value::make_number(static_cast<f64>(col_acc)));

        json::Value prim = json::Value::make_object();
        prim.set("attributes", std::move(attrs));
        prim.set("indices", json::Value::make_number(static_cast<f64>(idx_acc)));
        prim.set("material", json::Value::make_number(static_cast<f64>(sm.material_index)));
        prim.set("mode", json::Value::make_number(static_cast<f64>(gltf::kModeTriangles)));
        primitives.push_back(std::move(prim));
    }

    detail::pad_bin_4(bin);

    json::Value materials = json::Value::make_array();
    for (const auto& ms : mesh.materials) {
        json::Value mobj = json::Value::make_object();
        mobj.set("name", json::Value::make_string(ms.name));
        json::Value pbr = json::Value::make_object();
        json::Value bc = json::Value::make_array();
        for (int i = 0; i < 4; ++i) bc.push_back(json::Value::make_number(static_cast<f64>(ms.base_color[i])));
        pbr.set("baseColorFactor", std::move(bc));
        pbr.set("metallicFactor", json::Value::make_number(static_cast<f64>(ms.metallic)));
        pbr.set("roughnessFactor", json::Value::make_number(static_cast<f64>(ms.roughness)));
        mobj.set("pbrMetallicRoughness", std::move(pbr));

        if (ms.emissive[0] > 0.0f || ms.emissive[1] > 0.0f || ms.emissive[2] > 0.0f) {
            json::Value em = json::Value::make_array();
            for (int i = 0; i < 3; ++i) em.push_back(json::Value::make_number(static_cast<f64>(ms.emissive[i])));
            mobj.set("emissiveFactor", std::move(em));
        }
        materials.push_back(std::move(mobj));
    }

    json::Value root = json::Value::make_object();
    {
        json::Value asset = json::Value::make_object();
        asset.set("version", json::Value::make_string("2.0"));
        asset.set("generator", json::Value::make_string("VirtualEngine proc3d"));
        root.set("asset", std::move(asset));
    }
    root.set("scene", json::Value::make_number(0.0));
    {
        json::Value scenes = json::Value::make_array();
        json::Value sc0 = json::Value::make_object();
        json::Value snodes = json::Value::make_array();
        snodes.push_back(json::Value::make_number(0.0));
        sc0.set("nodes", std::move(snodes));
        scenes.push_back(std::move(sc0));
        root.set("scenes", std::move(scenes));
    }
    {
        json::Value nodes = json::Value::make_array();
        json::Value n0 = json::Value::make_object();
        n0.set("name", json::Value::make_string(mesh.name));
        n0.set("mesh", json::Value::make_number(0.0));
        nodes.push_back(std::move(n0));
        root.set("nodes", std::move(nodes));
    }
    root.set("materials", std::move(materials));
    {
        json::Value meshes = json::Value::make_array();
        json::Value m0 = json::Value::make_object();
        m0.set("name", json::Value::make_string(mesh.name));
        m0.set("primitives", std::move(primitives));
        meshes.push_back(std::move(m0));
        root.set("meshes", std::move(meshes));
    }
    {
        json::Value buffers = json::Value::make_array();
        json::Value b0 = json::Value::make_object();
        b0.set("byteLength", json::Value::make_number(static_cast<f64>(bin.size())));
        buffers.push_back(std::move(b0));
        root.set("buffers", std::move(buffers));
    }
    root.set("bufferViews", std::move(buffer_views));
    root.set("accessors", std::move(accessors));

    std::string json_str = json::dump(root, -1);
    while ((json_str.size() & 3u) != 0u) {
        json_str.push_back(' ');
    }

    const u32 json_len = static_cast<u32>(json_str.size());
    const u32 bin_len = static_cast<u32>(bin.size());
    const u32 total_len = 12u + 8u + json_len + 8u + bin_len;

    out_glb.reserve(total_len);
    detail::append_u32_le(out_glb, 0x46546C67u); // "glTF"
    detail::append_u32_le(out_glb, 2u);
    detail::append_u32_le(out_glb, total_len);
    detail::append_u32_le(out_glb, json_len);
    detail::append_u32_le(out_glb, 0x4E4F534Au); // "JSON"
    out_glb.insert(out_glb.end(), json_str.begin(), json_str.end());
    detail::append_u32_le(out_glb, bin_len);
    detail::append_u32_le(out_glb, 0x004E4942u); // "BIN\0"
    out_glb.insert(out_glb.end(), bin.begin(), bin.end());
    return true;
}

} // namespace geai::proc3d
