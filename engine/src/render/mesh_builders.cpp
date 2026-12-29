#include "geai/gpu_renderer.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace geai::gpu {

namespace {

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr u32 kMaxProceduralSubdiv = 512u;
inline constexpr usize kMaxObjVertices = 2'000'000u;

Vec3 vec3_sub(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

f32 vec3_dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 vec3_cross(Vec3 a, Vec3 b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

Vec3 vec3_normalize(Vec3 v) noexcept {
    const f32 len_sq = vec3_dot(v, v);
    if (len_sq <= 1e-12f) {
        return {0.0f, 1.0f, 0.0f};
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    return {v.x * inv_len, v.y * inv_len, v.z * inv_len};
}

bool parse_single_obj_index(const std::string& str, usize count, i32& out_idx) noexcept {
    if (str.empty()) {
        return false;
    }
    errno = 0;
    char* end_ptr = nullptr;
    const long idx = std::strtol(str.c_str(), &end_ptr, 10);
    if (errno == ERANGE || end_ptr == str.c_str() || *end_ptr != '\0' || idx == 0) {
        return false;
    }
    const i64 resolved = (idx > 0) ? (static_cast<i64>(idx) - 1)
                                   : (static_cast<i64>(count) + static_cast<i64>(idx));
    if (resolved < 0 || static_cast<usize>(resolved) >= count ||
        resolved > static_cast<i64>((std::numeric_limits<i32>::max)())) {
        return false;
    }
    out_idx = static_cast<i32>(resolved);
    return true;
}

bool parse_obj_index(const std::string& token,
                     usize vert_count,
                     usize uv_count,
                     usize norm_count,
                     i32& out_v,
                     i32& out_vt,
                     i32& out_vn) {
    out_v = -1;
    out_vt = -1;
    out_vn = -1;
    if (token.empty()) {
        return false;
    }

    const usize slash1 = token.find('/');
    const std::string v_str = (slash1 == std::string::npos) ? token : token.substr(0, slash1);
    if (!parse_single_obj_index(v_str, vert_count, out_v)) {
        return false;
    }

    if (slash1 != std::string::npos) {
        const usize slash2 = token.find('/', slash1 + 1);
        const std::string vt_str = (slash2 == std::string::npos)
                                       ? token.substr(slash1 + 1)
                                       : token.substr(slash1 + 1, slash2 - slash1 - 1);
        if (!vt_str.empty()) {
            if (!parse_single_obj_index(vt_str, uv_count, out_vt)) {
                return false;
            }
        }
        if (slash2 != std::string::npos) {
            const std::string vn_str = token.substr(slash2 + 1);
            if (!vn_str.empty()) {
                if (!parse_single_obj_index(vn_str, norm_count, out_vn)) {
                    return false;
                }
            }
        }
    }
    return true;
}

std::string_view strip_inline_comment(std::string_view line) noexcept {
    const usize hash = line.find('#');
    return (hash == std::string_view::npos) ? line : line.substr(0u, hash);
}

std::string trim_whitespace(std::string_view sv) {
    const usize start = sv.find_first_not_of(" \t\r\n");
    if (start == std::string_view::npos) {
        return {};
    }
    const usize end = sv.find_last_not_of(" \t\r\n");
    return std::string(sv.substr(start, end - start + 1u));
}

std::string read_rest_trimmed(std::istringstream& ls) {
    std::string rest;
    std::getline(ls, rest);
    return trim_whitespace(rest);
}

const ObjMaterial* find_material_by_name(const std::vector<ObjMaterial>& materials,
                                         const std::string& name) noexcept {
    for (const ObjMaterial& mat : materials) {
        if (mat.name == name) {
            return &mat;
        }
    }
    return nullptr;
}

}  // namespace

// ============================================================================
// Mat4 (row-major 4x4, cross-platform)
// ============================================================================

Mat4 Mat4::identity() noexcept {
    Mat4 out{};
    out.m[0] = 1.0f;
    out.m[5] = 1.0f;
    out.m[10] = 1.0f;
    out.m[15] = 1.0f;
    return out;
}

Mat4 Mat4::translation(f32 x, f32 y, f32 z) noexcept {
    Mat4 out = identity();
    out.m[12] = x;
    out.m[13] = y;
    out.m[14] = z;
    return out;
}

Mat4 Mat4::scale(f32 x, f32 y, f32 z) noexcept {
    Mat4 out{};
    out.m[0] = x;
    out.m[5] = y;
    out.m[10] = z;
    out.m[15] = 1.0f;
    return out;
}

Mat4 Mat4::rotation_x(f32 rad) noexcept {
    const f32 c = std::cos(rad);
    const f32 s = std::sin(rad);
    Mat4 out = identity();
    out.m[5] = c;
    out.m[6] = s;
    out.m[9] = -s;
    out.m[10] = c;
    return out;
}

Mat4 Mat4::rotation_y(f32 rad) noexcept {
    const f32 c = std::cos(rad);
    const f32 s = std::sin(rad);
    Mat4 out = identity();
    out.m[0] = c;
    out.m[2] = -s;
    out.m[8] = s;
    out.m[10] = c;
    return out;
}

Mat4 Mat4::rotation_z(f32 rad) noexcept {
    const f32 c = std::cos(rad);
    const f32 s = std::sin(rad);
    Mat4 out = identity();
    out.m[0] = c;
    out.m[1] = s;
    out.m[4] = -s;
    out.m[5] = c;
    return out;
}

Mat4 Mat4::multiply(const Mat4& a, const Mat4& b) noexcept {
    Mat4 out{};
    for (u32 r = 0u; r < 4u; ++r) {
        for (u32 c = 0u; c < 4u; ++c) {
            f32 sum = 0.0f;
            for (u32 k = 0u; k < 4u; ++k) {
                sum += a.m[r * 4u + k] * b.m[k * 4u + c];
            }
            out.m[r * 4u + c] = sum;
        }
    }
    return out;
}

// ============================================================================
// Procedural 3D Mesh Helpers & OBJ Loader (cross-platform)
// ============================================================================

void build_cube_mesh(f32 size,
                     f32 r,
                     f32 g,
                     f32 b,
                     std::vector<MeshVertex3D>& out_v,
                     std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();
    out_v.reserve(24u);
    out_i.reserve(36u);

    const f32 h = size * 0.5f;
    struct Face {
        Vec3 n;
        Vec3 v[4];
    };
    // Clockwise winding when viewed from outside in left-handed coordinates.
    const Face faces[6] = {
        // Front (-Z)
        {{0.0f, 0.0f, -1.0f}, {{-h, -h, -h}, {-h, h, -h}, {h, h, -h}, {h, -h, -h}}},
        // Back (+Z)
        {{0.0f, 0.0f, 1.0f}, {{h, -h, h}, {h, h, h}, {-h, h, h}, {-h, -h, h}}},
        // Left (-X)
        {{-1.0f, 0.0f, 0.0f}, {{-h, -h, h}, {-h, h, h}, {-h, h, -h}, {-h, -h, -h}}},
        // Right (+X)
        {{1.0f, 0.0f, 0.0f}, {{h, -h, -h}, {h, h, -h}, {h, h, h}, {h, -h, h}}},
        // Top (+Y)
        {{0.0f, 1.0f, 0.0f}, {{-h, h, -h}, {-h, h, h}, {h, h, h}, {h, h, -h}}},
        // Bottom (-Y)
        {{0.0f, -1.0f, 0.0f}, {{-h, -h, h}, {-h, -h, -h}, {h, -h, -h}, {h, -h, h}}},
    };

    static constexpr f32 kFaceU[4] = {0.0f, 0.0f, 1.0f, 1.0f};
    static constexpr f32 kFaceV[4] = {1.0f, 0.0f, 0.0f, 1.0f};

    for (u32 f = 0; f < 6u; ++f) {
        const u32 base = static_cast<u32>(out_v.size());
        const Face& face = faces[f];
        for (u32 k = 0; k < 4u; ++k) {
            out_v.push_back(MeshVertex3D{
                face.v[k].x,
                face.v[k].y,
                face.v[k].z,
                face.n.x,
                face.n.y,
                face.n.z,
                r,
                g,
                b,
                1.0f,
                kFaceU[k],
                kFaceV[k],
            });
        }
        out_i.push_back(base + 0u);
        out_i.push_back(base + 1u);
        out_i.push_back(base + 2u);
        out_i.push_back(base + 0u);
        out_i.push_back(base + 2u);
        out_i.push_back(base + 3u);
    }
}

void build_plane_mesh(f32 width,
                      f32 depth,
                      f32 r,
                      f32 g,
                      f32 b,
                      std::vector<MeshVertex3D>& out_v,
                      std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();
    out_v.reserve(4u);
    out_i.reserve(6u);

    const f32 hw = width * 0.5f;
    const f32 hd = depth * 0.5f;
    out_v.push_back(MeshVertex3D{-hw, 0.0f, -hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 0.0f, 1.0f});
    out_v.push_back(MeshVertex3D{-hw, 0.0f, hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 0.0f, 0.0f});
    out_v.push_back(MeshVertex3D{hw, 0.0f, hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 1.0f, 0.0f});
    out_v.push_back(MeshVertex3D{hw, 0.0f, -hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 1.0f, 1.0f});

    out_i.push_back(0u);
    out_i.push_back(1u);
    out_i.push_back(2u);
    out_i.push_back(0u);
    out_i.push_back(2u);
    out_i.push_back(3u);
}

void build_sphere_mesh(f32 radius,
                       u32 rings,
                       u32 sectors,
                       f32 r,
                       f32 g,
                       f32 b,
                       std::vector<MeshVertex3D>& out_v,
                       std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();

    const u32 n_rings = std::clamp(rings, 3u, kMaxProceduralSubdiv);
    const u32 n_sectors = std::clamp(sectors, 3u, kMaxProceduralSubdiv);
    const f32 rad = std::max(radius, 1e-4f);

    out_v.reserve(static_cast<usize>(n_rings + 1u) * static_cast<usize>(n_sectors + 1u));
    out_i.reserve(static_cast<usize>(n_rings) * static_cast<usize>(n_sectors) * 6u);

    for (u32 ri = 0u; ri <= n_rings; ++ri) {
        const f32 v = static_cast<f32>(ri) / static_cast<f32>(n_rings);
        const f32 phi = kPi * v;
        const f32 sin_phi = std::sin(phi);
        const f32 cos_phi = std::cos(phi);

        for (u32 si = 0u; si <= n_sectors; ++si) {
            const f32 u = static_cast<f32>(si) / static_cast<f32>(n_sectors);
            const f32 theta = 2.0f * kPi * u;
            const f32 nx = sin_phi * std::cos(theta);
            const f32 ny = cos_phi;
            const f32 nz = sin_phi * std::sin(theta);

            out_v.push_back(MeshVertex3D{
                nx * rad,
                ny * rad,
                nz * rad,
                nx,
                ny,
                nz,
                r,
                g,
                b,
                1.0f,
                u,
                v,
            });
        }
    }

    const u32 stride = n_sectors + 1u;
    for (u32 ri = 0u; ri < n_rings; ++ri) {
        for (u32 si = 0u; si < n_sectors; ++si) {
            const u32 a = ri * stride + si;
            const u32 b_idx = a + 1u;
            const u32 c = (ri + 1u) * stride + si + 1u;
            const u32 d = (ri + 1u) * stride + si;

            out_i.push_back(a);
            out_i.push_back(b_idx);
            out_i.push_back(c);

            out_i.push_back(a);
            out_i.push_back(c);
            out_i.push_back(d);
        }
    }
}

void build_cylinder_mesh(f32 radius,
                         f32 height,
                         u32 segments,
                         f32 r,
                         f32 g,
                         f32 b,
                         std::vector<MeshVertex3D>& out_v,
                         std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();

    const u32 segs = std::clamp(segments, 3u, kMaxProceduralSubdiv);
    const f32 rad = std::max(radius, 1e-4f);
    const f32 hh = std::max(height, 1e-4f) * 0.5f;

    // Side wall: 2 rows of (segs + 1) vertices
    const u32 side_base = 0u;
    for (u32 s = 0u; s <= segs; ++s) {
        const f32 u = static_cast<f32>(s) / static_cast<f32>(segs);
        const f32 theta = 2.0f * kPi * u;
        const f32 nx = std::cos(theta);
        const f32 nz = std::sin(theta);
        out_v.push_back(MeshVertex3D{nx * rad, hh, nz * rad, nx, 0.0f, nz, r, g, b, 1.0f, u, 0.0f});
        out_v.push_back(MeshVertex3D{nx * rad, -hh, nz * rad, nx, 0.0f, nz, r, g, b, 1.0f, u, 1.0f});
    }
    for (u32 s = 0u; s < segs; ++s) {
        const u32 top0 = side_base + s * 2u;
        const u32 bot0 = top0 + 1u;
        const u32 top1 = top0 + 2u;
        const u32 bot1 = top0 + 3u;
        out_i.push_back(top0);
        out_i.push_back(top1);
        out_i.push_back(bot1);
        out_i.push_back(top0);
        out_i.push_back(bot1);
        out_i.push_back(bot0);
    }

    // Top cap (+Y)
    const u32 top_center = static_cast<u32>(out_v.size());
    out_v.push_back(MeshVertex3D{0.0f, hh, 0.0f, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 0.5f, 0.5f});
    for (u32 s = 0u; s <= segs; ++s) {
        const f32 theta = 2.0f * kPi * (static_cast<f32>(s) / static_cast<f32>(segs));
        const f32 cx = std::cos(theta);
        const f32 cz = std::sin(theta);
        out_v.push_back(MeshVertex3D{cx * rad, hh, cz * rad, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 0.5f + 0.5f * cx, 0.5f + 0.5f * cz});
    }
    for (u32 s = 0u; s < segs; ++s) {
        out_i.push_back(top_center);
        out_i.push_back(top_center + 1u + s + 1u);
        out_i.push_back(top_center + 1u + s);
    }

    // Bottom cap (-Y)
    const u32 bot_center = static_cast<u32>(out_v.size());
    out_v.push_back(MeshVertex3D{0.0f, -hh, 0.0f, 0.0f, -1.0f, 0.0f, r, g, b, 1.0f, 0.5f, 0.5f});
    for (u32 s = 0u; s <= segs; ++s) {
        const f32 theta = 2.0f * kPi * (static_cast<f32>(s) / static_cast<f32>(segs));
        const f32 cx = std::cos(theta);
        const f32 cz = std::sin(theta);
        out_v.push_back(MeshVertex3D{cx * rad, -hh, cz * rad, 0.0f, -1.0f, 0.0f, r, g, b, 1.0f, 0.5f + 0.5f * cx, 0.5f - 0.5f * cz});
    }
    for (u32 s = 0u; s < segs; ++s) {
        out_i.push_back(bot_center);
        out_i.push_back(bot_center + 1u + s);
        out_i.push_back(bot_center + 1u + s + 1u);
    }
}

bool load_obj_mesh(const std::string& obj_text,
                   f32 r,
                   f32 g,
                   f32 b,
                   std::vector<MeshVertex3D>& out_v,
                   std::vector<u32>& out_i,
                   std::string& out_error) {
    out_v.clear();
    out_i.clear();
    out_error.clear();

    struct FaceRef {
        i32 v = -1;
        i32 vt = -1;
        i32 vn = -1;
    };

    std::vector<Vec3> positions;
    std::vector<std::pair<f32, f32>> texcoords;
    std::vector<Vec3> normals;
    std::vector<FaceRef> face_refs;
    face_refs.reserve(8u);

    std::istringstream stream(obj_text);
    std::string line;
    u32 line_num = 0u;

    while (std::getline(stream, line)) {
        ++line_num;
        // Strip inline comments, trim leading whitespace, and skip empty lines.
        const std::string_view content = strip_inline_comment(line);
        const usize first = content.find_first_not_of(" \t\r\n");
        if (first == std::string_view::npos) {
            continue;
        }
        std::istringstream ls(std::string(content.substr(first)));
        std::string tag;
        ls >> tag;

        if (tag == "v") {
            Vec3 p{};
            if (!(ls >> p.x >> p.y >> p.z) ||
                !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                out_error = "Invalid vertex on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }
            positions.push_back(p);
        } else if (tag == "vt") {
            f32 u = 0.0f;
            f32 v = 0.0f;
            if (!(ls >> u >> v) || !std::isfinite(u) || !std::isfinite(v)) {
                out_error = "Invalid texcoord on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }
            // Flip V for DirectX top-left UV origin; keep vertex positions and (0, 1, 2) winding verbatim
            // because mapping RH CCW triangles directly to LH DX11 already yields CW front faces.
            texcoords.emplace_back(u, 1.0f - v);
        } else if (tag == "vn") {
            Vec3 n{};
            if (!(ls >> n.x >> n.y >> n.z) ||
                !std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z)) {
                out_error = "Invalid normal on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }
            normals.push_back(vec3_normalize(n));
        } else if (tag == "f") {
            face_refs.clear();
            std::string tok;
            while (ls >> tok) {
                i32 v_idx = -1;
                i32 vt_idx = -1;
                i32 vn_idx = -1;
                if (!parse_obj_index(tok, positions.size(), texcoords.size(), normals.size(), v_idx, vt_idx, vn_idx)) {
                    out_error = "Invalid face index '" + tok + "' on OBJ line " + std::to_string(line_num);
                    out_v.clear();
                    out_i.clear();
                    return false;
                }
                face_refs.push_back(FaceRef{v_idx, vt_idx, vn_idx});
            }
            if (face_refs.size() < 3u) {
                out_error = "Face has fewer than 3 vertices on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }

            // Fan-triangulate (handles triangles, quads, and convex n-gons).
            for (usize k = 1u; k + 1u < face_refs.size(); ++k) {
                if (out_v.size() + 3u > kMaxObjVertices) {
                    out_error = "OBJ mesh exceeds maximum vertex count (2000000).";
                    out_v.clear();
                    out_i.clear();
                    return false;
                }
                const FaceRef& r0 = face_refs[0u];
                const FaceRef& r1 = face_refs[k];
                const FaceRef& r2 = face_refs[k + 1u];

                const Vec3 p0 = positions[static_cast<usize>(r0.v)];
                const Vec3 p1 = positions[static_cast<usize>(r1.v)];
                const Vec3 p2 = positions[static_cast<usize>(r2.v)];

                const Vec3 flat_n = vec3_normalize(vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0)));
                const Vec3 n0 = (r0.vn >= 0) ? normals[static_cast<usize>(r0.vn)] : flat_n;
                const Vec3 n1 = (r1.vn >= 0) ? normals[static_cast<usize>(r1.vn)] : flat_n;
                const Vec3 n2 = (r2.vn >= 0) ? normals[static_cast<usize>(r2.vn)] : flat_n;

                const auto uv0 = (r0.vt >= 0) ? texcoords[static_cast<usize>(r0.vt)] : std::pair<f32, f32>{0.0f, 0.0f};
                const auto uv1 = (r1.vt >= 0) ? texcoords[static_cast<usize>(r1.vt)] : std::pair<f32, f32>{0.0f, 0.0f};
                const auto uv2 = (r2.vt >= 0) ? texcoords[static_cast<usize>(r2.vt)] : std::pair<f32, f32>{0.0f, 0.0f};

                const u32 base = static_cast<u32>(out_v.size());
                out_v.push_back(MeshVertex3D{p0.x, p0.y, p0.z, n0.x, n0.y, n0.z, r, g, b, 1.0f, uv0.first, uv0.second});
                out_v.push_back(MeshVertex3D{p1.x, p1.y, p1.z, n1.x, n1.y, n1.z, r, g, b, 1.0f, uv1.first, uv1.second});
                out_v.push_back(MeshVertex3D{p2.x, p2.y, p2.z, n2.x, n2.y, n2.z, r, g, b, 1.0f, uv2.first, uv2.second});
                out_i.push_back(base + 0u);
                out_i.push_back(base + 1u);
                out_i.push_back(base + 2u);
            }
        }
    }

    if (out_i.empty()) {
        out_error = "OBJ mesh contains no valid faces.";
        return false;
    }
    return true;
}

bool parse_mtl_materials(const std::string& mtl_text, std::vector<ObjMaterial>& out_materials) {
    out_materials.clear();

    std::istringstream stream(mtl_text);
    std::string line;
    ObjMaterial current{};
    bool has_current = false;

    while (std::getline(stream, line)) {
        const std::string_view content = strip_inline_comment(line);
        const usize first = content.find_first_not_of(" \t\r\n");
        if (first == std::string_view::npos) {
            continue;
        }
        std::istringstream ls(std::string(content.substr(first)));
        std::string tag;
        ls >> tag;

        if (tag == "newmtl") {
            if (has_current) {
                out_materials.push_back(std::move(current));
            }
            current = ObjMaterial{};
            current.name = read_rest_trimmed(ls);
            has_current = true;
            continue;
        }

        if (!has_current) {
            continue;
        }

        if (tag == "Kd") {
            f32 r = 1.0f;
            f32 g = 1.0f;
            f32 b = 1.0f;
            if ((ls >> r >> g >> b) && std::isfinite(r) && std::isfinite(g) && std::isfinite(b)) {
                current.kd[0] = std::clamp(r, 0.0f, 1.0f);
                current.kd[1] = std::clamp(g, 0.0f, 1.0f);
                current.kd[2] = std::clamp(b, 0.0f, 1.0f);
            }
        } else if (tag == "Ks") {
            f32 r = 0.0f;
            f32 g = 0.0f;
            f32 b = 0.0f;
            if ((ls >> r >> g >> b) && std::isfinite(r) && std::isfinite(g) && std::isfinite(b)) {
                current.ks[0] = std::clamp(r, 0.0f, 1.0f);
                current.ks[1] = std::clamp(g, 0.0f, 1.0f);
                current.ks[2] = std::clamp(b, 0.0f, 1.0f);
            }
        } else if (tag == "Ns") {
            f32 ns = 0.0f;
            if ((ls >> ns) && std::isfinite(ns)) {
                const f32 clamped_ns = std::max(ns, 0.0f);
                current.roughness = std::clamp(std::sqrt(2.0f / (clamped_ns + 2.0f)), 0.04f, 1.0f);
            }
        } else if (tag == "Pr") {
            f32 pr = 0.5f;
            if ((ls >> pr) && std::isfinite(pr)) {
                current.roughness = std::clamp(pr, 0.0f, 1.0f);
            }
        } else if (tag == "Pm") {
            f32 pm = 0.0f;
            if ((ls >> pm) && std::isfinite(pm)) {
                current.metallic = std::clamp(pm, 0.0f, 1.0f);
            }
        } else if (tag == "map_Kd") {
            current.map_kd = read_rest_trimmed(ls);
        } else if (tag == "map_Bump" || tag == "map_bump" || tag == "bump") {
            current.map_bump = read_rest_trimmed(ls);
        }
    }

    if (has_current) {
        out_materials.push_back(std::move(current));
    }
    return !out_materials.empty();
}

bool load_obj_scene(const std::string& obj_text,
                    const std::string& mtl_text,
                    ObjScene& out_scene,
                    std::string& out_error) {
    out_scene = ObjScene{};
    out_error.clear();

    if (!mtl_text.empty()) {
        (void)parse_mtl_materials(mtl_text, out_scene.materials);
    }

    struct FaceRef {
        i32 v = -1;
        i32 vt = -1;
        i32 vn = -1;
    };

    std::vector<Vec3> positions;
    std::vector<std::pair<f32, f32>> texcoords;
    std::vector<Vec3> normals;
    std::vector<FaceRef> face_refs;
    face_refs.reserve(8u);

    std::string current_object_name = "default";
    std::string current_material_name;
    f32 cur_r = 1.0f;
    f32 cur_g = 1.0f;
    f32 cur_b = 1.0f;
    bool submesh_open = false;

    auto flush_submesh = [&]() {
        if (!submesh_open || out_scene.submeshes.empty()) {
            submesh_open = false;
            return;
        }
        ObjSubMesh& active = out_scene.submeshes.back();
        const u32 count = static_cast<u32>(out_scene.indices.size()) - active.first_index;
        if (count == 0u) {
            out_scene.submeshes.pop_back();
        } else {
            active.index_count = count;
        }
        submesh_open = false;
    };

    auto ensure_submesh = [&]() {
        if (!submesh_open) {
            ObjSubMesh sub{};
            sub.name = current_object_name;
            sub.material_name = current_material_name;
            sub.first_index = static_cast<u32>(out_scene.indices.size());
            sub.index_count = 0u;
            out_scene.submeshes.push_back(std::move(sub));
            submesh_open = true;
        }
    };

    std::istringstream stream(obj_text);
    std::string line;
    u32 line_num = 0u;

    while (std::getline(stream, line)) {
        ++line_num;
        const std::string_view content = strip_inline_comment(line);
        const usize first = content.find_first_not_of(" \t\r\n");
        if (first == std::string_view::npos) {
            continue;
        }
        std::istringstream ls(std::string(content.substr(first)));
        std::string tag;
        ls >> tag;

        if (tag == "mtllib") {
            out_scene.mtllib = read_rest_trimmed(ls);
        } else if (tag == "o" || tag == "g") {
            flush_submesh();
            const std::string obj_name = read_rest_trimmed(ls);
            if (!obj_name.empty()) {
                current_object_name = obj_name;
            }
        } else if (tag == "usemtl") {
            flush_submesh();
            current_material_name = read_rest_trimmed(ls);
            const ObjMaterial* mat = find_material_by_name(out_scene.materials, current_material_name);
            if (mat != nullptr) {
                cur_r = mat->kd[0];
                cur_g = mat->kd[1];
                cur_b = mat->kd[2];
            } else {
                cur_r = 1.0f;
                cur_g = 1.0f;
                cur_b = 1.0f;
            }
        } else if (tag == "v") {
            Vec3 p{};
            if (!(ls >> p.x >> p.y >> p.z) ||
                !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                out_error = "Invalid vertex on OBJ line " + std::to_string(line_num);
                out_scene = ObjScene{};
                return false;
            }
            positions.push_back(p);
        } else if (tag == "vt") {
            f32 u = 0.0f;
            f32 v = 0.0f;
            if (!(ls >> u >> v) || !std::isfinite(u) || !std::isfinite(v)) {
                out_error = "Invalid texcoord on OBJ line " + std::to_string(line_num);
                out_scene = ObjScene{};
                return false;
            }
            // Flip V for DirectX top-left UV origin; keep vertex positions and (0, 1, 2) winding verbatim
            // because mapping RH CCW triangles directly to LH DX11 already yields CW front faces.
            texcoords.emplace_back(u, 1.0f - v);
        } else if (tag == "vn") {
            Vec3 n{};
            if (!(ls >> n.x >> n.y >> n.z) ||
                !std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z)) {
                out_error = "Invalid normal on OBJ line " + std::to_string(line_num);
                out_scene = ObjScene{};
                return false;
            }
            normals.push_back(vec3_normalize(n));
        } else if (tag == "f") {
            face_refs.clear();
            std::string tok;
            while (ls >> tok) {
                i32 v_idx = -1;
                i32 vt_idx = -1;
                i32 vn_idx = -1;
                if (!parse_obj_index(tok, positions.size(), texcoords.size(), normals.size(), v_idx, vt_idx, vn_idx)) {
                    out_error = "Invalid face index '" + tok + "' on OBJ line " + std::to_string(line_num);
                    out_scene = ObjScene{};
                    return false;
                }
                face_refs.push_back(FaceRef{v_idx, vt_idx, vn_idx});
            }
            if (face_refs.size() < 3u) {
                out_error = "Face has fewer than 3 vertices on OBJ line " + std::to_string(line_num);
                out_scene = ObjScene{};
                return false;
            }

            ensure_submesh();

            // Fan-triangulate (handles triangles, quads, and convex n-gons).
            for (usize k = 1u; k + 1u < face_refs.size(); ++k) {
                if (out_scene.verts.size() + 3u > kMaxObjVertices) {
                    out_error = "OBJ scene exceeds maximum vertex count (2000000).";
                    out_scene = ObjScene{};
                    return false;
                }
                const FaceRef& r0 = face_refs[0u];
                const FaceRef& r1 = face_refs[k];
                const FaceRef& r2 = face_refs[k + 1u];

                const Vec3 p0 = positions[static_cast<usize>(r0.v)];
                const Vec3 p1 = positions[static_cast<usize>(r1.v)];
                const Vec3 p2 = positions[static_cast<usize>(r2.v)];

                const Vec3 flat_n = vec3_normalize(vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0)));
                const Vec3 n0 = (r0.vn >= 0) ? normals[static_cast<usize>(r0.vn)] : flat_n;
                const Vec3 n1 = (r1.vn >= 0) ? normals[static_cast<usize>(r1.vn)] : flat_n;
                const Vec3 n2 = (r2.vn >= 0) ? normals[static_cast<usize>(r2.vn)] : flat_n;

                const auto uv0 = (r0.vt >= 0) ? texcoords[static_cast<usize>(r0.vt)] : std::pair<f32, f32>{0.0f, 0.0f};
                const auto uv1 = (r1.vt >= 0) ? texcoords[static_cast<usize>(r1.vt)] : std::pair<f32, f32>{0.0f, 0.0f};
                const auto uv2 = (r2.vt >= 0) ? texcoords[static_cast<usize>(r2.vt)] : std::pair<f32, f32>{0.0f, 0.0f};

                const u32 base = static_cast<u32>(out_scene.verts.size());
                out_scene.verts.push_back(MeshVertex3D{p0.x, p0.y, p0.z, n0.x, n0.y, n0.z, cur_r, cur_g, cur_b, 1.0f, uv0.first, uv0.second});
                out_scene.verts.push_back(MeshVertex3D{p1.x, p1.y, p1.z, n1.x, n1.y, n1.z, cur_r, cur_g, cur_b, 1.0f, uv1.first, uv1.second});
                out_scene.verts.push_back(MeshVertex3D{p2.x, p2.y, p2.z, n2.x, n2.y, n2.z, cur_r, cur_g, cur_b, 1.0f, uv2.first, uv2.second});
                out_scene.indices.push_back(base + 0u);
                out_scene.indices.push_back(base + 1u);
                out_scene.indices.push_back(base + 2u);
            }
        }
    }

    flush_submesh();

    if (out_scene.indices.empty()) {
        out_error = "OBJ scene contains no valid faces.";
        out_scene = ObjScene{};
        return false;
    }
    return true;
}

}  // namespace geai::gpu
