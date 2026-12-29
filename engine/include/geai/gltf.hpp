#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace geai::gltf {

// ============================================================================
// glTF 2.0 Binary (.glb) Constants
// ============================================================================

inline constexpr u32 kGlbMagic = 0x46546C67u;       // "glTF"
inline constexpr u32 kGlbVersion = 2u;
inline constexpr u32 kChunkTypeJson = 0x4E4F534Au;  // "JSON"
inline constexpr u32 kChunkTypeBin = 0x004E4942u;   // "BIN\0"

inline constexpr u32 kComponentByte = 5120u;
inline constexpr u32 kComponentUnsignedByte = 5121u;
inline constexpr u32 kComponentShort = 5122u;
inline constexpr u32 kComponentUnsignedShort = 5123u;
inline constexpr u32 kComponentUnsignedInt = 5125u;
inline constexpr u32 kComponentFloat = 5126u;

inline constexpr u32 kModeTriangles = 4u;
inline constexpr usize kMaxGlbFileBytes = 256u * 1024u * 1024u;
inline constexpr usize kMaxGlbNodes = 16384u;
inline constexpr usize kMaxGlbPrimitives = 4096u;
inline constexpr usize kMaxGlbTotalVertices = 2'000'000u;
inline constexpr usize kMaxGlbTotalIndices = 6'000'000u;
inline constexpr usize kMaxGlbImages = 512u;
inline constexpr usize kMaxGlbTotalImageBytes = 128u * 1024u * 1024u;

namespace detail {

inline u16 read_u16_le(const u8* p) noexcept {
    u16 v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline u32 read_u32_le(const u8* p) noexcept {
    u32 v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline f32 read_f32_le(const u8* p) noexcept {
    f32 v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void append_u16_le(std::vector<u8>& buf, u16 v) {
    const usize pos = buf.size();
    buf.resize(pos + sizeof(v));
    std::memcpy(buf.data() + pos, &v, sizeof(v));
}

inline void append_u32_le(std::vector<u8>& buf, u32 v) {
    const usize pos = buf.size();
    buf.resize(pos + sizeof(v));
    std::memcpy(buf.data() + pos, &v, sizeof(v));
}

inline void append_f32_le(std::vector<u8>& buf, f32 v) {
    const usize pos = buf.size();
    buf.resize(pos + sizeof(v));
    std::memcpy(buf.data() + pos, &v, sizeof(v));
}

inline bool parse_nonneg_u64(const json::Value* val, u64& out) noexcept {
    if (val == nullptr || !val->is_number()) {
        return false;
    }
    const f64 d = val->as_number();
    constexpr f64 kMaxSafeInt = 9007199254740991.0;  // 2^53 - 1
    if (!std::isfinite(d) || d < 0.0 || d > kMaxSafeInt || std::floor(d) != d) {
        return false;
    }
    out = static_cast<u64>(d);
    return true;
}

inline bool parse_optional_nonneg_u64(const json::Value& obj,
                                      std::string_view key,
                                      u64 default_val,
                                      u64& out) noexcept {
    const json::Value* v = obj.find(key);
    if (v == nullptr) {
        out = default_val;
        return true;
    }
    return parse_nonneg_u64(v, out);
}

inline u32 component_byte_size(u32 component_type) noexcept {
    switch (component_type) {
        case kComponentByte:
        case kComponentUnsignedByte:
            return 1u;
        case kComponentShort:
        case kComponentUnsignedShort:
            return 2u;
        case kComponentUnsignedInt:
        case kComponentFloat:
            return 4u;
        default:
            return 0u;
    }
}

inline u32 type_component_count(std::string_view type_name) noexcept {
    if (type_name == "SCALAR") return 1u;
    if (type_name == "VEC2") return 2u;
    if (type_name == "VEC3") return 3u;
    if (type_name == "VEC4") return 4u;
    if (type_name == "MAT2") return 4u;
    if (type_name == "MAT3") return 9u;
    if (type_name == "MAT4") return 16u;
    return 0u;
}

struct AccessorView {
    const u8* data = nullptr;
    usize count = 0;
    usize stride = 0;
    u32 component_type = 0;
    u32 num_components = 0;
};

inline bool resolve_accessor(const json::Value& root,
                             usize accessor_idx,
                             std::span<const u8> bin,
                             AccessorView& out,
                             std::string& out_error) {
    const json::Value* accessors = root.find("accessors");
    const json::Value* buffer_views = root.find("bufferViews");
    if (accessors == nullptr || !accessors->is_array()) {
        out_error = "glTF JSON missing 'accessors' array";
        return false;
    }
    if (buffer_views == nullptr || !buffer_views->is_array()) {
        out_error = "glTF JSON missing 'bufferViews' array";
        return false;
    }
    if (accessor_idx >= accessors->size()) {
        out_error = "accessor index out of range";
        return false;
    }
    const json::Value& acc = (*accessors)[accessor_idx];
    if (!acc.is_object()) {
        out_error = "accessor entry is not an object";
        return false;
    }
    if (acc.find("sparse") != nullptr) {
        out_error = "sparse accessors are not supported";
        return false;
    }

    u64 bv_idx_u64 = 0;
    u64 comp_type_u64 = 0;
    u64 count_u64 = 0;
    u64 acc_offset = 0;
    if (!parse_nonneg_u64(acc.find("bufferView"), bv_idx_u64)) {
        out_error = "accessor missing valid 'bufferView'";
        return false;
    }
    if (!parse_nonneg_u64(acc.find("componentType"), comp_type_u64)) {
        out_error = "accessor missing valid 'componentType'";
        return false;
    }
    if (!parse_nonneg_u64(acc.find("count"), count_u64)) {
        out_error = "accessor missing valid 'count'";
        return false;
    }
    if (!parse_optional_nonneg_u64(acc, "byteOffset", 0u, acc_offset)) {
        out_error = "accessor has invalid 'byteOffset'";
        return false;
    }

    const std::string_view type_str = acc.string_at("type");
    const u32 num_components = type_component_count(type_str);
    if (num_components == 0u) {
        out_error = "accessor has invalid or unsupported 'type'";
        return false;
    }
    if (comp_type_u64 > std::numeric_limits<u32>::max()) {
        out_error = "accessor has invalid 'componentType'";
        return false;
    }
    const u32 comp_type = static_cast<u32>(comp_type_u64);
    const u32 comp_size = component_byte_size(comp_type);
    if (comp_size == 0u) {
        out_error = "accessor has unsupported 'componentType'";
        return false;
    }

    if (bv_idx_u64 >= static_cast<u64>(buffer_views->size())) {
        out_error = "bufferView index out of range";
        return false;
    }
    const json::Value& bv = (*buffer_views)[static_cast<usize>(bv_idx_u64)];
    if (!bv.is_object()) {
        out_error = "bufferView entry is not an object";
        return false;
    }

    u64 buffer_idx = 0;
    u64 bv_offset = 0;
    u64 bv_length = 0;
    u64 bv_stride = 0;
    if (!parse_optional_nonneg_u64(bv, "buffer", 0u, buffer_idx) || buffer_idx != 0u) {
        out_error = "bufferView references unsupported buffer index (only GLB buffer 0 supported)";
        return false;
    }
    if (!parse_optional_nonneg_u64(bv, "byteOffset", 0u, bv_offset)) {
        out_error = "bufferView has invalid 'byteOffset'";
        return false;
    }
    if (!parse_nonneg_u64(bv.find("byteLength"), bv_length)) {
        out_error = "bufferView missing valid 'byteLength'";
        return false;
    }
    if (!parse_optional_nonneg_u64(bv, "byteStride", 0u, bv_stride)) {
        out_error = "bufferView has invalid 'byteStride'";
        return false;
    }

    const u64 bin_size = static_cast<u64>(bin.size());
    if (bv_offset > bin_size || bv_length > bin_size - bv_offset) {
        out_error = "bufferView exceeds BIN chunk bounds";
        return false;
    }

    const u64 element_size = static_cast<u64>(num_components) * static_cast<u64>(comp_size);
    const u64 effective_stride = (bv_stride == 0u) ? element_size : bv_stride;
    if (effective_stride < element_size) {
        out_error = "bufferView byteStride is smaller than element size";
        return false;
    }

    if (acc_offset > bv_length) {
        out_error = "accessor byteOffset exceeds bufferView byteLength";
        return false;
    }

    if (count_u64 > 0u) {
        const u64 avail = bv_length - acc_offset;
        if (element_size > avail) {
            out_error = "accessor data exceeds bufferView bounds";
            return false;
        }
        if ((count_u64 - 1u) > (avail - element_size) / effective_stride) {
            out_error = "accessor range exceeds bufferView bounds";
            return false;
        }
    }

    const u64 total_offset = bv_offset + acc_offset;
    out.data = (count_u64 > 0u) ? (bin.data() + static_cast<usize>(total_offset)) : nullptr;
    out.count = static_cast<usize>(count_u64);
    out.stride = static_cast<usize>(effective_stride);
    out.component_type = comp_type;
    out.num_components = num_components;
    return true;
}

inline void compute_normals(std::vector<gpu::MeshVertex3D>& vertices,
                            const std::vector<u32>& indices) noexcept {
    for (gpu::MeshVertex3D& v : vertices) {
        v.nx = 0.0f;
        v.ny = 0.0f;
        v.nz = 0.0f;
    }

    const usize tri_limit = indices.size() - (indices.size() % 3u);
    for (usize i = 0; i < tri_limit; i += 3u) {
        const u32 i0 = indices[i];
        const u32 i1 = indices[i + 1u];
        const u32 i2 = indices[i + 2u];
        const gpu::MeshVertex3D& v0 = vertices[i0];
        const gpu::MeshVertex3D& v1 = vertices[i1];
        const gpu::MeshVertex3D& v2 = vertices[i2];

        const f32 e1x = v1.px - v0.px;
        const f32 e1y = v1.py - v0.py;
        const f32 e1z = v1.pz - v0.pz;

        const f32 e2x = v2.px - v0.px;
        const f32 e2y = v2.py - v0.py;
        const f32 e2z = v2.pz - v0.pz;

        const f32 nx = e1y * e2z - e1z * e2y;
        const f32 ny = e1z * e2x - e1x * e2z;
        const f32 nz = e1x * e2y - e1y * e2x;

        vertices[i0].nx += nx;
        vertices[i0].ny += ny;
        vertices[i0].nz += nz;

        vertices[i1].nx += nx;
        vertices[i1].ny += ny;
        vertices[i1].nz += nz;

        vertices[i2].nx += nx;
        vertices[i2].ny += ny;
        vertices[i2].nz += nz;
    }

    for (gpu::MeshVertex3D& v : vertices) {
        const f32 len_sq = v.nx * v.nx + v.ny * v.ny + v.nz * v.nz;
        if (std::isfinite(len_sq) && len_sq > 1e-12f) {
            const f32 inv_len = 1.0f / std::sqrt(len_sq);
            v.nx *= inv_len;
            v.ny *= inv_len;
            v.nz *= inv_len;
        } else {
            v.nx = 0.0f;
            v.ny = 1.0f;
            v.nz = 0.0f;
        }
    }
}

inline constexpr gpu::Mat4 mat4_identity() noexcept {
    return gpu::Mat4{{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    }};
}

inline gpu::Mat4 mat4_multiply(const gpu::Mat4& a, const gpu::Mat4& b) noexcept {
    gpu::Mat4 out{};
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

inline void quat_normalize(f32 q[4]) noexcept {
    const f32 len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (std::isfinite(len_sq) && len_sq > 1e-12f) {
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        q[0] *= inv_len;
        q[1] *= inv_len;
        q[2] *= inv_len;
        q[3] *= inv_len;
    } else {
        q[0] = 0.0f;
        q[1] = 0.0f;
        q[2] = 0.0f;
        q[3] = 1.0f;
    }
}

inline void quat_slerp(const f32 a_in[4], const f32 b_in[4], f32 alpha, f32 out[4]) noexcept {
    f32 a[4]{a_in[0], a_in[1], a_in[2], a_in[3]};
    f32 b[4]{b_in[0], b_in[1], b_in[2], b_in[3]};
    quat_normalize(a);
    quat_normalize(b);

    f32 dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (dot < 0.0f) {
        b[0] = -b[0];
        b[1] = -b[1];
        b[2] = -b[2];
        b[3] = -b[3];
        dot = -dot;
    }
    if (dot > 1.0f) {
        dot = 1.0f;
    }

    if (dot > 0.9995f) {
        for (usize i = 0; i < 4u; ++i) {
            out[i] = a[i] + alpha * (b[i] - a[i]);
        }
        quat_normalize(out);
        return;
    }

    const f32 theta = std::acos(dot);
    const f32 sin_theta = std::sin(theta);
    const f32 inv_sin = (std::fabs(sin_theta) > 1e-6f) ? (1.0f / sin_theta) : 0.0f;
    const f32 w0 = std::sin((1.0f - alpha) * theta) * inv_sin;
    const f32 w1 = std::sin(alpha * theta) * inv_sin;
    for (usize i = 0; i < 4u; ++i) {
        out[i] = w0 * a[i] + w1 * b[i];
    }
    quat_normalize(out);
}

inline gpu::Mat4 make_trs_row_major(const f32 t[3], const f32 q_in[4], const f32 s[3]) noexcept {
    f32 q[4]{q_in[0], q_in[1], q_in[2], q_in[3]};
    quat_normalize(q);
    const f32 x = q[0];
    const f32 y = q[1];
    const f32 z = q[2];
    const f32 w = q[3];
    const f32 xx = x * x;
    const f32 yy = y * y;
    const f32 zz = z * z;
    const f32 xy = x * y;
    const f32 xz = x * z;
    const f32 yz = y * z;
    const f32 wx = w * x;
    const f32 wy = w * y;
    const f32 wz = w * z;

    gpu::Mat4 m = mat4_identity();
    // Row-vector convention: v' = v * (S * R * T)
    m.m[0] = s[0] * (1.0f - 2.0f * (yy + zz));
    m.m[1] = s[0] * (2.0f * (xy + wz));
    m.m[2] = s[0] * (2.0f * (xz - wy));
    m.m[3] = 0.0f;

    m.m[4] = s[1] * (2.0f * (xy - wz));
    m.m[5] = s[1] * (1.0f - 2.0f * (xx + zz));
    m.m[6] = s[1] * (2.0f * (yz + wx));
    m.m[7] = 0.0f;

    m.m[8] = s[2] * (2.0f * (xz + wy));
    m.m[9] = s[2] * (2.0f * (yz - wx));
    m.m[10] = s[2] * (1.0f - 2.0f * (xx + yy));
    m.m[11] = 0.0f;

    m.m[12] = t[0];
    m.m[13] = t[1];
    m.m[14] = t[2];
    m.m[15] = 1.0f;
    return m;
}

inline void decompose_trs_row_major(const gpu::Mat4& m,
                                    f32 out_t[3],
                                    f32 out_q[4],
                                    f32 out_s[3]) noexcept {
    out_t[0] = m.m[12];
    out_t[1] = m.m[13];
    out_t[2] = m.m[14];

    f32 sx = std::sqrt(m.m[0] * m.m[0] + m.m[1] * m.m[1] + m.m[2] * m.m[2]);
    f32 sy = std::sqrt(m.m[4] * m.m[4] + m.m[5] * m.m[5] + m.m[6] * m.m[6]);
    f32 sz = std::sqrt(m.m[8] * m.m[8] + m.m[9] * m.m[9] + m.m[10] * m.m[10]);

    const f32 det =
        m.m[0] * (m.m[5] * m.m[10] - m.m[6] * m.m[9]) -
        m.m[1] * (m.m[4] * m.m[10] - m.m[6] * m.m[8]) +
        m.m[2] * (m.m[4] * m.m[9] - m.m[5] * m.m[8]);
    if (det < 0.0f) {
        sx = -sx;
    }

    out_s[0] = sx;
    out_s[1] = sy;
    out_s[2] = sz;

    const f32 inv_sx = (std::fabs(sx) > 1e-6f) ? (1.0f / sx) : 0.0f;
    const f32 inv_sy = (std::fabs(sy) > 1e-6f) ? (1.0f / sy) : 0.0f;
    const f32 inv_sz = (std::fabs(sz) > 1e-6f) ? (1.0f / sz) : 0.0f;

    const f32 r00 = (inv_sx != 0.0f) ? (m.m[0] * inv_sx) : 1.0f;
    const f32 r01 = (inv_sx != 0.0f) ? (m.m[1] * inv_sx) : 0.0f;
    const f32 r02 = (inv_sx != 0.0f) ? (m.m[2] * inv_sx) : 0.0f;

    const f32 r10 = (inv_sy != 0.0f) ? (m.m[4] * inv_sy) : 0.0f;
    const f32 r11 = (inv_sy != 0.0f) ? (m.m[5] * inv_sy) : 1.0f;
    const f32 r12 = (inv_sy != 0.0f) ? (m.m[6] * inv_sy) : 0.0f;

    const f32 r20 = (inv_sz != 0.0f) ? (m.m[8] * inv_sz) : 0.0f;
    const f32 r21 = (inv_sz != 0.0f) ? (m.m[9] * inv_sz) : 0.0f;
    const f32 r22 = (inv_sz != 0.0f) ? (m.m[10] * inv_sz) : 1.0f;

    const f32 trace = r00 + r11 + r22;
    if (trace > 0.0f) {
        const f32 s = 2.0f * std::sqrt(std::max(0.0f, trace + 1.0f));
        const f32 inv_s = (s > 1e-6f) ? (1.0f / s) : 0.0f;
        out_q[0] = (r12 - r21) * inv_s;
        out_q[1] = (r20 - r02) * inv_s;
        out_q[2] = (r01 - r10) * inv_s;
        out_q[3] = 0.25f * s;
    } else if (r00 > r11 && r00 > r22) {
        const f32 s = 2.0f * std::sqrt(std::max(0.0f, 1.0f + r00 - r11 - r22));
        const f32 inv_s = (s > 1e-6f) ? (1.0f / s) : 0.0f;
        out_q[0] = 0.25f * s;
        out_q[1] = (r01 + r10) * inv_s;
        out_q[2] = (r02 + r20) * inv_s;
        out_q[3] = (r12 - r21) * inv_s;
    } else if (r11 > r22) {
        const f32 s = 2.0f * std::sqrt(std::max(0.0f, 1.0f + r11 - r00 - r22));
        const f32 inv_s = (s > 1e-6f) ? (1.0f / s) : 0.0f;
        out_q[0] = (r01 + r10) * inv_s;
        out_q[1] = 0.25f * s;
        out_q[2] = (r12 + r21) * inv_s;
        out_q[3] = (r20 - r02) * inv_s;
    } else {
        const f32 s = 2.0f * std::sqrt(std::max(0.0f, 1.0f + r22 - r00 - r11));
        const f32 inv_s = (s > 1e-6f) ? (1.0f / s) : 0.0f;
        out_q[0] = (r02 + r20) * inv_s;
        out_q[1] = (r12 + r21) * inv_s;
        out_q[2] = 0.25f * s;
        out_q[3] = (r01 - r10) * inv_s;
    }
    quat_normalize(out_q);
}

inline bool mat4_inverse(const gpu::Mat4& src, gpu::Mat4& out) noexcept {
    // Gauss-Jordan elimination with partial pivoting on augmented [src | I].
    f64 aug[4][8]{};
    for (usize r = 0u; r < 4u; ++r) {
        for (usize c = 0u; c < 4u; ++c) {
            aug[r][c] = static_cast<f64>(src.m[r * 4u + c]);
        }
        aug[r][4u + r] = 1.0;
    }

    for (usize col = 0u; col < 4u; ++col) {
        usize pivot = col;
        f64 best = std::fabs(aug[col][col]);
        for (usize r = col + 1u; r < 4u; ++r) {
            const f64 v = std::fabs(aug[r][col]);
            if (v > best) {
                best = v;
                pivot = r;
            }
        }
        if (!std::isfinite(best) || best < 1e-12) {
            out = mat4_identity();
            return false;
        }
        if (pivot != col) {
            for (usize c = 0u; c < 8u; ++c) {
                std::swap(aug[col][c], aug[pivot][c]);
            }
        }
        const f64 inv_piv = 1.0 / aug[col][col];
        for (usize c = 0u; c < 8u; ++c) {
            aug[col][c] *= inv_piv;
        }
        for (usize r = 0u; r < 4u; ++r) {
            if (r == col) {
                continue;
            }
            const f64 factor = aug[r][col];
            if (factor == 0.0) {
                continue;
            }
            for (usize c = 0u; c < 8u; ++c) {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }

    for (usize r = 0u; r < 4u; ++r) {
        for (usize c = 0u; c < 4u; ++c) {
            const f32 v = static_cast<f32>(aug[r][4u + c]);
            if (!std::isfinite(v)) {
                out = mat4_identity();
                return false;
            }
            out.m[r * 4u + c] = v;
        }
    }
    return true;
}

inline void compute_normal_matrix_row_major(const gpu::Mat4& m, f32 out[9]) noexcept {
    // Upper-left 3x3 cofactor matrix (adjugate transpose) for row-vector normals n' = n * C.
    const f32 a00 = m.m[0], a01 = m.m[1], a02 = m.m[2];
    const f32 a10 = m.m[4], a11 = m.m[5], a12 = m.m[6];
    const f32 a20 = m.m[8], a21 = m.m[9], a22 = m.m[10];

    const f32 c00 = a11 * a22 - a12 * a21;
    const f32 c01 = -(a10 * a22 - a12 * a20);
    const f32 c02 = a10 * a21 - a11 * a20;
    const f32 c10 = -(a01 * a22 - a02 * a21);
    const f32 c11 = a00 * a22 - a02 * a20;
    const f32 c12 = -(a00 * a21 - a01 * a20);
    const f32 c20 = a01 * a12 - a02 * a11;
    const f32 c21 = -(a00 * a12 - a02 * a10);
    const f32 c22 = a00 * a11 - a01 * a10;

    const f32 det = a00 * c00 + a01 * c01 + a02 * c02;
    const f32 sign = (det < 0.0f) ? -1.0f : 1.0f;

    out[0] = c00 * sign; out[1] = c01 * sign; out[2] = c02 * sign;
    out[3] = c10 * sign; out[4] = c11 * sign; out[5] = c12 * sign;
    out[6] = c20 * sign; out[7] = c21 * sign; out[8] = c22 * sign;
}

inline void transform_vertex_row_major(gpu::MeshVertex3D& v,
                                       const gpu::Mat4& m,
                                       const f32 nmat[9]) noexcept {
    const f32 px = v.px, py = v.py, pz = v.pz;
    v.px = px * m.m[0] + py * m.m[4] + pz * m.m[8] + m.m[12];
    v.py = px * m.m[1] + py * m.m[5] + pz * m.m[9] + m.m[13];
    v.pz = px * m.m[2] + py * m.m[6] + pz * m.m[10] + m.m[14];

    const f32 nx = v.nx, ny = v.ny, nz = v.nz;
    const f32 tnx = nx * nmat[0] + ny * nmat[3] + nz * nmat[6];
    const f32 tny = nx * nmat[1] + ny * nmat[4] + nz * nmat[7];
    const f32 tnz = nx * nmat[2] + ny * nmat[5] + nz * nmat[8];
    const f32 len_sq = tnx * tnx + tny * tny + tnz * tnz;
    if (std::isfinite(len_sq) && len_sq > 1e-12f) {
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        v.nx = tnx * inv_len;
        v.ny = tny * inv_len;
        v.nz = tnz * inv_len;
    }
}

}  // namespace detail

// ============================================================================
// glTF 2.0 Scene Data Structures (PBR + Embedded Images + Skins + Animations)
// ============================================================================

struct GltfMaterial {
    std::string name;
    f32 base_color[4]{1.0f, 1.0f, 1.0f, 1.0f};
    f32 metallic = 0.0f;
    f32 roughness = 1.0f;
    f32 emissive[3]{0.0f, 0.0f, 0.0f};
    i32 albedo_image_idx = -1;
    i32 normal_image_idx = -1;
    i32 orm_image_idx = -1;
    i32 emissive_image_idx = -1;
    i32 occlusion_image_idx = -1;
    f32 normal_scale = 1.0f;
    u32 alpha_mode = 0u;  // 0=Opaque, 1=Mask, 2=Blend
    f32 alpha_cutoff = 0.5f;
    bool double_sided = false;
};

struct GltfEmbeddedImage {
    std::string name;
    std::string mime_type;
    std::vector<u8> bytes;
};

struct GltfSkinVertexWeight {
    u32 joints[4]{0u, 0u, 0u, 0u};
    f32 weights[4]{1.0f, 0.0f, 0.0f, 0.0f};
};

struct GltfSkin {
    std::string name;
    std::vector<u32> joint_nodes;
    std::vector<gpu::Mat4> inverse_bind_matrices;
};

struct GltfAnimChannel {
    u32 target_node = 0u;
    std::string path;  // "translation", "rotation", "scale"
    bool step_interpolation = false;
    std::vector<f32> times;
    std::vector<f32> values;
};

struct GltfAnimClip {
    std::string name;
    f32 duration = 0.0f;
    std::vector<GltfAnimChannel> channels;
};

struct GltfNode {
    std::string name;
    i32 parent = -1;
    std::vector<u32> children;
    f32 translation[3]{0.0f, 0.0f, 0.0f};
    f32 rotation[4]{0.0f, 0.0f, 0.0f, 1.0f};
    f32 scale[3]{1.0f, 1.0f, 1.0f};
    bool has_matrix = false;
    gpu::Mat4 matrix = detail::mat4_identity();
    i32 mesh_idx = -1;
    i32 skin_idx = -1;
};

struct GltfSubMesh {
    u32 first_index = 0u;
    u32 index_count = 0u;
    i32 material_idx = -1;
    i32 node_idx = -1;
};

struct GltfScene {
    std::vector<gpu::MeshVertex3D> verts;
    std::vector<GltfSkinVertexWeight> skin_weights;
    std::vector<u32> indices;
    std::vector<GltfMaterial> materials;
    std::vector<GltfEmbeddedImage> images;
    std::vector<GltfSkin> skins;
    std::vector<GltfAnimClip> animations;
    std::vector<GltfNode> nodes;
    std::vector<GltfSubMesh> submeshes;
    gpu::Vec3 bounds_min{};
    gpu::Vec3 bounds_max{};
};

namespace detail {

inline bool parse_glb_chunks(std::span<const u8> data,
                             json::Value& out_root,
                             std::span<const u8>& out_bin,
                             std::string& out_error) {
    out_bin = {};
    if (data.size() < 12u) {
        out_error = "GLB buffer too small for 12-byte header";
        return false;
    }

    const u32 magic = read_u32_le(data.data() + 0u);
    const u32 version = read_u32_le(data.data() + 4u);
    const u32 total_length = read_u32_le(data.data() + 8u);

    if (magic != kGlbMagic) {
        out_error = "invalid GLB magic";
        return false;
    }
    if (version != kGlbVersion) {
        out_error = "unsupported GLB version (expected 2)";
        return false;
    }
    if (total_length < 12u || static_cast<usize>(total_length) > data.size()) {
        out_error = "invalid GLB length";
        return false;
    }

    bool has_json = false;
    bool has_bin = false;
    std::string_view json_slice;
    std::span<const u8> bin_slice;

    usize offset = 12u;
    const usize limit = static_cast<usize>(total_length);
    while (offset < limit) {
        if (limit - offset < 8u) {
            out_error = "truncated GLB chunk header";
            return false;
        }
        const u32 chunk_length = read_u32_le(data.data() + offset);
        const u32 chunk_type = read_u32_le(data.data() + offset + 4u);
        offset += 8u;

        if (static_cast<usize>(chunk_length) > limit - offset) {
            out_error = "truncated GLB chunk payload";
            return false;
        }

        const u8* chunk_ptr = data.data() + offset;
        if (!has_json) {
            if (chunk_type != kChunkTypeJson) {
                out_error = "first GLB chunk must be JSON";
                return false;
            }
            json_slice = std::string_view(reinterpret_cast<const char*>(chunk_ptr),
                                          static_cast<usize>(chunk_length));
            has_json = true;
        } else if (chunk_type == kChunkTypeBin && !has_bin) {
            bin_slice = std::span<const u8>(chunk_ptr, static_cast<usize>(chunk_length));
            has_bin = true;
        } else if (chunk_type == kChunkTypeJson) {
            out_error = "duplicate JSON chunk in GLB";
            return false;
        }
        offset += static_cast<usize>(chunk_length);
    }

    if (!has_json) {
        out_error = "GLB missing JSON chunk";
        return false;
    }

    while (!json_slice.empty() && (json_slice.back() == ' ' || json_slice.back() == '\0')) {
        json_slice.remove_suffix(1u);
    }

    json::ParseError parse_err;
    if (!json::parse(json_slice, out_root, parse_err)) {
        out_error = "failed to parse GLB JSON chunk: " + parse_err.message;
        return false;
    }
    if (!out_root.is_object()) {
        out_error = "GLB JSON root must be an object";
        return false;
    }

    out_bin = bin_slice;
    return true;
}

inline i32 resolve_texture_image_index(const json::Value& root, const json::Value* tex_info) noexcept {
    if (tex_info == nullptr || !tex_info->is_object()) {
        return -1;
    }
    u64 tex_idx = 0;
    if (!parse_nonneg_u64(tex_info->find("index"), tex_idx)) {
        return -1;
    }
    const json::Value* textures = root.find("textures");
    if (textures == nullptr || !textures->is_array() || tex_idx >= static_cast<u64>(textures->size())) {
        return -1;
    }
    const json::Value& tex = (*textures)[static_cast<usize>(tex_idx)];
    if (!tex.is_object()) {
        return -1;
    }
    u64 img_idx = 0;
    if (!parse_nonneg_u64(tex.find("source"), img_idx)) {
        return -1;
    }
    const json::Value* images = root.find("images");
    if (images == nullptr || !images->is_array() || img_idx >= static_cast<u64>(images->size())) {
        return -1;
    }
    if (img_idx > static_cast<u64>(std::numeric_limits<i32>::max())) {
        return -1;
    }
    return static_cast<i32>(img_idx);
}

inline bool read_f32_tuple(const json::Value* arr, f32* out, usize count) noexcept {
    if (arr == nullptr || !arr->is_array() || arr->size() < count) {
        return false;
    }
    for (usize i = 0; i < count; ++i) {
        const json::Value& elem = (*arr)[i];
        if (!elem.is_number()) {
            return false;
        }
        const f32 v = static_cast<f32>(elem.as_number());
        if (!std::isfinite(v)) {
            return false;
        }
        out[i] = v;
    }
    return true;
}

inline bool load_mesh_prim_attributes(const json::Value& root,
                                      const json::Value& prim0,
                                      std::span<const u8> bin_slice,
                                      std::vector<gpu::MeshVertex3D>& out_vertices,
                                      std::vector<u32>& out_indices,
                                      std::vector<GltfSkinVertexWeight>* out_skin_weights,
                                      std::string& out_error) {
    u64 mode = kModeTriangles;
    if (!parse_optional_nonneg_u64(prim0, "mode", kModeTriangles, mode) ||
        mode != kModeTriangles) {
        out_error = "unsupported primitive mode (only TRIANGLES = 4 is supported)";
        return false;
    }

    const json::Value* attributes = prim0.find("attributes");
    if (attributes == nullptr || !attributes->is_object()) {
        out_error = "primitive missing 'attributes' object";
        return false;
    }

    // Required: POSITION (VEC3 FLOAT).
    u64 pos_acc_idx = 0;
    if (!parse_nonneg_u64(attributes->find("POSITION"), pos_acc_idx)) {
        out_error = "primitive missing valid 'POSITION' attribute";
        return false;
    }

    AccessorView pos_view;
    if (!resolve_accessor(root, static_cast<usize>(pos_acc_idx), bin_slice, pos_view, out_error)) {
        return false;
    }
    if (pos_view.component_type != kComponentFloat || pos_view.num_components != 3u) {
        out_error = "POSITION accessor must be VEC3 FLOAT";
        return false;
    }

    const usize vertex_count = pos_view.count;
    if (vertex_count == 0u) {
        out_error = "POSITION accessor has zero vertices";
        return false;
    }
    if (vertex_count > kMaxGlbTotalVertices) {
        out_error = "POSITION vertex count exceeds maximum allowed limit";
        return false;
    }

    std::vector<gpu::MeshVertex3D> vertices(vertex_count);
    for (usize i = 0; i < vertex_count; ++i) {
        const u8* p = pos_view.data + i * pos_view.stride;
        const f32 px = read_f32_le(p + 0u);
        const f32 py = read_f32_le(p + 4u);
        const f32 pz = read_f32_le(p + 8u);
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
            out_error = "POSITION contains non-finite coordinate";
            return false;
        }
        vertices[i].px = px;
        vertices[i].py = py;
        vertices[i].pz = pz;
    }

    // Optional: NORMAL (VEC3 FLOAT).
    bool has_normals = false;
    if (const json::Value* norm_val = attributes->find("NORMAL"); norm_val != nullptr) {
        u64 norm_acc_idx = 0;
        if (!parse_nonneg_u64(norm_val, norm_acc_idx)) {
            out_error = "invalid 'NORMAL' accessor index";
            return false;
        }
        AccessorView norm_view;
        if (!resolve_accessor(root, static_cast<usize>(norm_acc_idx), bin_slice, norm_view, out_error)) {
            return false;
        }
        if (norm_view.component_type != kComponentFloat || norm_view.num_components != 3u) {
            out_error = "NORMAL accessor must be VEC3 FLOAT";
            return false;
        }
        if (norm_view.count != vertex_count) {
            out_error = "NORMAL count does not match POSITION count";
            return false;
        }
        for (usize i = 0; i < vertex_count; ++i) {
            const u8* p = norm_view.data + i * norm_view.stride;
            const f32 nx = read_f32_le(p + 0u);
            const f32 ny = read_f32_le(p + 4u);
            const f32 nz = read_f32_le(p + 8u);
            if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) {
                out_error = "NORMAL contains non-finite component";
                return false;
            }
            vertices[i].nx = nx;
            vertices[i].ny = ny;
            vertices[i].nz = nz;
        }
        has_normals = true;
    }

    // Optional: TEXCOORD_0 (VEC2 FLOAT).
    if (const json::Value* uv_val = attributes->find("TEXCOORD_0"); uv_val != nullptr) {
        u64 uv_acc_idx = 0;
        if (!parse_nonneg_u64(uv_val, uv_acc_idx)) {
            out_error = "invalid 'TEXCOORD_0' accessor index";
            return false;
        }
        AccessorView uv_view;
        if (!resolve_accessor(root, static_cast<usize>(uv_acc_idx), bin_slice, uv_view, out_error)) {
            return false;
        }
        if (uv_view.component_type != kComponentFloat || uv_view.num_components != 2u) {
            out_error = "TEXCOORD_0 accessor must be VEC2 FLOAT";
            return false;
        }
        if (uv_view.count != vertex_count) {
            out_error = "TEXCOORD_0 count does not match POSITION count";
            return false;
        }
        for (usize i = 0; i < vertex_count; ++i) {
            const u8* p = uv_view.data + i * uv_view.stride;
            const f32 u = read_f32_le(p + 0u);
            const f32 v = read_f32_le(p + 4u);
            if (!std::isfinite(u) || !std::isfinite(v)) {
                out_error = "TEXCOORD_0 contains non-finite coordinate";
                return false;
            }
            vertices[i].u = u;
            vertices[i].v = v;
        }
    }

    // Optional: COLOR_0 (VEC3 or VEC4; FLOAT, UNSIGNED_BYTE normalized, or UNSIGNED_SHORT normalized).
    if (const json::Value* col_val = attributes->find("COLOR_0"); col_val != nullptr) {
        u64 col_acc_idx = 0;
        if (!parse_nonneg_u64(col_val, col_acc_idx)) {
            out_error = "invalid 'COLOR_0' accessor index";
            return false;
        }
        AccessorView col_view;
        if (!resolve_accessor(root, static_cast<usize>(col_acc_idx), bin_slice, col_view, out_error)) {
            return false;
        }
        if (col_view.num_components != 3u && col_view.num_components != 4u) {
            out_error = "COLOR_0 accessor must be VEC3 or VEC4";
            return false;
        }
        if (col_view.component_type != kComponentFloat &&
            col_view.component_type != kComponentUnsignedByte &&
            col_view.component_type != kComponentUnsignedShort) {
            out_error = "COLOR_0 accessor must be FLOAT, UNSIGNED_BYTE, or UNSIGNED_SHORT";
            return false;
        }
        if (col_view.count != vertex_count) {
            out_error = "COLOR_0 count does not match POSITION count";
            return false;
        }
        for (usize i = 0; i < vertex_count; ++i) {
            const u8* p = col_view.data + i * col_view.stride;
            f32 r = 1.0f;
            f32 g = 1.0f;
            f32 b = 1.0f;
            f32 a = 1.0f;
            if (col_view.component_type == kComponentFloat) {
                r = read_f32_le(p + 0u);
                g = read_f32_le(p + 4u);
                b = read_f32_le(p + 8u);
                if (col_view.num_components == 4u) {
                    a = read_f32_le(p + 12u);
                }
            } else if (col_view.component_type == kComponentUnsignedByte) {
                constexpr f32 kInv255 = 1.0f / 255.0f;
                r = static_cast<f32>(p[0u]) * kInv255;
                g = static_cast<f32>(p[1u]) * kInv255;
                b = static_cast<f32>(p[2u]) * kInv255;
                if (col_view.num_components == 4u) {
                    a = static_cast<f32>(p[3u]) * kInv255;
                }
            } else {
                constexpr f32 kInv65535 = 1.0f / 65535.0f;
                r = static_cast<f32>(read_u16_le(p + 0u)) * kInv65535;
                g = static_cast<f32>(read_u16_le(p + 2u)) * kInv65535;
                b = static_cast<f32>(read_u16_le(p + 4u)) * kInv65535;
                if (col_view.num_components == 4u) {
                    a = static_cast<f32>(read_u16_le(p + 6u)) * kInv65535;
                }
            }
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a)) {
                out_error = "COLOR_0 contains non-finite component";
                return false;
            }
            vertices[i].r = r;
            vertices[i].g = g;
            vertices[i].b = b;
            vertices[i].a = a;
        }
    }

    // Optional: JOINTS_0 and WEIGHTS_0 (only parsed when caller requests skin weights).
    if (out_skin_weights != nullptr) {
        out_skin_weights->clear();
        const json::Value* joints_val = attributes->find("JOINTS_0");
        const json::Value* weights_val = attributes->find("WEIGHTS_0");
        if (joints_val != nullptr || weights_val != nullptr) {
            out_skin_weights->resize(vertex_count);
            if (joints_val != nullptr) {
                u64 j_acc_idx = 0;
                if (!parse_nonneg_u64(joints_val, j_acc_idx)) {
                    out_error = "invalid 'JOINTS_0' accessor index";
                    return false;
                }
                AccessorView j_view;
                if (!resolve_accessor(root, static_cast<usize>(j_acc_idx), bin_slice, j_view, out_error)) {
                    return false;
                }
                if (j_view.num_components != 4u ||
                    (j_view.component_type != kComponentUnsignedByte &&
                     j_view.component_type != kComponentUnsignedShort)) {
                    out_error = "JOINTS_0 accessor must be VEC4 UNSIGNED_BYTE or UNSIGNED_SHORT";
                    return false;
                }
                if (j_view.count != vertex_count) {
                    out_error = "JOINTS_0 count does not match POSITION count";
                    return false;
                }
                for (usize i = 0; i < vertex_count; ++i) {
                    const u8* p = j_view.data + i * j_view.stride;
                    if (j_view.component_type == kComponentUnsignedByte) {
                        for (usize k = 0; k < 4u; ++k) {
                            (*out_skin_weights)[i].joints[k] = static_cast<u32>(p[k]);
                        }
                    } else {
                        for (usize k = 0; k < 4u; ++k) {
                            (*out_skin_weights)[i].joints[k] = static_cast<u32>(read_u16_le(p + k * 2u));
                        }
                    }
                }
            }
            if (weights_val != nullptr) {
                u64 w_acc_idx = 0;
                if (!parse_nonneg_u64(weights_val, w_acc_idx)) {
                    out_error = "invalid 'WEIGHTS_0' accessor index";
                    return false;
                }
                AccessorView w_view;
                if (!resolve_accessor(root, static_cast<usize>(w_acc_idx), bin_slice, w_view, out_error)) {
                    return false;
                }
                if (w_view.num_components != 4u ||
                    (w_view.component_type != kComponentFloat &&
                     w_view.component_type != kComponentUnsignedByte &&
                     w_view.component_type != kComponentUnsignedShort)) {
                    out_error = "WEIGHTS_0 accessor must be VEC4 FLOAT, UNSIGNED_BYTE, or UNSIGNED_SHORT";
                    return false;
                }
                if (w_view.count != vertex_count) {
                    out_error = "WEIGHTS_0 count does not match POSITION count";
                    return false;
                }
                for (usize i = 0; i < vertex_count; ++i) {
                    const u8* p = w_view.data + i * w_view.stride;
                    f32 w[4]{0.0f, 0.0f, 0.0f, 0.0f};
                    if (w_view.component_type == kComponentFloat) {
                        for (usize k = 0; k < 4u; ++k) {
                            w[k] = read_f32_le(p + k * 4u);
                        }
                    } else if (w_view.component_type == kComponentUnsignedByte) {
                        constexpr f32 kInv255 = 1.0f / 255.0f;
                        for (usize k = 0; k < 4u; ++k) {
                            w[k] = static_cast<f32>(p[k]) * kInv255;
                        }
                    } else {
                        constexpr f32 kInv65535 = 1.0f / 65535.0f;
                        for (usize k = 0; k < 4u; ++k) {
                            w[k] = static_cast<f32>(read_u16_le(p + k * 2u)) * kInv65535;
                        }
                    }
                    f32 sum = 0.0f;
                    for (usize k = 0; k < 4u; ++k) {
                        if (!std::isfinite(w[k])) {
                            out_error = "WEIGHTS_0 contains non-finite component";
                            return false;
                        }
                        sum += w[k];
                    }
                    if (sum > 1e-6f && std::fabs(sum - 1.0f) > 1e-4f) {
                        const f32 inv_sum = 1.0f / sum;
                        for (usize k = 0; k < 4u; ++k) {
                            w[k] *= inv_sum;
                        }
                    }
                    for (usize k = 0; k < 4u; ++k) {
                        (*out_skin_weights)[i].weights[k] = w[k];
                    }
                }
            }
        }
    }

    // Optional: indices (SCALAR UNSIGNED_BYTE, UNSIGNED_SHORT, or UNSIGNED_INT).
    std::vector<u32> indices;
    if (const json::Value* idx_val = prim0.find("indices"); idx_val != nullptr) {
        u64 idx_acc_idx = 0;
        if (!parse_nonneg_u64(idx_val, idx_acc_idx)) {
            out_error = "invalid 'indices' accessor index";
            return false;
        }
        AccessorView idx_view;
        if (!resolve_accessor(root, static_cast<usize>(idx_acc_idx), bin_slice, idx_view, out_error)) {
            return false;
        }
        if (idx_view.num_components != 1u ||
            (idx_view.component_type != kComponentUnsignedByte &&
             idx_view.component_type != kComponentUnsignedShort &&
             idx_view.component_type != kComponentUnsignedInt)) {
            out_error = "indices accessor must be SCALAR UNSIGNED_BYTE, UNSIGNED_SHORT, or UNSIGNED_INT";
            return false;
        }

        if (idx_view.count > kMaxGlbTotalIndices) {
            out_error = "indices count exceeds maximum allowed limit";
            return false;
        }
        indices.resize(idx_view.count);
        for (usize i = 0; i < idx_view.count; ++i) {
            const u8* p = idx_view.data + i * idx_view.stride;
            u32 idx = 0;
            if (idx_view.component_type == kComponentUnsignedByte) {
                idx = static_cast<u32>(p[0u]);
            } else if (idx_view.component_type == kComponentUnsignedShort) {
                idx = static_cast<u32>(read_u16_le(p));
            } else {
                idx = read_u32_le(p);
            }
            if (static_cast<usize>(idx) >= vertex_count) {
                out_error = "mesh index out of vertex range";
                return false;
            }
            indices[i] = idx;
        }
    } else {
        indices.resize(vertex_count);
        for (usize i = 0; i < vertex_count; ++i) {
            indices[i] = static_cast<u32>(i);
        }
    }

    if (!has_normals) {
        compute_normals(vertices, indices);
    }

    out_vertices = std::move(vertices);
    out_indices = std::move(indices);
    return true;
}

}  // namespace detail

// ============================================================================
// glTF 2.0 Binary (.glb) Loader
// ============================================================================

inline bool load_glb_memory(std::span<const u8> data,
                            std::vector<gpu::MeshVertex3D>& out_v,
                            std::vector<u32>& out_i,
                            std::string& out_error) {
    out_v.clear();
    out_i.clear();
    out_error.clear();

    if (data.size() > kMaxGlbFileBytes) {
        out_error = "GLB buffer exceeds maximum allowed size";
        return false;
    }

    json::Value root;
    std::span<const u8> bin_slice;
    if (!detail::parse_glb_chunks(data, root, bin_slice, out_error)) {
        return false;
    }

    const json::Value* meshes = root.find("meshes");
    if (meshes == nullptr || !meshes->is_array() || meshes->size() == 0u) {
        out_error = "glTF JSON missing non-empty 'meshes' array";
        return false;
    }
    const json::Value& mesh0 = (*meshes)[0u];
    if (!mesh0.is_object()) {
        out_error = "meshes[0] is not an object";
        return false;
    }

    const json::Value* primitives = mesh0.find("primitives");
    if (primitives == nullptr || !primitives->is_array() || primitives->size() == 0u) {
        out_error = "meshes[0] missing non-empty 'primitives' array";
        return false;
    }
    const json::Value& prim0 = (*primitives)[0u];
    if (!prim0.is_object()) {
        out_error = "meshes[0].primitives[0] is not an object";
        return false;
    }

    return detail::load_mesh_prim_attributes(root, prim0, bin_slice, out_v, out_i, nullptr, out_error);
}

inline bool load_glb_scene_memory(const u8* data,
                                  usize size,
                                  GltfScene& out_scene,
                                  std::string& out_error) {
    out_scene = GltfScene{};
    out_error.clear();

    if (data == nullptr || size < 12u) {
        out_error = "GLB buffer is null or too small for 12-byte header";
        return false;
    }
    if (size > kMaxGlbFileBytes) {
        out_error = "GLB buffer exceeds maximum allowed size";
        return false;
    }

    json::Value root;
    std::span<const u8> bin_slice;
    if (!detail::parse_glb_chunks(std::span<const u8>(data, size), root, bin_slice, out_error)) {
        return false;
    }

    GltfScene scene;

    // 0. Scene node hierarchy (rest-pose TRS, optional matrix, children -> parent, cycle rejection).
    if (const json::Value* nodes = root.find("nodes"); nodes != nullptr && nodes->is_array()) {
        if (nodes->size() > kMaxGlbNodes) {
            out_error = "glTF node count exceeds maximum allowed limit";
            return false;
        }
        scene.nodes.reserve(nodes->size());
        for (usize i = 0; i < nodes->size(); ++i) {
            const json::Value& node_obj = (*nodes)[i];
            if (!node_obj.is_object()) {
                out_error = "node entry is not an object";
                return false;
            }
            GltfNode node;
            node.name = std::string(node_obj.string_at("name"));

            if (const json::Value* t_val = node_obj.find("translation"); t_val != nullptr) {
                if (!detail::read_f32_tuple(t_val, node.translation, 3u)) {
                    out_error = "node 'translation' must be an array of 3 finite numbers";
                    return false;
                }
            }
            if (const json::Value* r_val = node_obj.find("rotation"); r_val != nullptr) {
                if (!detail::read_f32_tuple(r_val, node.rotation, 4u)) {
                    out_error = "node 'rotation' must be an array of 4 finite numbers";
                    return false;
                }
                detail::quat_normalize(node.rotation);
            }
            if (const json::Value* s_val = node_obj.find("scale"); s_val != nullptr) {
                if (!detail::read_f32_tuple(s_val, node.scale, 3u)) {
                    out_error = "node 'scale' must be an array of 3 finite numbers";
                    return false;
                }
            }
            if (const json::Value* m_val = node_obj.find("matrix"); m_val != nullptr) {
                if (!detail::read_f32_tuple(m_val, node.matrix.m, 16u)) {
                    out_error = "node 'matrix' must be an array of 16 finite numbers";
                    return false;
                }
                node.has_matrix = true;
                detail::decompose_trs_row_major(node.matrix, node.translation, node.rotation, node.scale);
            }
            if (const json::Value* mesh_val = node_obj.find("mesh"); mesh_val != nullptr) {
                u64 mesh_u64 = 0;
                if (!detail::parse_nonneg_u64(mesh_val, mesh_u64) ||
                    mesh_u64 > static_cast<u64>(std::numeric_limits<i32>::max())) {
                    out_error = "node has invalid 'mesh' index";
                    return false;
                }
                node.mesh_idx = static_cast<i32>(mesh_u64);
            }
            if (const json::Value* skin_val = node_obj.find("skin"); skin_val != nullptr) {
                u64 skin_u64 = 0;
                if (!detail::parse_nonneg_u64(skin_val, skin_u64) ||
                    skin_u64 > static_cast<u64>(std::numeric_limits<i32>::max())) {
                    out_error = "node has invalid 'skin' index";
                    return false;
                }
                node.skin_idx = static_cast<i32>(skin_u64);
            }
            if (const json::Value* ch_val = node_obj.find("children"); ch_val != nullptr) {
                if (!ch_val->is_array()) {
                    out_error = "node 'children' must be an array";
                    return false;
                }
                node.children.reserve(ch_val->size());
                for (usize c = 0; c < ch_val->size(); ++c) {
                    u64 child_idx = 0;
                    if (!detail::parse_nonneg_u64(&(*ch_val)[c], child_idx) ||
                        child_idx > static_cast<u64>(std::numeric_limits<u32>::max())) {
                        out_error = "node child index is invalid";
                        return false;
                    }
                    node.children.push_back(static_cast<u32>(child_idx));
                }
            }
            scene.nodes.push_back(std::move(node));
        }

        // Populate parent pointers and reject invalid / multi-parent / cyclic hierarchies.
        const usize node_count = scene.nodes.size();
        for (usize i = 0; i < node_count; ++i) {
            for (const u32 child_idx : scene.nodes[i].children) {
                if (static_cast<usize>(child_idx) >= node_count) {
                    out_error = "node child index out of range";
                    return false;
                }
                if (static_cast<usize>(child_idx) == i) {
                    out_error = "node hierarchy contains self-parent cycle";
                    return false;
                }
                if (scene.nodes[child_idx].parent != -1) {
                    out_error = "node has multiple parents";
                    return false;
                }
                scene.nodes[child_idx].parent = static_cast<i32>(i);
            }
        }
        for (usize i = 0; i < node_count; ++i) {
            i32 cur = scene.nodes[i].parent;
            usize steps = 0u;
            while (cur >= 0) {
                if (static_cast<usize>(cur) == i || steps >= node_count) {
                    out_error = "node hierarchy contains a cycle";
                    return false;
                }
                cur = scene.nodes[static_cast<usize>(cur)].parent;
                ++steps;
            }
        }
    }

    // 1. All primitives across all mesh-referencing nodes (applying rest-pose world transforms
    //    for static nodes and supporting multi-node instancing), plus any unreferenced meshes.
    const json::Value* meshes = root.find("meshes");
    if (meshes == nullptr || !meshes->is_array() || meshes->size() == 0u) {
        out_error = "glTF JSON missing non-empty 'meshes' array";
        return false;
    }

    // Precompute rest-pose world transforms for all nodes.
    std::vector<gpu::Mat4> rest_world(scene.nodes.size(), detail::mat4_identity());
    {
        const usize node_count = scene.nodes.size();
        std::vector<gpu::Mat4> local(node_count);
        for (usize i = 0u; i < node_count; ++i) {
            const GltfNode& n = scene.nodes[i];
            local[i] = n.has_matrix ? n.matrix : detail::make_trs_row_major(n.translation, n.rotation, n.scale);
        }
        std::vector<u8> state(node_count, 0u);
        auto resolve_world = [&](auto&& self, usize idx, usize depth) -> const gpu::Mat4& {
            if (state[idx] == 2u) {
                return rest_world[idx];
            }
            if (state[idx] == 1u || depth > node_count) {
                rest_world[idx] = local[idx];
                state[idx] = 2u;
                return rest_world[idx];
            }
            state[idx] = 1u;
            const i32 parent = scene.nodes[idx].parent;
            if (parent >= 0 && static_cast<usize>(parent) < node_count && static_cast<usize>(parent) != idx) {
                rest_world[idx] = detail::mat4_multiply(local[idx], self(self, static_cast<usize>(parent), depth + 1u));
            } else {
                rest_world[idx] = local[idx];
            }
            state[idx] = 2u;
            return rest_world[idx];
        };
        for (usize i = 0u; i < node_count; ++i) {
            if (state[i] == 0u) {
                (void)resolve_world(resolve_world, i, 0u);
            }
        }
    }

    usize total_primitives = 0u;
    auto append_mesh_instance = [&](usize mesh_idx,
                                    i32 node_idx,
                                    bool apply_world_xform,
                                    const gpu::Mat4& world_m) -> bool {
        if (mesh_idx >= meshes->size()) {
            out_error = "node mesh index out of range";
            return false;
        }
        const json::Value& mesh_obj = (*meshes)[mesh_idx];
        if (!mesh_obj.is_object()) {
            out_error = "mesh entry is not an object";
            return false;
        }
        const json::Value* primitives = mesh_obj.find("primitives");
        if (primitives == nullptr || !primitives->is_array() || primitives->size() == 0u) {
            out_error = "mesh missing non-empty 'primitives' array";
            return false;
        }

        f32 normal_mat[9]{};
        if (apply_world_xform) {
            detail::compute_normal_matrix_row_major(world_m, normal_mat);
        }

        for (usize p = 0; p < primitives->size(); ++p) {
            if (++total_primitives > kMaxGlbPrimitives) {
                out_error = "glTF primitive count exceeds maximum allowed limit";
                return false;
            }
            const json::Value& prim = (*primitives)[p];
            if (!prim.is_object()) {
                out_error = "mesh primitive entry is not an object";
                return false;
            }

            i32 material_idx = -1;
            if (const json::Value* mat_val = prim.find("material"); mat_val != nullptr) {
                u64 mat_u64 = 0;
                if (!detail::parse_nonneg_u64(mat_val, mat_u64) ||
                    mat_u64 > static_cast<u64>(std::numeric_limits<i32>::max())) {
                    out_error = "primitive has invalid 'material' index";
                    return false;
                }
                material_idx = static_cast<i32>(mat_u64);
            }

            std::vector<gpu::MeshVertex3D> prim_verts;
            std::vector<u32> prim_indices;
            std::vector<GltfSkinVertexWeight> prim_skin_weights;
            if (!detail::load_mesh_prim_attributes(
                    root, prim, bin_slice, prim_verts, prim_indices, &prim_skin_weights, out_error)) {
                return false;
            }

            if (apply_world_xform) {
                for (gpu::MeshVertex3D& v : prim_verts) {
                    detail::transform_vertex_row_major(v, world_m, normal_mat);
                }
            }

            const usize base_vertex_sz = scene.verts.size();
            if (prim_verts.size() > kMaxGlbTotalVertices - base_vertex_sz) {
                out_error = "combined vertex count exceeds maximum allowed limit";
                return false;
            }
            if (base_vertex_sz > static_cast<usize>(std::numeric_limits<u32>::max()) ||
                prim_verts.size() > static_cast<usize>(std::numeric_limits<u32>::max()) - base_vertex_sz) {
                out_error = "combined vertex count exceeds 32-bit index range";
                return false;
            }
            const usize base_index_sz = scene.indices.size();
            if (prim_indices.size() > kMaxGlbTotalIndices - base_index_sz) {
                out_error = "combined index count exceeds maximum allowed limit";
                return false;
            }
            if (base_index_sz > static_cast<usize>(std::numeric_limits<u32>::max()) ||
                prim_indices.size() > static_cast<usize>(std::numeric_limits<u32>::max()) - base_index_sz) {
                out_error = "combined index count exceeds 32-bit index range";
                return false;
            }
            const u32 base_vertex = static_cast<u32>(base_vertex_sz);
            const u32 first_index = static_cast<u32>(base_index_sz);

            scene.verts.insert(scene.verts.end(), prim_verts.begin(), prim_verts.end());

            scene.indices.reserve(scene.indices.size() + prim_indices.size());
            for (const u32 idx : prim_indices) {
                scene.indices.push_back(base_vertex + idx);
            }

            if (!prim_skin_weights.empty()) {
                if (scene.skin_weights.empty() && base_vertex_sz > 0u) {
                    scene.skin_weights.resize(base_vertex_sz);
                }
                scene.skin_weights.insert(
                    scene.skin_weights.end(), prim_skin_weights.begin(), prim_skin_weights.end());
            } else if (!scene.skin_weights.empty()) {
                scene.skin_weights.resize(scene.verts.size());
            }

            GltfSubMesh sub;
            sub.first_index = first_index;
            sub.index_count = static_cast<u32>(prim_indices.size());
            sub.material_idx = material_idx;
            sub.node_idx = node_idx;
            scene.submeshes.push_back(sub);
        }
        return true;
    };

    std::vector<u8> mesh_emitted(meshes->size(), 0u);
    for (usize n = 0; n < scene.nodes.size(); ++n) {
        const GltfNode& node = scene.nodes[n];
        if (node.mesh_idx < 0) {
            continue;
        }
        const usize m = static_cast<usize>(node.mesh_idx);
        if (m >= meshes->size()) {
            out_error = "node mesh index out of range";
            return false;
        }
        // Skinned meshes stay in local space because skin matrices include inverse(meshNodeWorld).
        const bool apply_xform = (node.skin_idx < 0);
        if (!append_mesh_instance(m, static_cast<i32>(n), apply_xform, rest_world[n])) {
            return false;
        }
        mesh_emitted[m] = 1u;
    }
    const gpu::Mat4 identity_m = detail::mat4_identity();
    for (usize m = 0; m < meshes->size(); ++m) {
        if (mesh_emitted[m] != 0u) {
            continue;
        }
        if (!append_mesh_instance(m, -1, false, identity_m)) {
            return false;
        }
    }

    // Compute axis-aligned bounding box.
    if (!scene.verts.empty()) {
        scene.bounds_min = {scene.verts[0u].px, scene.verts[0u].py, scene.verts[0u].pz};
        scene.bounds_max = scene.bounds_min;
        for (const gpu::MeshVertex3D& v : scene.verts) {
            if (v.px < scene.bounds_min.x) scene.bounds_min.x = v.px;
            if (v.py < scene.bounds_min.y) scene.bounds_min.y = v.py;
            if (v.pz < scene.bounds_min.z) scene.bounds_min.z = v.pz;
            if (v.px > scene.bounds_max.x) scene.bounds_max.x = v.px;
            if (v.py > scene.bounds_max.y) scene.bounds_max.y = v.py;
            if (v.pz > scene.bounds_max.z) scene.bounds_max.z = v.pz;
        }
    }

    // 2. Embedded images from bufferViews.
    const json::Value* buffer_views = root.find("bufferViews");
    if (const json::Value* images = root.find("images"); images != nullptr && images->is_array()) {
        if (images->size() > kMaxGlbImages) {
            out_error = "glTF image count exceeds maximum allowed limit";
            return false;
        }
        usize total_image_bytes = 0u;
        scene.images.reserve(images->size());
        for (usize i = 0; i < images->size(); ++i) {
            const json::Value& img_obj = (*images)[i];
            if (!img_obj.is_object()) {
                out_error = "image entry is not an object";
                return false;
            }
            GltfEmbeddedImage img;
            img.name = std::string(img_obj.string_at("name"));
            img.mime_type = std::string(img_obj.string_at("mimeType"));
            if (const json::Value* bv_val = img_obj.find("bufferView"); bv_val != nullptr) {
                u64 bv_idx = 0;
                if (!detail::parse_nonneg_u64(bv_val, bv_idx)) {
                    out_error = "image has invalid 'bufferView' index";
                    return false;
                }
                if (buffer_views == nullptr || !buffer_views->is_array() ||
                    bv_idx >= static_cast<u64>(buffer_views->size())) {
                    out_error = "image bufferView index out of range";
                    return false;
                }
                const json::Value& bv = (*buffer_views)[static_cast<usize>(bv_idx)];
                if (!bv.is_object()) {
                    out_error = "image bufferView entry is not an object";
                    return false;
                }
                u64 bv_buffer = 0;
                u64 bv_offset = 0;
                u64 bv_length = 0;
                if (!detail::parse_optional_nonneg_u64(bv, "buffer", 0u, bv_buffer) || bv_buffer != 0u) {
                    out_error = "image bufferView references unsupported buffer index";
                    return false;
                }
                if (!detail::parse_optional_nonneg_u64(bv, "byteOffset", 0u, bv_offset)) {
                    out_error = "image bufferView has invalid 'byteOffset'";
                    return false;
                }
                if (!detail::parse_nonneg_u64(bv.find("byteLength"), bv_length)) {
                    out_error = "image bufferView missing valid 'byteLength'";
                    return false;
                }
                const u64 bin_size = static_cast<u64>(bin_slice.size());
                if (bv_offset > bin_size || bv_length > bin_size - bv_offset) {
                    out_error = "image bufferView exceeds BIN chunk bounds";
                    return false;
                }
                if (bv_length > static_cast<u64>(kMaxGlbTotalImageBytes - total_image_bytes)) {
                    out_error = "combined embedded image size exceeds maximum allowed limit";
                    return false;
                }
                total_image_bytes += static_cast<usize>(bv_length);
                img.bytes.assign(bin_slice.data() + static_cast<usize>(bv_offset),
                                 bin_slice.data() + static_cast<usize>(bv_offset + bv_length));
            }
            scene.images.push_back(std::move(img));
        }
    }

    // 3. PBR materials.
    if (const json::Value* materials = root.find("materials"); materials != nullptr && materials->is_array()) {
        scene.materials.reserve(materials->size());
        for (usize i = 0; i < materials->size(); ++i) {
            const json::Value& mat_obj = (*materials)[i];
            if (!mat_obj.is_object()) {
                out_error = "material entry is not an object";
                return false;
            }
            GltfMaterial mat;
            mat.name = std::string(mat_obj.string_at("name"));
            if (const json::Value* pbr = mat_obj.find("pbrMetallicRoughness"); pbr != nullptr && pbr->is_object()) {
                (void)detail::read_f32_tuple(pbr->find("baseColorFactor"), mat.base_color, 4u);
                if (const json::Value* m = pbr->find("metallicFactor"); m != nullptr && m->is_number()) {
                    const f32 mv = static_cast<f32>(m->as_number());
                    if (std::isfinite(mv)) {
                        mat.metallic = mv;
                    }
                }
                if (const json::Value* r = pbr->find("roughnessFactor"); r != nullptr && r->is_number()) {
                    const f32 rv = static_cast<f32>(r->as_number());
                    if (std::isfinite(rv)) {
                        mat.roughness = rv;
                    }
                }
                mat.albedo_image_idx = detail::resolve_texture_image_index(root, pbr->find("baseColorTexture"));
                mat.orm_image_idx = detail::resolve_texture_image_index(root, pbr->find("metallicRoughnessTexture"));
            }
            (void)detail::read_f32_tuple(mat_obj.find("emissiveFactor"), mat.emissive, 3u);
            const json::Value* normal_tex = mat_obj.find("normalTexture");
            mat.normal_image_idx = detail::resolve_texture_image_index(root, normal_tex);
            if (normal_tex != nullptr && normal_tex->is_object()) {
                if (const json::Value* sc = normal_tex->find("scale"); sc != nullptr && sc->is_number()) {
                    const f32 sv = static_cast<f32>(sc->as_number());
                    if (std::isfinite(sv)) {
                        mat.normal_scale = sv;
                    }
                }
            }
            mat.emissive_image_idx = detail::resolve_texture_image_index(root, mat_obj.find("emissiveTexture"));
            mat.occlusion_image_idx = detail::resolve_texture_image_index(root, mat_obj.find("occlusionTexture"));
            const std::string_view alpha_mode = mat_obj.string_at("alphaMode");
            if (alpha_mode == "MASK") {
                mat.alpha_mode = 1u;
            } else if (alpha_mode == "BLEND") {
                mat.alpha_mode = 2u;
            } else {
                mat.alpha_mode = 0u;
            }
            if (const json::Value* ac = mat_obj.find("alphaCutoff"); ac != nullptr && ac->is_number()) {
                const f32 av = static_cast<f32>(ac->as_number());
                if (std::isfinite(av) && av >= 0.0f) {
                    mat.alpha_cutoff = av;
                }
            }
            if (const json::Value* ds = mat_obj.find("doubleSided"); ds != nullptr && ds->is_bool()) {
                mat.double_sided = ds->as_bool();
            }
            scene.materials.push_back(std::move(mat));
        }
    }

    // 4. Skins & inverse bind matrices.
    if (const json::Value* skins = root.find("skins"); skins != nullptr && skins->is_array()) {
        scene.skins.reserve(skins->size());
        for (usize i = 0; i < skins->size(); ++i) {
            const json::Value& skin_obj = (*skins)[i];
            if (!skin_obj.is_object()) {
                out_error = "skin entry is not an object";
                return false;
            }
            GltfSkin skin;
            skin.name = std::string(skin_obj.string_at("name"));
            if (const json::Value* joints = skin_obj.find("joints"); joints != nullptr && joints->is_array()) {
                skin.joint_nodes.reserve(joints->size());
                for (usize j = 0; j < joints->size(); ++j) {
                    u64 node_idx = 0;
                    if (!detail::parse_nonneg_u64(&(*joints)[j], node_idx) ||
                        node_idx > static_cast<u64>(std::numeric_limits<u32>::max())) {
                        out_error = "skin joint node index is invalid";
                        return false;
                    }
                    skin.joint_nodes.push_back(static_cast<u32>(node_idx));
                }
            }
            if (const json::Value* ibm_val = skin_obj.find("inverseBindMatrices"); ibm_val != nullptr) {
                u64 ibm_acc_idx = 0;
                if (!detail::parse_nonneg_u64(ibm_val, ibm_acc_idx)) {
                    out_error = "skin has invalid 'inverseBindMatrices' accessor index";
                    return false;
                }
                detail::AccessorView ibm_view;
                if (!detail::resolve_accessor(root, static_cast<usize>(ibm_acc_idx), bin_slice, ibm_view, out_error)) {
                    return false;
                }
                if (ibm_view.component_type != kComponentFloat || ibm_view.num_components != 16u) {
                    out_error = "inverseBindMatrices accessor must be MAT4 FLOAT";
                    return false;
                }
                if (ibm_view.count < skin.joint_nodes.size()) {
                    out_error = "inverseBindMatrices accessor count is smaller than skin joints count";
                    return false;
                }
                skin.inverse_bind_matrices.resize(ibm_view.count);
                for (usize m = 0; m < ibm_view.count; ++m) {
                    const u8* p = ibm_view.data + m * ibm_view.stride;
                    for (usize k = 0; k < 16u; ++k) {
                        const f32 val = detail::read_f32_le(p + k * 4u);
                        if (!std::isfinite(val)) {
                            out_error = "inverseBindMatrices contains non-finite element";
                            return false;
                        }
                        skin.inverse_bind_matrices[m].m[k] = val;
                    }
                }
            }
            scene.skins.push_back(std::move(skin));
        }
    }

    // 4b. Post-load index validation for submeshes and nodes.
    for (const GltfSubMesh& sub : scene.submeshes) {
        if (sub.material_idx >= 0 &&
            static_cast<usize>(sub.material_idx) >= scene.materials.size()) {
            out_error = "primitive material index out of range";
            return false;
        }
    }
    for (const GltfNode& node : scene.nodes) {
        if (node.mesh_idx >= 0 &&
            static_cast<usize>(node.mesh_idx) >= meshes->size()) {
            out_error = "node mesh index out of range";
            return false;
        }
        if (node.skin_idx >= 0 &&
            static_cast<usize>(node.skin_idx) >= scene.skins.size()) {
            out_error = "node skin index out of range";
            return false;
        }
    }

    // 5. Keyframe animations.
    if (const json::Value* anims = root.find("animations"); anims != nullptr && anims->is_array()) {
        scene.animations.reserve(anims->size());
        for (usize i = 0; i < anims->size(); ++i) {
            const json::Value& anim_obj = (*anims)[i];
            if (!anim_obj.is_object()) {
                out_error = "animation entry is not an object";
                return false;
            }
            const json::Value* samplers = anim_obj.find("samplers");
            const json::Value* channels = anim_obj.find("channels");
            if (samplers == nullptr || !samplers->is_array() ||
                channels == nullptr || !channels->is_array()) {
                out_error = "animation missing 'samplers' or 'channels' array";
                return false;
            }

            GltfAnimClip clip;
            clip.name = std::string(anim_obj.string_at("name"));
            clip.channels.reserve(channels->size());

            for (usize c = 0; c < channels->size(); ++c) {
                const json::Value& ch_obj = (*channels)[c];
                if (!ch_obj.is_object()) {
                    out_error = "animation channel entry is not an object";
                    return false;
                }
                u64 sampler_idx = 0;
                if (!detail::parse_nonneg_u64(ch_obj.find("sampler"), sampler_idx) ||
                    sampler_idx >= static_cast<u64>(samplers->size())) {
                    out_error = "animation channel has invalid 'sampler' index";
                    return false;
                }
                const json::Value* target_val = ch_obj.find("target");
                if (target_val == nullptr || !target_val->is_object()) {
                    out_error = "animation channel missing valid 'target' object";
                    return false;
                }
                const json::Value& target = *target_val;

                const json::Value* node_val = target.find("node");
                if (node_val == nullptr) {
                    continue;  // glTF 2.0 section 5.7.1: skip channel when target.node is omitted.
                }

                GltfAnimChannel ch;
                u64 target_node = 0;
                if (!detail::parse_nonneg_u64(node_val, target_node) ||
                    target_node > static_cast<u64>(std::numeric_limits<u32>::max())) {
                    out_error = "animation channel target node index is invalid";
                    return false;
                }
                ch.target_node = static_cast<u32>(target_node);
                ch.path = std::string(target.string_at("path"));
                if (ch.path != "translation" && ch.path != "rotation" && ch.path != "scale") {
                    continue;  // Ignore unsupported paths such as "weights".
                }

                const json::Value& samp_obj = (*samplers)[static_cast<usize>(sampler_idx)];
                if (!samp_obj.is_object()) {
                    out_error = "animation sampler entry is not an object";
                    return false;
                }
                u64 in_acc_idx = 0;
                u64 out_acc_idx = 0;
                if (!detail::parse_nonneg_u64(samp_obj.find("input"), in_acc_idx) ||
                    !detail::parse_nonneg_u64(samp_obj.find("output"), out_acc_idx)) {
                    out_error = "animation sampler missing valid 'input' or 'output'";
                    return false;
                }

                detail::AccessorView in_view;
                if (!detail::resolve_accessor(root, static_cast<usize>(in_acc_idx), bin_slice, in_view, out_error)) {
                    return false;
                }
                if (in_view.component_type != kComponentFloat || in_view.num_components != 1u) {
                    out_error = "animation sampler input accessor must be SCALAR FLOAT";
                    return false;
                }

                detail::AccessorView out_view;
                if (!detail::resolve_accessor(root, static_cast<usize>(out_acc_idx), bin_slice, out_view, out_error)) {
                    return false;
                }
                if (out_view.component_type != kComponentFloat) {
                    out_error = "animation sampler output accessor must be FLOAT";
                    return false;
                }
                const u32 expected_comps = (ch.path == "rotation") ? 4u : 3u;
                if (out_view.num_components != expected_comps) {
                    out_error = "animation sampler output component count does not match path";
                    return false;
                }

                const std::string_view interp = samp_obj.string_at("interpolation");
                if (interp == "CUBICSPLINE") {
                    out_error = "animation sampler interpolation 'CUBICSPLINE' is not supported";
                    return false;
                }
                if (!interp.empty() && interp != "LINEAR" && interp != "STEP") {
                    out_error = "animation sampler has unsupported interpolation mode";
                    return false;
                }
                ch.step_interpolation = (interp == "STEP");
                if (out_view.count != in_view.count) {
                    out_error = "animation sampler output keyframe count does not match input count";
                    return false;
                }

                ch.times.resize(in_view.count);
                for (usize k = 0; k < in_view.count; ++k) {
                    const f32 t = detail::read_f32_le(in_view.data + k * in_view.stride);
                    if (!std::isfinite(t)) {
                        out_error = "animation keyframe time is non-finite";
                        return false;
                    }
                    if (k > 0u && t < ch.times[k - 1u]) {
                        out_error = "animation keyframe times must be monotonically non-decreasing";
                        return false;
                    }
                    ch.times[k] = t;
                    if (t > clip.duration) {
                        clip.duration = t;
                    }
                }

                ch.values.resize(out_view.count * static_cast<usize>(out_view.num_components));
                for (usize k = 0; k < out_view.count; ++k) {
                    const u8* p = out_view.data + k * out_view.stride;
                    for (u32 n = 0; n < out_view.num_components; ++n) {
                        const f32 val = detail::read_f32_le(p + static_cast<usize>(n) * 4u);
                        if (!std::isfinite(val)) {
                            out_error = "animation keyframe value is non-finite";
                            return false;
                        }
                        ch.values[k * static_cast<usize>(out_view.num_components) + static_cast<usize>(n)] = val;
                    }
                }

                clip.channels.push_back(std::move(ch));
            }
            scene.animations.push_back(std::move(clip));
        }
    }

    out_scene = std::move(scene);
    return true;
}

inline bool load_glb_scene_file(const std::string& path_utf8,
                                GltfScene& out_scene,
                                std::string& out_error) {
    out_scene = GltfScene{};
    out_error.clear();

    const std::filesystem::path fs_path(
        std::u8string_view(reinterpret_cast<const char8_t*>(path_utf8.data()), path_utf8.size()));
    std::ifstream file(fs_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        out_error = "failed to open GLB file: " + path_utf8;
        return false;
    }

    const std::streampos end_pos = file.tellg();
    if (end_pos <= 0) {
        out_error = "GLB file is empty or unreadable: " + path_utf8;
        return false;
    }
    const u64 file_size = static_cast<u64>(end_pos);
    if (file_size > static_cast<u64>(kMaxGlbFileBytes)) {
        out_error = "GLB file exceeds maximum allowed size";
        return false;
    }

    std::vector<u8> bytes(static_cast<usize>(file_size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        out_error = "failed to read GLB file: " + path_utf8;
        return false;
    }

    return load_glb_scene_memory(bytes.data(), bytes.size(), out_scene, out_error);
}

inline bool load_glb_file(const std::string& path,
                          std::vector<gpu::MeshVertex3D>& out_v,
                          std::vector<u32>& out_i,
                          std::string& out_error) {
    out_v.clear();
    out_i.clear();
    out_error.clear();

    const std::filesystem::path fs_path(
        std::u8string_view(reinterpret_cast<const char8_t*>(path.data()), path.size()));
    std::ifstream file(fs_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        out_error = "failed to open GLB file: " + path;
        return false;
    }

    const std::streampos end_pos = file.tellg();
    if (end_pos <= 0) {
        out_error = "GLB file is empty or unreadable: " + path;
        return false;
    }
    const u64 file_size = static_cast<u64>(end_pos);
    if (file_size > static_cast<u64>(kMaxGlbFileBytes)) {
        out_error = "GLB file exceeds maximum allowed size";
        return false;
    }

    std::vector<u8> bytes(static_cast<usize>(file_size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        out_error = "failed to read GLB file: " + path;
        return false;
    }

    return load_glb_memory(std::span<const u8>(bytes.data(), bytes.size()), out_v, out_i, out_error);
}

// ============================================================================
// glTF 2.0 Skeletal Hierarchy Evaluation & Animation Blending
// ============================================================================

namespace detail {

struct NodePose {
    f32 t[3]{0.0f, 0.0f, 0.0f};
    f32 r[4]{0.0f, 0.0f, 0.0f, 1.0f};
    f32 s[3]{1.0f, 1.0f, 1.0f};
    bool use_raw_matrix = false;
    gpu::Mat4 raw_matrix = mat4_identity();
};

inline void init_rest_poses(const GltfScene& scene, std::vector<NodePose>& poses) {
    poses.resize(scene.nodes.size());
    for (usize i = 0; i < scene.nodes.size(); ++i) {
        const GltfNode& n = scene.nodes[i];
        NodePose& p = poses[i];
        p.use_raw_matrix = n.has_matrix;
        p.raw_matrix = n.matrix;
        if (n.has_matrix) {
            decompose_trs_row_major(n.matrix, p.t, p.r, p.s);
        } else {
            p.t[0] = n.translation[0];
            p.t[1] = n.translation[1];
            p.t[2] = n.translation[2];
            p.r[0] = n.rotation[0];
            p.r[1] = n.rotation[1];
            p.r[2] = n.rotation[2];
            p.r[3] = n.rotation[3];
            p.s[0] = n.scale[0];
            p.s[1] = n.scale[1];
            p.s[2] = n.scale[2];
        }
    }
}

inline void sample_anim_into_poses(const GltfAnimClip& clip,
                                   f32 time_sec,
                                   bool loop,
                                   std::vector<NodePose>& poses) {
    f32 sample_t = std::isfinite(time_sec) ? time_sec : 0.0f;
    if (clip.duration > 0.0f) {
        if (loop) {
            sample_t = std::fmod(sample_t, clip.duration);
            if (sample_t < 0.0f) {
                sample_t += clip.duration;
            }
        } else {
            sample_t = std::clamp(sample_t, 0.0f, clip.duration);
        }
    } else {
        sample_t = 0.0f;
    }

    for (const GltfAnimChannel& ch : clip.channels) {
        if (static_cast<usize>(ch.target_node) >= poses.size() || ch.times.empty()) {
            continue;
        }
        const usize comp = (ch.path == "rotation") ? 4u : 3u;
        if (ch.values.size() < ch.times.size() * comp ||
            !std::is_sorted(ch.times.begin(), ch.times.end())) {
            continue;
        }

        usize k0 = 0u;
        usize k1 = 0u;
        f32 alpha = 0.0f;
        if (ch.times.size() == 1u || sample_t <= ch.times.front()) {
            k0 = 0u;
            k1 = 0u;
            alpha = 0.0f;
        } else if (sample_t >= ch.times.back()) {
            k0 = ch.times.size() - 1u;
            k1 = k0;
            alpha = 0.0f;
        } else {
            const auto it = std::upper_bound(ch.times.begin(), ch.times.end(), sample_t);
            k1 = static_cast<usize>(it - ch.times.begin());
            if (k1 >= ch.times.size()) {
                k1 = ch.times.size() - 1u;
            }
            k0 = (k1 > 0u) ? (k1 - 1u) : 0u;
            const f32 dt = ch.times[k1] - ch.times[k0];
            alpha = (ch.step_interpolation || dt <= 1e-6f)
                ? 0.0f
                : std::clamp((sample_t - ch.times[k0]) / dt, 0.0f, 1.0f);
        }

        NodePose& dst = poses[ch.target_node];
        dst.use_raw_matrix = false;
        if (ch.path == "translation") {
            const f32* v0 = &ch.values[k0 * 3u];
            const f32* v1 = &ch.values[k1 * 3u];
            dst.t[0] = v0[0] + alpha * (v1[0] - v0[0]);
            dst.t[1] = v0[1] + alpha * (v1[1] - v0[1]);
            dst.t[2] = v0[2] + alpha * (v1[2] - v0[2]);
        } else if (ch.path == "scale") {
            const f32* v0 = &ch.values[k0 * 3u];
            const f32* v1 = &ch.values[k1 * 3u];
            dst.s[0] = v0[0] + alpha * (v1[0] - v0[0]);
            dst.s[1] = v0[1] + alpha * (v1[1] - v0[1]);
            dst.s[2] = v0[2] + alpha * (v1[2] - v0[2]);
        } else if (ch.path == "rotation") {
            const f32* q0 = &ch.values[k0 * 4u];
            const f32* q1 = &ch.values[k1 * 4u];
            quat_slerp(q0, q1, alpha, dst.r);
        }
    }
}

inline u32 compute_world_and_skin_matrices(const GltfScene& scene,
                                           const GltfSkin& skin,
                                           i32 mesh_node_idx,
                                           const std::vector<NodePose>& poses,
                                           std::vector<gpu::Mat4>& out_bones) {
    const usize node_count = scene.nodes.size();
    std::vector<gpu::Mat4> local(node_count);
    for (usize i = 0; i < node_count; ++i) {
        const NodePose& p = poses[i];
        local[i] = p.use_raw_matrix ? p.raw_matrix : make_trs_row_major(p.t, p.r, p.s);
    }

    std::vector<gpu::Mat4> world(node_count, mat4_identity());
    std::vector<u8> state(node_count, 0u);  // 0 = unvisited, 1 = visiting, 2 = done

    auto compute_world = [&](auto&& self, usize idx, usize depth) -> const gpu::Mat4& {
        if (state[idx] == 2u) {
            return world[idx];
        }
        if (state[idx] == 1u || depth > node_count) {
            world[idx] = local[idx];
            state[idx] = 2u;
            return world[idx];
        }
        state[idx] = 1u;
        const i32 parent = scene.nodes[idx].parent;
        if (parent >= 0 && static_cast<usize>(parent) < node_count && static_cast<usize>(parent) != idx) {
            const gpu::Mat4& parent_world = self(self, static_cast<usize>(parent), depth + 1u);
            world[idx] = mat4_multiply(local[idx], parent_world);
        } else {
            world[idx] = local[idx];
        }
        state[idx] = 2u;
        return world[idx];
    };

    for (usize i = 0; i < node_count; ++i) {
        if (state[i] == 0u) {
            (void)compute_world(compute_world, i, 0u);
        }
    }

    gpu::Mat4 inv_mesh_world = mat4_identity();
    if (mesh_node_idx >= 0 && static_cast<usize>(mesh_node_idx) < node_count) {
        (void)mat4_inverse(world[static_cast<usize>(mesh_node_idx)], inv_mesh_world);
    }

    const u32 bone_count = static_cast<u32>(
        std::min<usize>(skin.joint_nodes.size(), static_cast<usize>(gpu::kMaxBones)));
    out_bones.resize(bone_count);
    for (u32 j = 0u; j < bone_count; ++j) {
        const u32 joint_node = skin.joint_nodes[j];
        const gpu::Mat4& world_m =
            (static_cast<usize>(joint_node) < node_count) ? world[joint_node] : mat4_identity();
        const gpu::Mat4& ibm =
            (static_cast<usize>(j) < skin.inverse_bind_matrices.size())
                ? skin.inverse_bind_matrices[j]
                : mat4_identity();
        out_bones[j] = mat4_multiply(mat4_multiply(ibm, world_m), inv_mesh_world);
    }
    return bone_count;
}

inline i32 find_skin_mesh_node(const GltfScene& scene, u32 skin_idx) noexcept {
    i32 fallback = -1;
    for (usize i = 0u; i < scene.nodes.size(); ++i) {
        if (scene.nodes[i].skin_idx == static_cast<i32>(skin_idx)) {
            if (scene.nodes[i].mesh_idx >= 0) {
                return static_cast<i32>(i);
            }
            if (fallback < 0) {
                fallback = static_cast<i32>(i);
            }
        }
    }
    return fallback;
}

}  // namespace detail

inline u32 evaluate_skin_matrices(const GltfScene& scene,
                                  u32 skin_idx,
                                  u32 anim_idx,
                                  f32 time_sec,
                                  bool loop,
                                  std::vector<gpu::Mat4>& out_bones) {
    out_bones.clear();
    if (static_cast<usize>(skin_idx) >= scene.skins.size()) {
        return 0u;
    }
    const GltfSkin& skin = scene.skins[skin_idx];
    if (skin.joint_nodes.empty()) {
        return 0u;
    }

    std::vector<detail::NodePose> poses;
    detail::init_rest_poses(scene, poses);
    if (static_cast<usize>(anim_idx) < scene.animations.size()) {
        detail::sample_anim_into_poses(scene.animations[anim_idx], time_sec, loop, poses);
    }
    return detail::compute_world_and_skin_matrices(
        scene, skin, detail::find_skin_mesh_node(scene, skin_idx), poses, out_bones);
}

inline u32 blend_skin_matrices(const GltfScene& scene,
                               u32 skin_idx,
                               u32 anim_a,
                               f32 time_a,
                               u32 anim_b,
                               f32 time_b,
                               f32 blend_alpha,
                               bool loop,
                               std::vector<gpu::Mat4>& out_bones) {
    out_bones.clear();
    if (static_cast<usize>(skin_idx) >= scene.skins.size()) {
        return 0u;
    }
    const GltfSkin& skin = scene.skins[skin_idx];
    if (skin.joint_nodes.empty()) {
        return 0u;
    }

    const f32 alpha = std::isfinite(blend_alpha) ? std::clamp(blend_alpha, 0.0f, 1.0f) : 0.0f;

    std::vector<detail::NodePose> poses_a;
    std::vector<detail::NodePose> poses_b;
    detail::init_rest_poses(scene, poses_a);
    detail::init_rest_poses(scene, poses_b);

    if (static_cast<usize>(anim_a) < scene.animations.size()) {
        detail::sample_anim_into_poses(scene.animations[anim_a], time_a, loop, poses_a);
    }
    if (static_cast<usize>(anim_b) < scene.animations.size()) {
        detail::sample_anim_into_poses(scene.animations[anim_b], time_b, loop, poses_b);
    }

    const usize node_count = scene.nodes.size();
    std::vector<detail::NodePose> blended(node_count);
    for (usize i = 0; i < node_count; ++i) {
        const detail::NodePose& a = poses_a[i];
        const detail::NodePose& b = poses_b[i];
        detail::NodePose& dst = blended[i];
        if (a.use_raw_matrix && b.use_raw_matrix) {
            dst.use_raw_matrix = true;
            dst.raw_matrix = a.raw_matrix;
        } else {
            dst.use_raw_matrix = false;
            dst.t[0] = a.t[0] + alpha * (b.t[0] - a.t[0]);
            dst.t[1] = a.t[1] + alpha * (b.t[1] - a.t[1]);
            dst.t[2] = a.t[2] + alpha * (b.t[2] - a.t[2]);
            dst.s[0] = a.s[0] + alpha * (b.s[0] - a.s[0]);
            dst.s[1] = a.s[1] + alpha * (b.s[1] - a.s[1]);
            dst.s[2] = a.s[2] + alpha * (b.s[2] - a.s[2]);
            detail::quat_slerp(a.r, b.r, alpha, dst.r);
        }
    }

    return detail::compute_world_and_skin_matrices(
        scene, skin, detail::find_skin_mesh_node(scene, skin_idx), blended, out_bones);
}

// ============================================================================
// glTF 2.0 Binary (.glb) Serializer (for round-trip tests & procedural export)
// ============================================================================

inline std::vector<u8> build_test_glb(std::span<const gpu::MeshVertex3D> vertices,
                                      std::span<const u32> indices,
                                      bool use_u32_indices = false,
                                      bool include_normals = true,
                                      bool include_uvs = true,
                                      bool include_colors = true,
                                      bool interleaved = false) {
    std::vector<u8> bin;
    json::Value buffer_views = json::Value::make_array();
    json::Value accessors = json::Value::make_array();
    json::Value attributes = json::Value::make_object();

    auto make_accessor_obj = [](usize bv_idx,
                                usize byte_offset,
                                u32 comp_type,
                                usize count,
                                const char* type_str) {
        json::Value acc = json::Value::make_object();
        acc.set("bufferView", json::Value::make_number(static_cast<f64>(bv_idx)));
        if (byte_offset != 0u) {
            acc.set("byteOffset", json::Value::make_number(static_cast<f64>(byte_offset)));
        }
        acc.set("componentType", json::Value::make_number(static_cast<f64>(comp_type)));
        acc.set("count", json::Value::make_number(static_cast<f64>(count)));
        acc.set("type", json::Value::make_string(type_str));
        return acc;
    };

    auto make_bv_obj = [](usize byte_offset, usize byte_length, usize byte_stride, u32 target) {
        json::Value bv = json::Value::make_object();
        bv.set("buffer", json::Value::make_number(0.0));
        bv.set("byteOffset", json::Value::make_number(static_cast<f64>(byte_offset)));
        bv.set("byteLength", json::Value::make_number(static_cast<f64>(byte_length)));
        if (byte_stride != 0u) {
            bv.set("byteStride", json::Value::make_number(static_cast<f64>(byte_stride)));
        }
        if (target != 0u) {
            bv.set("target", json::Value::make_number(static_cast<f64>(target)));
        }
        return bv;
    };

    // Compute POSITION min/max bounds.
    f32 min_x = 0.0f, min_y = 0.0f, min_z = 0.0f;
    f32 max_x = 0.0f, max_y = 0.0f, max_z = 0.0f;
    if (!vertices.empty()) {
        min_x = max_x = vertices[0u].px;
        min_y = max_y = vertices[0u].py;
        min_z = max_z = vertices[0u].pz;
        for (const gpu::MeshVertex3D& v : vertices) {
            if (v.px < min_x) min_x = v.px;
            if (v.py < min_y) min_y = v.py;
            if (v.pz < min_z) min_z = v.pz;
            if (v.px > max_x) max_x = v.px;
            if (v.py > max_y) max_y = v.py;
            if (v.pz > max_z) max_z = v.pz;
        }
    }

    auto attach_pos_bounds = [&](json::Value& acc) {
        if (!vertices.empty()) {
            json::Value vmin = json::Value::make_array();
            vmin.push_back(json::Value::make_number(static_cast<f64>(min_x)));
            vmin.push_back(json::Value::make_number(static_cast<f64>(min_y)));
            vmin.push_back(json::Value::make_number(static_cast<f64>(min_z)));
            json::Value vmax = json::Value::make_array();
            vmax.push_back(json::Value::make_number(static_cast<f64>(max_x)));
            vmax.push_back(json::Value::make_number(static_cast<f64>(max_y)));
            vmax.push_back(json::Value::make_number(static_cast<f64>(max_z)));
            acc.set("min", std::move(vmin));
            acc.set("max", std::move(vmax));
        }
    };

    constexpr u32 kTargetArrayBuffer = 34962u;
    constexpr u32 kTargetElementArrayBuffer = 34963u;

    if (interleaved) {
        usize stride = 12u;  // POSITION
        const usize pos_off = 0u;
        const usize norm_off = stride;
        if (include_normals) stride += 12u;
        const usize uv_off = stride;
        if (include_uvs) stride += 8u;
        const usize col_off = stride;
        if (include_colors) stride += 16u;

        const usize bv_offset = bin.size();
        for (const gpu::MeshVertex3D& v : vertices) {
            detail::append_f32_le(bin, v.px);
            detail::append_f32_le(bin, v.py);
            detail::append_f32_le(bin, v.pz);
            if (include_normals) {
                detail::append_f32_le(bin, v.nx);
                detail::append_f32_le(bin, v.ny);
                detail::append_f32_le(bin, v.nz);
            }
            if (include_uvs) {
                detail::append_f32_le(bin, v.u);
                detail::append_f32_le(bin, v.v);
            }
            if (include_colors) {
                detail::append_f32_le(bin, v.r);
                detail::append_f32_le(bin, v.g);
                detail::append_f32_le(bin, v.b);
                detail::append_f32_le(bin, v.a);
            }
        }
        const usize bv_idx = buffer_views.size();
        buffer_views.push_back(make_bv_obj(bv_offset, bin.size() - bv_offset, stride, kTargetArrayBuffer));

        {
            const usize acc_idx = accessors.size();
            json::Value acc = make_accessor_obj(bv_idx, pos_off, kComponentFloat, vertices.size(), "VEC3");
            attach_pos_bounds(acc);
            accessors.push_back(std::move(acc));
            attributes.set("POSITION", json::Value::make_number(static_cast<f64>(acc_idx)));
        }
        if (include_normals) {
            const usize acc_idx = accessors.size();
            accessors.push_back(make_accessor_obj(bv_idx, norm_off, kComponentFloat, vertices.size(), "VEC3"));
            attributes.set("NORMAL", json::Value::make_number(static_cast<f64>(acc_idx)));
        }
        if (include_uvs) {
            const usize acc_idx = accessors.size();
            accessors.push_back(make_accessor_obj(bv_idx, uv_off, kComponentFloat, vertices.size(), "VEC2"));
            attributes.set("TEXCOORD_0", json::Value::make_number(static_cast<f64>(acc_idx)));
        }
        if (include_colors) {
            const usize acc_idx = accessors.size();
            accessors.push_back(make_accessor_obj(bv_idx, col_off, kComponentFloat, vertices.size(), "VEC4"));
            attributes.set("COLOR_0", json::Value::make_number(static_cast<f64>(acc_idx)));
        }
    } else {
        // Packed separate buffer views per attribute.
        {
            const usize bv_offset = bin.size();
            for (const gpu::MeshVertex3D& v : vertices) {
                detail::append_f32_le(bin, v.px);
                detail::append_f32_le(bin, v.py);
                detail::append_f32_le(bin, v.pz);
            }
            const usize bv_idx = buffer_views.size();
            buffer_views.push_back(make_bv_obj(bv_offset, bin.size() - bv_offset, 0u, kTargetArrayBuffer));
            const usize acc_idx = accessors.size();
            json::Value acc = make_accessor_obj(bv_idx, 0u, kComponentFloat, vertices.size(), "VEC3");
            attach_pos_bounds(acc);
            accessors.push_back(std::move(acc));
            attributes.set("POSITION", json::Value::make_number(static_cast<f64>(acc_idx)));
        }
        if (include_normals) {
            const usize bv_offset = bin.size();
            for (const gpu::MeshVertex3D& v : vertices) {
                detail::append_f32_le(bin, v.nx);
                detail::append_f32_le(bin, v.ny);
                detail::append_f32_le(bin, v.nz);
            }
            const usize bv_idx = buffer_views.size();
            buffer_views.push_back(make_bv_obj(bv_offset, bin.size() - bv_offset, 0u, kTargetArrayBuffer));
            const usize acc_idx = accessors.size();
            accessors.push_back(make_accessor_obj(bv_idx, 0u, kComponentFloat, vertices.size(), "VEC3"));
            attributes.set("NORMAL", json::Value::make_number(static_cast<f64>(acc_idx)));
        }
        if (include_uvs) {
            const usize bv_offset = bin.size();
            for (const gpu::MeshVertex3D& v : vertices) {
                detail::append_f32_le(bin, v.u);
                detail::append_f32_le(bin, v.v);
            }
            const usize bv_idx = buffer_views.size();
            buffer_views.push_back(make_bv_obj(bv_offset, bin.size() - bv_offset, 0u, kTargetArrayBuffer));
            const usize acc_idx = accessors.size();
            accessors.push_back(make_accessor_obj(bv_idx, 0u, kComponentFloat, vertices.size(), "VEC2"));
            attributes.set("TEXCOORD_0", json::Value::make_number(static_cast<f64>(acc_idx)));
        }
        if (include_colors) {
            const usize bv_offset = bin.size();
            for (const gpu::MeshVertex3D& v : vertices) {
                detail::append_f32_le(bin, v.r);
                detail::append_f32_le(bin, v.g);
                detail::append_f32_le(bin, v.b);
                detail::append_f32_le(bin, v.a);
            }
            const usize bv_idx = buffer_views.size();
            buffer_views.push_back(make_bv_obj(bv_offset, bin.size() - bv_offset, 0u, kTargetArrayBuffer));
            const usize acc_idx = accessors.size();
            accessors.push_back(make_accessor_obj(bv_idx, 0u, kComponentFloat, vertices.size(), "VEC4"));
            attributes.set("COLOR_0", json::Value::make_number(static_cast<f64>(acc_idx)));
        }
    }

    // Indices buffer view & accessor (optional if indices is empty).
    json::Value prim = json::Value::make_object();
    prim.set("attributes", std::move(attributes));
    prim.set("mode", json::Value::make_number(static_cast<f64>(kModeTriangles)));

    if (!indices.empty()) {
        while ((bin.size() % 4u) != 0u) {
            bin.push_back(0u);
        }
        bool need_u32 = use_u32_indices;
        if (!need_u32) {
            for (u32 idx : indices) {
                if (idx > 65535u) {
                    need_u32 = true;
                    break;
                }
            }
        }
        const usize bv_offset = bin.size();
        if (need_u32) {
            for (u32 idx : indices) {
                detail::append_u32_le(bin, idx);
            }
        } else {
            for (u32 idx : indices) {
                detail::append_u16_le(bin, static_cast<u16>(idx));
            }
        }
        const usize bv_idx = buffer_views.size();
        buffer_views.push_back(make_bv_obj(bv_offset, bin.size() - bv_offset, 0u, kTargetElementArrayBuffer));
        const usize acc_idx = accessors.size();
        accessors.push_back(make_accessor_obj(
            bv_idx,
            0u,
            need_u32 ? kComponentUnsignedInt : kComponentUnsignedShort,
            indices.size(),
            "SCALAR"));
        prim.set("indices", json::Value::make_number(static_cast<f64>(acc_idx)));
    }

    // Pad BIN chunk to 4-byte alignment with 0x00.
    while ((bin.size() % 4u) != 0u) {
        bin.push_back(0u);
    }

    json::Value root = json::Value::make_object();
    {
        json::Value asset = json::Value::make_object();
        asset.set("version", json::Value::make_string("2.0"));
        asset.set("generator", json::Value::make_string("geai::gltf"));
        root.set("asset", std::move(asset));
    }
    root.set("scene", json::Value::make_number(0.0));
    {
        json::Value scenes = json::Value::make_array();
        json::Value scene0 = json::Value::make_object();
        json::Value nodes_arr = json::Value::make_array();
        nodes_arr.push_back(json::Value::make_number(0.0));
        scene0.set("nodes", std::move(nodes_arr));
        scenes.push_back(std::move(scene0));
        root.set("scenes", std::move(scenes));
    }
    {
        json::Value nodes = json::Value::make_array();
        json::Value node0 = json::Value::make_object();
        node0.set("mesh", json::Value::make_number(0.0));
        nodes.push_back(std::move(node0));
        root.set("nodes", std::move(nodes));
    }
    {
        json::Value meshes = json::Value::make_array();
        json::Value mesh0 = json::Value::make_object();
        json::Value prims = json::Value::make_array();
        prims.push_back(std::move(prim));
        mesh0.set("primitives", std::move(prims));
        meshes.push_back(std::move(mesh0));
        root.set("meshes", std::move(meshes));
    }
    {
        json::Value buffers = json::Value::make_array();
        json::Value buf0 = json::Value::make_object();
        buf0.set("byteLength", json::Value::make_number(static_cast<f64>(bin.size())));
        buffers.push_back(std::move(buf0));
        root.set("buffers", std::move(buffers));
    }
    root.set("bufferViews", std::move(buffer_views));
    root.set("accessors", std::move(accessors));

    std::string json_str = json::dump(root, -1);
    while ((json_str.size() % 4u) != 0u) {
        json_str.push_back(' ');
    }

    const u32 json_chunk_len = static_cast<u32>(json_str.size());
    const u32 bin_chunk_len = static_cast<u32>(bin.size());
    const u32 total_len = 12u + 8u + json_chunk_len + (bin_chunk_len > 0u ? (8u + bin_chunk_len) : 0u);

    std::vector<u8> glb;
    glb.reserve(static_cast<usize>(total_len));

    // 12-byte GLB header.
    detail::append_u32_le(glb, kGlbMagic);
    detail::append_u32_le(glb, kGlbVersion);
    detail::append_u32_le(glb, total_len);

    // JSON chunk.
    detail::append_u32_le(glb, json_chunk_len);
    detail::append_u32_le(glb, kChunkTypeJson);
    const usize json_pos = glb.size();
    glb.resize(json_pos + json_str.size());
    std::memcpy(glb.data() + json_pos, json_str.data(), json_str.size());

    // BIN chunk.
    if (bin_chunk_len > 0u) {
        detail::append_u32_le(glb, bin_chunk_len);
        detail::append_u32_le(glb, kChunkTypeBin);
        const usize bin_pos = glb.size();
        glb.resize(bin_pos + bin.size());
        std::memcpy(glb.data() + bin_pos, bin.data(), bin.size());
    }

    return glb;
}

inline std::vector<u8> build_test_pbr_skinned_glb() {
    std::vector<u8> bin;
    json::Value buffer_views = json::Value::make_array();
    json::Value accessors = json::Value::make_array();

    auto add_bv = [&](usize byte_offset, usize byte_length, u32 target) -> usize {
        json::Value bv = json::Value::make_object();
        bv.set("buffer", json::Value::make_number(0.0));
        bv.set("byteOffset", json::Value::make_number(static_cast<f64>(byte_offset)));
        bv.set("byteLength", json::Value::make_number(static_cast<f64>(byte_length)));
        if (target != 0u) {
            bv.set("target", json::Value::make_number(static_cast<f64>(target)));
        }
        const usize idx = buffer_views.size();
        buffer_views.push_back(std::move(bv));
        return idx;
    };

    auto add_acc = [&](usize bv_idx, u32 comp_type, usize count, const char* type_str) -> usize {
        json::Value acc = json::Value::make_object();
        acc.set("bufferView", json::Value::make_number(static_cast<f64>(bv_idx)));
        acc.set("componentType", json::Value::make_number(static_cast<f64>(comp_type)));
        acc.set("count", json::Value::make_number(static_cast<f64>(count)));
        acc.set("type", json::Value::make_string(type_str));
        const usize idx = accessors.size();
        accessors.push_back(std::move(acc));
        return idx;
    };

    auto align4 = [&]() {
        while ((bin.size() % 4u) != 0u) {
            bin.push_back(0u);
        }
    };

    constexpr u32 kTargetArrayBuffer = 34962u;
    constexpr u32 kTargetElementArrayBuffer = 34963u;

    // 0: POSITION (3 x VEC3 FLOAT)
    const usize pos_off = bin.size();
    const f32 positions[9] = {
        0.0f, 0.0f, 0.0f,
        2.0f, 0.0f, 0.0f,
        0.0f, 3.0f, 0.0f,
    };
    for (f32 f : positions) detail::append_f32_le(bin, f);
    const usize pos_bv = add_bv(pos_off, bin.size() - pos_off, kTargetArrayBuffer);
    const usize pos_acc = add_acc(pos_bv, kComponentFloat, 3u, "VEC3");

    // 1: NORMAL (3 x VEC3 FLOAT)
    const usize norm_off = bin.size();
    const f32 normals[9] = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    for (f32 f : normals) detail::append_f32_le(bin, f);
    const usize norm_bv = add_bv(norm_off, bin.size() - norm_off, kTargetArrayBuffer);
    const usize norm_acc = add_acc(norm_bv, kComponentFloat, 3u, "VEC3");

    // 2: TEXCOORD_0 (3 x VEC2 FLOAT)
    const usize uv_off = bin.size();
    const f32 uvs[6] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        0.0f, 1.0f,
    };
    for (f32 f : uvs) detail::append_f32_le(bin, f);
    const usize uv_bv = add_bv(uv_off, bin.size() - uv_off, kTargetArrayBuffer);
    const usize uv_acc = add_acc(uv_bv, kComponentFloat, 3u, "VEC2");

    // 3: JOINTS_0 (3 x VEC4 UNSIGNED_BYTE)
    const usize j_off = bin.size();
    const u8 joints[12] = {
        0u, 1u, 0u, 0u,
        0u, 1u, 0u, 0u,
        1u, 0u, 0u, 0u,
    };
    bin.insert(bin.end(), joints, joints + 12);
    const usize j_bv = add_bv(j_off, 12u, kTargetArrayBuffer);
    const usize j_acc = add_acc(j_bv, kComponentUnsignedByte, 3u, "VEC4");

    // 4: WEIGHTS_0 (3 x VEC4 FLOAT)
    const usize w_off = bin.size();
    const f32 weights[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.5f, 0.5f, 0.0f, 0.0f,
        0.75f, 0.25f, 0.0f, 0.0f,
    };
    for (f32 f : weights) detail::append_f32_le(bin, f);
    const usize w_bv = add_bv(w_off, bin.size() - w_off, kTargetArrayBuffer);
    const usize w_acc = add_acc(w_bv, kComponentFloat, 3u, "VEC4");

    // 5: indices (3 x SCALAR UNSIGNED_SHORT)
    align4();
    const usize idx_off = bin.size();
    detail::append_u16_le(bin, 0u);
    detail::append_u16_le(bin, 1u);
    detail::append_u16_le(bin, 2u);
    const usize idx_bv = add_bv(idx_off, 6u, kTargetElementArrayBuffer);
    const usize idx_acc = add_acc(idx_bv, kComponentUnsignedShort, 3u, "SCALAR");

    // 6: inverseBindMatrices (2 x MAT4 FLOAT)
    align4();
    const usize ibm_off = bin.size();
    const f32 ibm0[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    const f32 ibm1[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, -1.0f, 0.0f, 1.0f,
    };
    for (f32 f : ibm0) detail::append_f32_le(bin, f);
    for (f32 f : ibm1) detail::append_f32_le(bin, f);
    const usize ibm_bv = add_bv(ibm_off, bin.size() - ibm_off, 0u);
    const usize ibm_acc = add_acc(ibm_bv, kComponentFloat, 2u, "MAT4");

    // 7: animation times (2 x SCALAR FLOAT)
    const usize t_off = bin.size();
    detail::append_f32_le(bin, 0.0f);
    detail::append_f32_le(bin, 1.5f);
    const usize t_bv = add_bv(t_off, bin.size() - t_off, 0u);
    const usize t_acc = add_acc(t_bv, kComponentFloat, 2u, "SCALAR");

    // 8: animation translation values (2 x VEC3 FLOAT)
    const usize tv_off = bin.size();
    const f32 trans_vals[6] = {
        0.0f, 0.0f, 0.0f,
        1.0f, 2.0f, 3.0f,
    };
    for (f32 f : trans_vals) detail::append_f32_le(bin, f);
    const usize tv_bv = add_bv(tv_off, bin.size() - tv_off, 0u);
    const usize tv_acc = add_acc(tv_bv, kComponentFloat, 2u, "VEC3");

    // 9: embedded valid 1x1 white PNG image bufferView (69 bytes, decodable by WIC/stb/etc.)
    align4();
    const usize img_off = bin.size();
    const u8 png_bytes[69] = {
        0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
        0x00u, 0x00u, 0x00u, 0x0Du, 0x49u, 0x48u, 0x44u, 0x52u,
        0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x01u,
        0x08u, 0x02u, 0x00u, 0x00u, 0x00u, 0x90u, 0x77u, 0x53u,
        0xDEu, 0x00u, 0x00u, 0x00u, 0x0Cu, 0x49u, 0x44u, 0x41u,
        0x54u, 0x08u, 0xD7u, 0x63u, 0xF8u, 0xFFu, 0xFFu, 0x3Fu,
        0x00u, 0x05u, 0xFEu, 0x02u, 0xFEu, 0xDCu, 0xCCu, 0x59u,
        0xE7u, 0x00u, 0x00u, 0x00u, 0x00u, 0x49u, 0x45u, 0x4Eu,
        0x44u, 0xAEu, 0x42u, 0x60u, 0x82u,
    };
    bin.insert(bin.end(), png_bytes, png_bytes + sizeof(png_bytes));
    const usize img_bv = add_bv(img_off, sizeof(png_bytes), 0u);

    align4();

    // Build JSON document.
    json::Value root = json::Value::make_object();
    {
        json::Value asset = json::Value::make_object();
        asset.set("version", json::Value::make_string("2.0"));
        asset.set("generator", json::Value::make_string("geai::gltf::build_test_pbr_skinned_glb"));
        root.set("asset", std::move(asset));
    }

    // Images
    {
        json::Value images = json::Value::make_array();
        json::Value img0 = json::Value::make_object();
        img0.set("name", json::Value::make_string("albedo_png"));
        img0.set("mimeType", json::Value::make_string("image/png"));
        img0.set("bufferView", json::Value::make_number(static_cast<f64>(img_bv)));
        images.push_back(std::move(img0));
        root.set("images", std::move(images));
    }

    // Textures
    {
        json::Value textures = json::Value::make_array();
        json::Value tex0 = json::Value::make_object();
        tex0.set("source", json::Value::make_number(0.0));
        textures.push_back(std::move(tex0));
        root.set("textures", std::move(textures));
    }

    // Materials
    {
        json::Value materials = json::Value::make_array();
        json::Value mat0 = json::Value::make_object();
        mat0.set("name", json::Value::make_string("TestPbrMat"));

        json::Value pbr = json::Value::make_object();
        json::Value bc = json::Value::make_array();
        bc.push_back(json::Value::make_number(0.8));
        bc.push_back(json::Value::make_number(0.4));
        bc.push_back(json::Value::make_number(0.2));
        bc.push_back(json::Value::make_number(1.0));
        pbr.set("baseColorFactor", std::move(bc));
        pbr.set("metallicFactor", json::Value::make_number(0.75));
        pbr.set("roughnessFactor", json::Value::make_number(0.25));

        json::Value bc_tex = json::Value::make_object();
        bc_tex.set("index", json::Value::make_number(0.0));
        pbr.set("baseColorTexture", std::move(bc_tex));

        json::Value orm_tex = json::Value::make_object();
        orm_tex.set("index", json::Value::make_number(0.0));
        pbr.set("metallicRoughnessTexture", std::move(orm_tex));

        mat0.set("pbrMetallicRoughness", std::move(pbr));

        json::Value em = json::Value::make_array();
        em.push_back(json::Value::make_number(0.1));
        em.push_back(json::Value::make_number(0.2));
        em.push_back(json::Value::make_number(0.3));
        mat0.set("emissiveFactor", std::move(em));

        json::Value n_tex = json::Value::make_object();
        n_tex.set("index", json::Value::make_number(0.0));
        mat0.set("normalTexture", std::move(n_tex));

        materials.push_back(std::move(mat0));
        root.set("materials", std::move(materials));
    }

    // Meshes
    {
        json::Value attributes = json::Value::make_object();
        attributes.set("POSITION", json::Value::make_number(static_cast<f64>(pos_acc)));
        attributes.set("NORMAL", json::Value::make_number(static_cast<f64>(norm_acc)));
        attributes.set("TEXCOORD_0", json::Value::make_number(static_cast<f64>(uv_acc)));
        attributes.set("JOINTS_0", json::Value::make_number(static_cast<f64>(j_acc)));
        attributes.set("WEIGHTS_0", json::Value::make_number(static_cast<f64>(w_acc)));

        json::Value prim = json::Value::make_object();
        prim.set("attributes", std::move(attributes));
        prim.set("indices", json::Value::make_number(static_cast<f64>(idx_acc)));
        prim.set("material", json::Value::make_number(0.0));
        prim.set("mode", json::Value::make_number(static_cast<f64>(kModeTriangles)));

        json::Value prims = json::Value::make_array();
        prims.push_back(std::move(prim));
        json::Value mesh0 = json::Value::make_object();
        mesh0.set("primitives", std::move(prims));
        json::Value meshes = json::Value::make_array();
        meshes.push_back(std::move(mesh0));
        root.set("meshes", std::move(meshes));
    }

    // Nodes (0 = mesh node, 1 = root joint, 2 = child joint)
    {
        json::Value nodes = json::Value::make_array();
        json::Value n0 = json::Value::make_object();
        n0.set("name", json::Value::make_string("SkinnedMesh"));
        n0.set("mesh", json::Value::make_number(0.0));
        n0.set("skin", json::Value::make_number(0.0));
        nodes.push_back(std::move(n0));

        json::Value n1 = json::Value::make_object();
        n1.set("name", json::Value::make_string("RootJoint"));
        json::Value children = json::Value::make_array();
        children.push_back(json::Value::make_number(2.0));
        n1.set("children", std::move(children));
        nodes.push_back(std::move(n1));

        json::Value n2 = json::Value::make_object();
        n2.set("name", json::Value::make_string("TipJoint"));
        nodes.push_back(std::move(n2));
        root.set("nodes", std::move(nodes));
    }

    // Skins
    {
        json::Value skins = json::Value::make_array();
        json::Value s0 = json::Value::make_object();
        s0.set("name", json::Value::make_string("TestSkin"));
        json::Value s_joints = json::Value::make_array();
        s_joints.push_back(json::Value::make_number(1.0));
        s_joints.push_back(json::Value::make_number(2.0));
        s0.set("joints", std::move(s_joints));
        s0.set("inverseBindMatrices", json::Value::make_number(static_cast<f64>(ibm_acc)));
        skins.push_back(std::move(s0));
        root.set("skins", std::move(skins));
    }

    // Animations
    {
        json::Value anims = json::Value::make_array();
        json::Value a0 = json::Value::make_object();
        a0.set("name", json::Value::make_string("TestMove"));

        json::Value samplers = json::Value::make_array();
        json::Value samp0 = json::Value::make_object();
        samp0.set("input", json::Value::make_number(static_cast<f64>(t_acc)));
        samp0.set("output", json::Value::make_number(static_cast<f64>(tv_acc)));
        samp0.set("interpolation", json::Value::make_string("LINEAR"));
        samplers.push_back(std::move(samp0));
        a0.set("samplers", std::move(samplers));

        json::Value channels = json::Value::make_array();
        json::Value ch0 = json::Value::make_object();
        ch0.set("sampler", json::Value::make_number(0.0));
        json::Value target = json::Value::make_object();
        target.set("node", json::Value::make_number(1.0));
        target.set("path", json::Value::make_string("translation"));
        ch0.set("target", std::move(target));
        channels.push_back(std::move(ch0));
        a0.set("channels", std::move(channels));

        anims.push_back(std::move(a0));
        root.set("animations", std::move(anims));
    }

    // Buffers, bufferViews, accessors
    {
        json::Value buffers = json::Value::make_array();
        json::Value buf0 = json::Value::make_object();
        buf0.set("byteLength", json::Value::make_number(static_cast<f64>(bin.size())));
        buffers.push_back(std::move(buf0));
        root.set("buffers", std::move(buffers));
    }
    root.set("bufferViews", std::move(buffer_views));
    root.set("accessors", std::move(accessors));

    std::string json_str = json::dump(root, -1);
    while ((json_str.size() % 4u) != 0u) {
        json_str.push_back(' ');
    }

    const u32 json_chunk_len = static_cast<u32>(json_str.size());
    const u32 bin_chunk_len = static_cast<u32>(bin.size());
    const u32 total_len = 12u + 8u + json_chunk_len + 8u + bin_chunk_len;

    std::vector<u8> glb;
    glb.reserve(static_cast<usize>(total_len));
    detail::append_u32_le(glb, kGlbMagic);
    detail::append_u32_le(glb, kGlbVersion);
    detail::append_u32_le(glb, total_len);
    detail::append_u32_le(glb, json_chunk_len);
    detail::append_u32_le(glb, kChunkTypeJson);
    glb.insert(glb.end(), json_str.begin(), json_str.end());
    detail::append_u32_le(glb, bin_chunk_len);
    detail::append_u32_le(glb, kChunkTypeBin);
    glb.insert(glb.end(), bin.begin(), bin.end());
    return glb;
}

}  // namespace geai::gltf
