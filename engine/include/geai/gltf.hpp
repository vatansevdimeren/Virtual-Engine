#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/json.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <cstring>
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

    if (data.size() < 12u) {
        out_error = "GLB buffer too small for 12-byte header";
        return false;
    }

    const u32 magic = detail::read_u32_le(data.data() + 0u);
    const u32 version = detail::read_u32_le(data.data() + 4u);
    const u32 total_length = detail::read_u32_le(data.data() + 8u);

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

    // Parse GLB chunks.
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
        const u32 chunk_length = detail::read_u32_le(data.data() + offset);
        const u32 chunk_type = detail::read_u32_le(data.data() + offset + 4u);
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

    // Trim GLB trailing 0x20 space padding (and tolerate trailing NUL padding).
    while (!json_slice.empty() && (json_slice.back() == ' ' || json_slice.back() == '\0')) {
        json_slice.remove_suffix(1u);
    }

    json::Value root;
    json::ParseError parse_err;
    if (!json::parse(json_slice, root, parse_err)) {
        out_error = "failed to parse GLB JSON chunk: " + parse_err.message;
        return false;
    }
    if (!root.is_object()) {
        out_error = "GLB JSON root must be an object";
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

    u64 mode = kModeTriangles;
    if (!detail::parse_optional_nonneg_u64(prim0, "mode", kModeTriangles, mode) ||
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
    if (!detail::parse_nonneg_u64(attributes->find("POSITION"), pos_acc_idx)) {
        out_error = "primitive missing valid 'POSITION' attribute";
        return false;
    }

    detail::AccessorView pos_view;
    if (!detail::resolve_accessor(root, static_cast<usize>(pos_acc_idx), bin_slice, pos_view, out_error)) {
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

    std::vector<gpu::MeshVertex3D> vertices(vertex_count);
    for (usize i = 0; i < vertex_count; ++i) {
        const u8* p = pos_view.data + i * pos_view.stride;
        const f32 px = detail::read_f32_le(p + 0u);
        const f32 py = detail::read_f32_le(p + 4u);
        const f32 pz = detail::read_f32_le(p + 8u);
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
        if (!detail::parse_nonneg_u64(norm_val, norm_acc_idx)) {
            out_error = "invalid 'NORMAL' accessor index";
            return false;
        }
        detail::AccessorView norm_view;
        if (!detail::resolve_accessor(root, static_cast<usize>(norm_acc_idx), bin_slice, norm_view, out_error)) {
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
            const f32 nx = detail::read_f32_le(p + 0u);
            const f32 ny = detail::read_f32_le(p + 4u);
            const f32 nz = detail::read_f32_le(p + 8u);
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
        if (!detail::parse_nonneg_u64(uv_val, uv_acc_idx)) {
            out_error = "invalid 'TEXCOORD_0' accessor index";
            return false;
        }
        detail::AccessorView uv_view;
        if (!detail::resolve_accessor(root, static_cast<usize>(uv_acc_idx), bin_slice, uv_view, out_error)) {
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
            const f32 u = detail::read_f32_le(p + 0u);
            const f32 v = detail::read_f32_le(p + 4u);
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
        if (!detail::parse_nonneg_u64(col_val, col_acc_idx)) {
            out_error = "invalid 'COLOR_0' accessor index";
            return false;
        }
        detail::AccessorView col_view;
        if (!detail::resolve_accessor(root, static_cast<usize>(col_acc_idx), bin_slice, col_view, out_error)) {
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
                r = detail::read_f32_le(p + 0u);
                g = detail::read_f32_le(p + 4u);
                b = detail::read_f32_le(p + 8u);
                if (col_view.num_components == 4u) {
                    a = detail::read_f32_le(p + 12u);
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
                r = static_cast<f32>(detail::read_u16_le(p + 0u)) * kInv65535;
                g = static_cast<f32>(detail::read_u16_le(p + 2u)) * kInv65535;
                b = static_cast<f32>(detail::read_u16_le(p + 4u)) * kInv65535;
                if (col_view.num_components == 4u) {
                    a = static_cast<f32>(detail::read_u16_le(p + 6u)) * kInv65535;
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

    // Optional: indices (SCALAR UNSIGNED_BYTE, UNSIGNED_SHORT, or UNSIGNED_INT).
    std::vector<u32> indices;
    if (const json::Value* idx_val = prim0.find("indices"); idx_val != nullptr) {
        u64 idx_acc_idx = 0;
        if (!detail::parse_nonneg_u64(idx_val, idx_acc_idx)) {
            out_error = "invalid 'indices' accessor index";
            return false;
        }
        detail::AccessorView idx_view;
        if (!detail::resolve_accessor(root, static_cast<usize>(idx_acc_idx), bin_slice, idx_view, out_error)) {
            return false;
        }
        if (idx_view.num_components != 1u ||
            (idx_view.component_type != kComponentUnsignedByte &&
             idx_view.component_type != kComponentUnsignedShort &&
             idx_view.component_type != kComponentUnsignedInt)) {
            out_error = "indices accessor must be SCALAR UNSIGNED_BYTE, UNSIGNED_SHORT, or UNSIGNED_INT";
            return false;
        }

        indices.resize(idx_view.count);
        for (usize i = 0; i < idx_view.count; ++i) {
            const u8* p = idx_view.data + i * idx_view.stride;
            u32 idx = 0;
            if (idx_view.component_type == kComponentUnsignedByte) {
                idx = static_cast<u32>(p[0u]);
            } else if (idx_view.component_type == kComponentUnsignedShort) {
                idx = static_cast<u32>(detail::read_u16_le(p));
            } else {
                idx = detail::read_u32_le(p);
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
        detail::compute_normals(vertices, indices);
    }

    out_v = std::move(vertices);
    out_i = std::move(indices);
    return true;
}

inline bool load_glb_file(const std::string& path,
                          std::vector<gpu::MeshVertex3D>& out_v,
                          std::vector<u32>& out_i,
                          std::string& out_error) {
    out_v.clear();
    out_i.clear();
    out_error.clear();

    std::ifstream file(path, std::ios::binary | std::ios::ate);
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

}  // namespace geai::gltf
