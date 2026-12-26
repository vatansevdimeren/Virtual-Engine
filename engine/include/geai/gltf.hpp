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
    std::vector<f32> times;
    std::vector<f32> values;
};

struct GltfAnimClip {
    std::string name;
    f32 duration = 0.0f;
    std::vector<GltfAnimChannel> channels;
};

struct GltfScene {
    std::vector<gpu::MeshVertex3D> verts;
    std::vector<GltfSkinVertexWeight> skin_weights;
    std::vector<u32> indices;
    std::vector<GltfMaterial> materials;
    std::vector<GltfEmbeddedImage> images;
    std::vector<GltfSkin> skins;
    std::vector<GltfAnimClip> animations;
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

    json::Value root;
    std::span<const u8> bin_slice;
    if (!detail::parse_glb_chunks(std::span<const u8>(data, size), root, bin_slice, out_error)) {
        return false;
    }

    GltfScene scene;

    // 1. Primary mesh primitive (with optional JOINTS_0 / WEIGHTS_0).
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

    if (!detail::load_mesh_prim_attributes(
            root, prim0, bin_slice, scene.verts, scene.indices, &scene.skin_weights, out_error)) {
        return false;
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
            mat.normal_image_idx = detail::resolve_texture_image_index(root, mat_obj.find("normalTexture"));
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
                const json::Value& target = ch_obj.find("target") != nullptr
                    ? *ch_obj.find("target")
                    : ch_obj;
                if (!target.is_object()) {
                    out_error = "animation channel target is not an object";
                    return false;
                }

                GltfAnimChannel ch;
                u64 target_node = 0;
                if (const json::Value* node_val = target.find("node"); node_val != nullptr) {
                    if (!detail::parse_nonneg_u64(node_val, target_node) ||
                        target_node > static_cast<u64>(std::numeric_limits<u32>::max())) {
                        out_error = "animation channel target node index is invalid";
                        return false;
                    }
                    ch.target_node = static_cast<u32>(target_node);
                }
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

    std::ifstream file(path_utf8, std::ios::binary | std::ios::ate);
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
