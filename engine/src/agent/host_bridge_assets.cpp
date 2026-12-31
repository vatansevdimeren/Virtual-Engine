// ============================================================================
// File Purpose & Data-Flow Overview: host_bridge_assets.cpp
// ============================================================================
// Implements asset loading, caching, and procedural geometry callbacks that
// populate `FrameCaptureBuffer`:
//   - Built-in primitive mesh cache (handles 0..7) and custom/procedural/OBJ/
//     GLB mesh tables (handles >= 100 so they never collide with primitives).
//   - Deferred 1-based texture table uploaded lazily on the DX11 render thread
//     via `resolve_gpu_texture` and freed via `pending_destroy_gpu_textures`.
//   - Sandboxed filesystem resolution and `.gpak` virtual filesystem overlays.
//   - GLB scene skeletal animation sampling/blending, procedural 3D terrain
//     heightfields, and Catmull-Rom 3D splines.
// ============================================================================

#include "agent/host_bridge.hpp"
#include "agent/agent_common.hpp"

#include "geai/gltf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

template <typename VertT>
LocalBounds3D compute_local_bounds_impl(const std::vector<VertT>& verts) noexcept {
    if (verts.empty()) {
        return LocalBounds3D{};
    }
    f32 min_x = std::numeric_limits<f32>::max();
    f32 min_y = std::numeric_limits<f32>::max();
    f32 min_z = std::numeric_limits<f32>::max();
    f32 max_x = -std::numeric_limits<f32>::max();
    f32 max_y = -std::numeric_limits<f32>::max();
    f32 max_z = -std::numeric_limits<f32>::max();
    bool any_valid = false;
    for (const auto& v : verts) {
        if (!finite_f32(v.px) || !finite_f32(v.py) || !finite_f32(v.pz)) {
            continue;
        }
        min_x = std::min(min_x, v.px);
        min_y = std::min(min_y, v.py);
        min_z = std::min(min_z, v.pz);
        max_x = std::max(max_x, v.px);
        max_y = std::max(max_y, v.py);
        max_z = std::max(max_z, v.pz);
        any_valid = true;
    }
    if (!any_valid) {
        return LocalBounds3D{};
    }
    const f32 cx = (min_x + max_x) * 0.5f;
    const f32 cy = (min_y + max_y) * 0.5f;
    const f32 cz = (min_z + max_z) * 0.5f;
    f32 max_r2 = 0.0f;
    for (const auto& v : verts) {
        if (!finite_f32(v.px) || !finite_f32(v.py) || !finite_f32(v.pz)) {
            continue;
        }
        const f32 dx = v.px - cx;
        const f32 dy = v.py - cy;
        const f32 dz = v.pz - cz;
        max_r2 = std::max(max_r2, dx * dx + dy * dy + dz * dz);
    }
    return LocalBounds3D{cx, cy, cz, std::max(std::sqrt(max_r2), 0.1f)};
}

}  // namespace

// ============================================================================
// Built-in Mesh Cache & Shared Asset Resolution Helpers
// ============================================================================

void BuiltinMeshCache::init() {
    if (initialized) {
        return;
    }
    geai::gpu::build_cube_mesh(
        1.0f, 1.0f, 1.0f, 1.0f,
        meshes[GEAI_MESH_CUBE].verts, meshes[GEAI_MESH_CUBE].indices);
    geai::gpu::build_plane_mesh(
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
        meshes[GEAI_MESH_PLANE].verts, meshes[GEAI_MESH_PLANE].indices);
    geai::gpu::build_sphere_mesh(
        0.5f, 12u, 16u, 1.0f, 1.0f, 1.0f,
        meshes[GEAI_MESH_SPHERE].verts, meshes[GEAI_MESH_SPHERE].indices);
    geai::gpu::build_cylinder_mesh(
        0.5f, 1.0f, 16u, 1.0f, 1.0f, 1.0f,
        meshes[GEAI_MESH_CYLINDER].verts, meshes[GEAI_MESH_CYLINDER].indices);
    geai::gpu::build_cone_mesh(
        0.5f, 1.0f, 20u, 1.0f, 1.0f, 1.0f,
        meshes[GEAI_MESH_CONE].verts, meshes[GEAI_MESH_CONE].indices);
    geai::gpu::build_capsule_mesh(
        0.35f, 0.7f, 8u, 16u, 1.0f, 1.0f, 1.0f,
        meshes[GEAI_MESH_CAPSULE].verts, meshes[GEAI_MESH_CAPSULE].indices);
    geai::gpu::build_torus_mesh(
        0.5f, 0.18f, 24u, 12u, 1.0f, 1.0f, 1.0f,
        meshes[GEAI_MESH_TORUS].verts, meshes[GEAI_MESH_TORUS].indices);
    geai::gpu::build_wedge_mesh(
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
        meshes[GEAI_MESH_WEDGE].verts, meshes[GEAI_MESH_WEDGE].indices);
    for (auto& m : meshes) {
        m.bounds = compute_local_bounds_impl(m.verts);
    }
    initialized = true;
}

bool resolve_sandboxed_asset_path(const FrameCaptureBuffer& buf,
                                  std::string_view raw_path,
                                  std::filesystem::path& out_disk_path,
                                  std::string& out_error) {
    out_disk_path.clear();
    out_error.clear();
    if (raw_path.empty() || raw_path.size() > 512u) {
        out_error = "invalid asset path (empty or exceeds 512 bytes)";
        return false;
    }
    for (char ch : raw_path) {
        if (static_cast<unsigned char>(ch) < 0x20u || ch == '\0') {
            out_error = "invalid asset path (control character rejected)";
            return false;
        }
    }
    if (raw_path.size() >= 2u &&
        ((raw_path[0] == '\\' && raw_path[1] == '\\') ||
         (raw_path[0] == '/' && raw_path[1] == '/'))) {
        out_error = "invalid asset path (UNC/device path rejected)";
        return false;
    }

    auto has_invalid_segment_chars = [](std::string_view seg) noexcept {
        for (char c : seg) {
            if (c == ':' || c == '*' || c == '?' || c == '"' ||
                c == '<' || c == '>' || c == '|') {
                return true;
            }
        }
        return false;
    };
    auto segment_is_reserved = [](std::string_view seg) noexcept {
        const usize dot = seg.find('.');
        const std::string_view stem = (dot == std::string_view::npos) ? seg : seg.substr(0u, dot);
        return is_windows_reserved_name(stem);
    };

    namespace fs = std::filesystem;
    const fs::path target{std::string(raw_path)};
    for (const fs::path& part : target.relative_path()) {
        const std::string seg = part.string();
        if (seg.empty() || seg == ".") {
            continue;
        }
        if (seg == "..") {
            out_error = "asset path traversal ('..') rejected";
            return false;
        }
        if (seg.back() == '.' || seg.back() == ' ') {
            out_error = "asset path segment must not end with '.' or space";
            return false;
        }
        if (has_invalid_segment_chars(seg)) {
            out_error = "asset path segment contains invalid characters";
            return false;
        }
        if (segment_is_reserved(seg)) {
            out_error = "asset path contains Windows reserved device name";
            return false;
        }
    }

    std::error_code ec;
    const fs::path root = buf.asset_root.empty() ? fs::current_path(ec) : fs::path(buf.asset_root);
    if (ec) {
        out_error = "failed to resolve asset sandbox root: " + ec.message();
        return false;
    }
    const fs::path canon_root = fs::weakly_canonical(root, ec);
    if (ec) {
        out_error = "failed to canonicalize asset sandbox root: " + ec.message();
        return false;
    }
    const fs::path candidate = target.is_absolute() ? target : (canon_root / target);
    const fs::path canon_target = fs::weakly_canonical(candidate, ec);
    if (ec) {
        out_error = "failed to canonicalize asset path: " + ec.message();
        return false;
    }

    auto split_parts = [](const fs::path& p) {
        std::vector<std::string> parts;
        for (const fs::path& part : p) {
            const std::string s = part.string();
            if (!s.empty()) {
                parts.push_back(s);
            }
        }
        return parts;
    };
    auto parts_equal = [](std::string_view a, std::string_view b) noexcept {
#if defined(_WIN32)
        if (a.size() != b.size()) {
            return false;
        }
        for (usize i = 0u; i < a.size(); ++i) {
            unsigned char ca = static_cast<unsigned char>(a[i]);
            unsigned char cb = static_cast<unsigned char>(b[i]);
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
            if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
            if (ca != cb) {
                return false;
            }
        }
        return true;
#else
        return a == b;
#endif
    };

    const std::vector<std::string> root_parts = split_parts(canon_root);
    const std::vector<std::string> target_parts = split_parts(canon_target);
    if (target_parts.size() <= root_parts.size()) {
        out_error = "asset path must lie strictly inside asset_root";
        return false;
    }
    for (usize i = 0u; i < root_parts.size(); ++i) {
        if (!parts_equal(root_parts[i], target_parts[i])) {
            out_error = "asset path escapes asset_root sandbox";
            return false;
        }
    }
    for (usize i = root_parts.size(); i < target_parts.size(); ++i) {
        const std::string_view seg = target_parts[i];
        if (seg == ".." || seg.back() == '.' || seg.back() == ' ' || segment_is_reserved(seg)) {
            out_error = "resolved asset path contains forbidden segment";
            return false;
        }
    }

    out_disk_path = canon_target;
    return true;
}

bool try_read_mounted_pak(const FrameCaptureBuffer& buf,
                          const char* vpath,
                          std::vector<u8>& out_bytes) {
    if (!vpath || vpath[0] == '\0') {
        return false;
    }
    for (auto it = buf.mounted_paks.rbegin(); it != buf.mounted_paks.rend(); ++it) {
        std::string perr;
        if ((*it)->read_entry(vpath, out_bytes, perr)) {
            return true;
        }
    }
    return false;
}

const BuiltinMesh3D& resolve_gpu_mesh(const FrameCaptureBuffer& capture,
                                      const BuiltinMeshCache& mesh_cache,
                                      u32 mesh_id) noexcept {
    // Handle IDs >= 100 address dynamically created/loaded meshes; 0..7 are built-in primitives.
    if (mesh_id >= 100u && (mesh_id - 100u) < capture.custom_meshes.size()) {
        return capture.custom_meshes[mesh_id - 100u];
    }
    return mesh_cache.meshes[mesh_id < 8u ? mesh_id : 0u];
}

const CustomSkinnedMesh3D* resolve_gpu_skinned_mesh(const FrameCaptureBuffer& capture,
                                                    u32 skinned_mesh_id) noexcept {
    if (skinned_mesh_id == 0u || skinned_mesh_id > capture.skinned_meshes.size()) {
        return nullptr;
    }
    return &capture.skinned_meshes[skinned_mesh_id - 1u];
}

u32 resolve_gpu_texture(geai::gpu::Dx11Renderer& renderer,
                        FrameCaptureBuffer& capture,
                        u32 logical_id) {
    // Handle 0 is reserved as "no texture"; valid DLL handles are 1-based indices into `textures`.
    if (logical_id == 0u || logical_id > capture.textures.size()) {
        return 0u;
    }
    DeferredTexture& deferred_tex = capture.textures[logical_id - 1u];
    if (!deferred_tex.attempted) {
        deferred_tex.attempted = true;
        if (!deferred_tex.png_path.empty()) {
            std::vector<u8> pak_bytes;
            if (try_read_mounted_pak(capture, deferred_tex.png_path.c_str(), pak_bytes) && !pak_bytes.empty()) {
                deferred_tex.gpu_id = renderer.create_texture_from_png_memory(
                    pak_bytes.data(), pak_bytes.size(), deferred_tex.pixel_art);
                if (deferred_tex.gpu_id == 0u) {
                    set_host_error(&capture, "load_texture_png: failed to decode image from pak: " + deferred_tex.png_path);
                }
            } else {
                std::filesystem::path disk_path;
                std::string path_err;
                if (resolve_sandboxed_asset_path(capture, deferred_tex.png_path, disk_path, path_err)) {
                    deferred_tex.gpu_id = renderer.create_texture_from_png_file(disk_path.string(), deferred_tex.pixel_art);
                    if (deferred_tex.gpu_id == 0u) {
                        set_host_error(&capture, "load_texture_png: failed to decode image file: " + deferred_tex.png_path);
                    }
                } else {
                    set_host_error(&capture, "load_texture_png: " + path_err);
                }
            }
        } else if (!deferred_tex.encoded_image_bytes.empty()) {
            deferred_tex.gpu_id = renderer.create_texture_from_png_memory(
                deferred_tex.encoded_image_bytes.data(), deferred_tex.encoded_image_bytes.size(), deferred_tex.pixel_art);
            if (deferred_tex.gpu_id == 0u) {
                set_host_error(&capture, "load_texture: failed to decode embedded image bytes");
            }
        } else if (!deferred_tex.rgba.empty() && deferred_tex.w > 0u && deferred_tex.h > 0u) {
            deferred_tex.gpu_id = renderer.create_texture_rgba8(deferred_tex.w, deferred_tex.h, deferred_tex.rgba.data(), deferred_tex.pixel_art);
            if (deferred_tex.gpu_id == 0u) {
                set_host_error(&capture, "create_texture_rgba8: GPU texture upload failed");
            }
        }
        if (deferred_tex.gpu_id != 0u) {
            deferred_tex.rgba.clear();
            deferred_tex.rgba.shrink_to_fit();
            deferred_tex.encoded_image_bytes.clear();
            deferred_tex.encoded_image_bytes.shrink_to_fit();
        } else if (!deferred_tex.png_path.empty()) {
            const std::string cache_key = (deferred_tex.pixel_art ? "1:" : "0:") + deferred_tex.png_path;
            capture.texture_path_cache.erase(cache_key);
        }
    }
    return deferred_tex.gpu_id;
}

// ============================================================================
// Textures & .gpak VFS Callbacks
// ============================================================================

uint32_t cb_create_texture_rgba8(void* user, uint32_t w, uint32_t h, const uint8_t* rgba, uint32_t pixel_art) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!rgba || w == 0u || h == 0u || w > 4096u || h > 4096u) {
        set_host_error(buf, "create_texture_rgba8: invalid dimensions or null pixel data");
        return 0u;
    }
    if (buf->free_texture_slots.empty() && buf->textures.size() >= 1024u) {
        ++buf->anomalies;
        set_host_error(buf, "create_texture_rgba8: texture slot limit (1024) reached");
        return 0u;
    }
    const usize bytes = static_cast<usize>(w) * static_cast<usize>(h) * 4u;
    DeferredTexture tex{};
    tex.w = w;
    tex.h = h;
    tex.rgba.assign(rgba, rgba + bytes);
    tex.pixel_art = (pixel_art != 0u);
    clear_host_error(buf);
    if (!buf->free_texture_slots.empty()) {
        const u32 idx = buf->free_texture_slots.back();
        buf->free_texture_slots.pop_back();
        buf->textures[idx] = std::move(tex);
        return idx + 1u;  // 1-based handle
    }
    buf->textures.push_back(std::move(tex));
    return static_cast<uint32_t>(buf->textures.size());  // 1-based handle
}

uint32_t cb_load_texture_png(void* user, const char* path_utf8, uint32_t pixel_art) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!path_utf8 || path_utf8[0] == '\0') {
        set_host_error(buf, "load_texture_png: empty path");
        return 0u;
    }
    std::filesystem::path disk_path;
    std::string path_err;
    if (!resolve_sandboxed_asset_path(*buf, path_utf8, disk_path, path_err)) {
        set_host_error(buf, "load_texture_png: " + path_err);
        return 0u;
    }
    const std::string norm_path = normalize_slashes(path_utf8);
    const std::string cache_key = (pixel_art != 0u ? "1:" : "0:") + norm_path;
    if (auto it = buf->texture_path_cache.find(cache_key); it != buf->texture_path_cache.end()) {
        const u32 cached_id = it->second;
        if (cached_id > 0u && cached_id <= buf->textures.size()) {
            const auto& slot = buf->textures[cached_id - 1u];
            const bool is_freed = slot.attempted && slot.gpu_id == 0u &&
                                  slot.png_path.empty() && slot.rgba.empty() &&
                                  slot.encoded_image_bytes.empty() &&
                                  slot.w == 0u && slot.h == 0u;
            const bool is_failed = slot.attempted && slot.gpu_id == 0u;
            if (!is_freed && !is_failed) {
                clear_host_error(buf);
                return cached_id;
            }
        }
        buf->texture_path_cache.erase(it);
    }
    if (buf->free_texture_slots.empty() && buf->textures.size() >= 1024u) {
        ++buf->anomalies;
        set_host_error(buf, "load_texture_png: texture slot limit (1024) reached");
        return 0u;
    }
    DeferredTexture tex{};
    tex.png_path = norm_path;
    tex.pixel_art = (pixel_art != 0u);
    u32 handle = 0u;
    if (!buf->free_texture_slots.empty()) {
        const u32 idx = buf->free_texture_slots.back();
        buf->free_texture_slots.pop_back();
        buf->textures[idx] = std::move(tex);
        handle = idx + 1u;  // 1-based handle
    } else {
        buf->textures.push_back(std::move(tex));
        handle = static_cast<uint32_t>(buf->textures.size());  // 1-based handle
    }
    buf->texture_path_cache[cache_key] = handle;
    clear_host_error(buf);
    return handle;
}

void cb_destroy_texture(void* user, uint32_t texture_id) {
    if (!user || texture_id == 0u) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    const usize idx = static_cast<usize>(texture_id - 1u);
    if (idx < buf->textures.size()) {
        auto& slot = buf->textures[idx];
        const bool already_freed = slot.attempted && slot.gpu_id == 0u &&
                                   slot.png_path.empty() && slot.rgba.empty() &&
                                   slot.encoded_image_bytes.empty() &&
                                   slot.w == 0u && slot.h == 0u;
        if (already_freed) {
            return;
        }
        if (slot.gpu_id != 0u) {
            buf->pending_destroy_gpu_textures.push_back(slot.gpu_id);
        }
        for (auto it = buf->texture_path_cache.begin(); it != buf->texture_path_cache.end(); ) {
            if (it->second == texture_id) {
                it = buf->texture_path_cache.erase(it);
            } else {
                ++it;
            }
        }
        slot = DeferredTexture{};
        slot.attempted = true;
        buf->free_texture_slots.push_back(static_cast<u32>(idx));
    }
}

int host_mount_pak(FrameCaptureBuffer& capture, const std::string& pak_path_utf8) {
    if (pak_path_utf8.empty()) {
        set_host_error(&capture, "mount_pak: empty path");
        return -1;
    }
    if (capture.mounted_paks.size() >= 16u) {
        set_host_error(&capture, "mount_pak: mounted archive limit (16) reached");
        return -1;
    }
    auto reader = std::make_unique<geai::pak::PakReader>();
    std::string err;
    if (!reader->open(pak_path_utf8, err)) {
        set_host_error(&capture, "mount_pak failed: " + (err.empty() ? pak_path_utf8 : err));
        return -1;
    }
    capture.mounted_paks.push_back(std::move(reader));
    clear_host_error(&capture);
    return 0;
}

int cb_mount_pak(void* user, const char* pak_path_utf8) {
    if (!user) return -1;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!pak_path_utf8 || pak_path_utf8[0] == '\0') {
        set_host_error(buf, "mount_pak: empty path");
        return -1;
    }
    std::filesystem::path disk_path;
    std::string path_err;
    if (!resolve_sandboxed_asset_path(*buf, pak_path_utf8, disk_path, path_err)) {
        set_host_error(buf, "mount_pak: " + path_err);
        return -1;
    }
    return host_mount_pak(*buf, disk_path.string());
}

// ============================================================================
// Internal Mesh & Texture Helpers
// ============================================================================

namespace {

bool has_glb_extension(std::string_view psv) noexcept {
    if (psv.size() < 4u) {
        return false;
    }
    const std::string_view ext = psv.substr(psv.size() - 4u);
    auto lower_ascii = [](char c) noexcept -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    };
    return ext[0] == '.' &&
           lower_ascii(ext[1]) == 'g' &&
           lower_ascii(ext[2]) == 'l' &&
           lower_ascii(ext[3]) == 'b';
}

// Validates raw vertex/index buffer geometry submitted by gameplay DLLs before
// allocating or overwriting a custom mesh slot.
bool validate_mesh_buffers(const float* pos_xyz,
                           uint32_t vert_count,
                           const uint32_t* indices,
                           uint32_t index_count,
                           uint32_t max_verts,
                           uint32_t max_indices,
                           const char*& out_reason) noexcept {
    if (!pos_xyz || !indices || vert_count == 0u || index_count < 3u ||
        (index_count % 3u) != 0u || vert_count > max_verts || index_count > max_indices) {
        out_reason = "invalid vertex or index buffer parameters";
        return false;
    }
    for (uint32_t i = 0u; i < index_count; ++i) {
        if (indices[i] >= vert_count) {
            out_reason = "index out of range";
            return false;
        }
    }
    return true;
}

uint32_t load_mesh_internal(void* user, const char* path_utf8, float r, float g, float b, bool force_glb) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!path_utf8 || path_utf8[0] == '\0') {
        set_host_error(buf, "load_mesh: empty path");
        return 0u;
    }
    std::filesystem::path disk_path;
    std::string path_err;
    if (!resolve_sandboxed_asset_path(*buf, path_utf8, disk_path, path_err)) {
        set_host_error(buf, "load_mesh: " + path_err);
        return 0u;
    }
    if (buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        set_host_error(buf, "load_mesh: custom mesh slot limit (128) reached");
        return 0u;
    }

    BuiltinMesh3D mesh{};
    std::string parse_err;
    std::vector<u8> pak_bytes;
    const bool in_pak = try_read_mounted_pak(*buf, path_utf8, pak_bytes);
    const bool is_glb = force_glb || has_glb_extension(std::string_view(path_utf8));
    if (is_glb) {
        const bool ok = in_pak
            ? geai::gltf::load_glb_memory(std::span<const u8>(pak_bytes.data(), pak_bytes.size()), mesh.verts, mesh.indices, parse_err)
            : geai::gltf::load_glb_file(disk_path.string(), mesh.verts, mesh.indices, parse_err);
        if (!ok) {
            set_host_error(buf, std::string("load_mesh_glb failed: ") + path_utf8 + (parse_err.empty() ? "" : (": " + parse_err)));
            return 0u;
        }
    } else {
        std::string obj_text;
        if (in_pak) {
            obj_text.assign(reinterpret_cast<const char*>(pak_bytes.data()), pak_bytes.size());
        } else {
            std::string io_err;
            if (!read_text_file(disk_path.string(), obj_text, io_err)) {
                set_host_error(buf, std::string("load_mesh_obj read failed: ") + path_utf8);
                return 0u;
            }
        }
        if (!geai::gpu::load_obj_mesh(obj_text, r, g, b, mesh.verts, mesh.indices, parse_err)) {
            set_host_error(buf, std::string("load_mesh_obj parse failed: ") + path_utf8 + (parse_err.empty() ? "" : (": " + parse_err)));
            return 0u;
        }
    }
    mesh.bounds = compute_local_bounds_impl(mesh.verts);
    buf->custom_meshes.push_back(std::move(mesh));
    clear_host_error(buf);
    return 100u + static_cast<uint32_t>(buf->custom_meshes.size() - 1u);
}

int cb_update_mesh_3d(void* user,
                      uint32_t mesh_id,
                      const float* pos_xyz,
                      const float* norm_xyz,
                      const float* uv_xy,
                      const float* color_rgba,
                      uint32_t vertex_count,
                      const uint32_t* indices,
                      uint32_t index_count) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (mesh_id < 100u || (mesh_id - 100u) >= buf->custom_meshes.size()) {
        record_anomaly(buf, "update_mesh_3d", "invalid mesh_id (must be >= 100 and allocated)");
        set_host_error(buf, "update_mesh_3d: invalid mesh_id");
        return 0;
    }
    if (!pos_xyz || !indices || vertex_count == 0u || index_count < 3u ||
        (index_count % 3u) != 0u || vertex_count > 500000u || index_count > 3000000u) {
        record_anomaly(buf, "update_mesh_3d", "invalid vertex or index buffer parameters");
        set_host_error(buf, "update_mesh_3d: invalid vertex or index buffer parameters");
        return 0;
    }
    for (uint32_t i = 0u; i < index_count; ++i) {
        if (indices[i] >= vertex_count) {
            record_anomaly(buf, "update_mesh_3d", "index out of range");
            set_host_error(buf, "update_mesh_3d: index out of range");
            return 0;
        }
    }
    std::vector<geai::gpu::MeshVertex3D> verts;
    verts.resize(vertex_count);
    for (uint32_t i = 0u; i < vertex_count; ++i) {
        auto& v = verts[i];
        v.px = pos_xyz[i * 3u + 0u];
        v.py = pos_xyz[i * 3u + 1u];
        v.pz = pos_xyz[i * 3u + 2u];
        v.nx = norm_xyz ? norm_xyz[i * 3u + 0u] : 0.0f;
        v.ny = norm_xyz ? norm_xyz[i * 3u + 1u] : 1.0f;
        v.nz = norm_xyz ? norm_xyz[i * 3u + 2u] : 0.0f;
        v.r = color_rgba ? color_rgba[i * 4u + 0u] : 1.0f;
        v.g = color_rgba ? color_rgba[i * 4u + 1u] : 1.0f;
        v.b = color_rgba ? color_rgba[i * 4u + 2u] : 1.0f;
        v.a = color_rgba ? color_rgba[i * 4u + 3u] : 1.0f;
        v.u = uv_xy ? uv_xy[i * 2u + 0u] : 0.0f;
        v.v = uv_xy ? uv_xy[i * 2u + 1u] : 0.0f;
        if (!finite_f32(v.px) || !finite_f32(v.py) || !finite_f32(v.pz) ||
            !finite_f32(v.nx) || !finite_f32(v.ny) || !finite_f32(v.nz) ||
            !finite_f32(v.r) || !finite_f32(v.g) || !finite_f32(v.b) || !finite_f32(v.a) ||
            !finite_f32(v.u) || !finite_f32(v.v)) {
            record_anomaly(buf, "update_mesh_3d", "non-finite vertex attribute");
            set_host_error(buf, "update_mesh_3d: non-finite vertex attribute");
            return 0;
        }
    }
    BuiltinMesh3D& target = buf->custom_meshes[mesh_id - 100u];
    target.verts = std::move(verts);
    target.indices.assign(indices, indices + index_count);
    target.bounds = compute_local_bounds_impl(target.verts);
    clear_host_error(buf);
    return 1;
}

uint32_t register_deferred_encoded_texture(FrameCaptureBuffer* buf,
                                           const std::vector<u8>& bytes,
                                           bool pixel_art) {
    if (buf == nullptr) {
        return 0u;
    }
    if (bytes.empty()) {
        set_host_error(buf, "register_deferred_encoded_texture: empty encoded image bytes");
        return 0u;
    }
    DeferredTexture dt{};
    dt.encoded_image_bytes = bytes;
    dt.pixel_art = pixel_art;
    if (!buf->free_texture_slots.empty()) {
        const u32 slot = buf->free_texture_slots.back();
        buf->free_texture_slots.pop_back();
        if (slot < buf->textures.size()) {
            buf->textures[slot] = std::move(dt);
            return slot + 1u;
        }
    }
    if (buf->textures.size() >= 1024u) {
        ++buf->anomalies;
        set_host_error(buf, "register_deferred_encoded_texture: texture slot limit (1024) reached");
        return 0u;
    }
    buf->textures.push_back(std::move(dt));
    return static_cast<uint32_t>(buf->textures.size());
}

}  // namespace

// ============================================================================
// OBJ / Custom / Skinned Mesh & GLB Loader Callbacks
// ============================================================================

uint32_t cb_load_mesh_obj(void* user, const char* path_utf8, float r, float g, float b) {
    return load_mesh_internal(user, path_utf8, r, g, b, false);
}

uint32_t cb_create_mesh_3d(void* user,
                           const float* pos_xyz,
                           const float* norm_xyz,
                           const float* uv_xy,
                           const float* col_rgba,
                           uint32_t vert_count,
                           const uint32_t* indices,
                           uint32_t index_count) {
    if (!user) {
        return 0u;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (frame_buffer->custom_meshes.size() >= 128u) {
        ++frame_buffer->anomalies;
        set_host_error(frame_buffer, "create_mesh_3d: custom mesh slot limit (128) reached");
        return 0u;
    }
    const char* validation_reason = nullptr;
    if (!validate_mesh_buffers(pos_xyz, vert_count, indices, index_count, 500000u, 3000000u, validation_reason)) {
        if (pos_xyz && indices && vert_count > 0u && index_count >= 3u && (index_count % 3u) == 0u) {
            ++frame_buffer->anomalies;
        }
        set_host_error(frame_buffer, std::string("create_mesh_3d: ") + validation_reason);
        return 0u;
    }
    BuiltinMesh3D mesh{};
    mesh.verts.resize(vert_count);
    for (uint32_t i = 0u; i < vert_count; ++i) {
        auto& vert = mesh.verts[i];
        vert.px = pos_xyz[i * 3u + 0u];
        vert.py = pos_xyz[i * 3u + 1u];
        vert.pz = pos_xyz[i * 3u + 2u];
        vert.nx = norm_xyz ? norm_xyz[i * 3u + 0u] : 0.0f;
        vert.ny = norm_xyz ? norm_xyz[i * 3u + 1u] : 1.0f;
        vert.nz = norm_xyz ? norm_xyz[i * 3u + 2u] : 0.0f;
        vert.r = col_rgba ? col_rgba[i * 4u + 0u] : 1.0f;
        vert.g = col_rgba ? col_rgba[i * 4u + 1u] : 1.0f;
        vert.b = col_rgba ? col_rgba[i * 4u + 2u] : 1.0f;
        vert.a = col_rgba ? col_rgba[i * 4u + 3u] : 1.0f;
        vert.u = uv_xy ? uv_xy[i * 2u + 0u] : 0.0f;
        vert.v = uv_xy ? uv_xy[i * 2u + 1u] : 0.0f;
        if (!finite_f32(vert.px) || !finite_f32(vert.py) || !finite_f32(vert.pz) ||
            !finite_f32(vert.nx) || !finite_f32(vert.ny) || !finite_f32(vert.nz) ||
            !finite_f32(vert.r) || !finite_f32(vert.g) || !finite_f32(vert.b) || !finite_f32(vert.a) ||
            !finite_f32(vert.u) || !finite_f32(vert.v)) {
            ++frame_buffer->anomalies;
            set_host_error(frame_buffer, "create_mesh_3d: non-finite vertex attribute");
            return 0u;
        }
    }
    mesh.indices.assign(indices, indices + index_count);
    mesh.bounds = compute_local_bounds_impl(mesh.verts);
    frame_buffer->custom_meshes.push_back(std::move(mesh));
    clear_host_error(frame_buffer);
    // Offset by 100 so custom meshes never collide with built-in primitive IDs (0..7).
    return 100u + static_cast<uint32_t>(frame_buffer->custom_meshes.size() - 1u);
}

int cb_update_mesh_3d(void* user,
                      uint32_t mesh_id,
                      const float* pos_xyz,
                      const float* norm_xyz,
                      const float* uv_xy,
                      const float* color_rgba,
                      uint32_t vertex_count,
                      const uint32_t* indices,
                      uint32_t index_count) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (mesh_id < 100u || (mesh_id - 100u) >= frame_buffer->custom_meshes.size()) {
        record_anomaly(frame_buffer, "update_mesh_3d", "invalid mesh_id (must be >= 100 and allocated)");
        set_host_error(frame_buffer, "update_mesh_3d: invalid mesh_id");
        return 0;
    }
    const char* validation_reason = nullptr;
    if (!validate_mesh_buffers(pos_xyz, vertex_count, indices, index_count, 500000u, 3000000u, validation_reason)) {
        record_anomaly(frame_buffer, "update_mesh_3d", validation_reason);
        set_host_error(frame_buffer, std::string("update_mesh_3d: ") + validation_reason);
        return 0;
    }
    std::vector<geai::gpu::MeshVertex3D> verts;
    verts.resize(vertex_count);
    for (uint32_t i = 0u; i < vertex_count; ++i) {
        auto& vert = verts[i];
        vert.px = pos_xyz[i * 3u + 0u];
        vert.py = pos_xyz[i * 3u + 1u];
        vert.pz = pos_xyz[i * 3u + 2u];
        vert.nx = norm_xyz ? norm_xyz[i * 3u + 0u] : 0.0f;
        vert.ny = norm_xyz ? norm_xyz[i * 3u + 1u] : 1.0f;
        vert.nz = norm_xyz ? norm_xyz[i * 3u + 2u] : 0.0f;
        vert.r = color_rgba ? color_rgba[i * 4u + 0u] : 1.0f;
        vert.g = color_rgba ? color_rgba[i * 4u + 1u] : 1.0f;
        vert.b = color_rgba ? color_rgba[i * 4u + 2u] : 1.0f;
        vert.a = color_rgba ? color_rgba[i * 4u + 3u] : 1.0f;
        vert.u = uv_xy ? uv_xy[i * 2u + 0u] : 0.0f;
        vert.v = uv_xy ? uv_xy[i * 2u + 1u] : 0.0f;
        if (!finite_f32(vert.px) || !finite_f32(vert.py) || !finite_f32(vert.pz) ||
            !finite_f32(vert.nx) || !finite_f32(vert.ny) || !finite_f32(vert.nz) ||
            !finite_f32(vert.r) || !finite_f32(vert.g) || !finite_f32(vert.b) || !finite_f32(vert.a) ||
            !finite_f32(vert.u) || !finite_f32(vert.v)) {
            record_anomaly(frame_buffer, "update_mesh_3d", "non-finite vertex attribute");
            set_host_error(frame_buffer, "update_mesh_3d: non-finite vertex attribute");
            return 0;
        }
    }
    BuiltinMesh3D& target = frame_buffer->custom_meshes[mesh_id - 100u];
    target.verts = std::move(verts);
    target.indices.assign(indices, indices + index_count);
    target.bounds = compute_local_bounds_impl(target.verts);
    clear_host_error(frame_buffer);
    return 1;
}

uint32_t cb_load_mesh_glb(void* user, const char* path_utf8) {
    return load_mesh_internal(user, path_utf8, 1.0f, 1.0f, 1.0f, true);
}

uint32_t cb_create_skinned_mesh_3d(void* user,
                                   const float* pos_xyz,
                                   const float* norm_xyz,
                                   const float* uv_xy,
                                   const float* col_rgba,
                                   const uint32_t* bone_idx4,
                                   const float* bone_weight4,
                                   uint32_t vert_count,
                                   const uint32_t* indices,
                                   uint32_t index_count) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!pos_xyz || !indices || vert_count == 0u || index_count < 3u ||
        (index_count % 3u) != 0u || vert_count > 200000u || index_count > 1200000u) {
        set_host_error(buf, "create_skinned_mesh_3d: invalid vertex or index buffer parameters");
        return 0u;
    }
    if (buf->skinned_meshes.size() >= 128u) {
        ++buf->anomalies;
        set_host_error(buf, "create_skinned_mesh_3d: skinned mesh slot limit (128) reached");
        return 0u;
    }
    for (uint32_t i = 0u; i < index_count; ++i) {
        if (indices[i] >= vert_count) {
            ++buf->anomalies;
            set_host_error(buf, "create_skinned_mesh_3d: index out of range");
            return 0u;
        }
    }
    CustomSkinnedMesh3D mesh{};
    mesh.verts.resize(vert_count);
    for (uint32_t i = 0u; i < vert_count; ++i) {
        auto& v = mesh.verts[i];
        v.px = pos_xyz[i * 3u + 0u]; v.py = pos_xyz[i * 3u + 1u]; v.pz = pos_xyz[i * 3u + 2u];
        v.nx = norm_xyz ? norm_xyz[i * 3u + 0u] : 0.0f;
        v.ny = norm_xyz ? norm_xyz[i * 3u + 1u] : 1.0f;
        v.nz = norm_xyz ? norm_xyz[i * 3u + 2u] : 0.0f;
        v.r = col_rgba ? col_rgba[i * 4u + 0u] : 1.0f;
        v.g = col_rgba ? col_rgba[i * 4u + 1u] : 1.0f;
        v.b = col_rgba ? col_rgba[i * 4u + 2u] : 1.0f;
        v.a = col_rgba ? col_rgba[i * 4u + 3u] : 1.0f;
        v.u = uv_xy ? uv_xy[i * 2u + 0u] : 0.0f;
        v.v = uv_xy ? uv_xy[i * 2u + 1u] : 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) {
            v.bone_idx[k] = bone_idx4 ? std::min(bone_idx4[i * 4u + k], geai::gpu::kMaxBones - 1u) : 0u;
            v.bone_weight[k] = bone_weight4 ? bone_weight4[i * 4u + k] : (k == 0u ? 1.0f : 0.0f);
        }
        if (!finite_f32(v.px) || !finite_f32(v.py) || !finite_f32(v.pz) ||
            !finite_f32(v.nx) || !finite_f32(v.ny) || !finite_f32(v.nz) ||
            !finite_f32(v.r) || !finite_f32(v.g) || !finite_f32(v.b) || !finite_f32(v.a) ||
            !finite_f32(v.u) || !finite_f32(v.v) ||
            !finite_f32(v.bone_weight[0]) || !finite_f32(v.bone_weight[1]) ||
            !finite_f32(v.bone_weight[2]) || !finite_f32(v.bone_weight[3])) {
            ++buf->anomalies;
            set_host_error(buf, "create_skinned_mesh_3d: non-finite vertex attribute");
            return 0u;
        }
    }
    mesh.indices.assign(indices, indices + index_count);
    mesh.bounds = compute_local_bounds_impl(mesh.verts);
    buf->skinned_meshes.push_back(std::move(mesh));
    clear_host_error(buf);
    return static_cast<uint32_t>(buf->skinned_meshes.size());  // 1-based handle
}

// ============================================================================
// GLB Scene Loading & Skeletal Animation Sampling / Blending
// ============================================================================

uint32_t cb_load_glb_scene(void* user, const char* path_utf8, GeaiGlbSceneInfo* out_info) {
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf == nullptr) {
        return 0u;
    }
    if (path_utf8 == nullptr || path_utf8[0] == '\0') {
        set_host_error(buf, "load_glb_scene: empty path");
        return 0u;
    }
    std::filesystem::path disk_path;
    std::string path_err;
    if (!resolve_sandboxed_asset_path(*buf, path_utf8, disk_path, path_err)) {
        set_host_error(buf, "load_glb_scene: " + path_err);
        return 0u;
    }
    if (buf->glb_scenes.size() >= 64u || buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        set_host_error(buf, "load_glb_scene: scene or custom mesh limit reached");
        return 0u;
    }

    geai::gltf::GltfScene scene;
    std::string err;
    std::vector<u8> pak_bytes;
    const bool in_pak = try_read_mounted_pak(*buf, path_utf8, pak_bytes);
    const bool loaded = in_pak
        ? (!pak_bytes.empty() && geai::gltf::load_glb_scene_memory(pak_bytes.data(), pak_bytes.size(), scene, err))
        : geai::gltf::load_glb_scene_file(disk_path.string(), scene, err);
    if (!loaded || scene.verts.empty() || scene.indices.empty()) {
        ++buf->anomalies;
        set_host_error(buf, std::string("load_glb_scene failed: ") + path_utf8 + (err.empty() ? "" : (": " + err)));
        return 0u;
    }

    BuiltinMesh3D static_mesh;
    static_mesh.verts = scene.verts;
    static_mesh.indices = scene.indices;
    static_mesh.bounds = compute_local_bounds_impl(static_mesh.verts);
    buf->custom_meshes.push_back(std::move(static_mesh));
    const u32 mesh_id = 100u + static_cast<u32>(buf->custom_meshes.size() - 1u);

    u32 skinned_mesh_id = 0u;
    if (!scene.skin_weights.empty() && scene.skin_weights.size() == scene.verts.size() &&
        buf->skinned_meshes.size() < 128u) {
        CustomSkinnedMesh3D sk_mesh;
        sk_mesh.verts.resize(scene.verts.size());
        for (usize i = 0u; i < scene.verts.size(); ++i) {
            const auto& v = scene.verts[i];
            const auto& sw = scene.skin_weights[i];
            auto& dst = sk_mesh.verts[i];
            dst.px = v.px; dst.py = v.py; dst.pz = v.pz;
            dst.nx = v.nx; dst.ny = v.ny; dst.nz = v.nz;
            dst.r = v.r; dst.g = v.g; dst.b = v.b; dst.a = v.a;
            dst.u = v.u; dst.v = v.v;
            for (u32 k = 0u; k < 4u; ++k) {
                dst.bone_idx[k] = std::min(sw.joints[k], geai::gpu::kMaxBones - 1u);
                dst.bone_weight[k] = sw.weights[k];
            }
        }
        sk_mesh.indices = scene.indices;
        sk_mesh.bounds = compute_local_bounds_impl(sk_mesh.verts);
        buf->skinned_meshes.push_back(std::move(sk_mesh));
        skinned_mesh_id = static_cast<u32>(buf->skinned_meshes.size());
    }

    u32 albedo_tex_id = 0u;
    u32 normal_tex_id = 0u;
    u32 orm_tex_id = 0u;
    f32 roughness = 0.5f;
    f32 metallic = 0.0f;
    f32 emissive = 0.0f;
    if (!scene.materials.empty()) {
        const auto& mat = scene.materials[0u];
        roughness = std::clamp(mat.roughness, 0.05f, 1.0f);
        metallic = std::clamp(mat.metallic, 0.0f, 1.0f);
        emissive = std::max({mat.emissive[0], mat.emissive[1], mat.emissive[2], 0.0f});
        if (mat.albedo_image_idx >= 0 && static_cast<usize>(mat.albedo_image_idx) < scene.images.size()) {
            albedo_tex_id = register_deferred_encoded_texture(
                buf, scene.images[static_cast<usize>(mat.albedo_image_idx)].bytes, false);
        }
        if (mat.normal_image_idx >= 0 && static_cast<usize>(mat.normal_image_idx) < scene.images.size()) {
            normal_tex_id = register_deferred_encoded_texture(
                buf, scene.images[static_cast<usize>(mat.normal_image_idx)].bytes, false);
        }
        if (mat.orm_image_idx >= 0 && static_cast<usize>(mat.orm_image_idx) < scene.images.size()) {
            orm_tex_id = register_deferred_encoded_texture(
                buf, scene.images[static_cast<usize>(mat.orm_image_idx)].bytes, false);
        }
    }

    const u32 bone_count = scene.skins.empty()
                               ? 0u
                               : static_cast<u32>(std::min<usize>(scene.skins[0u].joint_nodes.size(), 64u));
    const u32 anim_count = static_cast<u32>(scene.animations.size());

    if (out_info != nullptr) {
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->mesh_id = mesh_id;
        out_info->skinned_mesh_id = skinned_mesh_id;
        out_info->albedo_tex_id = albedo_tex_id;
        out_info->normal_tex_id = normal_tex_id;
        out_info->orm_tex_id = orm_tex_id;
        out_info->roughness = roughness;
        out_info->metallic = metallic;
        out_info->emissive = emissive;
        out_info->bone_count = bone_count;
        out_info->anim_count = anim_count;
        out_info->bounds_min[0] = scene.bounds_min.x;
        out_info->bounds_min[1] = scene.bounds_min.y;
        out_info->bounds_min[2] = scene.bounds_min.z;
        out_info->bounds_max[0] = scene.bounds_max.x;
        out_info->bounds_max[1] = scene.bounds_max.y;
        out_info->bounds_max[2] = scene.bounds_max.z;
    }

    buf->glb_scenes.push_back(std::move(scene));
    clear_host_error(buf);
    return static_cast<uint32_t>(buf->glb_scenes.size());
}

uint32_t cb_sample_glb_animation(void* user,
                                 uint32_t scene_id,
                                 uint32_t anim_index,
                                 float time_sec,
                                 uint32_t loop,
                                 float* out_bone_matrices_16,
                                 uint32_t max_bones) {
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf == nullptr) {
        return 0u;
    }
    if (out_bone_matrices_16 == nullptr || max_bones == 0u || !finite_f32(time_sec)) {
        set_host_error(buf, "sample_glb_animation: invalid output buffer, max_bones, or non-finite time");
        return 0u;
    }
    if (scene_id == 0u || scene_id > buf->glb_scenes.size()) {
        set_host_error(buf, "sample_glb_animation: invalid scene_id");
        return 0u;
    }
    const auto& scene = buf->glb_scenes[scene_id - 1u];
    if (scene.skins.empty() || anim_index >= scene.animations.size()) {
        set_host_error(buf, "sample_glb_animation: scene has no skin or animation index out of range");
        return 0u;
    }

    std::vector<geai::gpu::Mat4> bones;
    geai::gltf::evaluate_skin_matrices(scene, 0u, anim_index, time_sec, loop != 0u, bones);
    const u32 count = static_cast<u32>(
        std::min<usize>({bones.size(), static_cast<usize>(max_bones), 64u}));
    for (u32 j = 0u; j < count; ++j) {
        std::memcpy(out_bone_matrices_16 + static_cast<usize>(j) * 16u, bones[j].m, 16u * sizeof(f32));
    }
    clear_host_error(buf);
    return count;
}

uint32_t cb_blend_glb_animations(void* user,
                                 uint32_t scene_id,
                                 uint32_t anim_a, float time_a,
                                 uint32_t anim_b, float time_b,
                                 float blend_alpha,
                                 uint32_t loop,
                                 float* out_bone_matrices_16,
                                 uint32_t max_bones) {
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf == nullptr) {
        return 0u;
    }
    if (out_bone_matrices_16 == nullptr || max_bones == 0u ||
        !finite_f32(time_a) || !finite_f32(time_b) || !finite_f32(blend_alpha)) {
        set_host_error(buf, "blend_glb_animations: invalid output buffer, max_bones, or non-finite time/alpha");
        return 0u;
    }
    if (scene_id == 0u || scene_id > buf->glb_scenes.size()) {
        set_host_error(buf, "blend_glb_animations: invalid scene_id");
        return 0u;
    }
    const auto& scene = buf->glb_scenes[scene_id - 1u];
    if (scene.skins.empty() || anim_a >= scene.animations.size() || anim_b >= scene.animations.size()) {
        set_host_error(buf, "blend_glb_animations: scene has no skin or animation index out of range");
        return 0u;
    }

    const f32 alpha = std::clamp(blend_alpha, 0.0f, 1.0f);
    const f32 inv_alpha = 1.0f - alpha;
    std::vector<geai::gpu::Mat4> mats_a;
    std::vector<geai::gpu::Mat4> mats_b;
    geai::gltf::evaluate_skin_matrices(scene, 0u, anim_a, time_a, loop != 0u, mats_a);
    geai::gltf::evaluate_skin_matrices(scene, 0u, anim_b, time_b, loop != 0u, mats_b);

    const u32 count = static_cast<u32>(
        std::min<usize>({mats_a.size(), mats_b.size(), static_cast<usize>(max_bones), 64u}));

    for (u32 j = 0u; j < count; ++j) {
        f32 ta[3]{}, qa[4]{}, sa[3]{};
        f32 tb[3]{}, qb[4]{}, sb[3]{};
        geai::gltf::detail::decompose_trs_row_major(mats_a[j], ta, qa, sa);
        geai::gltf::detail::decompose_trs_row_major(mats_b[j], tb, qb, sb);

        f32 t[3]{
            inv_alpha * ta[0] + alpha * tb[0],
            inv_alpha * ta[1] + alpha * tb[1],
            inv_alpha * ta[2] + alpha * tb[2],
        };
        f32 s[3]{
            inv_alpha * sa[0] + alpha * sb[0],
            inv_alpha * sa[1] + alpha * sb[1],
            inv_alpha * sa[2] + alpha * sb[2],
        };
        f32 q[4]{};
        geai::gltf::detail::quat_slerp(qa, qb, alpha, q);

        const geai::gpu::Mat4 blended = geai::gltf::detail::make_trs_row_major(t, q, s);
        std::memcpy(out_bone_matrices_16 + static_cast<usize>(j) * 16u, blended.m, 16u * sizeof(f32));
    }
    clear_host_error(buf);
    return count;
}

// ============================================================================
// ABI v5.3 Procedural 3D Terrain & 3D Spline Bridges
// ============================================================================

uint32_t cb_create_terrain_3d(void* user, const GeaiTerrainConfig3D* cfg, uint32_t* out_mesh_id) {
    if (out_mesh_id) {
        *out_mesh_id = 0u;
    }
    if (!user || !cfg) {
        if (user) {
            auto* buf = static_cast<FrameCaptureBuffer*>(user);
            record_anomaly(buf, "create_terrain_3d", "null config");
            set_host_error(buf, "create_terrain_3d: null config");
        }
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cfg->cell_size) || !finite_f32(cfg->max_height) || !finite_f32(cfg->noise_scale)) {
        record_anomaly(buf, "create_terrain_3d", "non-finite terrain config parameter");
        set_host_error(buf, "create_terrain_3d: non-finite terrain config parameter");
        return 0u;
    }
    if (buf->terrains_3d.size() >= 32u) {
        record_anomaly(buf, "create_terrain_3d", "terrain slot limit (32) reached");
        set_host_error(buf, "create_terrain_3d: terrain slot limit (32) reached");
        return 0u;
    }
    if (buf->custom_meshes.size() >= 128u) {
        record_anomaly(buf, "create_terrain_3d", "custom mesh slot limit (128) reached");
        set_host_error(buf, "create_terrain_3d: custom mesh slot limit (128) reached");
        return 0u;
    }

    geai::terrain::TerrainConfig tcfg{};
    tcfg.grid_x = cfg->grid_x;
    tcfg.grid_z = cfg->grid_z;
    tcfg.cell_size = cfg->cell_size;
    tcfg.max_height = cfg->max_height;
    tcfg.noise_scale = cfg->noise_scale;
    tcfg.octaves = cfg->octaves;
    tcfg.seed = cfg->seed;
    tcfg.island_falloff = (cfg->island_falloff != 0u);

    geai::terrain::TerrainGrid grid{};
    grid.generate(tcfg);
    if (!grid.is_valid()) {
        set_host_error(buf, "create_terrain_3d: generated terrain grid is invalid");
        return 0u;
    }

    BuiltinMesh3D mesh{};
    grid.build_mesh(mesh.verts, mesh.indices);
    if (mesh.verts.empty() || mesh.indices.empty()) {
        set_host_error(buf, "create_terrain_3d: built terrain mesh is empty");
        return 0u;
    }
    mesh.bounds = compute_local_bounds_impl(mesh.verts);
    buf->custom_meshes.push_back(std::move(mesh));
    const uint32_t mesh_id = 100u + static_cast<uint32_t>(buf->custom_meshes.size() - 1u);

    buf->terrains_3d.push_back(std::move(grid));
    if (out_mesh_id) {
        *out_mesh_id = mesh_id;
    }
    clear_host_error(buf);
    return static_cast<uint32_t>(buf->terrains_3d.size());  // 1-based handle
}

int cb_terrain_3d_sample_height(void* user,
                                uint32_t terrain_id,
                                float world_x,
                                float world_z,
                                float* out_y,
                                float* out_nx,
                                float* out_ny,
                                float* out_nz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (terrain_id == 0u || terrain_id > buf->terrains_3d.size()) {
        set_host_error(buf, "terrain_3d_sample_height: invalid terrain_id");
        return 0;
    }
    if (!finite_f32(world_x) || !finite_f32(world_z)) {
        record_anomaly(buf, "terrain_3d_sample_height", "non-finite world coordinates");
        set_host_error(buf, "terrain_3d_sample_height: non-finite world coordinates");
        return 0;
    }
    const auto& grid = buf->terrains_3d[terrain_id - 1u];
    const f32 h = grid.sample_height(world_x, world_z);
    const auto n = grid.sample_normal(world_x, world_z);
    if (out_y) *out_y = h;
    if (out_nx) *out_nx = n.x;
    if (out_ny) *out_ny = n.y;
    if (out_nz) *out_nz = n.z;
    clear_host_error(buf);
    return 1;
}

uint32_t cb_spline_3d_create(void* user,
                             const float* xyz_points,
                             uint32_t point_count,
                             uint32_t closed) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!xyz_points || point_count < 2u || point_count > 4096u) {
        record_anomaly(buf, "spline_3d_create", "invalid points buffer or point_count (2..4096)");
        set_host_error(buf, "spline_3d_create: invalid points buffer or point_count (2..4096)");
        return 0u;
    }
    for (uint32_t i = 0u; i < point_count; ++i) {
        const f32 px = xyz_points[i * 3u + 0u];
        const f32 py = xyz_points[i * 3u + 1u];
        const f32 pz = xyz_points[i * 3u + 2u];
        if (!finite_f32(px) || !finite_f32(py) || !finite_f32(pz)) {
            record_anomaly(buf, "spline_3d_create", "non-finite control point");
            set_host_error(buf, "spline_3d_create: non-finite control point");
            return 0u;
        }
    }

    usize slot_idx = buf->splines_3d.size();
    for (usize i = 0u; i < buf->splines_3d.size(); ++i) {
        if (!buf->splines_3d[i].active) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == buf->splines_3d.size()) {
        if (buf->splines_3d.size() >= 128u) {
            record_anomaly(buf, "spline_3d_create", "spline slot limit (128) reached");
            set_host_error(buf, "spline_3d_create: spline slot limit (128) reached");
            return 0u;
        }
        buf->splines_3d.emplace_back();
    }

    SplineSlot& slot = buf->splines_3d[slot_idx];
    slot.spline.clear();
    for (uint32_t i = 0u; i < point_count; ++i) {
        slot.spline.add_point({
            xyz_points[i * 3u + 0u],
            xyz_points[i * 3u + 1u],
            xyz_points[i * 3u + 2u],
        });
    }
    slot.spline.set_closed(closed != 0u);
    slot.active = true;
    clear_host_error(buf);
    return static_cast<uint32_t>(slot_idx + 1u);  // 1-based handle
}

int cb_spline_3d_sample(void* user,
                        uint32_t spline_id,
                        float t,
                        float* out_px,
                        float* out_py,
                        float* out_pz,
                        float* out_tx,
                        float* out_ty,
                        float* out_tz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (spline_id == 0u || spline_id > buf->splines_3d.size() || !buf->splines_3d[spline_id - 1u].active) {
        set_host_error(buf, "spline_3d_sample: invalid or inactive spline_id");
        return 0;
    }
    if (!finite_f32(t)) {
        record_anomaly(buf, "spline_3d_sample", "non-finite parameter t");
        set_host_error(buf, "spline_3d_sample: non-finite parameter t");
        return 0;
    }
    const auto& spline = buf->splines_3d[spline_id - 1u].spline;
    const auto pos = spline.evaluate(t);
    const auto tan = spline.tangent(t);
    if (out_px) *out_px = pos.x;
    if (out_py) *out_py = pos.y;
    if (out_pz) *out_pz = pos.z;
    if (out_tx) *out_tx = tan.x;
    if (out_ty) *out_ty = tan.y;
    if (out_tz) *out_tz = tan.z;
    clear_host_error(buf);
    return 1;
}

int cb_spline_3d_destroy(void* user, uint32_t spline_id) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (spline_id == 0u || spline_id > buf->splines_3d.size() || !buf->splines_3d[spline_id - 1u].active) {
        set_host_error(buf, "spline_3d_destroy: invalid or inactive spline_id");
        return 0;
    }
    buf->splines_3d[spline_id - 1u].spline.clear();
    buf->splines_3d[spline_id - 1u].active = false;
    clear_host_error(buf);
    return 1;
}

}  // namespace geai::agent
