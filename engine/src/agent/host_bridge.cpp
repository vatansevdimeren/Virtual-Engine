#include "agent/host_bridge.hpp"
#include "agent/agent_common.hpp"

#include "geai/gltf.hpp"
#include "geai/picture.hpp"
#include "geai/world_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace geai::agent {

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
    initialized = true;
}

void cb_set_camera_2d(void* user, float center_x, float center_y, float view_w, float view_h, float ambient) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(center_x) || !finite_f32(center_y) || !finite_f32(view_w) ||
        !finite_f32(view_h) || !finite_f32(ambient) || view_w <= 0.0f || view_h <= 0.0f) {
        ++buf->anomalies;
        return;
    }
    buf->camera.center_x = center_x;
    buf->camera.center_y = center_y;
    buf->camera.view_height = view_h;
    buf->camera.view_width = (buf->target_aspect > 0.01f) ? (view_h * buf->target_aspect) : view_w;
    buf->ambient_intensity = std::clamp(ambient, 0.0f, 1.0f);
}

void cb_emit_ui_rect(void* user, float x, float y, float w, float h, float r, float g, float b, float a) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(w) || !finite_f32(h) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b) || !finite_f32(a) ||
        w <= 0.0f || h <= 0.0f) {
        ++buf->anomalies;
        return;
    }
    if (buf->ui_rects.size() >= kMaxFrameQuads) {
        ++buf->anomalies;
        return;
    }
    buf->ui_rects.push_back(UiRectDraw{x, y, w, h, r, g, b, a});
}

void cb_emit_quad(void* user, const GeaiDrawQuad* q) {
    if (!user || !q) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(q->x) || !finite_f32(q->y) || !finite_f32(q->w) || !finite_f32(q->h) ||
        !finite_f32(q->rot) || !finite_f32(q->r) || !finite_f32(q->g) || !finite_f32(q->b) ||
        !finite_f32(q->a) || !finite_f32(q->emissive) ||
        !finite_f32(q->u0) || !finite_f32(q->v0) || !finite_f32(q->u1) || !finite_f32(q->v1)) {
        ++buf->anomalies;
        return;
    }
    if (buf->quads.size() >= kMaxFrameQuads) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::Quad2D out{};
    out.x = q->x;
    out.y = q->y;
    out.w = q->w;
    out.h = q->h;
    out.rotation = q->rot;
    out.r = q->r;
    out.g = q->g;
    out.b = q->b;
    out.a = q->a;
    out.emissive = q->emissive;
    out.texture_id = q->texture_id;
    out.u0 = q->u0;
    out.v0 = q->v0;
    out.u1 = q->u1;
    out.v1 = q->v1;
    out.blend = (q->blend_mode == static_cast<uint32_t>(GEAI_BLEND_ADDITIVE))
                    ? geai::gpu::BlendMode::Additive
                    : geai::gpu::BlendMode::Alpha;
    buf->quads.push_back(out);
}

void cb_emit_light(void* user, const GeaiPointLight* l) {
    if (!user || !l) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(l->x) || !finite_f32(l->y) || !finite_f32(l->radius) ||
        !finite_f32(l->intensity) || !finite_f32(l->r) || !finite_f32(l->g) || !finite_f32(l->b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->lights.size() >= kMaxFrameLights) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::PointLight2D out{};
    out.x = l->x;
    out.y = l->y;
    out.radius = l->radius;
    out.intensity = l->intensity;
    out.r = l->r;
    out.g = l->g;
    out.b = l->b;
    buf->lights.push_back(out);
}

void cb_emit_debug_box(void* user, const GeaiDebugBox* b) {
    if (!user || !b) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(b->min_x) || !finite_f32(b->min_y) || !finite_f32(b->max_x) || !finite_f32(b->max_y) ||
        !finite_f32(b->r) || !finite_f32(b->g) || !finite_f32(b->b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->debug_boxes.size() >= kMaxFrameDebugBoxes) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::DebugBox2D out{};
    out.min_x = b->min_x;
    out.min_y = b->min_y;
    out.max_x = b->max_x;
    out.max_y = b->max_y;
    out.r = b->r;
    out.g = b->g;
    out.b = b->b;
    buf->debug_boxes.push_back(out);
}

void cb_emit_text(void* user, const GeaiDrawText* text) {
    if (!user || !text || !text->text || text->text[0] == '\0') {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(text->x) || !finite_f32(text->y) || !finite_f32(text->scale) ||
        !finite_f32(text->r) || !finite_f32(text->g) || !finite_f32(text->b) || !finite_f32(text->a)) {
        ++buf->anomalies;
        return;
    }
    if (buf->texts.size() >= kMaxFrameTexts) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::TextDraw out{};
    out.x = text->x;
    out.y = text->y;
    out.scale = text->scale;
    out.r = text->r;
    out.g = text->g;
    out.b = text->b;
    out.a = text->a;
    out.text = text->text;
    buf->texts.push_back(std::move(out));
}

void cb_emit_sfx(void* user, GeaiSfxId sfx, float volume, float /*pitch*/) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (sfx == GEAI_SFX_NONE) {
        return;
    }
    ++buf->sfx_events;
    if (buf->mixer) {
        const u32 idx = static_cast<u32>(sfx);
        if (idx >= 1u && idx <= 8u) {
            const f32 vol = finite_f32(volume) ? std::clamp(volume, 0.0f, 1.0f) : 0.7f;
            buf->mixer->play(idx, vol, 0.0f);
        }
    }
}

void cb_emit_sfx_spatial(void* user, GeaiSfxId sfx, float world_x, float world_y, float volume, float pitch) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (sfx == GEAI_SFX_NONE) {
        return;
    }
    if (!finite_f32(world_x) || !finite_f32(world_y) || !finite_f32(volume) || !finite_f32(pitch)) {
        ++buf->anomalies;
        return;
    }
    ++buf->sfx_events;
    if (buf->mixer) {
        const u32 idx = static_cast<u32>(sfx);
        if (idx >= 1u && idx <= 8u) {
            const f32 base_vol = std::clamp(volume, 0.0f, 1.0f);
            const geai::audio::SpatialParams sp = geai::audio::compute_spatial_2d(
                buf->camera.center_x, buf->camera.center_y, world_x, world_y, 26.0f, base_vol);
            if (sp.gain > 0.0f) {
                buf->mixer->play_panned(idx, sp.gain, sp.pan);
            }
        }
    }
}

void cb_set_music_state(void* user, uint32_t track_id, float intensity) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(intensity)) {
        ++buf->anomalies;
        return;
    }
    buf->music_track_id = track_id;
    buf->music_intensity = std::clamp(intensity, 0.0f, 1.0f);
    {
        std::scoped_lock lock(buf->audio_mutex);
        if (buf->mixer) {
            const auto builtin = geai::audio::builtin_music();
            if (track_id == geai::audio::Mixer::kNoMusic || buf->music_intensity <= 0.0f || builtin.empty()) {
                buf->mixer->set_music(geai::audio::Mixer::kNoMusic);
            } else {
                const u32 resolved = track_id % static_cast<u32>(builtin.size());
                buf->mixer->set_music(resolved);
            }
        }
    }
}

void cb_set_camera_3d(void* user, const GeaiCamera3D* cam) {
    if (!user || !cam) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cam->px) || !finite_f32(cam->py) || !finite_f32(cam->pz) ||
        !finite_f32(cam->tx) || !finite_f32(cam->ty) || !finite_f32(cam->tz) ||
        !finite_f32(cam->ux) || !finite_f32(cam->uy) || !finite_f32(cam->uz) ||
        !finite_f32(cam->fov_deg) || !finite_f32(cam->near_z) || !finite_f32(cam->far_z) ||
        cam->fov_deg <= 0.0f || cam->fov_deg >= 179.0f || cam->near_z <= 0.0f || cam->far_z <= cam->near_z) {
        ++buf->anomalies;
        return;
    }
    buf->camera_3d.pos = {cam->px, cam->py, cam->pz};
    buf->camera_3d.target = {cam->tx, cam->ty, cam->tz};
    buf->camera_3d.up = {cam->ux, cam->uy, cam->uz};
    buf->camera_3d.fov_deg = cam->fov_deg;
    buf->camera_3d.near_z = cam->near_z;
    buf->camera_3d.far_z = cam->far_z;
    buf->has_camera_3d = true;
}

void cb_emit_mesh_3d(void* user, const GeaiMesh3DInstance* mesh) {
    if (!user || !mesh) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    bool ok = finite_f32(mesh->r) && finite_f32(mesh->g) && finite_f32(mesh->b) && finite_f32(mesh->a);
    for (int i = 0; i < 16 && ok; ++i) {
        if (!finite_f32(mesh->model_mat4[i])) {
            ok = false;
        }
    }
    if (!ok) {
        ++buf->anomalies;
        return;
    }
    if (buf->meshes_3d.size() >= kMaxFrameMeshes3D) {
        ++buf->anomalies;
        return;
    }
    buf->meshes_3d.push_back(*mesh);
}

void cb_emit_light_3d(void* user, const GeaiPointLight3D* light) {
    if (!user || !light) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(light->x) || !finite_f32(light->y) || !finite_f32(light->z) ||
        !finite_f32(light->radius) || !finite_f32(light->r) || !finite_f32(light->g) ||
        !finite_f32(light->b) || !finite_f32(light->intensity)) {
        ++buf->anomalies;
        return;
    }
    if (buf->lights_3d.size() >= kMaxFrameLights) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::PointLight3D out{};
    out.pos = {light->x, light->y, light->z};
    out.radius = light->radius;
    out.r = light->r;
    out.g = light->g;
    out.b = light->b;
    out.intensity = light->intensity;
    buf->lights_3d.push_back(out);
}

void cb_emit_spot_light_3d(void* user, const GeaiSpotLight3D* spot) {
    if (!user || !spot) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(spot->x) || !finite_f32(spot->y) || !finite_f32(spot->z) ||
        !finite_f32(spot->dir_x) || !finite_f32(spot->dir_y) || !finite_f32(spot->dir_z) ||
        !finite_f32(spot->range) || !finite_f32(spot->inner_cos) || !finite_f32(spot->outer_cos) ||
        !finite_f32(spot->r) || !finite_f32(spot->g) || !finite_f32(spot->b) ||
        !finite_f32(spot->intensity)) {
        ++buf->anomalies;
        return;
    }
    if (buf->spot_lights_3d.size() >= geai::gpu::kMaxSpotLights3D) {
        ++buf->anomalies;
        return;
    }
    f32 dx = spot->dir_x;
    f32 dy = spot->dir_y;
    f32 dz = spot->dir_z;
    const f32 dlen = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dlen > 1e-6f) {
        const f32 inv = 1.0f / dlen;
        dx *= inv;
        dy *= inv;
        dz *= inv;
    } else {
        dx = 0.0f;
        dy = -1.0f;
        dz = 0.0f;
    }
    geai::gpu::SpotLight3D out{};
    out.pos = {spot->x, spot->y, spot->z};
    out.dir = {dx, dy, dz};
    out.range = std::max(spot->range, 0.01f);
    out.inner_cos = std::clamp(spot->inner_cos, -1.0f, 1.0f);
    out.outer_cos = std::clamp(spot->outer_cos, -1.0f, 1.0f);
    if (out.outer_cos > out.inner_cos) {
        std::swap(out.inner_cos, out.outer_cos);
    }
    out.r = std::max(spot->r, 0.0f);
    out.g = std::max(spot->g, 0.0f);
    out.b = std::max(spot->b, 0.0f);
    out.intensity = std::max(spot->intensity, 0.0f);
    buf->spot_lights_3d.push_back(out);
}

void cb_log_msg(void* /*user*/, const char* msg) {
    if (msg) {
        std::cerr << "[module] " << msg << '\n';
    }
}

uint32_t cb_create_texture_rgba8(void* user, uint32_t w, uint32_t h, const uint8_t* rgba, uint32_t pixel_art) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!rgba || w == 0u || h == 0u || w > 4096u || h > 4096u) {
        buf->last_error = "create_texture_rgba8: invalid dimensions or null pixel data";
        return 0u;
    }
    if (buf->free_texture_slots.empty() && buf->textures.size() >= 1024u) {
        ++buf->anomalies;
        buf->last_error = "create_texture_rgba8: texture slot limit (1024) reached";
        return 0u;
    }
    const usize bytes = static_cast<usize>(w) * static_cast<usize>(h) * 4u;
    DeferredTexture tex{};
    tex.w = w;
    tex.h = h;
    tex.rgba.assign(rgba, rgba + bytes);
    tex.pixel_art = (pixel_art != 0u);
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
        buf->last_error = "load_texture_png: empty path";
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
                                  slot.w == 0u && slot.h == 0u;
            const bool is_failed = slot.attempted && slot.gpu_id == 0u;
            if (!is_freed && !is_failed) {
                return cached_id;
            }
        }
        buf->texture_path_cache.erase(it);
    }
    if (buf->free_texture_slots.empty() && buf->textures.size() >= 1024u) {
        ++buf->anomalies;
        buf->last_error = "load_texture_png: texture slot limit (1024) reached";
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
    return handle;
}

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

uint32_t load_mesh_internal(void* user, const char* path_utf8, float r, float g, float b, bool force_glb) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!path_utf8 || path_utf8[0] == '\0') {
        buf->last_error = "load_mesh: empty path";
        return 0u;
    }
    if (buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        buf->last_error = "load_mesh: custom mesh slot limit (128) reached";
        return 0u;
    }
    auto try_read_pak = [&](const char* vpath, std::vector<u8>& out_bytes) -> bool {
        for (auto it = buf->mounted_paks.rbegin(); it != buf->mounted_paks.rend(); ++it) {
            std::string perr;
            if ((*it)->read_entry(vpath, out_bytes, perr)) {
                return true;
            }
        }
        return false;
    };

    BuiltinMesh3D mesh{};
    std::string parse_err;
    const bool is_glb = force_glb || has_glb_extension(std::string_view(path_utf8));
    if (is_glb) {
        if (!geai::gltf::load_glb_file(path_utf8, mesh.verts, mesh.indices, parse_err)) {
            std::vector<u8> pak_bytes;
            if (!try_read_pak(path_utf8, pak_bytes) ||
                !geai::gltf::load_glb_memory(std::span<const u8>(pak_bytes.data(), pak_bytes.size()), mesh.verts, mesh.indices, parse_err)) {
                buf->last_error = std::string("load_mesh_glb failed: ") + path_utf8 + (parse_err.empty() ? "" : (": " + parse_err));
                return 0u;
            }
        }
    } else {
        std::string obj_text;
        std::string io_err;
        if (!read_text_file(path_utf8, obj_text, io_err)) {
            std::vector<u8> pak_bytes;
            if (!try_read_pak(path_utf8, pak_bytes)) {
                buf->last_error = std::string("load_mesh_obj read failed: ") + path_utf8;
                return 0u;
            }
            obj_text.assign(reinterpret_cast<const char*>(pak_bytes.data()), pak_bytes.size());
        }
        if (!geai::gpu::load_obj_mesh(obj_text, r, g, b, mesh.verts, mesh.indices, parse_err)) {
            buf->last_error = std::string("load_mesh_obj parse failed: ") + path_utf8 + (parse_err.empty() ? "" : (": " + parse_err));
            return 0u;
        }
    }
    buf->custom_meshes.push_back(std::move(mesh));
    return 100u + static_cast<uint32_t>(buf->custom_meshes.size() - 1u);
}

}  // namespace

uint32_t cb_load_mesh_obj(void* user, const char* path_utf8, float r, float g, float b) {
    return load_mesh_internal(user, path_utf8, r, g, b, false);
}

void cb_emit_occluder_2d(void* user, float min_x, float min_y, float max_x, float max_y) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(max_x) || !finite_f32(max_y)) {
        ++buf->anomalies;
        return;
    }
    if (buf->occluders.size() >= geai::gpu::kMaxOccluders2D) {
        ++buf->anomalies;
        return;
    }
    buf->occluders.push_back(geai::gpu::Occluder2D{min_x, min_y, max_x, max_y});
}

void cb_set_post_process(void* user, const GeaiPostProcess* pp) {
    if (!user || !pp) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(pp->bloom_threshold) || !finite_f32(pp->bloom_intensity) ||
        !finite_f32(pp->exposure) || !finite_f32(pp->vignette)) {
        ++buf->anomalies;
        return;
    }
    buf->post_process_override.enable_bloom = (pp->enable_bloom != 0u);
    buf->post_process_override.bloom_threshold = std::clamp(pp->bloom_threshold, 0.1f, 4.0f);
    buf->post_process_override.bloom_intensity = std::clamp(pp->bloom_intensity, 0.0f, 2.5f);
    buf->post_process_override.exposure = std::clamp(pp->exposure, 0.2f, 3.0f);
    buf->post_process_override.vignette = std::clamp(pp->vignette, 0.0f, 1.0f);
    buf->has_post_process_override = true;
}

void cb_set_fog_3d(void* user, const GeaiFog3D* fog) {
    if (!user || !fog) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(fog->start) || !finite_f32(fog->end) ||
        !finite_f32(fog->r) || !finite_f32(fog->g) || !finite_f32(fog->b)) {
        ++buf->anomalies;
        return;
    }
    buf->fog_3d_override.enabled = (fog->enabled != 0u);
    buf->fog_3d_override.start = std::clamp(fog->start, 0.5f, 500.0f);
    buf->fog_3d_override.end = std::max(buf->fog_3d_override.start + 1.0f, std::clamp(fog->end, 1.0f, 1000.0f));
    buf->fog_3d_override.r = std::clamp(fog->r, 0.0f, 1.0f);
    buf->fog_3d_override.g = std::clamp(fog->g, 0.0f, 1.0f);
    buf->fog_3d_override.b = std::clamp(fog->b, 0.0f, 1.0f);
    buf->has_fog_3d_override = true;
}

void cb_set_skybox_3d(void* user, const GeaiSkybox3D* sky) {
    if (!user || !sky) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(sky->zenith_r) || !finite_f32(sky->zenith_g) || !finite_f32(sky->zenith_b) ||
        !finite_f32(sky->horizon_r) || !finite_f32(sky->horizon_g) || !finite_f32(sky->horizon_b) ||
        !finite_f32(sky->ground_r) || !finite_f32(sky->ground_g) || !finite_f32(sky->ground_b) ||
        !finite_f32(sky->sun_dir_x) || !finite_f32(sky->sun_dir_y) || !finite_f32(sky->sun_dir_z) ||
        !finite_f32(sky->sun_r) || !finite_f32(sky->sun_g) || !finite_f32(sky->sun_b) ||
        !finite_f32(sky->sun_intensity)) {
        ++buf->anomalies;
        return;
    }
    buf->skybox_3d_override.enabled = (sky->enabled != 0u);
    buf->skybox_3d_override.zenith_r = std::clamp(sky->zenith_r, 0.0f, 4.0f);
    buf->skybox_3d_override.zenith_g = std::clamp(sky->zenith_g, 0.0f, 4.0f);
    buf->skybox_3d_override.zenith_b = std::clamp(sky->zenith_b, 0.0f, 4.0f);
    buf->skybox_3d_override.horizon_r = std::clamp(sky->horizon_r, 0.0f, 4.0f);
    buf->skybox_3d_override.horizon_g = std::clamp(sky->horizon_g, 0.0f, 4.0f);
    buf->skybox_3d_override.horizon_b = std::clamp(sky->horizon_b, 0.0f, 4.0f);
    buf->skybox_3d_override.ground_r = std::clamp(sky->ground_r, 0.0f, 4.0f);
    buf->skybox_3d_override.ground_g = std::clamp(sky->ground_g, 0.0f, 4.0f);
    buf->skybox_3d_override.ground_b = std::clamp(sky->ground_b, 0.0f, 4.0f);
    buf->skybox_3d_override.sun_dir = {sky->sun_dir_x, sky->sun_dir_y, sky->sun_dir_z};
    buf->skybox_3d_override.sun_r = std::clamp(sky->sun_r, 0.0f, 4.0f);
    buf->skybox_3d_override.sun_g = std::clamp(sky->sun_g, 0.0f, 4.0f);
    buf->skybox_3d_override.sun_b = std::clamp(sky->sun_b, 0.0f, 4.0f);
    buf->skybox_3d_override.sun_intensity = std::clamp(sky->sun_intensity, 0.0f, 10.0f);
    buf->has_skybox_3d_override = true;
}

void cb_emit_mesh_3d_pbr(void* user, const GeaiMesh3DPbrInstance* mesh) {
    if (!user || !mesh) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    bool ok = finite_f32(mesh->r) && finite_f32(mesh->g) && finite_f32(mesh->b) && finite_f32(mesh->a) &&
              finite_f32(mesh->roughness) && finite_f32(mesh->metallic) &&
              finite_f32(mesh->emissive) && finite_f32(mesh->normal_scale);
    for (int i = 0; i < 16 && ok; ++i) {
        if (!finite_f32(mesh->model_mat4[i])) {
            ok = false;
        }
    }
    if (!ok) {
        ++buf->anomalies;
        return;
    }
    if (buf->meshes_3d_pbr.size() >= kMaxFrameMeshes3D * 4u) {
        ++buf->anomalies;
        return;
    }
    buf->meshes_3d_pbr.push_back(*mesh);
}

void cb_emit_billboard_3d(void* user, const GeaiBillboard3D* bb) {
    if (!user || !bb) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(bb->x) || !finite_f32(bb->y) || !finite_f32(bb->z) ||
        !finite_f32(bb->size) || bb->size <= 0.0f ||
        !finite_f32(bb->r) || !finite_f32(bb->g) || !finite_f32(bb->b) || !finite_f32(bb->a) ||
        !finite_f32(bb->emissive)) {
        ++buf->anomalies;
        return;
    }
    if (buf->billboards_3d.size() >= kMaxFrameQuads) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::Billboard3D out{};
    out.pos = {bb->x, bb->y, bb->z};
    out.size = bb->size;
    out.r = bb->r;
    out.g = bb->g;
    out.b = bb->b;
    out.a = bb->a;
    out.emissive = bb->emissive;
    out.texture_id = bb->texture_id;
    out.blend = (bb->blend_mode == static_cast<uint32_t>(GEAI_BLEND_ADDITIVE))
                    ? geai::gpu::BlendMode::Additive
                    : geai::gpu::BlendMode::Alpha;
    buf->billboards_3d.push_back(out);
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
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!pos_xyz || !indices || vert_count == 0u || index_count < 3u ||
        (index_count % 3u) != 0u || vert_count > 500000u || index_count > 3000000u) {
        buf->last_error = "create_mesh_3d: invalid vertex or index buffer parameters";
        return 0u;
    }
    if (buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        buf->last_error = "create_mesh_3d: custom mesh slot limit (128) reached";
        return 0u;
    }
    for (uint32_t i = 0u; i < index_count; ++i) {
        if (indices[i] >= vert_count) {
            ++buf->anomalies;
            buf->last_error = "create_mesh_3d: index out of range";
            return 0u;
        }
    }
    BuiltinMesh3D mesh{};
    mesh.verts.resize(vert_count);
    for (uint32_t i = 0u; i < vert_count; ++i) {
        auto& v = mesh.verts[i];
        v.px = pos_xyz[i * 3u + 0u];
        v.py = pos_xyz[i * 3u + 1u];
        v.pz = pos_xyz[i * 3u + 2u];
        v.nx = norm_xyz ? norm_xyz[i * 3u + 0u] : 0.0f;
        v.ny = norm_xyz ? norm_xyz[i * 3u + 1u] : 1.0f;
        v.nz = norm_xyz ? norm_xyz[i * 3u + 2u] : 0.0f;
        v.r = col_rgba ? col_rgba[i * 4u + 0u] : 1.0f;
        v.g = col_rgba ? col_rgba[i * 4u + 1u] : 1.0f;
        v.b = col_rgba ? col_rgba[i * 4u + 2u] : 1.0f;
        v.a = col_rgba ? col_rgba[i * 4u + 3u] : 1.0f;
        v.u = uv_xy ? uv_xy[i * 2u + 0u] : 0.0f;
        v.v = uv_xy ? uv_xy[i * 2u + 1u] : 0.0f;
        if (!finite_f32(v.px) || !finite_f32(v.py) || !finite_f32(v.pz) ||
            !finite_f32(v.nx) || !finite_f32(v.ny) || !finite_f32(v.nz) ||
            !finite_f32(v.r) || !finite_f32(v.g) || !finite_f32(v.b) || !finite_f32(v.a) ||
            !finite_f32(v.u) || !finite_f32(v.v)) {
            ++buf->anomalies;
            return 0u;
        }
    }
    mesh.indices.assign(indices, indices + index_count);
    buf->custom_meshes.push_back(std::move(mesh));
    return 100u + static_cast<uint32_t>(buf->custom_meshes.size() - 1u);
}

uint32_t cb_load_mesh_glb(void* user, const char* path_utf8) {
    return load_mesh_internal(user, path_utf8, 1.0f, 1.0f, 1.0f, true);
}

uint32_t cb_load_wav_clip(void* user, const char* path_utf8) {
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    {
        std::scoped_lock lock(buf->audio_mutex);
        if (buf->wav_mixer.clip_count() >= 128u) {
            return 0u;
        }
    }
    geai::audio::wav::AudioClip clip{};
    std::string err;
    if (!geai::audio::wav::load_wav_file(path_utf8, clip, err)) {
        bool loaded_from_pak = false;
        for (auto it = buf->mounted_paks.rbegin(); it != buf->mounted_paks.rend(); ++it) {
            std::vector<u8> pak_bytes;
            std::string perr;
            if ((*it)->read_entry(path_utf8, pak_bytes, perr) &&
                geai::audio::wav::load_wav_memory(std::span<const u8>(pak_bytes.data(), pak_bytes.size()), clip, err)) {
                loaded_from_pak = true;
                break;
            }
        }
        if (!loaded_from_pak) {
            return 0u;
        }
    }
    std::scoped_lock lock(buf->audio_mutex);
    if (buf->wav_mixer.clip_count() >= 128u) {
        return 0u;
    }
    return buf->wav_mixer.add_clip(std::move(clip)) + 1u;  // 1-based handle
}

void cb_play_wav_clip(void* user, uint32_t clip_id, float volume, float pan) {
    if (!user || clip_id == 0u || !finite_f32(volume) || !finite_f32(pan)) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    if (buf->wav_mixer.play(clip_id - 1u, std::clamp(volume, 0.0f, 2.0f), std::clamp(pan, -1.0f, 1.0f), 1.0f, false)) {
        ++buf->sfx_events;
    }
}

void mix_wav_clips_into_pcm(FrameCaptureBuffer& capture, std::span<i16> stereo_pcm) noexcept {
    if (stereo_pcm.empty()) {
        return;
    }
    std::scoped_lock lock(capture.audio_mutex);
    const bool has_wav = (capture.wav_mixer.active_voices() > 0u);
    if (!has_wav && !capture.live_reverb_enabled) {
        return;
    }
    const f32 vol = std::clamp(capture.master_volume.load(std::memory_order_relaxed), 0.0f, 1.0f);
    i16 chunk[1024]{};
    usize offset = 0u;
    while (offset < stereo_pcm.size()) {
        const usize n = std::min<usize>(stereo_pcm.size() - offset, 1024u);
        const usize aligned = n & ~usize{1u};
        if (aligned == 0u) {
            break;
        }
        if (has_wav) {
            std::span<i16> chunk_span(chunk, aligned);
            capture.wav_mixer.render(chunk_span);
            if (vol > 0.0f) {
                for (usize i = 0u; i < aligned; ++i) {
                    const i32 scaled = static_cast<i32>(std::lround(static_cast<f32>(chunk[i]) * vol));
                    const i32 mixed = static_cast<i32>(stereo_pcm[offset + i]) + scaled;
                    stereo_pcm[offset + i] = static_cast<i16>(std::clamp(mixed, -32768, 32767));
                }
            }
        }
        if (capture.live_reverb_enabled) {
            f32 fbuf[1024]{};
            const usize frames = aligned / 2u;
            for (usize i = 0u; i < aligned; ++i) {
                fbuf[i] = static_cast<f32>(stereo_pcm[offset + i]) / 32768.0f;
            }
            capture.live_reverb.process_stereo(fbuf, frames);
            for (usize i = 0u; i < aligned; ++i) {
                stereo_pcm[offset + i] = static_cast<i16>(std::clamp(fbuf[i] * 32767.0f, -32768.0f, 32767.0f));
            }
        }
        offset += aligned;
    }
}

void cb_set_post_process_v2(void* user, const GeaiPostProcessV2* pp) {
    if (!user || !pp) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(pp->bloom_threshold) || !finite_f32(pp->bloom_intensity) ||
        !finite_f32(pp->exposure) || !finite_f32(pp->vignette) ||
        !finite_f32(pp->ssao_strength) || !finite_f32(pp->saturation) ||
        !finite_f32(pp->contrast) || !finite_f32(pp->temperature) ||
        !finite_f32(pp->chromatic_aberration) || !finite_f32(pp->film_grain)) {
        ++buf->anomalies;
        return;
    }
    buf->post_process_override.enable_bloom = (pp->enable_bloom != 0u);
    buf->post_process_override.bloom_threshold = std::clamp(pp->bloom_threshold, 0.1f, 4.0f);
    buf->post_process_override.bloom_intensity = std::clamp(pp->bloom_intensity, 0.0f, 2.5f);
    buf->post_process_override.exposure = std::clamp(pp->exposure, 0.2f, 3.0f);
    buf->post_process_override.vignette = std::clamp(pp->vignette, 0.0f, 1.0f);
    buf->post_process_override.ssao_strength = std::clamp(pp->ssao_strength, 0.0f, 1.5f);
    buf->post_process_override.saturation = std::clamp(pp->saturation, 0.0f, 2.5f);
    buf->post_process_override.contrast = std::clamp(pp->contrast, 0.2f, 2.5f);
    buf->post_process_override.temperature = std::clamp(pp->temperature, -1.0f, 1.0f);
    buf->post_process_override.chromatic_aberration = std::clamp(pp->chromatic_aberration, 0.0f, 1.0f);
    buf->post_process_override.film_grain = std::clamp(pp->film_grain, 0.0f, 1.0f);
    buf->has_post_process_override = true;
}

void cb_set_shadow_config_3d(void* user, const GeaiShadowConfig3D* scfg) {
    if (!user || !scfg) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(scfg->ortho_half_size) || !finite_f32(scfg->near_z) ||
        !finite_f32(scfg->far_z) || !finite_f32(scfg->bias) || !finite_f32(scfg->strength)) {
        ++buf->anomalies;
        return;
    }
    buf->shadow_config_override.enabled = (scfg->enabled != 0u);
    buf->shadow_config_override.ortho_half_size = std::clamp(scfg->ortho_half_size, 4.0f, 256.0f);
    buf->shadow_config_override.near_z = std::clamp(scfg->near_z, 0.05f, 50.0f);
    buf->shadow_config_override.far_z = std::max(buf->shadow_config_override.near_z + 1.0f, std::clamp(scfg->far_z, 10.0f, 1000.0f));
    buf->shadow_config_override.bias = std::clamp(scfg->bias, 0.0001f, 0.05f);
    buf->shadow_config_override.strength = std::clamp(scfg->strength, 0.0f, 1.0f);
    buf->has_shadow_config_override = true;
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
    if (!user || !pos_xyz || !indices || vert_count == 0u || index_count < 3u ||
        (index_count % 3u) != 0u || vert_count > 200000u || index_count > 1200000u) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->skinned_meshes.size() >= 64u) {
        ++buf->anomalies;
        return 0u;
    }
    for (uint32_t i = 0u; i < index_count; ++i) {
        if (indices[i] >= vert_count) {
            ++buf->anomalies;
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
            return 0u;
        }
    }
    mesh.indices.assign(indices, indices + index_count);
    buf->skinned_meshes.push_back(std::move(mesh));
    return static_cast<uint32_t>(buf->skinned_meshes.size());  // 1-based handle
}

void cb_emit_mesh_3d_skinned(void* user, const GeaiSkinnedMesh3DInstance* inst) {
    if (!user || !inst || inst->skinned_mesh_id == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (inst->skinned_mesh_id > buf->skinned_meshes.size() || buf->skinned_meshes_3d.size() >= 256u) {
        ++buf->anomalies;
        return;
    }
    bool ok = finite_f32(inst->roughness) && finite_f32(inst->metallic) &&
              finite_f32(inst->emissive) && finite_f32(inst->normal_scale);
    for (int i = 0; i < 16 && ok; ++i) {
        if (!finite_f32(inst->model_mat4[i])) {
            ok = false;
        }
    }
    const u32 bc = (inst->bone_matrices_16 != nullptr) ? std::min(inst->bone_count, geai::gpu::kMaxBones) : 0u;
    for (u32 b = 0u; b < bc && ok; ++b) {
        for (u32 k = 0u; k < 16u; ++k) {
            if (!finite_f32(inst->bone_matrices_16[b * 16u + k])) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        ++buf->anomalies;
        return;
    }
    CapturedSkinnedDraw3D draw{};
    draw.skinned_mesh_id = inst->skinned_mesh_id;
    std::memcpy(draw.model.m, inst->model_mat4, sizeof(draw.model.m));
    draw.material.roughness = std::clamp(inst->roughness, 0.05f, 1.0f);
    draw.material.metallic = std::clamp(inst->metallic, 0.0f, 1.0f);
    draw.material.emissive = std::max(inst->emissive, 0.0f);
    draw.material.normal_scale = std::clamp(inst->normal_scale, 0.0f, 4.0f);
    draw.material.albedo_tex_id = inst->albedo_tex_id;
    draw.material.normal_tex_id = inst->normal_tex_id;
    draw.material.orm_tex_id = inst->orm_tex_id;
    draw.bones.resize(bc);
    for (u32 b = 0u; b < bc; ++b) {
        std::memcpy(draw.bones[b].m, inst->bone_matrices_16 + b * 16u, sizeof(geai::gpu::Mat4::m));
    }
    buf->skinned_meshes_3d.push_back(std::move(draw));
}

void cb_emit_mesh_3d_skinned_pbr_v2(void* user, const GeaiSkinnedMesh3DPbrV2Instance* inst) {
    if (!user || !inst || inst->skinned_mesh_id == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (inst->skinned_mesh_id > buf->skinned_meshes.size() || buf->skinned_meshes_3d.size() >= 256u) {
        ++buf->anomalies;
        return;
    }
    bool ok = finite_f32(inst->roughness) && finite_f32(inst->metallic) &&
              finite_f32(inst->emissive) && finite_f32(inst->normal_scale) &&
              finite_f32(inst->alpha_cutoff);
    for (int i = 0; i < 16 && ok; ++i) {
        if (!finite_f32(inst->model_mat4[i])) {
            ok = false;
        }
    }
    const u32 bc = (inst->bone_matrices_16 != nullptr) ? std::min(inst->bone_count, geai::gpu::kMaxBones) : 0u;
    for (u32 b = 0u; b < bc && ok; ++b) {
        for (u32 k = 0u; k < 16u; ++k) {
            if (!finite_f32(inst->bone_matrices_16[b * 16u + k])) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        ++buf->anomalies;
        return;
    }
    CapturedSkinnedDraw3D draw{};
    draw.skinned_mesh_id = inst->skinned_mesh_id;
    std::memcpy(draw.model.m, inst->model_mat4, sizeof(draw.model.m));
    draw.material.roughness = std::clamp(inst->roughness, 0.05f, 1.0f);
    draw.material.metallic = std::clamp(inst->metallic, 0.0f, 1.0f);
    draw.material.emissive = std::max(inst->emissive, 0.0f);
    draw.material.normal_scale = std::clamp(inst->normal_scale, 0.0f, 4.0f);
    draw.material.albedo_tex_id = inst->albedo_tex_id;
    draw.material.normal_tex_id = inst->normal_tex_id;
    draw.material.orm_tex_id = inst->orm_tex_id;
    draw.emissive_tex_id = inst->emissive_tex_id;
    draw.alpha_mode = inst->alpha_mode;
    draw.alpha_cutoff = std::clamp(inst->alpha_cutoff, 0.0f, 1.0f);
    draw.double_sided = inst->double_sided;
    draw.bones.resize(bc);
    for (u32 b = 0u; b < bc; ++b) {
        std::memcpy(draw.bones[b].m, inst->bone_matrices_16 + b * 16u, sizeof(geai::gpu::Mat4::m));
    }
    buf->skinned_meshes_3d.push_back(std::move(draw));
}

void cb_emit_debug_box_3d(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z, float r, float g, float b) {
    if (!user) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(min_z) ||
        !finite_f32(max_x) || !finite_f32(max_y) || !finite_f32(max_z) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->debug_boxes_3d.size() >= kMaxFrameDebugBoxes) {
        ++buf->anomalies;
        return;
    }
    buf->debug_boxes_3d.push_back(DebugBox3DDraw{{min_x, min_y, min_z}, {max_x, max_y, max_z}, r, g, b});
}

void cb_destroy_texture(void* user, uint32_t texture_id) {
    if (!user || texture_id == 0u) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    const usize idx = static_cast<usize>(texture_id - 1u);
    if (idx < buf->textures.size()) {
        auto& slot = buf->textures[idx];
        const bool already_freed = slot.attempted && slot.gpu_id == 0u &&
                                   slot.png_path.empty() && slot.rgba.empty() &&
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

int cb_mount_pak(void* user, const char* pak_path_utf8) {
    if (!user || !pak_path_utf8 || pak_path_utf8[0] == '\0') return -1;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->mounted_paks.size() >= 16u) return -1;
    auto reader = std::make_unique<geai::pak::PakReader>();
    std::string err;
    if (!reader->open(pak_path_utf8, err)) {
        return -1;
    }
    buf->mounted_paks.push_back(std::move(reader));
    return 0;
}

void cb_set_audio_listener_3d(void* user, const GeaiAudioListener3D* l) {
    if (!user || !l) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(l->px) || !finite_f32(l->py) || !finite_f32(l->pz) ||
        !finite_f32(l->vx) || !finite_f32(l->vy) || !finite_f32(l->vz) ||
        !finite_f32(l->fx) || !finite_f32(l->fy) || !finite_f32(l->fz) ||
        !finite_f32(l->ux) || !finite_f32(l->uy) || !finite_f32(l->uz)) {
        ++buf->anomalies;
        return;
    }
    buf->audio_listener_3d.pos = {l->px, l->py, l->pz};
    buf->audio_listener_3d.vel = {l->vx, l->vy, l->vz};
    buf->audio_listener_3d.forward = {l->fx, l->fy, l->fz};
    buf->audio_listener_3d.up = {l->ux, l->uy, l->uz};
}

void cb_play_wav_clip_ex(void* user, uint32_t clip_id, float volume, float pan, float pitch, uint32_t loop) {
    if (!user || clip_id == 0u || !finite_f32(volume) || !finite_f32(pan) || !finite_f32(pitch)) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    if (buf->wav_mixer.play(clip_id - 1u, std::clamp(volume, 0.0f, 2.0f), std::clamp(pan, -1.0f, 1.0f),
                            std::clamp(pitch, 0.25f, 4.0f), loop != 0u)) {
        ++buf->sfx_events;
    }
}

void cb_play_wav_clip_3d(void* user, uint32_t clip_id, float x, float y, float z, float min_dist, float max_dist, float volume, uint32_t loop) {
    if (!user || clip_id == 0u) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(min_dist) || !finite_f32(max_dist) || !finite_f32(volume)) {
        ++buf->anomalies;
        return;
    }
    geai::audio3d::Emitter3D em{};
    em.pos = {x, y, z};
    em.min_dist = std::max(min_dist, 0.1f);
    em.max_dist = std::max(max_dist, em.min_dist + 0.5f);
    em.base_gain = std::clamp(volume, 0.0f, 2.0f);
    const auto mix = geai::audio3d::solve_spatial_3d(buf->audio_listener_3d, em);
    if (mix.audible) {
        std::scoped_lock lock(buf->audio_mutex);
        if (buf->wav_mixer.play(clip_id - 1u, mix.gain, mix.pan, mix.pitch, loop != 0u)) {
            ++buf->sfx_events;
        }
    }
}

void cb_set_audio_reverb(void* user, float room_size, float damping, float wet_mix) {
    if (!user || !finite_f32(room_size) || !finite_f32(damping) || !finite_f32(wet_mix)) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    const f32 w = std::clamp(wet_mix, 0.0f, 1.0f);
    std::scoped_lock lock(buf->audio_mutex);
    buf->live_reverb.set_room_size(std::clamp(room_size, 0.0f, 1.0f));
    buf->live_reverb.set_damping(std::clamp(damping, 0.0f, 1.0f));
    buf->live_reverb.set_wet(w);
    buf->live_reverb_enabled = (w > 0.005f);
}

void cb_emit_decal_3d(void* user, const GeaiDecal3D* d) {
    if (!user || !d) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(d->x) || !finite_f32(d->y) || !finite_f32(d->z) ||
        !finite_f32(d->width) || !finite_f32(d->depth) || !finite_f32(d->rotation_y) ||
        !finite_f32(d->r) || !finite_f32(d->g) || !finite_f32(d->b) || !finite_f32(d->a)) {
        ++buf->anomalies;
        return;
    }
    if (buf->decals_3d.size() >= 256u) {
        ++buf->anomalies;
        return;
    }
    buf->decals_3d.push_back(geai::gpu::Decal3D{{d->x, d->y, d->z}, d->width, d->depth, d->rotation_y, d->r, d->g, d->b, d->a, d->texture_id});
}

void cb_emit_water_3d(void* user, const GeaiWaterPlane3D* w) {
    if (!user || !w) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(w->cx) || !finite_f32(w->cy) || !finite_f32(w->cz) ||
        !finite_f32(w->width) || !finite_f32(w->depth) || !finite_f32(w->wave_amp) || !finite_f32(w->wave_freq) ||
        !finite_f32(w->shallow_r) || !finite_f32(w->shallow_g) || !finite_f32(w->shallow_b) ||
        !finite_f32(w->deep_r) || !finite_f32(w->deep_g) || !finite_f32(w->deep_b) ||
        !finite_f32(w->alpha) || w->width <= 0.0f || w->depth <= 0.0f) {
        ++buf->anomalies;
        return;
    }
    if (buf->waters_3d.size() >= 8u) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::WaterPlane3D wp{};
    wp.center = {w->cx, w->cy, w->cz};
    wp.width = w->width; wp.depth = w->depth;
    wp.wave_amp = w->wave_amp; wp.wave_freq = w->wave_freq;
    wp.shallow_r = w->shallow_r; wp.shallow_g = w->shallow_g; wp.shallow_b = w->shallow_b;
    wp.deep_r = w->deep_r; wp.deep_g = w->deep_g; wp.deep_b = w->deep_b;
    wp.alpha = w->alpha;
    buf->waters_3d.push_back(wp);
}

namespace {

uint32_t register_deferred_encoded_texture(FrameCaptureBuffer* buf,
                                           const std::vector<u8>& bytes,
                                           bool pixel_art) {
    if (buf == nullptr || bytes.empty()) {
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
        buf->last_error = "register_deferred_encoded_texture: texture slot limit (1024) reached";
        return 0u;
    }
    buf->textures.push_back(std::move(dt));
    return static_cast<uint32_t>(buf->textures.size());
}

}  // namespace

uint32_t cb_load_glb_scene(void* user, const char* path_utf8, GeaiGlbSceneInfo* out_info) {
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf == nullptr) {
        return 0u;
    }
    if (path_utf8 == nullptr || path_utf8[0] == '\0') {
        buf->last_error = "load_glb_scene: empty path";
        return 0u;
    }
    if (buf->glb_scenes.size() >= 64u || buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        buf->last_error = "load_glb_scene: scene or custom mesh limit reached";
        return 0u;
    }

    geai::gltf::GltfScene scene;
    std::string err;
    bool loaded = geai::gltf::load_glb_scene_file(path_utf8, scene, err);
    if (!loaded) {
        for (auto it = buf->mounted_paks.rbegin(); it != buf->mounted_paks.rend(); ++it) {
            std::vector<u8> pak_bytes;
            std::string perr;
            if ((*it)->read_entry(path_utf8, pak_bytes, perr) && !pak_bytes.empty()) {
                loaded = geai::gltf::load_glb_scene_memory(pak_bytes.data(), pak_bytes.size(), scene, err);
                if (loaded) {
                    break;
                }
            }
        }
    }
    if (!loaded || scene.verts.empty() || scene.indices.empty()) {
        ++buf->anomalies;
        buf->last_error = std::string("load_glb_scene failed: ") + path_utf8 + (err.empty() ? "" : (": " + err));
        return 0u;
    }

    BuiltinMesh3D static_mesh;
    static_mesh.verts = scene.verts;
    static_mesh.indices = scene.indices;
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
                dst.bone_idx[k] = sw.joints[k];
                dst.bone_weight[k] = sw.weights[k];
            }
        }
        sk_mesh.indices = scene.indices;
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
    if (buf == nullptr || out_bone_matrices_16 == nullptr || max_bones == 0u ||
        scene_id == 0u || scene_id > buf->glb_scenes.size() || !finite_f32(time_sec)) {
        return 0u;
    }
    const auto& scene = buf->glb_scenes[scene_id - 1u];
    if (scene.skins.empty() || anim_index >= scene.animations.size()) {
        return 0u;
    }

    std::vector<geai::gpu::Mat4> bones;
    geai::gltf::evaluate_skin_matrices(scene, 0u, anim_index, time_sec, loop != 0u, bones);
    const u32 count = static_cast<u32>(
        std::min<usize>({bones.size(), static_cast<usize>(max_bones), 64u}));
    for (u32 j = 0u; j < count; ++j) {
        std::memcpy(out_bone_matrices_16 + static_cast<usize>(j) * 16u, bones[j].m, 16u * sizeof(f32));
    }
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
        buf->last_error = "blend_glb_animations: invalid output buffer, max_bones, or non-finite time/alpha";
        return 0u;
    }
    if (scene_id == 0u || scene_id > buf->glb_scenes.size()) {
        buf->last_error = "blend_glb_animations: invalid scene_id";
        return 0u;
    }
    const auto& scene = buf->glb_scenes[scene_id - 1u];
    if (scene.skins.empty() || anim_a >= scene.animations.size() || anim_b >= scene.animations.size()) {
        buf->last_error = "blend_glb_animations: scene has no skin or animation index out of range";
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

    auto dot3 = [](const f32* a, const f32* b) noexcept -> f32 {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };

    for (u32 j = 0u; j < count; ++j) {
        f32 m[16]{};
        for (u32 k = 0u; k < 16u; ++k) {
            m[k] = inv_alpha * mats_a[j].m[k] + alpha * mats_b[j].m[k];
        }

        // Gram-Schmidt re-orthonormalization of upper-left 3x3 basis preserving scale
        f32 r0[3] = {m[0], m[1], m[2]};
        f32 r1[3] = {m[4], m[5], m[6]};
        f32 r2[3] = {m[8], m[9], m[10]};

        const f32 s0 = std::sqrt(dot3(r0, r0));
        const f32 s1 = std::sqrt(dot3(r1, r1));
        const f32 s2 = std::sqrt(dot3(r2, r2));

        if (s0 > 1e-6f && s1 > 1e-6f && s2 > 1e-6f) {
            const f32 inv0 = 1.0f / s0;
            f32 u0[3] = {r0[0] * inv0, r0[1] * inv0, r0[2] * inv0};

            const f32 d10 = dot3(r1, u0);
            f32 u1[3] = {r1[0] - d10 * u0[0], r1[1] - d10 * u0[1], r1[2] - d10 * u0[2]};
            const f32 l1 = std::sqrt(dot3(u1, u1));
            if (l1 > 1e-6f) {
                const f32 inv1 = 1.0f / l1;
                u1[0] *= inv1; u1[1] *= inv1; u1[2] *= inv1;

                const f32 d20 = dot3(r2, u0);
                const f32 d21 = dot3(r2, u1);
                f32 u2[3] = {
                    r2[0] - d20 * u0[0] - d21 * u1[0],
                    r2[1] - d20 * u0[1] - d21 * u1[1],
                    r2[2] - d20 * u0[2] - d21 * u1[2],
                };
                const f32 l2 = std::sqrt(dot3(u2, u2));
                if (l2 > 1e-6f) {
                    const f32 inv2 = 1.0f / l2;
                    u2[0] *= inv2; u2[1] *= inv2; u2[2] *= inv2;

                    m[0] = u0[0] * s0; m[1] = u0[1] * s0; m[2] = u0[2] * s0;
                    m[4] = u1[0] * s1; m[5] = u1[1] * s1; m[6] = u1[2] * s1;
                    m[8] = u2[0] * s2; m[9] = u2[1] * s2; m[10] = u2[2] * s2;
                }
            }
        }

        std::memcpy(out_bone_matrices_16 + static_cast<usize>(j) * 16u, m, 16u * sizeof(f32));
    }
    return count;
}

const char* cb_get_last_error(void* user) {
    if (!user) {
        return "";
    }
    const auto* buf = static_cast<const FrameCaptureBuffer*>(user);
    return !buf->last_error.empty() ? buf->last_error.c_str() : "";
}

namespace {

constexpr usize kMaxSaveSlotNameLen = 64u;
constexpr usize kMaxSaveBytes = 16u * 1024u * 1024u;  // 16 MiB cap

bool is_valid_save_slot_name(const char* slot_name) noexcept {
    if (slot_name == nullptr || slot_name[0] == '\0') {
        return false;
    }
    usize len = 0u;
    for (const char* p = slot_name; *p != '\0'; ++p) {
        const char c = *p;
        const bool ok = (c >= 'a' && c <= 'z') ||
                        (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') ||
                        c == '_' || c == '-';
        if (!ok) {
            return false;
        }
        ++len;
        if (len > kMaxSaveSlotNameLen) {
            return false;
        }
    }
    if (len == 0u) {
        return false;
    }
    if (is_windows_reserved_name(std::string_view(slot_name, len))) {
        return false;
    }
    return true;
}

}  // namespace

void cb_set_cursor_locked(void* user, uint32_t locked) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->req_cursor_locked = (locked != 0u);
    buf->want_cursor_lock_change = true;
}

void cb_set_window_title(void* user, const char* title_utf8) {
    if (!user || !title_utf8) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    const std::string_view sv(title_utf8);
    const usize clamped_len = std::min<usize>(sv.size(), 256u);
    buf->req_window_title.assign(sv.data(), clamped_len);
    buf->want_title_change = true;
}

void cb_set_fullscreen(void* user, uint32_t fullscreen) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->req_fullscreen = (fullscreen != 0u);
    buf->want_fullscreen_change = true;
}

void cb_set_vsync(void* user, uint32_t vsync) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->req_vsync = (vsync != 0u);
}

void cb_request_quit(void* user) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->req_quit = true;
}

uint32_t cb_play_wav_voice(void* user,
                           uint32_t clip_id,
                           float volume,
                           float pan,
                           float pitch,
                           uint32_t loop,
                           uint32_t bus_id) {
    if (!user || clip_id == 0u || !finite_f32(volume) || !finite_f32(pan) || !finite_f32(pitch)) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    const u32 voice = buf->wav_mixer.play_voice(
        clip_id - 1u,
        std::clamp(volume, 0.0f, 2.0f),
        std::clamp(pan, -1.0f, 1.0f),
        std::clamp(pitch, 0.25f, 4.0f),
        loop != 0u,
        bus_id);
    if (voice != 0u) {
        ++buf->sfx_events;
    }
    return voice;
}

void cb_stop_wav_voice(void* user, uint32_t voice_id) {
    if (!user || voice_id == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    (void)buf->wav_mixer.stop_voice(voice_id);
}

void cb_update_wav_voice_3d(void* user,
                            uint32_t voice_id,
                            float x,
                            float y,
                            float z,
                            float min_dist,
                            float max_dist,
                            float volume) {
    if (!user || voice_id == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(min_dist) || !finite_f32(max_dist) || !finite_f32(volume)) {
        ++buf->anomalies;
        return;
    }
    geai::audio3d::Emitter3D em{};
    em.pos = {x, y, z};
    em.min_dist = std::max(min_dist, 0.1f);
    em.max_dist = std::max(max_dist, em.min_dist + 0.5f);
    em.base_gain = std::clamp(volume, 0.0f, 2.0f);
    const auto mix = geai::audio3d::solve_spatial_3d(buf->audio_listener_3d, em);
    const f32 eff_gain = mix.audible ? mix.gain : 0.0f;
    std::scoped_lock lock(buf->audio_mutex);
    (void)buf->wav_mixer.set_voice_params(voice_id, eff_gain, mix.pan, mix.pitch);
}

void cb_set_audio_bus_volume(void* user, uint32_t bus_id, float volume) {
    if (!user || !finite_f32(volume)) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    buf->wav_mixer.set_bus_volume(bus_id, std::clamp(volume, 0.0f, 2.0f));
}

int cb_save_write(void* user, const char* slot_name, const void* data, size_t size) {
    if (!user) {
        return -1;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!is_valid_save_slot_name(slot_name)) {
        buf->last_error = "save_write: invalid slot name (path traversal or disallowed characters)";
        return -1;
    }
    if (size > kMaxSaveBytes || (size > 0u && data == nullptr)) {
        buf->last_error = "save_write: invalid payload size or null data";
        return -1;
    }
    const std::filesystem::path dir_path = buf->save_dir.empty()
                                               ? std::filesystem::path("saves")
                                               : std::filesystem::path(buf->save_dir);
    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    if (ec) {
        return -1;
    }
    const std::string filename = std::string(slot_name) + ".sav";
    const std::filesystem::path dst_path = dir_path / filename;
    const std::filesystem::path tmp_path = dir_path / (filename + ".tmp");

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return -1;
        }
        if (size > 0u) {
            ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
            if (!ofs) {
                ofs.close();
                std::filesystem::remove(tmp_path, ec);
                return -1;
            }
        }
        ofs.flush();
        if (!ofs) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return -1;
        }
    }

    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return -1;
    }
    return 0;
}

int cb_save_read(void* user, const char* slot_name, void* out_buf, size_t capacity, size_t* out_size) {
    if (out_size) {
        *out_size = 0u;
    }
    if (!user) {
        return -1;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!is_valid_save_slot_name(slot_name)) {
        buf->last_error = "save_read: invalid slot name (path traversal or disallowed characters)";
        return -1;
    }
    const std::filesystem::path dir_path = buf->save_dir.empty()
                                               ? std::filesystem::path("saves")
                                               : std::filesystem::path(buf->save_dir);
    const std::filesystem::path src_path = dir_path / (std::string(slot_name) + ".sav");
    std::error_code ec;
    if (!std::filesystem::exists(src_path, ec) || ec || !std::filesystem::is_regular_file(src_path, ec) || ec) {
        return -1;
    }
    const auto file_size_raw = std::filesystem::file_size(src_path, ec);
    if (ec || file_size_raw > static_cast<std::uintmax_t>(kMaxSaveBytes)) {
        return -1;
    }
    const size_t file_size = static_cast<size_t>(file_size_raw);
    if (out_size) {
        *out_size = file_size;
    }
    if (file_size == 0u) {
        return 0;
    }
    if (out_buf == nullptr || capacity < file_size) {
        return -1;
    }
    std::ifstream ifs(src_path, std::ios::binary);
    if (!ifs) {
        return -1;
    }
    ifs.read(static_cast<char*>(out_buf), static_cast<std::streamsize>(file_size));
    if (static_cast<size_t>(ifs.gcount()) != file_size) {
        return -1;
    }
    return 0;
}

void cb_report_entity_meta(void* user, const GeaiEntityMeta* meta) {
    if (!user || !meta) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(meta->x) || !finite_f32(meta->y) || !finite_f32(meta->z) ||
        !finite_f32(meta->radius) || !finite_f32(meta->health)) {
        ++buf->anomalies;
        return;
    }
    if (buf->entities_meta.size() >= 512u) {
        ++buf->anomalies;
        return;
    }
    CapturedEntityMeta out{};
    out.entity_id = meta->entity_id;
    if (meta->name) {
        const std::string_view sv(meta->name);
        out.name.assign(sv.data(), std::min<usize>(sv.size(), 64u));
    }
    if (meta->tag) {
        const std::string_view sv(meta->tag);
        out.tag.assign(sv.data(), std::min<usize>(sv.size(), 64u));
    }
    out.x = meta->x;
    out.y = meta->y;
    out.z = meta->z;
    out.radius = std::max(meta->radius, 0.05f);
    out.health = meta->health;
    out.flags = meta->flags;
    buf->entities_meta.push_back(std::move(out));
}

namespace {

constexpr u32 kMaxHostPhysics3DBodies = 2048u;

bool ensure_physics_3d_initialized(FrameCaptureBuffer* buf) noexcept {
    if (buf == nullptr) {
        return false;
    }
    if (buf->physics_3d.capacity() == 0u) {
        if (!buf->physics_3d_arena.is_initialized()) {
            if (!buf->physics_3d_arena.init(1024ULL * 1024ULL, 256ULL * 1024ULL, geai::memory::MEM_PHYSICS)) {
                return false;
            }
        }
        buf->physics_3d_arena.reset();
        if (!buf->physics_3d.init(kMaxHostPhysics3DBodies, buf->physics_3d_arena)) {
            return false;
        }
        buf->physics_3d_layers.assign(kMaxHostPhysics3DBodies, 0u);
    }
    return true;
}

bool is_input_key_token_down(const FrameCaptureBuffer& buf, std::string_view k) noexcept {
    if (k.empty()) {
        return false;
    }
    if (k.size() == 1u) {
        const unsigned char c = static_cast<unsigned char>(k[0]);
        if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
            return buf.input_state.keys[c] != 0u;
        }
        return false;
    }
    if (k == "Left")   return buf.input_state.keys[0x25] != 0u;
    if (k == "Up")     return buf.input_state.keys[0x26] != 0u;
    if (k == "Right")  return buf.input_state.keys[0x27] != 0u;
    if (k == "Down")   return buf.input_state.keys[0x28] != 0u;
    if (k == "Space")  return buf.input_state.keys[0x20] != 0u;
    if (k == "Shift")  return buf.input_state.keys[0x10] != 0u || buf.input_state.keys[0xA0] != 0u || buf.input_state.keys[0xA1] != 0u;
    if (k == "Ctrl")   return buf.input_state.keys[0x11] != 0u || buf.input_state.keys[0xA2] != 0u || buf.input_state.keys[0xA3] != 0u;
    if (k == "Alt")    return buf.input_state.keys[0x12] != 0u || buf.input_state.keys[0xA4] != 0u || buf.input_state.keys[0xA5] != 0u;
    if (k == "Enter")  return buf.input_state.keys[0x0D] != 0u;
    if (k == "Escape") return buf.input_state.keys[0x1B] != 0u;
    if (k == "Tab")    return buf.input_state.keys[0x09] != 0u;
    if (k == "LMB")    return (buf.ui_mouse_buttons & GEAI_MOUSE_LMB) != 0u || buf.input_state.keys[0x01] != 0u;
    if (k == "RMB")    return (buf.ui_mouse_buttons & GEAI_MOUSE_RMB) != 0u || buf.input_state.keys[0x02] != 0u;
    if (k == "GamepadA")     return (buf.input_state.gamepad_buttons & 0x1000u) != 0u;
    if (k == "GamepadB")     return (buf.input_state.gamepad_buttons & 0x2000u) != 0u;
    if (k == "GamepadX")     return (buf.input_state.gamepad_buttons & 0x4000u) != 0u;
    if (k == "GamepadY")     return (buf.input_state.gamepad_buttons & 0x8000u) != 0u;
    if (k == "GamepadUp")    return (buf.input_state.gamepad_buttons & 0x0001u) != 0u || buf.input_state.gamepad_ly > 0.35f;
    if (k == "GamepadDown")  return (buf.input_state.gamepad_buttons & 0x0002u) != 0u || buf.input_state.gamepad_ly < -0.35f;
    if (k == "GamepadLeft")  return (buf.input_state.gamepad_buttons & 0x0004u) != 0u || buf.input_state.gamepad_lx < -0.35f;
    if (k == "GamepadRight") return (buf.input_state.gamepad_buttons & 0x0008u) != 0u || buf.input_state.gamepad_lx > 0.35f;
    if (k == "GamepadLT")    return buf.input_state.gamepad_lt > 0.25f;
    if (k == "GamepadRT")    return buf.input_state.gamepad_rt > 0.25f;
    return false;
}

}  // namespace

void cb_physics_3d_clear(void* user) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d_arena.is_initialized()) {
        buf->physics_3d_arena.reset();
        (void)buf->physics_3d.init(kMaxHostPhysics3DBodies, buf->physics_3d_arena);
        buf->physics_3d_layers.assign(buf->physics_3d.capacity(), 0u);
    }
}

uint32_t cb_physics_3d_add_box(void* user,
                               float min_x, float min_y, float min_z,
                               float max_x, float max_y, float max_z,
                               uint32_t layer_mask) {
    if (!user) {
        return geai::physics3d::kInvalidBody;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(min_z) ||
        !finite_f32(max_x) || !finite_f32(max_y) || !finite_f32(max_z)) {
        ++buf->anomalies;
        return geai::physics3d::kInvalidBody;
    }
    if (!ensure_physics_3d_initialized(buf)) {
        return geai::physics3d::kInvalidBody;
    }
    const f32 x0 = std::min(min_x, max_x);
    const f32 x1 = std::max(min_x, max_x);
    const f32 y0 = std::min(min_y, max_y);
    const f32 y1 = std::max(min_y, max_y);
    const f32 z0 = std::min(min_z, max_z);
    const f32 z1 = std::max(min_z, max_z);

    geai::physics3d::BodyDesc3D desc{};
    desc.pos = {(x0 + x1) * 0.5f, (y0 + y1) * 0.5f, (z0 + z1) * 0.5f};
    desc.half_extents = {
        std::max((x1 - x0) * 0.5f, 0.001f),
        std::max((y1 - y0) * 0.5f, 0.001f),
        std::max((z1 - z0) * 0.5f, 0.001f),
    };
    desc.shape = geai::physics3d::ShapeType::AABB;
    desc.is_static = 1u;
    desc.inv_mass = 0.0f;
    desc.layer_mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    desc.collide_mask = 0xFFFFFFFFu;

    const u32 id = buf->physics_3d.add_body(desc);
    if (id != geai::physics3d::kInvalidBody && id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[id] = desc.layer_mask;
    }
    return id;
}

int cb_physics_3d_raycast(void* user,
                          float ox, float oy, float oz,
                          float dx, float dy, float dz,
                          float max_dist,
                          uint32_t layer_mask,
                          GeaiRaycastHit3D* out_hit) {
    if (out_hit) {
        *out_hit = GeaiRaycastHit3D{};
        out_hit->body_id = geai::physics3d::kInvalidBody;
    }
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(ox) || !finite_f32(oy) || !finite_f32(oz) ||
        !finite_f32(dx) || !finite_f32(dy) || !finite_f32(dz) ||
        !finite_f32(max_dist) || max_dist < 0.0f) {
        ++buf->anomalies;
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || buf->physics_3d.active_count() == 0u) {
        return 0;
    }
    const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    const geai::physics3d::RaycastHit3D h =
        buf->physics_3d.raycast({ox, oy, oz}, {dx, dy, dz}, max_dist, mask);
    if (!h.hit) {
        return 0;
    }
    if (out_hit) {
        out_hit->hit = 1u;
        out_hit->body_id = h.body;
        out_hit->t = h.distance;
        out_hit->px = h.point.x;
        out_hit->py = h.point.y;
        out_hit->pz = h.point.z;
        out_hit->nx = h.normal.x;
        out_hit->ny = h.normal.y;
        out_hit->nz = h.normal.z;
    }
    return 1;
}

int cb_physics_3d_sphere_overlap(void* user,
                                 float cx, float cy, float cz,
                                 float radius,
                                 uint32_t layer_mask,
                                 uint32_t* out_body_id) {
    if (out_body_id) {
        *out_body_id = geai::physics3d::kInvalidBody;
    }
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(radius) || radius < 0.0f) {
        ++buf->anomalies;
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || buf->physics_3d.active_count() == 0u) {
        return 0;
    }
    const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    const f32 r2 = radius * radius;
    const u32 cap = buf->physics_3d.capacity();
    for (u32 id = 0u; id < cap; ++id) {
        if (!buf->physics_3d.is_active(id)) {
            continue;
        }
        if (id < buf->physics_3d_layers.size() && (buf->physics_3d_layers[id] & mask) == 0u) {
            continue;
        }
        const geai::physics3d::AABB3 box = buf->physics_3d.body_aabb(id);
        const f32 px = std::clamp(cx, box.min.x, box.max.x);
        const f32 py = std::clamp(cy, box.min.y, box.max.y);
        const f32 pz = std::clamp(cz, box.min.z, box.max.z);
        const f32 ddx = px - cx;
        const f32 ddy = py - cy;
        const f32 ddz = pz - cz;
        if (ddx * ddx + ddy * ddy + ddz * ddz <= r2) {
            if (out_body_id) {
                *out_body_id = id;
            }
            return 1;
        }
    }
    return 0;
}

uint32_t cb_physics_3d_add_dynamic_box(void* user,
                                       float cx, float cy, float cz,
                                       float hx, float hy, float hz,
                                       float mass,
                                       uint32_t layer_mask) {
    if (!user) {
        return geai::physics3d::kInvalidBody;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(hx) || !finite_f32(hy) || !finite_f32(hz) ||
        !finite_f32(mass) || hx <= 0.0f || hy <= 0.0f || hz <= 0.0f ||
        mass < 1e-6f || !finite_f32(1.0f / mass)) {
        ++buf->anomalies;
        buf->last_error = "physics_3d_add_dynamic_box: invalid extents or mass";
        return geai::physics3d::kInvalidBody;
    }
    if (!ensure_physics_3d_initialized(buf)) {
        return geai::physics3d::kInvalidBody;
    }

    geai::physics3d::BodyDesc3D desc{};
    desc.pos = {cx, cy, cz};
    desc.half_extents = {
        std::max(hx, 0.001f),
        std::max(hy, 0.001f),
        std::max(hz, 0.001f),
    };
    desc.shape = geai::physics3d::ShapeType::AABB;
    desc.is_static = 0u;
    desc.inv_mass = 1.0f / mass;
    desc.layer_mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    desc.collide_mask = 0xFFFFFFFFu;

    const u32 id = buf->physics_3d.add_body(desc);
    if (id != geai::physics3d::kInvalidBody && id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[id] = desc.layer_mask;
    }
    return id;
}

void cb_physics_3d_step(void* user, float dt, float gravity_y) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(dt) || !finite_f32(gravity_y) || dt < 0.0f) {
        ++buf->anomalies;
        return;
    }
    if (dt == 0.0f || buf->physics_3d.capacity() == 0u || buf->physics_3d.active_count() == 0u) {
        return;
    }
    const f32 clamped_dt = std::clamp(dt, 0.0f, 0.1f);
    alignas(64) thread_local geai::byte scratch_buf[256u * 1024u];
    geai::memory::FrameStackAllocator scratch;
    if (!scratch.init_external(scratch_buf, sizeof(scratch_buf))) {
        return;
    }
    (void)buf->physics_3d.step(scratch, clamped_dt, {0.0f, gravity_y, 0.0f}, nullptr, 0u);
}

int cb_physics_3d_get_body_pos(void* user,
                               uint32_t body_id,
                               float* out_x, float* out_y, float* out_z) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        return 0;
    }
    const geai::physics3d::Vec3 pos = buf->physics_3d.position(body_id);
    if (!finite_f32(pos.x) || !finite_f32(pos.y) || !finite_f32(pos.z)) {
        ++buf->anomalies;
        return 0;
    }
    if (out_x) *out_x = pos.x;
    if (out_y) *out_y = pos.y;
    if (out_z) *out_z = pos.z;
    return 1;
}

int cb_physics_3d_set_body_vel(void* user,
                               uint32_t body_id,
                               float vx, float vy, float vz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(vx) || !finite_f32(vy) || !finite_f32(vz)) {
        ++buf->anomalies;
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        return 0;
    }
    buf->physics_3d.set_velocity(body_id, {vx, vy, vz});
    return 1;
}

uint32_t cb_physics_3d_add_sphere(void* user,
                                  float cx, float cy, float cz,
                                  float radius, float mass,
                                  uint32_t layer_mask) {
    if (!user) {
        return geai::physics3d::kInvalidBody;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(radius) || !finite_f32(mass) || radius <= 0.0f ||
        mass < 0.0f || (mass > 0.0f && (mass < 1e-6f || !finite_f32(1.0f / mass)))) {
        ++buf->anomalies;
        buf->last_error = "physics_3d_add_sphere: invalid radius or mass";
        return geai::physics3d::kInvalidBody;
    }
    if (!ensure_physics_3d_initialized(buf)) {
        return geai::physics3d::kInvalidBody;
    }

    geai::physics3d::BodyDesc3D desc{};
    desc.pos = {cx, cy, cz};
    const f32 r = std::max(radius, 0.001f);
    desc.radius = r;
    desc.half_extents = {r, r, r};
    desc.shape = geai::physics3d::ShapeType::Sphere;
    if (mass == 0.0f) {
        desc.is_static = 1u;
        desc.inv_mass = 0.0f;
    } else {
        desc.is_static = 0u;
        desc.inv_mass = 1.0f / mass;
    }
    desc.layer_mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    desc.collide_mask = 0xFFFFFFFFu;

    const u32 id = buf->physics_3d.add_body(desc);
    if (id != geai::physics3d::kInvalidBody && id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[id] = desc.layer_mask;
    }
    return id;
}

uint32_t cb_physics_3d_add_capsule(void* user,
                                   float cx, float cy, float cz,
                                   float radius, float half_height, float mass,
                                   uint32_t layer_mask) {
    if (!user) {
        return geai::physics3d::kInvalidBody;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(radius) || !finite_f32(half_height) || !finite_f32(mass) ||
        radius <= 0.0f || half_height < 0.0f || mass < 0.0f ||
        (mass > 0.0f && (mass < 1e-6f || !finite_f32(1.0f / mass)))) {
        ++buf->anomalies;
        buf->last_error = "physics_3d_add_capsule: invalid radius, half_height, or mass";
        return geai::physics3d::kInvalidBody;
    }
    if (!ensure_physics_3d_initialized(buf)) {
        buf->last_error = "physics_3d_add_capsule: failed to initialize physics world";
        return geai::physics3d::kInvalidBody;
    }

    geai::physics3d::BodyDesc3D desc{};
    desc.pos = {cx, cy, cz};
    const f32 r = std::max(radius, 0.001f);
    const f32 hh = std::max(half_height, 0.0f);
    desc.radius = r;
    desc.height = 2.0f * (hh + r);
    desc.half_extents = {r, hh + r, r};
    desc.shape = geai::physics3d::ShapeType::Capsule;
    if (mass == 0.0f) {
        desc.is_static = 1u;
        desc.inv_mass = 0.0f;
    } else {
        desc.is_static = 0u;
        desc.inv_mass = 1.0f / mass;
    }
    desc.layer_mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    desc.collide_mask = 0xFFFFFFFFu;

    const u32 id = buf->physics_3d.add_body(desc);
    if (id != geai::physics3d::kInvalidBody && id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[id] = desc.layer_mask;
    }
    return id;
}

int cb_character_3d_move_and_slide(void* user,
                                   float x, float y, float z,
                                   float vx, float vy, float vz,
                                   float radius, float half_height,
                                   float dt, float gravity_y, float step_height,
                                   uint32_t layer_mask,
                                   GeaiCharMoveResult3D* out_res) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!out_res) {
        buf->last_error = "character_3d_move_and_slide: null out_res";
        return 0;
    }
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(vx) || !finite_f32(vy) || !finite_f32(vz) ||
        !finite_f32(radius) || !finite_f32(half_height) ||
        !finite_f32(dt) || !finite_f32(gravity_y) || !finite_f32(step_height) ||
        radius <= 0.0f || half_height < 0.0f || dt <= 0.0f || step_height < 0.0f) {
        ++buf->anomalies;
        buf->last_error = "character_3d_move_and_slide: invalid or non-finite arguments";
        return 0;
    }

    *out_res = GeaiCharMoveResult3D{};
    out_res->hit_body_id = geai::physics3d::kInvalidBody;

    vy += gravity_y * dt;

    f32 px = x;
    f32 py = y;
    f32 pz = z;
    const f32 char_hy = half_height + radius;
    const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    constexpr f32 kSkinEps = 1e-4f;

    const u32 cap = buf->physics_3d.capacity();
    const bool has_world = (cap > 0u && buf->physics_3d.active_count() > 0u);

    auto find_first_overlap = [&](f32 tx, f32 ty, f32 tz, u32& out_id, geai::physics3d::AABB3& out_box) -> bool {
        if (!has_world) {
            return false;
        }
        for (u32 id = 0u; id < cap; ++id) {
            if (!buf->physics_3d.is_active(id)) {
                continue;
            }
            if (id < buf->physics_3d_layers.size() && (buf->physics_3d_layers[id] & mask) == 0u) {
                continue;
            }
            const geai::physics3d::AABB3 box = buf->physics_3d.body_aabb(id);
            if (tx > box.min.x - radius && tx < box.max.x + radius &&
                ty > box.min.y - char_hy && ty < box.max.y + char_hy &&
                tz > box.min.z - radius && tz < box.max.z + radius) {
                out_id = id;
                out_box = box;
                return true;
            }
        }
        return false;
    };

    // Resolve horizontal X movement with optional step-up and wall slide
    {
        const f32 next_x = px + vx * dt;
        u32 hit_id = geai::physics3d::kInvalidBody;
        geai::physics3d::AABB3 hit_box{};
        if (vx != 0.0f && find_first_overlap(next_x, py, pz, hit_id, hit_box)) {
            bool stepped = false;
            if (step_height > 0.0f) {
                const f32 foot_y = py - char_hy;
                const f32 obs_top = hit_box.max.y;
                if (obs_top > foot_y && obs_top <= foot_y + step_height) {
                    const f32 step_y = obs_top + char_hy + kSkinEps;
                    u32 blk_id = geai::physics3d::kInvalidBody;
                    geai::physics3d::AABB3 blk_box{};
                    if (!find_first_overlap(next_x, step_y, pz, blk_id, blk_box)) {
                        px = next_x;
                        py = step_y;
                        out_res->grounded = 1u;
                        out_res->hit_body_id = hit_id;
                        stepped = true;
                    }
                }
            }
            if (!stepped) {
                if (vx > 0.0f) {
                    px = std::min(next_x, hit_box.min.x - radius - kSkinEps);
                } else {
                    px = std::max(next_x, hit_box.max.x + radius + kSkinEps);
                }
                vx = 0.0f;
                out_res->hit_wall = 1u;
                out_res->hit_body_id = hit_id;
            }
        } else {
            px = next_x;
        }
    }

    // Resolve horizontal Z movement with optional step-up and wall slide
    {
        const f32 next_z = pz + vz * dt;
        u32 hit_id = geai::physics3d::kInvalidBody;
        geai::physics3d::AABB3 hit_box{};
        if (vz != 0.0f && find_first_overlap(px, py, next_z, hit_id, hit_box)) {
            bool stepped = false;
            if (step_height > 0.0f) {
                const f32 foot_y = py - char_hy;
                const f32 obs_top = hit_box.max.y;
                if (obs_top > foot_y && obs_top <= foot_y + step_height) {
                    const f32 step_y = obs_top + char_hy + kSkinEps;
                    u32 blk_id = geai::physics3d::kInvalidBody;
                    geai::physics3d::AABB3 blk_box{};
                    if (!find_first_overlap(px, step_y, next_z, blk_id, blk_box)) {
                        pz = next_z;
                        py = step_y;
                        out_res->grounded = 1u;
                        out_res->hit_body_id = hit_id;
                        stepped = true;
                    }
                }
            }
            if (!stepped) {
                if (vz > 0.0f) {
                    pz = std::min(next_z, hit_box.min.z - radius - kSkinEps);
                } else {
                    pz = std::max(next_z, hit_box.max.z + radius + kSkinEps);
                }
                vz = 0.0f;
                out_res->hit_wall = 1u;
                out_res->hit_body_id = hit_id;
            }
        } else {
            pz = next_z;
        }
    }

    // Resolve vertical Y movement (floor / ceiling)
    {
        const f32 next_y = py + vy * dt;
        if (has_world) {
            bool hit_vert = false;
            f32 resolved_y = next_y;
            u32 best_id = geai::physics3d::kInvalidBody;

            for (u32 id = 0u; id < cap; ++id) {
                if (!buf->physics_3d.is_active(id)) {
                    continue;
                }
                if (id < buf->physics_3d_layers.size() && (buf->physics_3d_layers[id] & mask) == 0u) {
                    continue;
                }
                const geai::physics3d::AABB3 box = buf->physics_3d.body_aabb(id);
                if (px > box.min.x - radius && px < box.max.x + radius &&
                    next_y > box.min.y - char_hy && next_y < box.max.y + char_hy &&
                    pz > box.min.z - radius && pz < box.max.z + radius) {
                    if (vy <= 0.0f) {
                        const f32 top_y = box.max.y + char_hy;
                        if (!hit_vert || top_y > resolved_y) {
                            resolved_y = top_y;
                            best_id = id;
                            hit_vert = true;
                        }
                    } else {
                        const f32 bot_y = box.min.y - char_hy;
                        if (!hit_vert || bot_y < resolved_y) {
                            resolved_y = bot_y;
                            best_id = id;
                            hit_vert = true;
                        }
                    }
                }
            }

            if (hit_vert) {
                py = resolved_y;
                if (vy <= 0.0f) {
                    out_res->grounded = 1u;
                } else {
                    out_res->hit_ceiling = 1u;
                }
                vy = 0.0f;
                out_res->hit_body_id = best_id;
            } else {
                py = next_y;
            }
        } else {
            py = next_y;
        }
    }

    out_res->x = px;
    out_res->y = py;
    out_res->z = pz;
    out_res->vx = vx;
    out_res->vy = vy;
    out_res->vz = vz;
    return 1;
}

int cb_physics_3d_remove_body(void* user, uint32_t body_id) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        buf->last_error = "physics_3d_remove_body: invalid or inactive body id";
        return 0;
    }
    buf->physics_3d.remove_body(body_id);
    if (body_id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[body_id] = 0u;
    }
    return 1;
}

int cb_camera_screen_to_ray_3d(void* user,
                               float screen_x, float screen_y,
                               float* out_ox, float* out_oy, float* out_oz,
                               float* out_dx, float* out_dy, float* out_dz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(screen_x) || !finite_f32(screen_y)) {
        ++buf->anomalies;
        return 0;
    }
    const auto& c = buf->camera_3d;
    if (!finite_f32(c.pos.x) || !finite_f32(c.pos.y) || !finite_f32(c.pos.z) ||
        !finite_f32(c.target.x) || !finite_f32(c.target.y) || !finite_f32(c.target.z) ||
        !finite_f32(c.up.x) || !finite_f32(c.up.y) || !finite_f32(c.up.z) ||
        !finite_f32(c.fov_deg)) {
        ++buf->anomalies;
        return 0;
    }
    const f32 fb_w = (buf->window_info.framebuffer_w > 0u && buf->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(buf->window_info.framebuffer_w)
                         : 640.0f;
    const f32 fb_h = (buf->window_info.framebuffer_w > 0u && buf->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(buf->window_info.framebuffer_h)
                         : 360.0f;
    const f32 aspect = (buf->target_aspect > 0.01f && finite_f32(buf->target_aspect))
                           ? buf->target_aspect
                           : (fb_w / fb_h);

    const f32 ndc_x = (screen_x / fb_w) * 2.0f - 1.0f;
    const f32 ndc_y = 1.0f - (screen_y / fb_h) * 2.0f;

    const f32 fx = c.target.x - c.pos.x;
    const f32 fy = c.target.y - c.pos.y;
    const f32 fz = c.target.z - c.pos.z;
    const f32 fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    const f32 zx = (fl > 1e-6f) ? (fx / fl) : 0.0f;
    const f32 zy = (fl > 1e-6f) ? (fy / fl) : 0.0f;
    const f32 zz = (fl > 1e-6f) ? (fz / fl) : 1.0f;

    f32 ux = c.up.x;
    f32 uy = c.up.y;
    f32 uz = c.up.z;
    f32 rx = uy * zz - uz * zy;
    f32 ry = uz * zx - ux * zz;
    f32 rz = ux * zy - uy * zx;
    f32 rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (rl <= 1e-5f) {
        ux = 0.0f;
        uy = (std::fabs(zy) > 0.98f) ? 0.0f : 1.0f;
        uz = (std::fabs(zy) > 0.98f) ? 1.0f : 0.0f;
        rx = uy * zz - uz * zy;
        ry = uz * zx - ux * zz;
        rz = ux * zy - uy * zx;
        rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    }
    const f32 inv_rl = (rl > 1e-6f) ? (1.0f / rl) : 1.0f;
    rx *= inv_rl;
    ry *= inv_rl;
    rz *= inv_rl;

    const f32 yx = zy * rz - zz * ry;
    const f32 yy = zz * rx - zx * rz;
    const f32 yz = zx * ry - zy * rx;

    const f32 fov_rad = std::clamp(c.fov_deg, 10.0f, 150.0f) * 3.1415926535f / 180.0f;
    const f32 tan_half = std::tan(fov_rad * 0.5f);
    const f32 vx = ndc_x * tan_half * aspect;
    const f32 vy = ndc_y * tan_half;

    f32 dx = rx * vx + yx * vy + zx;
    f32 dy = ry * vx + yy * vy + zy;
    f32 dz = rz * vx + yz * vy + zz;
    const f32 dlen = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dlen <= 1e-6f || !finite_f32(dlen)) {
        ++buf->anomalies;
        return 0;
    }
    const f32 inv_dlen = 1.0f / dlen;
    dx *= inv_dlen;
    dy *= inv_dlen;
    dz *= inv_dlen;

    if (out_ox) *out_ox = c.pos.x;
    if (out_oy) *out_oy = c.pos.y;
    if (out_oz) *out_oz = c.pos.z;
    if (out_dx) *out_dx = dx;
    if (out_dy) *out_dy = dy;
    if (out_dz) *out_dz = dz;
    return 1;
}

void cb_nav_3d_clear(void* user) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->nav_3d.clear();
    buf->nav_3d_dirty = false;
}

uint32_t cb_nav_3d_add_poly(void* user, const float* xyz_verts, uint32_t vert_count) {
    if (!user) {
        return 0xFFFFFFFFu;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!xyz_verts || vert_count < 3u || vert_count > 16u) {
        ++buf->anomalies;
        return 0xFFFFFFFFu;
    }
    std::vector<geai::nav3d::Vec3> verts;
    verts.reserve(vert_count);
    for (uint32_t i = 0u; i < vert_count; ++i) {
        const f32 x = xyz_verts[i * 3u + 0u];
        const f32 y = xyz_verts[i * 3u + 1u];
        const f32 z = xyz_verts[i * 3u + 2u];
        if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z)) {
            ++buf->anomalies;
            return 0xFFFFFFFFu;
        }
        verts.emplace_back(x, y, z);
    }
    const u32 id = buf->nav_3d.add_polygon(std::move(verts));
    buf->nav_3d_dirty = true;
    return id;
}

uint32_t cb_nav_3d_find_path(void* user,
                             float sx, float sy, float sz,
                             float gx, float gy, float gz,
                             float* out_xyz_points, uint32_t max_points) {
    if (!user || !out_xyz_points || max_points == 0u) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(sx) || !finite_f32(sy) || !finite_f32(sz) ||
        !finite_f32(gx) || !finite_f32(gy) || !finite_f32(gz)) {
        ++buf->anomalies;
        return 0u;
    }
    if (buf->nav_3d.poly_count() == 0u) {
        return 0u;
    }
    if (buf->nav_3d_dirty) {
        buf->nav_3d.build_adjacency();
        buf->nav_3d_dirty = false;
    }
    std::vector<geai::nav3d::Vec3> waypoints;
    if (!buf->nav_3d.find_path({sx, sy, sz}, {gx, gy, gz}, waypoints)) {
        return 0u;
    }
    const u32 count = static_cast<u32>(std::min<usize>(waypoints.size(), static_cast<usize>(max_points)));
    for (u32 i = 0u; i < count; ++i) {
        out_xyz_points[i * 3u + 0u] = waypoints[i].x;
        out_xyz_points[i * 3u + 1u] = waypoints[i].y;
        out_xyz_points[i * 3u + 2u] = waypoints[i].z;
    }
    return count;
}

int cb_ui_button(void* user, uint32_t id,
                 float x, float y, float w, float h,
                 const char* label, float r, float g, float b) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(w) || !finite_f32(h) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b) ||
        w <= 0.0f || h <= 0.0f) {
        ++buf->anomalies;
        return 0;
    }
    const u32 button_key = (id != 0u) ? id : 1u;

    const bool hovered = (buf->ui_mouse_x >= x && buf->ui_mouse_x <= x + w &&
                          buf->ui_mouse_y >= y && buf->ui_mouse_y <= y + h);
    const bool lmb_down = (buf->ui_mouse_buttons & GEAI_MOUSE_LMB) != 0u;
    const bool lmb_prev = (buf->ui_prev_mouse_buttons & GEAI_MOUSE_LMB) != 0u;
    if (!lmb_down) {
        buf->ui_active_button_id = 0u;
    }
    bool clicked = false;
    if (hovered && lmb_down && !lmb_prev && buf->ui_active_button_id == 0u) {
        buf->ui_active_button_id = button_key;
        clicked = true;
    }
    const bool active = hovered && lmb_down && (buf->ui_active_button_id == button_key);

    const f32 boost = active ? 1.35f : (hovered ? 1.18f : 1.0f);
    const f32 cr = std::clamp(r * boost, 0.0f, 1.0f);
    const f32 cg = std::clamp(g * boost, 0.0f, 1.0f);
    const f32 cb = std::clamp(b * boost, 0.0f, 1.0f);

    if (buf->ui_rects.size() + 2u <= kMaxFrameQuads) {
        buf->ui_rects.push_back(UiRectDraw{x, y, w, h, cr, cg, cb, 0.90f});
        const f32 br = std::clamp(cr + (hovered ? 0.25f : 0.12f), 0.0f, 1.0f);
        const f32 bg = std::clamp(cg + (hovered ? 0.25f : 0.12f), 0.0f, 1.0f);
        const f32 bb = std::clamp(cb + (hovered ? 0.25f : 0.12f), 0.0f, 1.0f);
        buf->ui_rects.push_back(UiRectDraw{x, y, w, std::min(1.5f, h), br, bg, bb, 0.95f});
    }
    if (label && label[0] != '\0' && buf->texts.size() < kMaxFrameTexts) {
        const f32 scale = 1.0f;
        const f32 text_w = static_cast<f32>(std::strlen(label)) * 6.0f * scale;
        const f32 tx = x + std::max(4.0f, (w - text_w) * 0.5f);
        const f32 ty = y + std::max(2.0f, (h - 8.0f * scale) * 0.5f);
        geai::gpu::TextDraw td{};
        td.x = tx;
        td.y = ty;
        td.scale = scale;
        td.r = 1.0f;
        td.g = 1.0f;
        td.b = 1.0f;
        td.a = 1.0f;
        td.text = label;
        buf->texts.push_back(std::move(td));
    }
    return clicked ? 1 : 0;
}

int cb_ui_slider(void* user, uint32_t id,
                 float x, float y, float w, float h,
                 const char* label, float* value_inout,
                 float min_val, float max_val) {
    if (!user || !value_inout) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(w) || !finite_f32(h) ||
        !finite_f32(min_val) || !finite_f32(max_val) || !finite_f32(*value_inout) ||
        w <= 0.0f || h <= 0.0f || max_val <= min_val) {
        ++buf->anomalies;
        return 0;
    }
    const u32 slider_key = (id != 0u) ? id : 1u;
    const bool hovered = (buf->ui_mouse_x >= x && buf->ui_mouse_x <= x + w &&
                          buf->ui_mouse_y >= y && buf->ui_mouse_y <= y + h);
    const bool lmb_down = (buf->ui_mouse_buttons & GEAI_MOUSE_LMB) != 0u;
    const bool lmb_prev = (buf->ui_prev_mouse_buttons & GEAI_MOUSE_LMB) != 0u;

    if (!lmb_down) {
        buf->ui_active_slider_id = 0u;
    }
    if (hovered && lmb_down && !lmb_prev) {
        buf->ui_active_slider_id = slider_key;
    }
    const bool active = lmb_down && (buf->ui_active_slider_id == slider_key);

    f32 cur_val = std::clamp(*value_inout, min_val, max_val);
    bool changed = false;
    if (active) {
        const f32 t = std::clamp((buf->ui_mouse_x - x) / w, 0.0f, 1.0f);
        const f32 new_val = min_val + t * (max_val - min_val);
        if (std::fabs(new_val - cur_val) > 1e-6f) {
            changed = true;
        }
        cur_val = new_val;
        *value_inout = cur_val;
    }

    const f32 frac = std::clamp((cur_val - min_val) / (max_val - min_val), 0.0f, 1.0f);
    if (buf->ui_rects.size() + 3u <= kMaxFrameQuads) {
        buf->ui_rects.push_back(UiRectDraw{x, y, w, h, 0.14f, 0.16f, 0.22f, 0.88f});
        const f32 fill_w = std::max(1.0f, w * frac);
        const f32 fr = active ? 0.30f : (hovered ? 0.24f : 0.18f);
        const f32 fg = active ? 0.86f : (hovered ? 0.78f : 0.70f);
        const f32 fb = 0.96f;
        buf->ui_rects.push_back(UiRectDraw{x, y, fill_w, h, fr, fg, fb, 0.92f});
        const f32 knob_w = std::min(6.0f, w * 0.2f);
        const f32 knob_x = std::clamp(x + w * frac - knob_w * 0.5f, x, x + w - knob_w);
        buf->ui_rects.push_back(UiRectDraw{knob_x, y, knob_w, h, 0.95f, 0.97f, 1.0f, 0.98f});
    }
    if (label && label[0] != '\0' && buf->texts.size() < kMaxFrameTexts) {
        geai::gpu::TextDraw td{};
        td.x = x + 4.0f;
        td.y = y + std::max(2.0f, (h - 8.0f) * 0.5f);
        td.scale = 1.0f;
        td.r = 1.0f;
        td.g = 1.0f;
        td.b = 1.0f;
        td.a = 1.0f;
        td.text = label;
        buf->texts.push_back(std::move(td));
    }
    return changed ? 1 : 0;
}

void cb_emit_line_3d(void* user,
                     float ax, float ay, float az,
                     float bx, float by, float bz,
                     float r, float g, float b) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(ax) || !finite_f32(ay) || !finite_f32(az) ||
        !finite_f32(bx) || !finite_f32(by) || !finite_f32(bz) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->lines_3d.size() >= kMaxFrameDebugBoxes) {
        ++buf->anomalies;
        return;
    }
    buf->lines_3d.push_back(Line3DDraw{{ax, ay, az}, {bx, by, bz}, r, g, b});
}

void cb_emit_sphere_wire_3d(void* user,
                            float cx, float cy, float cz,
                            float radius,
                            float r, float g, float b) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(radius) || radius <= 0.0f ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->spheres_wire_3d.size() >= kMaxFrameDebugBoxes) {
        ++buf->anomalies;
        return;
    }
    buf->spheres_wire_3d.push_back(SphereWire3DDraw{{cx, cy, cz}, radius, r, g, b});
}

void cb_emit_line_2d(void* user,
                     float x0, float y0,
                     float x1, float y1,
                     float r, float g, float b) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x0) || !finite_f32(y0) || !finite_f32(x1) || !finite_f32(y1) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->lines_2d.size() >= kMaxFrameDebugBoxes) {
        ++buf->anomalies;
        return;
    }
    buf->lines_2d.push_back(Line2DDraw{x0, y0, x1, y1, r, g, b});
}

void cb_emit_mesh_3d_pbr_v2(void* user, const GeaiMesh3DPbrV2Instance* mesh) {
    if (!user || !mesh) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    bool ok = finite_f32(mesh->r) && finite_f32(mesh->g) && finite_f32(mesh->b) && finite_f32(mesh->a) &&
              finite_f32(mesh->roughness) && finite_f32(mesh->metallic) &&
              finite_f32(mesh->emissive) && finite_f32(mesh->normal_scale) &&
              finite_f32(mesh->alpha_cutoff);
    for (int i = 0; i < 16 && ok; ++i) {
        if (!finite_f32(mesh->model_mat4[i])) {
            ok = false;
        }
    }
    if (!ok) {
        ++buf->anomalies;
        return;
    }
    if (buf->meshes_3d_pbr_v2.size() >= kMaxFrameMeshes3D * 4u) {
        ++buf->anomalies;
        return;
    }
    buf->meshes_3d_pbr_v2.push_back(*mesh);
}

int cb_load_input_map(void* user, const char* json_path_utf8) {
    if (!user || !json_path_utf8 || json_path_utf8[0] == '\0') {
        return -1;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::string text;
    std::string io_err;
    if (!read_text_file(json_path_utf8, text, io_err)) {
        bool loaded_from_pak = false;
        for (auto it = buf->mounted_paks.rbegin(); it != buf->mounted_paks.rend(); ++it) {
            std::vector<u8> pak_bytes;
            std::string perr;
            if ((*it)->read_entry(json_path_utf8, pak_bytes, perr) && !pak_bytes.empty()) {
                text.assign(reinterpret_cast<const char*>(pak_bytes.data()), pak_bytes.size());
                loaded_from_pak = true;
                break;
            }
        }
        if (!loaded_from_pak) {
            return -1;
        }
    }
    geai::input::InputMap parsed{};
    std::string parse_err;
    if (!geai::input::parse_input_map_json(text, parsed, parse_err)) {
        return -1;
    }
    buf->input_map = std::move(parsed);
    buf->has_input_map = true;
    return 0;
}

int cb_is_action_down(void* user, const char* action_name) {
    if (!user || !action_name || action_name[0] == '\0') {
        return 0;
    }
    const auto* buf = static_cast<const FrameCaptureBuffer*>(user);
    const std::string_view act(action_name);
    if (buf->has_input_map) {
        for (const auto& b : buf->input_map.bindings) {
            if (b.action != act) {
                continue;
            }
            for (const auto& k : b.keys) {
                if (is_input_key_token_down(*buf, k)) {
                    return 1;
                }
            }
            if (b.button_bit != 0u && (buf->ui_buttons_mask & b.button_bit) != 0u) {
                return 1;
            }
            if (b.mouse_bit != 0u && (buf->ui_mouse_buttons & b.mouse_bit) != 0u) {
                return 1;
            }
            return 0;
        }
        return 0;
    }
    u32 btn_bit = 0u;
    u32 mouse_bit = 0u;
    if (geai::input::resolve_standard_button(act, btn_bit, mouse_bit)) {
        if ((btn_bit != 0u && (buf->ui_buttons_mask & btn_bit) != 0u) ||
            (mouse_bit != 0u && (buf->ui_mouse_buttons & mouse_bit) != 0u)) {
            return 1;
        }
    }
    return 0;
}

void init_host_context(GeaiHostContext& ctx, FrameCaptureBuffer& capture) noexcept {
    ctx = GeaiHostContext{};
    ctx.api_version = GEAI_MODULE_API_VERSION;
    ctx.tick = 0u;
    ctx.dt = 1.0f / 60.0f;
    ctx.buttons = 0u;
    ctx.prev_buttons = 0u;
    ctx.mouse_buttons = 0u;
    ctx.mouse_x = 0.0f;
    ctx.mouse_y = 0.0f;
    ctx.mouse_world_x = 0.0f;
    ctx.mouse_world_y = 0.0f;
    ctx.persistent_state = nullptr;
    ctx.persistent_capacity = 0u;
    ctx.set_camera_2d = &cb_set_camera_2d;
    ctx.emit_quad = &cb_emit_quad;
    ctx.emit_light = &cb_emit_light;
    ctx.emit_debug_box = &cb_emit_debug_box;
    ctx.emit_text = &cb_emit_text;
    ctx.emit_sfx = &cb_emit_sfx;
    ctx.log_msg = &cb_log_msg;
    ctx.render_user = &capture;
    ctx.set_camera_3d = &cb_set_camera_3d;
    ctx.emit_mesh_3d = &cb_emit_mesh_3d;
    ctx.emit_light_3d = &cb_emit_light_3d;
    ctx.emit_sfx_spatial = &cb_emit_sfx_spatial;
    ctx.set_music_state = &cb_set_music_state;
    ctx.emit_ui_rect = &cb_emit_ui_rect;
    ctx.create_texture_rgba8 = &cb_create_texture_rgba8;
    ctx.load_texture_png = &cb_load_texture_png;
    ctx.load_mesh_obj = &cb_load_mesh_obj;
    ctx.emit_occluder_2d = &cb_emit_occluder_2d;
    ctx.set_post_process = &cb_set_post_process;
    ctx.set_fog_3d = &cb_set_fog_3d;
    ctx.art_style = capture.has_art_style ? &capture.art_style : nullptr;
    ctx.mouse_wheel = 0.0f;
    ctx.set_skybox_3d = &cb_set_skybox_3d;
    ctx.emit_mesh_3d_pbr = &cb_emit_mesh_3d_pbr;
    ctx.emit_billboard_3d = &cb_emit_billboard_3d;
    ctx.create_mesh_3d = &cb_create_mesh_3d;
    ctx.load_mesh_glb = &cb_load_mesh_glb;
    ctx.load_wav_clip = &cb_load_wav_clip;
    ctx.play_wav_clip = &cb_play_wav_clip;
    ctx.set_post_process_v2 = &cb_set_post_process_v2;
    ctx.set_shadow_config_3d = &cb_set_shadow_config_3d;
    ctx.create_skinned_mesh_3d = &cb_create_skinned_mesh_3d;
    ctx.emit_mesh_3d_skinned = &cb_emit_mesh_3d_skinned;
    ctx.emit_debug_box_3d = &cb_emit_debug_box_3d;
    ctx.destroy_texture = &cb_destroy_texture;
    ctx.mount_pak = &cb_mount_pak;
    ctx.set_audio_listener_3d = &cb_set_audio_listener_3d;
    ctx.play_wav_clip_ex = &cb_play_wav_clip_ex;
    ctx.play_wav_clip_3d = &cb_play_wav_clip_3d;
    ctx.set_audio_reverb = &cb_set_audio_reverb;
    ctx.emit_decal_3d = &cb_emit_decal_3d;
    ctx.emit_water_3d = &cb_emit_water_3d;
    ctx.load_glb_scene = &cb_load_glb_scene;
    ctx.sample_glb_animation = &cb_sample_glb_animation;
    ctx.input_state = &capture.input_state;
    ctx.window_info = &capture.window_info;
    ctx.set_cursor_locked = &cb_set_cursor_locked;
    ctx.set_window_title = &cb_set_window_title;
    ctx.set_fullscreen = &cb_set_fullscreen;
    ctx.set_vsync = &cb_set_vsync;
    ctx.request_quit = &cb_request_quit;
    ctx.play_wav_voice = &cb_play_wav_voice;
    ctx.stop_wav_voice = &cb_stop_wav_voice;
    ctx.update_wav_voice_3d = &cb_update_wav_voice_3d;
    ctx.set_audio_bus_volume = &cb_set_audio_bus_volume;
    ctx.save_write = &cb_save_write;
    ctx.save_read = &cb_save_read;
    ctx.report_entity_meta = &cb_report_entity_meta;
    ctx.physics_3d_clear = &cb_physics_3d_clear;
    ctx.physics_3d_add_box = &cb_physics_3d_add_box;
    ctx.physics_3d_raycast = &cb_physics_3d_raycast;
    ctx.physics_3d_sphere_overlap = &cb_physics_3d_sphere_overlap;
    ctx.ui_button = &cb_ui_button;
    ctx.ui_slider = &cb_ui_slider;
    ctx.emit_line_3d = &cb_emit_line_3d;
    ctx.emit_sphere_wire_3d = &cb_emit_sphere_wire_3d;
    ctx.emit_line_2d = &cb_emit_line_2d;
    ctx.emit_mesh_3d_pbr_v2 = &cb_emit_mesh_3d_pbr_v2;
    ctx.load_input_map = &cb_load_input_map;
    ctx.is_action_down = &cb_is_action_down;
    ctx.physics_3d_add_dynamic_box = &cb_physics_3d_add_dynamic_box;
    ctx.physics_3d_step = &cb_physics_3d_step;
    ctx.physics_3d_get_body_pos = &cb_physics_3d_get_body_pos;
    ctx.physics_3d_set_body_vel = &cb_physics_3d_set_body_vel;
    ctx.emit_mesh_3d_skinned_pbr_v2 = &cb_emit_mesh_3d_skinned_pbr_v2;
    ctx.physics_3d_add_sphere = &cb_physics_3d_add_sphere;
    ctx.physics_3d_remove_body = &cb_physics_3d_remove_body;
    ctx.camera_screen_to_ray_3d = &cb_camera_screen_to_ray_3d;
    ctx.nav_3d_clear = &cb_nav_3d_clear;
    ctx.nav_3d_add_poly = &cb_nav_3d_add_poly;
    ctx.nav_3d_find_path = &cb_nav_3d_find_path;
    ctx.get_last_error = &cb_get_last_error;
    ctx.emit_spot_light_3d = &cb_emit_spot_light_3d;
    ctx.physics_3d_add_capsule = &cb_physics_3d_add_capsule;
    ctx.character_3d_move_and_slide = &cb_character_3d_move_and_slide;
    ctx.blend_glb_animations = &cb_blend_glb_animations;
}

void draw_captured_ui(geai::gpu::Dx11Renderer& renderer,
                      const std::vector<UiRectDraw>& ui_rects,
                      const std::vector<geai::gpu::TextDraw>& texts) {
    const f32 sx = static_cast<f32>(renderer.width()) / 640.0f;
    const f32 sy = static_cast<f32>(renderer.height()) / 360.0f;
    const f32 s_uniform = std::min(sx, sy);
    for (const auto& r : ui_rects) {
        renderer.draw_ui_rect_screen(r.x * sx, r.y * sy, r.w * sx, r.h * sy, r.r, r.g, r.b, r.a);
    }
    for (const auto& t : texts) {
        renderer.draw_text_screen(t.x * sx, t.y * sy, t.scale * s_uniform, t.r, t.g, t.b, t.a, t.text);
    }
}

std::vector<SomMark> draw_som_overlay(geai::gpu::Dx11Renderer& renderer,
                                      const FrameCaptureBuffer& capture) {
    std::vector<SomMark> marks;
    if (renderer.width() == 0u || renderer.height() == 0u) {
        return marks;
    }

    std::vector<CapturedEntityMeta> synthesized;
    const std::vector<CapturedEntityMeta>* source = &capture.entities_meta;
    if (source->empty()) {
        constexpr usize kMaxSynthesized = 24u;
        auto matrix_scale = [](const f32 m[16]) noexcept -> f32 {
            const f32 sx = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            const f32 sy = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
            const f32 sz = std::sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
            return std::max({sx, sy, sz, 0.25f});
        };

        if (!capture.meshes_3d_pbr.empty()) {
            std::vector<usize> candidates;
            candidates.reserve(capture.meshes_3d_pbr.size());
            for (usize i = 0u; i < capture.meshes_3d_pbr.size(); ++i) {
                if (matrix_scale(capture.meshes_3d_pbr[i].model_mat4) <= 40.0f) {
                    candidates.push_back(i);
                }
            }
            if (candidates.empty()) {
                for (usize i = 0u; i < capture.meshes_3d_pbr.size(); ++i) {
                    candidates.push_back(i);
                }
            }
            const usize count = std::min<usize>(candidates.size(), kMaxSynthesized);
            synthesized.reserve(count);
            for (usize k = 0u; k < count; ++k) {
                const usize idx = (count == candidates.size())
                                      ? candidates[k]
                                      : candidates[(k * candidates.size()) / count];
                const auto& inst = capture.meshes_3d_pbr[idx];
                CapturedEntityMeta em{};
                em.entity_id = static_cast<u32>(idx + 1u);
                em.name = "mesh_pbr_" + std::to_string(idx);
                em.tag = "mesh3d";
                em.x = inst.model_mat4[12];
                em.y = inst.model_mat4[13];
                em.z = inst.model_mat4[14];
                em.radius = std::clamp(matrix_scale(inst.model_mat4) * 0.5f, 0.35f, 4.0f);
                synthesized.push_back(std::move(em));
            }
        } else if (!capture.meshes_3d_pbr_v2.empty()) {
            std::vector<usize> candidates;
            candidates.reserve(capture.meshes_3d_pbr_v2.size());
            for (usize i = 0u; i < capture.meshes_3d_pbr_v2.size(); ++i) {
                if (matrix_scale(capture.meshes_3d_pbr_v2[i].model_mat4) <= 40.0f) {
                    candidates.push_back(i);
                }
            }
            if (candidates.empty()) {
                for (usize i = 0u; i < capture.meshes_3d_pbr_v2.size(); ++i) {
                    candidates.push_back(i);
                }
            }
            const usize count = std::min<usize>(candidates.size(), kMaxSynthesized);
            synthesized.reserve(count);
            for (usize k = 0u; k < count; ++k) {
                const usize idx = (count == candidates.size())
                                      ? candidates[k]
                                      : candidates[(k * candidates.size()) / count];
                const auto& inst = capture.meshes_3d_pbr_v2[idx];
                CapturedEntityMeta em{};
                em.entity_id = static_cast<u32>(idx + 1u);
                em.name = "mesh_pbr_v2_" + std::to_string(idx);
                em.tag = "mesh3d";
                em.x = inst.model_mat4[12];
                em.y = inst.model_mat4[13];
                em.z = inst.model_mat4[14];
                em.radius = std::clamp(matrix_scale(inst.model_mat4) * 0.5f, 0.35f, 4.0f);
                synthesized.push_back(std::move(em));
            }
        } else if (!capture.meshes_3d.empty()) {
            std::vector<usize> candidates;
            candidates.reserve(capture.meshes_3d.size());
            for (usize i = 0u; i < capture.meshes_3d.size(); ++i) {
                if (matrix_scale(capture.meshes_3d[i].model_mat4) <= 40.0f) {
                    candidates.push_back(i);
                }
            }
            if (candidates.empty()) {
                for (usize i = 0u; i < capture.meshes_3d.size(); ++i) {
                    candidates.push_back(i);
                }
            }
            const usize count = std::min<usize>(candidates.size(), kMaxSynthesized);
            synthesized.reserve(count);
            for (usize k = 0u; k < count; ++k) {
                const usize idx = (count == candidates.size())
                                      ? candidates[k]
                                      : candidates[(k * candidates.size()) / count];
                const auto& inst = capture.meshes_3d[idx];
                CapturedEntityMeta em{};
                em.entity_id = static_cast<u32>(idx + 1u);
                em.name = "mesh3d_" + std::to_string(idx);
                em.tag = "mesh3d";
                em.x = inst.model_mat4[12];
                em.y = inst.model_mat4[13];
                em.z = inst.model_mat4[14];
                em.radius = std::clamp(matrix_scale(inst.model_mat4) * 0.5f, 0.35f, 4.0f);
                synthesized.push_back(std::move(em));
            }
        } else if (!capture.quads.empty()) {
            const usize count = std::min<usize>(capture.quads.size(), kMaxSynthesized);
            synthesized.reserve(count);
            for (usize k = 0u; k < count; ++k) {
                const usize idx = (count == capture.quads.size())
                                      ? k
                                      : ((k * capture.quads.size()) / count);
                const auto& q = capture.quads[idx];
                CapturedEntityMeta em{};
                em.entity_id = static_cast<u32>(idx + 1u);
                em.name = "quad_" + std::to_string(idx);
                em.tag = "quad2d";
                em.x = q.x;
                em.y = q.y;
                em.z = 0.0f;
                em.radius = std::clamp(std::max(q.w, q.h) * 0.5f, 0.25f, 8.0f);
                synthesized.push_back(std::move(em));
            }
        }
        source = &synthesized;
    }

    if (source->empty()) {
        return marks;
    }

    // Precompute 3D View-Projection matrix (DX LH row-vector) if 3D camera is active.
    f32 vp[16]{};
    f32 proj_xs = 1.0f;
    f32 proj_ys = 1.0f;
    const f32 aspect = static_cast<f32>(renderer.width()) / static_cast<f32>(renderer.height());
    if (capture.has_camera_3d) {
        const auto& c = capture.camera_3d;
        const f32 fx = c.target.x - c.pos.x;
        const f32 fy = c.target.y - c.pos.y;
        const f32 fz = c.target.z - c.pos.z;
        const f32 fl = std::sqrt(fx * fx + fy * fy + fz * fz);
        const f32 zx = (fl > 1e-6f) ? (fx / fl) : 0.0f;
        const f32 zy = (fl > 1e-6f) ? (fy / fl) : 0.0f;
        const f32 zz = (fl > 1e-6f) ? (fz / fl) : 1.0f;
        f32 ux = c.up.x, uy = c.up.y, uz = c.up.z;
        f32 rx = uy * zz - uz * zy;
        f32 ry = uz * zx - ux * zz;
        f32 rz = ux * zy - uy * zx;
        f32 rl = std::sqrt(rx * rx + ry * ry + rz * rz);
        if (rl <= 1e-5f) {
            ux = 0.0f;
            uy = (std::fabs(zy) > 0.98f) ? 0.0f : 1.0f;
            uz = (std::fabs(zy) > 0.98f) ? 1.0f : 0.0f;
            rx = uy * zz - uz * zy;
            ry = uz * zx - ux * zz;
            rz = ux * zy - uy * zx;
            rl = std::sqrt(rx * rx + ry * ry + rz * rz);
        }
        const f32 inv_rl = (rl > 1e-6f) ? (1.0f / rl) : 1.0f;
        rx *= inv_rl; ry *= inv_rl; rz *= inv_rl;
        const f32 yx = zy * rz - zz * ry;
        const f32 yy = zz * rx - zx * rz;
        const f32 yz = zx * ry - zy * rx;

        const f32 tx = -(rx * c.pos.x + ry * c.pos.y + rz * c.pos.z);
        const f32 ty = -(yx * c.pos.x + yy * c.pos.y + yz * c.pos.z);
        const f32 tz = -(zx * c.pos.x + zy * c.pos.y + zz * c.pos.z);

        const f32 view[16] = {
            rx, yx, zx, 0.0f,
            ry, yy, zy, 0.0f,
            rz, yz, zz, 0.0f,
            tx, ty, tz, 1.0f,
        };
        const f32 fov_rad = std::clamp(c.fov_deg, 10.0f, 150.0f) * 3.1415926535f / 180.0f;
        proj_ys = 1.0f / std::tan(fov_rad * 0.5f);
        proj_xs = proj_ys / std::max(aspect, 0.1f);
        const f32 zn = std::max(c.near_z, 0.01f);
        const f32 zf = std::max(c.far_z, zn + 1.0f);
        const f32 q = zf / (zf - zn);
        const f32 proj[16] = {
            proj_xs, 0.0f,    0.0f,    0.0f,
            0.0f,    proj_ys, 0.0f,    0.0f,
            0.0f,    0.0f,    q,       1.0f,
            0.0f,    0.0f,    -zn * q, 0.0f,
        };
        for (u32 r = 0u; r < 4u; ++r) {
            for (u32 col = 0u; col < 4u; ++col) {
                vp[r * 4u + col] =
                    view[r * 4u + 0u] * proj[0u * 4u + col] +
                    view[r * 4u + 1u] * proj[1u * 4u + col] +
                    view[r * 4u + 2u] * proj[2u * 4u + col] +
                    view[r * 4u + 3u] * proj[3u * 4u + col];
            }
        }
    }

    const f32 scale_x = static_cast<f32>(renderer.width()) / 640.0f;
    const f32 scale_y = static_cast<f32>(renderer.height()) / 360.0f;
    const f32 s_uniform = std::min(scale_x, scale_y);

    static constexpr f32 kPalette[6][3] = {
        {0.15f, 0.95f, 1.00f},  // Cyan
        {1.00f, 0.92f, 0.18f},  // Yellow
        {1.00f, 0.35f, 0.88f},  // Magenta
        {0.35f, 1.00f, 0.42f},  // Lime
        {1.00f, 0.58f, 0.18f},  // Orange
        {0.55f, 0.72f, 1.00f},  // Sky
    };

    const f32 cam2d_vw = (capture.camera.view_width > 1e-4f) ? capture.camera.view_width : 32.0f;
    const f32 cam2d_vh = (capture.camera.view_height > 1e-4f) ? capture.camera.view_height : 18.0f;

    for (const auto& e : *source) {
        if (marks.size() >= 64u) {
            break;
        }
        f32 vx = 0.0f;
        f32 vy = 0.0f;
        f32 half_w = 16.0f;
        f32 half_h = 16.0f;

        if (capture.has_camera_3d) {
            const f32 cx = e.x * vp[0] + e.y * vp[4] + e.z * vp[8] + vp[12];
            const f32 cy = e.x * vp[1] + e.y * vp[5] + e.z * vp[9] + vp[13];
            const f32 cz = e.x * vp[2] + e.y * vp[6] + e.z * vp[10] + vp[14];
            const f32 cw = e.x * vp[3] + e.y * vp[7] + e.z * vp[11] + vp[15];
            if (cw <= 0.05f) {
                continue;
            }
            const f32 ndc_x = cx / cw;
            const f32 ndc_y = cy / cw;
            const f32 ndc_z = cz / cw;
            if (ndc_z < 0.0f || ndc_z > 1.0f) {
                continue;
            }
            vx = (ndc_x * 0.5f + 0.5f) * 640.0f;
            vy = (0.5f - ndc_y * 0.5f) * 360.0f;
            half_w = std::clamp((e.radius * proj_xs / cw) * 320.0f, 10.0f, 160.0f);
            half_h = std::clamp((e.radius * proj_ys / cw) * 180.0f, 10.0f, 120.0f);
        } else {
            vx = ((e.x - capture.camera.center_x) / cam2d_vw + 0.5f) * 640.0f;
            vy = (0.5f - (e.y - capture.camera.center_y) / cam2d_vh) * 360.0f;
            half_w = std::clamp((e.radius / cam2d_vw) * 640.0f, 10.0f, 160.0f);
            half_h = std::clamp((e.radius / cam2d_vh) * 360.0f, 10.0f, 120.0f);
        }

        if (vx + half_w < 0.0f || vx - half_w > 640.0f ||
            vy + half_h < 0.0f || vy - half_h > 360.0f) {
            continue;
        }

        const f32 bx = std::clamp(vx - half_w, 0.0f, 639.0f);
        const f32 by = std::clamp(vy - half_h, 0.0f, 359.0f);
        const f32 bx2 = std::clamp(vx + half_w, 1.0f, 640.0f);
        const f32 by2 = std::clamp(vy + half_h, 1.0f, 360.0f);
        const f32 bw = std::max(4.0f, bx2 - bx);
        const f32 bh = std::max(4.0f, by2 - by);

        SomMark m{};
        m.mark = static_cast<u32>(marks.size() + 1u);
        m.entity_id = e.entity_id;
        m.name = e.name;
        m.tag = e.tag;
        m.wx = e.x;
        m.wy = e.y;
        m.wz = e.z;
        m.sx = bx;
        m.sy = by;
        m.sw = bw;
        m.sh = bh;
        m.health = e.health;

        f32 cr = kPalette[(m.mark - 1u) % 6u][0];
        f32 cg = kPalette[(m.mark - 1u) % 6u][1];
        f32 cb = kPalette[(m.mark - 1u) % 6u][2];
        if (m.tag == "enemy" || m.tag == "boss") {
            cr = 1.00f; cg = 0.25f; cb = 0.22f;
        } else if (m.tag == "player") {
            cr = 0.12f; cg = 0.96f; cb = 1.00f;
        } else if (m.tag == "pickup" || m.tag == "item" || m.tag == "goal") {
            cr = 1.00f; cg = 0.92f; cb = 0.16f;
        }

        const f32 px = bx * scale_x;
        const f32 py = by * scale_y;
        const f32 pw = bw * scale_x;
        const f32 ph = bh * scale_y;
        const f32 thickness = std::max(1.5f, 1.5f * s_uniform);

        // High-contrast 4-edge bounding box
        renderer.draw_ui_rect_screen(px, py, pw, thickness, cr, cg, cb, 0.95f);
        renderer.draw_ui_rect_screen(px, py + ph - thickness, pw, thickness, cr, cg, cb, 0.95f);
        renderer.draw_ui_rect_screen(px, py, thickness, ph, cr, cg, cb, 0.95f);
        renderer.draw_ui_rect_screen(px + pw - thickness, py, thickness, ph, cr, cg, cb, 0.95f);

        // High-contrast [N] badge
        const std::string badge = "[" + std::to_string(m.mark) + "]";
        const f32 text_scale = std::max(1.0f, 1.25f * s_uniform);
        const f32 badge_w = static_cast<f32>(badge.size()) * 6.0f * text_scale + 6.0f * s_uniform;
        const f32 badge_h = 8.0f * text_scale + 4.0f * s_uniform;
        const f32 badge_x = std::clamp(px, 0.0f, std::max(0.0f, static_cast<f32>(renderer.width()) - badge_w));
        const f32 badge_y = (py >= badge_h) ? (py - badge_h) : py;

        renderer.draw_ui_rect_screen(badge_x, badge_y, badge_w, badge_h, 0.04f, 0.05f, 0.09f, 0.90f);
        renderer.draw_ui_rect_screen(badge_x, badge_y, badge_w, std::max(1.0f, s_uniform), cr, cg, cb, 0.95f);
        renderer.draw_text_screen(badge_x + 3.0f * s_uniform, badge_y + 2.0f * s_uniform,
                                  text_scale, cr, cg, cb, 1.0f, badge);

        marks.push_back(std::move(m));
    }

    return marks;
}

std::string serialize_som_marks_json(const std::vector<SomMark>& marks) {
    std::string out;
    out.reserve(marks.size() * 140u + 2u);
    out.push_back('[');
    for (usize i = 0u; i < marks.size(); ++i) {
        const auto& m = marks[i];
        if (i > 0u) {
            out.push_back(',');
        }
        out += "{\"mark\":";
        out += std::to_string(m.mark);
        out += ",\"entity_id\":";
        out += std::to_string(m.entity_id);
        out += ",\"name\":\"";
        out += json_escape(m.name);
        out += "\",\"tag\":\"";
        out += json_escape(m.tag);
        out += "\",\"world\":[";
        out += format_double(static_cast<double>(m.wx));
        out.push_back(',');
        out += format_double(static_cast<double>(m.wy));
        out.push_back(',');
        out += format_double(static_cast<double>(m.wz));
        out += "],\"screen\":[";
        out += format_double(static_cast<double>(m.sx));
        out.push_back(',');
        out += format_double(static_cast<double>(m.sy));
        out.push_back(',');
        out += format_double(static_cast<double>(m.sw));
        out.push_back(',');
        out += format_double(static_cast<double>(m.sh));
        out += "],\"health\":";
        out += format_double(static_cast<double>(m.health));
        out.push_back('}');
    }
    out.push_back(']');
    return out;
}

std::string serialize_entities_meta_json(const FrameCaptureBuffer& capture) {
    std::string out;
    out.reserve(capture.entities_meta.size() * 128u + 2u);
    out.push_back('[');
    for (usize i = 0u; i < capture.entities_meta.size(); ++i) {
        const auto& e = capture.entities_meta[i];
        if (i > 0u) {
            out.push_back(',');
        }
        out += "{\"entity_id\":";
        out += std::to_string(e.entity_id);
        out += ",\"name\":\"";
        out += json_escape(e.name);
        out += "\",\"tag\":\"";
        out += json_escape(e.tag);
        out += "\",\"pos\":[";
        out += format_double(static_cast<double>(e.x));
        out.push_back(',');
        out += format_double(static_cast<double>(e.y));
        out.push_back(',');
        out += format_double(static_cast<double>(e.z));
        out += "],\"radius\":";
        out += format_double(static_cast<double>(e.radius));
        out += ",\"health\":";
        out += format_double(static_cast<double>(e.health));
        out += ",\"flags\":";
        out += std::to_string(e.flags);
        out.push_back('}');
    }
    out.push_back(']');
    return out;
}

u32 resolve_gpu_texture(geai::gpu::Dx11Renderer& renderer,
                        FrameCaptureBuffer& capture,
                        u32 logical_id) {
    if (logical_id == 0u || logical_id > capture.textures.size()) {
        return 0u;
    }
    DeferredTexture& dt = capture.textures[logical_id - 1u];
    if (!dt.attempted) {
        dt.attempted = true;
        if (!dt.png_path.empty()) {
            dt.gpu_id = renderer.create_texture_from_png_file(dt.png_path, dt.pixel_art);
            if (dt.gpu_id == 0u) {
                for (auto it = capture.mounted_paks.rbegin(); it != capture.mounted_paks.rend(); ++it) {
                    std::vector<u8> pak_bytes;
                    std::string perr;
                    if ((*it)->read_entry(dt.png_path, pak_bytes, perr) && !pak_bytes.empty()) {
                        dt.gpu_id = renderer.create_texture_from_png_memory(
                            pak_bytes.data(), pak_bytes.size(), dt.pixel_art);
                        if (dt.gpu_id != 0u) {
                            break;
                        }
                    }
                }
            }
        } else if (!dt.encoded_image_bytes.empty()) {
            dt.gpu_id = renderer.create_texture_from_png_memory(
                dt.encoded_image_bytes.data(), dt.encoded_image_bytes.size(), dt.pixel_art);
        } else if (!dt.rgba.empty() && dt.w > 0u && dt.h > 0u) {
            dt.gpu_id = renderer.create_texture_rgba8(dt.w, dt.h, dt.rgba.data(), dt.pixel_art);
        }
        if (dt.gpu_id == 0u && !dt.png_path.empty()) {
            const std::string cache_key = (dt.pixel_art ? "1:" : "0:") + dt.png_path;
            capture.texture_path_cache.erase(cache_key);
        }
    }
    return dt.gpu_id;
}

void render_captured_frame(geai::gpu::Dx11Renderer& renderer,
                           FrameCaptureBuffer& capture,
                           BuiltinMeshCache& mesh_cache,
                           bool debug,
                           f32 sim_time_sec,
                           bool call_end_frame,
                           bool auto_3d_bloom,
                           bool draw_som,
                           std::vector<SomMark>* out_som_marks) {
    for (u32 dead_gpu_id : capture.pending_destroy_gpu_textures) {
        renderer.destroy_texture(dead_gpu_id);
    }
    capture.pending_destroy_gpu_textures.clear();

    geai::gpu::PostProcessConfig pp =
        capture.has_post_process_override ? capture.post_process_override : renderer.post_process();
    const bool has_any_3d = !capture.meshes_3d.empty() || !capture.meshes_3d_pbr.empty() ||
                            !capture.meshes_3d_pbr_v2.empty() ||
                            !capture.skinned_meshes_3d.empty() || !capture.billboards_3d.empty() ||
                            !capture.decals_3d.empty() || !capture.waters_3d.empty() ||
                            !capture.debug_boxes_3d.empty() || !capture.lines_3d.empty() ||
                            !capture.spheres_wire_3d.empty() ||
                            (capture.has_skybox_3d_override && capture.skybox_3d_override.enabled);

    pp.time_sec = sim_time_sec;
    if (auto_3d_bloom && has_any_3d && !capture.has_post_process_override) {
        pp.enable_bloom = true;
    }
    renderer.set_post_process(pp);

    if (capture.has_fog_3d_override) {
        renderer.set_fog_3d(capture.fog_3d_override);
    } else if (has_any_3d) {
        geai::gpu::Fog3D fog{};
        fog.enabled = true;
        fog.start = 18.0f;
        fog.end = 65.0f;
        fog.r = capture.clear_r;
        fog.g = capture.clear_g;
        fog.b = capture.clear_b;
        renderer.set_fog_3d(fog);
    }

    if (capture.has_skybox_3d_override) {
        renderer.set_skybox_3d(capture.skybox_3d_override);
    } else {
        geai::gpu::Skybox3D sky{};
        sky.enabled = false;
        renderer.set_skybox_3d(sky);
    }

    renderer.begin_frame(capture.clear_r, capture.clear_g, capture.clear_b);

    if (has_any_3d) {
        mesh_cache.init();
        const geai::gpu::Camera3D cam3d = capture.has_camera_3d ? capture.camera_3d : geai::gpu::Camera3D{};
        const geai::gpu::Vec3 sun_dir = capture.has_skybox_3d_override
                                            ? capture.skybox_3d_override.sun_dir
                                            : geai::gpu::Vec3{0.45f, 0.85f, -0.45f};

        // 1. Directional Shadow Map Pass
        geai::gpu::ShadowConfig3D scfg = capture.has_shadow_config_override
                                             ? capture.shadow_config_override
                                             : geai::gpu::ShadowConfig3D{};
        if (!capture.has_shadow_config_override) {
            scfg.enabled = true;
            scfg.ortho_half_size = 36.0f;
            scfg.near_z = 0.5f;
            scfg.far_z = 140.0f;
        }
        scfg.light_dir = sun_dir;
        scfg.focus_pos = cam3d.target;
        renderer.begin_shadow_pass(scfg);
        auto resolve_mesh = [&](u32 mesh_id) -> const BuiltinMesh3D& {
            if (mesh_id >= 100u && (mesh_id - 100u) < capture.custom_meshes.size()) {
                return capture.custom_meshes[mesh_id - 100u];
            }
            return mesh_cache.meshes[mesh_id < 4u ? mesh_id : 0u];
        };
        for (const auto& inst : capture.meshes_3d) {
            const auto& base = resolve_mesh(inst.mesh_id);
            geai::gpu::Mat4 model{};
            std::memcpy(model.m, inst.model_mat4, sizeof(model.m));
            renderer.draw_shadow_caster(base.verts.data(), static_cast<u32>(base.verts.size()),
                                        base.indices.data(), static_cast<u32>(base.indices.size()), &model);
        }
        auto& sh_batch = capture.scratch_inst_batch;
        sh_batch.clear();
        usize sh_i = 0u;
        while (sh_i < capture.meshes_3d_pbr.size()) {
            if (capture.meshes_3d_pbr[sh_i].cast_shadow == 0u) {
                ++sh_i;
                continue;
            }
            const u32 mid = capture.meshes_3d_pbr[sh_i].mesh_id;
            usize sh_end = sh_i + 1u;
            while (sh_end < capture.meshes_3d_pbr.size() &&
                   capture.meshes_3d_pbr[sh_end].cast_shadow != 0u &&
                   capture.meshes_3d_pbr[sh_end].mesh_id == mid) {
                ++sh_end;
            }
            const auto& base = resolve_mesh(mid);
            const usize count = sh_end - sh_i;
            if (count >= 2u) {
                sh_batch.resize(count);
                for (usize k = 0u; k < count; ++k) {
                    std::memcpy(sh_batch[k].model.m, capture.meshes_3d_pbr[sh_i + k].model_mat4, sizeof(sh_batch[k].model.m));
                }
                renderer.draw_shadow_caster_instanced(
                    base.verts.data(), static_cast<u32>(base.verts.size()),
                    base.indices.data(), static_cast<u32>(base.indices.size()),
                    sh_batch.data(), static_cast<u32>(count));
            } else {
                geai::gpu::Mat4 model{};
                std::memcpy(model.m, capture.meshes_3d_pbr[sh_i].model_mat4, sizeof(model.m));
                renderer.draw_shadow_caster(base.verts.data(), static_cast<u32>(base.verts.size()),
                                            base.indices.data(), static_cast<u32>(base.indices.size()), &model);
            }
            sh_i = sh_end;
        }
        usize sh2_i = 0u;
        while (sh2_i < capture.meshes_3d_pbr_v2.size()) {
            if (capture.meshes_3d_pbr_v2[sh2_i].cast_shadow == 0u ||
                capture.meshes_3d_pbr_v2[sh2_i].alpha_mode == 2u) {
                ++sh2_i;
                continue;
            }
            const u32 mid = capture.meshes_3d_pbr_v2[sh2_i].mesh_id;
            usize sh2_end = sh2_i + 1u;
            while (sh2_end < capture.meshes_3d_pbr_v2.size() &&
                   capture.meshes_3d_pbr_v2[sh2_end].cast_shadow != 0u &&
                   capture.meshes_3d_pbr_v2[sh2_end].alpha_mode != 2u &&
                   capture.meshes_3d_pbr_v2[sh2_end].mesh_id == mid) {
                ++sh2_end;
            }
            const auto& base = resolve_mesh(mid);
            const usize count = sh2_end - sh2_i;
            if (count >= 2u) {
                sh_batch.resize(count);
                for (usize k = 0u; k < count; ++k) {
                    std::memcpy(sh_batch[k].model.m, capture.meshes_3d_pbr_v2[sh2_i + k].model_mat4, sizeof(sh_batch[k].model.m));
                }
                renderer.draw_shadow_caster_instanced(
                    base.verts.data(), static_cast<u32>(base.verts.size()),
                    base.indices.data(), static_cast<u32>(base.indices.size()),
                    sh_batch.data(), static_cast<u32>(count));
            } else {
                geai::gpu::Mat4 model{};
                std::memcpy(model.m, capture.meshes_3d_pbr_v2[sh2_i].model_mat4, sizeof(model.m));
                renderer.draw_shadow_caster(base.verts.data(), static_cast<u32>(base.verts.size()),
                                            base.indices.data(), static_cast<u32>(base.indices.size()), &model);
            }
            sh2_i = sh2_end;
        }
        for (const auto& sk : capture.skinned_meshes_3d) {
            if (sk.skinned_mesh_id == 0u || sk.skinned_mesh_id > capture.skinned_meshes.size()) continue;
            const auto& base = capture.skinned_meshes[sk.skinned_mesh_id - 1u];
            renderer.draw_shadow_caster_skinned(
                base.verts.data(), static_cast<u32>(base.verts.size()),
                base.indices.data(), static_cast<u32>(base.indices.size()),
                sk.bones.empty() ? nullptr : sk.bones.data(), static_cast<u32>(sk.bones.size()),
                &sk.model);
        }
        renderer.end_shadow_pass();

        // Build conservative 3D view frustum (DX LH row-vector convention) for culling
        auto build_cam_frustum_lh = [&](const geai::gpu::Camera3D& c) -> geai::world_stream::Frustum3D {
            const f32 aspect = (renderer.height() > 0u)
                                   ? (static_cast<f32>(renderer.width()) / static_cast<f32>(renderer.height()))
                                   : capture.target_aspect;
            const f32 fx = c.target.x - c.pos.x;
            const f32 fy = c.target.y - c.pos.y;
            const f32 fz = c.target.z - c.pos.z;
            const f32 fl = std::sqrt(fx * fx + fy * fy + fz * fz);
            const f32 zx = (fl > 1e-6f) ? (fx / fl) : 0.0f;
            const f32 zy = (fl > 1e-6f) ? (fy / fl) : 0.0f;
            const f32 zz = (fl > 1e-6f) ? (fz / fl) : 1.0f;
            f32 ux = c.up.x, uy = c.up.y, uz = c.up.z;
            f32 rx = uy * zz - uz * zy;
            f32 ry = uz * zx - ux * zz;
            f32 rz = ux * zy - uy * zx;
            f32 rl = std::sqrt(rx * rx + ry * ry + rz * rz);
            if (rl <= 1e-5f) {
                ux = 0.0f; uy = (std::fabs(zy) > 0.98f) ? 0.0f : 1.0f; uz = (std::fabs(zy) > 0.98f) ? 1.0f : 0.0f;
                rx = uy * zz - uz * zy;
                ry = uz * zx - ux * zz;
                rz = ux * zy - uy * zx;
                rl = std::sqrt(rx * rx + ry * ry + rz * rz);
            }
            const f32 inv_rl = (rl > 1e-6f) ? (1.0f / rl) : 1.0f;
            rx *= inv_rl; ry *= inv_rl; rz *= inv_rl;
            const f32 yx = zy * rz - zz * ry;
            const f32 yy = zz * rx - zx * rz;
            const f32 yz = zx * ry - zy * rx;

            const f32 tx = -(rx * c.pos.x + ry * c.pos.y + rz * c.pos.z);
            const f32 ty = -(yx * c.pos.x + yy * c.pos.y + yz * c.pos.z);
            const f32 tz = -(zx * c.pos.x + zy * c.pos.y + zz * c.pos.z);

            const f32 view[16] = {
                rx, yx, zx, 0.0f,
                ry, yy, zy, 0.0f,
                rz, yz, zz, 0.0f,
                tx, ty, tz, 1.0f,
            };
            const f32 fov_rad = std::clamp(c.fov_deg, 10.0f, 150.0f) * 3.1415926535f / 180.0f;
            const f32 ys = 1.0f / std::tan(fov_rad * 0.5f);
            const f32 xs = ys / std::max(aspect, 0.1f);
            const f32 zn = std::max(c.near_z, 0.01f);
            const f32 zf = std::max(c.far_z, zn + 1.0f);
            const f32 q = zf / (zf - zn);
            const f32 proj[16] = {
                xs,   0.0f, 0.0f,    0.0f,
                0.0f, ys,   0.0f,    0.0f,
                0.0f, 0.0f, q,       1.0f,
                0.0f, 0.0f, -zn * q, 0.0f,
            };
            f32 vp[16]{};
            for (u32 r = 0u; r < 4u; ++r) {
                for (u32 col = 0u; col < 4u; ++col) {
                    vp[r * 4u + col] =
                        view[r * 4u + 0u] * proj[0u * 4u + col] +
                        view[r * 4u + 1u] * proj[1u * 4u + col] +
                        view[r * 4u + 2u] * proj[2u * 4u + col] +
                        view[r * 4u + 3u] * proj[3u * 4u + col];
                }
            }
            return geai::world_stream::extract_frustum_lh(vp);
        };

        const geai::world_stream::Frustum3D frustum = build_cam_frustum_lh(cam3d);
        auto is_model_visible = [&](const f32 m[16], u32 mesh_id) -> bool {
            // Custom meshes (e.g. large terrain chunks) get a generous radius so they are never falsely culled.
            const f32 base_r = (mesh_id >= 100u) ? 96.0f : 2.5f;
            const f32 sx = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            const f32 sy = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
            const f32 sz = std::sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
            const f32 max_scale = std::max({sx, sy, sz, 1.0f});
            const f32 radius = base_r * max_scale;
            if (!std::isfinite(radius)) return true;
            return geai::world_stream::test_sphere(frustum, m[12], m[13], m[14], radius);
        };
        capture.culled_3d_count = 0u;

        // 2. Procedural 3D Skybox Pass
        if (capture.has_skybox_3d_override && capture.skybox_3d_override.enabled) {
            renderer.draw_skybox_3d(cam3d);
        }

        // 2b. Forward 3D Spot Lights (ABI v4.11)
        for (const auto& spot : capture.spot_lights_3d) {
            renderer.add_spot_light_3d(spot);
        }

        // Camera-prioritized 3D point light selection when exceeding kMaxPointLights3D (64)
        const geai::gpu::PointLight3D* l3d = nullptr;
        u32 l3d_count = 0u;
        if (capture.lights_3d.size() > geai::gpu::kMaxPointLights3D) {
            auto& sorted_lights = capture.scratch_lights_3d;
            sorted_lights.assign(capture.lights_3d.begin(), capture.lights_3d.end());
            auto light_score = [&](const geai::gpu::PointLight3D& l) noexcept -> f32 {
                const f32 dx = l.pos.x - cam3d.pos.x;
                const f32 dy = l.pos.y - cam3d.pos.y;
                const f32 dz = l.pos.z - cam3d.pos.z;
                const f32 dist_sq = dx * dx + dy * dy + dz * dz;
                return dist_sq / std::max(l.intensity, 0.01f);
            };
            std::nth_element(
                sorted_lights.begin(),
                sorted_lights.begin() + geai::gpu::kMaxPointLights3D,
                sorted_lights.end(),
                [&](const geai::gpu::PointLight3D& a, const geai::gpu::PointLight3D& b) noexcept {
                    return light_score(a) < light_score(b);
                });
            l3d = sorted_lights.data();
            l3d_count = geai::gpu::kMaxPointLights3D;
        } else if (!capture.lights_3d.empty()) {
            l3d = capture.lights_3d.data();
            l3d_count = static_cast<u32>(capture.lights_3d.size());
        }

        // 3. Legacy v4 3D meshes
        for (const auto& inst : capture.meshes_3d) {
            if (!is_model_visible(inst.model_mat4, inst.mesh_id)) {
                ++capture.culled_3d_count;
                continue;
            }
            const auto& base = resolve_mesh(inst.mesh_id);
            geai::gpu::Mat4 model{};
            std::memcpy(model.m, inst.model_mat4, sizeof(model.m));

            const bool tinted = (inst.r != 1.0f || inst.g != 1.0f || inst.b != 1.0f || inst.a != 1.0f);
            const geai::gpu::MeshVertex3D* vptr = base.verts.data();
            if (tinted) {
                mesh_cache.tinted_scratch = base.verts;
                for (auto& v : mesh_cache.tinted_scratch) {
                    v.r = inst.r;
                    v.g = inst.g;
                    v.b = inst.b;
                    v.a = inst.a;
                }
                vptr = mesh_cache.tinted_scratch.data();
            }

            const u32 gpu_tex = resolve_gpu_texture(renderer, capture, inst.texture_id);
            renderer.draw_3d_mesh(
                cam3d, vptr, static_cast<u32>(base.verts.size()),
                base.indices.data(), static_cast<u32>(base.indices.size()),
                sun_dir, l3d, l3d_count, &model, gpu_tex);
        }

        // 4. v4.2 PBR 3D meshes (frustum-culled, then auto-batched into GPU Instancing!)
        auto& visible_pbr = capture.scratch_visible_pbr;
        visible_pbr.clear();
        for (const auto& inst : capture.meshes_3d_pbr) {
            if (is_model_visible(inst.model_mat4, inst.mesh_id)) {
                visible_pbr.push_back(&inst);
            } else {
                ++capture.culled_3d_count;
            }
        }
        usize pbr_i = 0u;
        auto& inst_batch = capture.scratch_inst_batch;
        inst_batch.clear();
        while (pbr_i < visible_pbr.size()) {
            const auto& first = *visible_pbr[pbr_i];
            usize pbr_end = pbr_i + 1u;
            while (pbr_end < visible_pbr.size()) {
                const auto& cur = *visible_pbr[pbr_end];
                if (cur.mesh_id != first.mesh_id ||
                    cur.albedo_tex_id != first.albedo_tex_id ||
                    cur.normal_tex_id != first.normal_tex_id ||
                    cur.orm_tex_id != first.orm_tex_id ||
                    cur.roughness != first.roughness ||
                    cur.metallic != first.metallic ||
                    cur.emissive != first.emissive) {
                    break;
                }
                ++pbr_end;
            }
            const auto& base = resolve_mesh(first.mesh_id);
            geai::gpu::Material3D mat{};
            mat.roughness = first.roughness;
            mat.metallic = first.metallic;
            mat.emissive = first.emissive;
            mat.normal_scale = first.normal_scale;
            mat.albedo_tex_id = resolve_gpu_texture(renderer, capture, first.albedo_tex_id);
            mat.normal_tex_id = resolve_gpu_texture(renderer, capture, first.normal_tex_id);
            mat.orm_tex_id = resolve_gpu_texture(renderer, capture, first.orm_tex_id);

            const usize batch_count = pbr_end - pbr_i;
            if (batch_count >= 2u) {
                inst_batch.resize(batch_count);
                for (usize k = 0u; k < batch_count; ++k) {
                    const auto& src = *visible_pbr[pbr_i + k];
                    std::memcpy(inst_batch[k].model.m, src.model_mat4, sizeof(inst_batch[k].model.m));
                    inst_batch[k].r = src.r;
                    inst_batch[k].g = src.g;
                    inst_batch[k].b = src.b;
                    inst_batch[k].a = src.a;
                }
                renderer.draw_3d_mesh_instanced(
                    cam3d, base.verts.data(), static_cast<u32>(base.verts.size()),
                    base.indices.data(), static_cast<u32>(base.indices.size()),
                    inst_batch.data(), static_cast<u32>(batch_count),
                    mat, sun_dir, l3d, l3d_count);
            } else {
                geai::gpu::Mat4 model{};
                std::memcpy(model.m, first.model_mat4, sizeof(model.m));
                const bool tinted = (first.r != 1.0f || first.g != 1.0f || first.b != 1.0f || first.a != 1.0f);
                const geai::gpu::MeshVertex3D* vptr = base.verts.data();
                if (tinted) {
                    mesh_cache.tinted_scratch = base.verts;
                    for (auto& v : mesh_cache.tinted_scratch) {
                        v.r *= first.r; v.g *= first.g; v.b *= first.b; v.a *= first.a;
                    }
                    vptr = mesh_cache.tinted_scratch.data();
                }
                renderer.draw_3d_mesh_pbr(
                    cam3d, vptr, static_cast<u32>(base.verts.size()),
                    base.indices.data(), static_cast<u32>(base.indices.size()),
                    mat, sun_dir, l3d, l3d_count, &model);
            }
            pbr_i = pbr_end;
        }

        // 4a. v4.6 PBR v2 3D meshes: separate Opaque/Mask before Blend
        auto& visible_pbr_v2_opaque = capture.scratch_visible_pbr_v2_opaque;
        auto& visible_pbr_v2_blend = capture.scratch_visible_pbr_v2_blend;
        visible_pbr_v2_opaque.clear();
        visible_pbr_v2_blend.clear();
        for (const auto& inst : capture.meshes_3d_pbr_v2) {
            if (!is_model_visible(inst.model_mat4, inst.mesh_id)) {
                ++capture.culled_3d_count;
                continue;
            }
            if (inst.alpha_mode == 2u) {
                visible_pbr_v2_blend.push_back(&inst);
            } else {
                visible_pbr_v2_opaque.push_back(&inst);
            }
        }
        auto render_pbr_v2_list = [&](const std::vector<const GeaiMesh3DPbrV2Instance*>& list) {
            usize idx = 0u;
            while (idx < list.size()) {
                const auto& first = *list[idx];
                usize end_idx = idx + 1u;
                while (end_idx < list.size()) {
                    const auto& cur = *list[end_idx];
                    if (cur.mesh_id != first.mesh_id ||
                        cur.albedo_tex_id != first.albedo_tex_id ||
                        cur.normal_tex_id != first.normal_tex_id ||
                        cur.orm_tex_id != first.orm_tex_id ||
                        cur.emissive_tex_id != first.emissive_tex_id ||
                        cur.roughness != first.roughness ||
                        cur.metallic != first.metallic ||
                        cur.emissive != first.emissive ||
                        cur.normal_scale != first.normal_scale ||
                        cur.alpha_mode != first.alpha_mode ||
                        cur.alpha_cutoff != first.alpha_cutoff ||
                        cur.double_sided != first.double_sided) {
                        break;
                    }
                    ++end_idx;
                }
                const auto& base = resolve_mesh(first.mesh_id);
                geai::gpu::Material3D mat{};
                mat.roughness = std::clamp(first.roughness, 0.05f, 1.0f);
                mat.metallic = std::clamp(first.metallic, 0.0f, 1.0f);
                mat.emissive = std::max(first.emissive, 0.0f);
                mat.normal_scale = std::clamp(first.normal_scale, 0.0f, 4.0f);
                mat.albedo_tex_id = resolve_gpu_texture(renderer, capture, first.albedo_tex_id);
                mat.normal_tex_id = resolve_gpu_texture(renderer, capture, first.normal_tex_id);
                mat.orm_tex_id = resolve_gpu_texture(renderer, capture, first.orm_tex_id);
                mat.emissive_tex_id = resolve_gpu_texture(renderer, capture, first.emissive_tex_id);
                mat.alpha_mode = (first.alpha_mode == 1u)
                                     ? geai::gpu::AlphaMode3D::Mask
                                     : ((first.alpha_mode == 2u) ? geai::gpu::AlphaMode3D::Blend
                                                                 : geai::gpu::AlphaMode3D::Opaque);
                mat.alpha_cutoff = std::clamp(first.alpha_cutoff, 0.0f, 1.0f);
                mat.double_sided = (first.double_sided != 0u);

                const usize batch_count = end_idx - idx;
                if (batch_count >= 2u) {
                    inst_batch.resize(batch_count);
                    for (usize k = 0u; k < batch_count; ++k) {
                        const auto& src = *list[idx + k];
                        std::memcpy(inst_batch[k].model.m, src.model_mat4, sizeof(inst_batch[k].model.m));
                        inst_batch[k].r = src.r;
                        inst_batch[k].g = src.g;
                        inst_batch[k].b = src.b;
                        inst_batch[k].a = src.a;
                    }
                    renderer.draw_3d_mesh_instanced(
                        cam3d, base.verts.data(), static_cast<u32>(base.verts.size()),
                        base.indices.data(), static_cast<u32>(base.indices.size()),
                        inst_batch.data(), static_cast<u32>(batch_count),
                        mat, sun_dir, l3d, l3d_count);
                } else {
                    geai::gpu::Mat4 model{};
                    std::memcpy(model.m, first.model_mat4, sizeof(model.m));
                    const bool tinted = (first.r != 1.0f || first.g != 1.0f || first.b != 1.0f || first.a != 1.0f);
                    const geai::gpu::MeshVertex3D* vptr = base.verts.data();
                    if (tinted) {
                        mesh_cache.tinted_scratch = base.verts;
                        for (auto& v : mesh_cache.tinted_scratch) {
                            v.r *= first.r; v.g *= first.g; v.b *= first.b; v.a *= first.a;
                        }
                        vptr = mesh_cache.tinted_scratch.data();
                    }
                    renderer.draw_3d_mesh_pbr(
                        cam3d, vptr, static_cast<u32>(base.verts.size()),
                        base.indices.data(), static_cast<u32>(base.indices.size()),
                        mat, sun_dir, l3d, l3d_count, &model);
                }
                idx = end_idx;
            }
        };
        render_pbr_v2_list(visible_pbr_v2_opaque);

        // 4b. v4.3 / v4.8 Hardware GPU-Skinned 3D Meshes
        for (const auto& sk : capture.skinned_meshes_3d) {
            if (sk.skinned_mesh_id == 0u || sk.skinned_mesh_id > capture.skinned_meshes.size()) continue;
            if (!is_model_visible(sk.model.m, 100u)) {
                ++capture.culled_3d_count;
                continue;
            }
            const auto& base = capture.skinned_meshes[sk.skinned_mesh_id - 1u];
            geai::gpu::Material3D mat = sk.material;
            mat.albedo_tex_id = resolve_gpu_texture(renderer, capture, mat.albedo_tex_id);
            mat.normal_tex_id = resolve_gpu_texture(renderer, capture, mat.normal_tex_id);
            mat.orm_tex_id = resolve_gpu_texture(renderer, capture, mat.orm_tex_id);
            mat.emissive_tex_id = resolve_gpu_texture(renderer, capture, sk.emissive_tex_id);
            mat.alpha_mode = (sk.alpha_mode == 1u)
                                 ? geai::gpu::AlphaMode3D::Mask
                                 : ((sk.alpha_mode == 2u) ? geai::gpu::AlphaMode3D::Blend
                                                          : geai::gpu::AlphaMode3D::Opaque);
            mat.alpha_cutoff = std::clamp(sk.alpha_cutoff, 0.0f, 1.0f);
            mat.double_sided = (sk.double_sided != 0u);
            renderer.draw_3d_mesh_skinned(
                cam3d, base.verts.data(), static_cast<u32>(base.verts.size()),
                base.indices.data(), static_cast<u32>(base.indices.size()),
                sk.bones.empty() ? nullptr : sk.bones.data(), static_cast<u32>(sk.bones.size()),
                mat, sun_dir, l3d, l3d_count, &sk.model);
        }

        // 5. 3D Decals, Animated Water, and Billboard Particles
        if (!capture.decals_3d.empty()) {
            auto& resolved_decals = capture.scratch_decals;
            resolved_decals.clear();
            for (const auto& dc_in : capture.decals_3d) {
                const f32 dc_r = std::max(dc_in.width, dc_in.depth) * 0.75f + 1.0f;
                if (!geai::world_stream::test_sphere(frustum, dc_in.pos.x, dc_in.pos.y, dc_in.pos.z, dc_r)) {
                    ++capture.culled_3d_count;
                    continue;
                }
                geai::gpu::Decal3D dc = dc_in;
                if (dc.texture_id != 0u) {
                    dc.texture_id = resolve_gpu_texture(renderer, capture, dc.texture_id);
                }
                resolved_decals.push_back(dc);
            }
            if (!resolved_decals.empty()) {
                renderer.draw_3d_decals(cam3d, resolved_decals.data(), static_cast<u32>(resolved_decals.size()),
                                        sun_dir, l3d, l3d_count);
            }
        }
        for (auto& wp : capture.waters_3d) {
            wp.time_sec = sim_time_sec;
            renderer.draw_3d_water(cam3d, wp, sun_dir);
        }
        if (!capture.billboards_3d.empty()) {
            auto& resolved_billboards = capture.scratch_billboards;
            resolved_billboards.clear();
            for (const auto& bb_in : capture.billboards_3d) {
                const f32 bb_r = bb_in.size * 0.75f + 1.0f;
                if (!geai::world_stream::test_sphere(frustum, bb_in.pos.x, bb_in.pos.y, bb_in.pos.z, bb_r)) {
                    ++capture.culled_3d_count;
                    continue;
                }
                geai::gpu::Billboard3D bb = bb_in;
                if (bb.texture_id != 0u) {
                    bb.texture_id = resolve_gpu_texture(renderer, capture, bb.texture_id);
                }
                resolved_billboards.push_back(bb);
            }
            if (!resolved_billboards.empty()) {
                renderer.draw_3d_billboards(cam3d, resolved_billboards.data(), static_cast<u32>(resolved_billboards.size()));
            }
        }

        // 5a. v4.6 PBR v2 transparent/blended 3D meshes (sorted back-to-front after opaque/water/billboards)
        if (visible_pbr_v2_blend.size() > 1u) {
            std::sort(visible_pbr_v2_blend.begin(), visible_pbr_v2_blend.end(),
                      [&](const GeaiMesh3DPbrV2Instance* a, const GeaiMesh3DPbrV2Instance* b) noexcept {
                          const f32 dax = a->model_mat4[12] - cam3d.pos.x;
                          const f32 day = a->model_mat4[13] - cam3d.pos.y;
                          const f32 daz = a->model_mat4[14] - cam3d.pos.z;
                          const f32 dbx = b->model_mat4[12] - cam3d.pos.x;
                          const f32 dby = b->model_mat4[13] - cam3d.pos.y;
                          const f32 dbz = b->model_mat4[14] - cam3d.pos.z;
                          return (dax * dax + day * day + daz * daz) > (dbx * dbx + dby * dby + dbz * dbz);
                      });
        }
        render_pbr_v2_list(visible_pbr_v2_blend);

        // 5b. 3D Debug Wireframe Boxes & 3D Gizmos (lines, wireframe spheres)
        if (debug && !capture.debug_boxes_3d.empty()) {
            for (const auto& db : capture.debug_boxes_3d) {
                renderer.draw_3d_debug_box(cam3d, db.min_p, db.max_p, db.r, db.g, db.b);
            }
        }
        for (const auto& ln : capture.lines_3d) {
            renderer.draw_3d_line(cam3d, ln.a, ln.b, ln.r, ln.g, ln.b_col);
        }
        for (const auto& sp : capture.spheres_wire_3d) {
            renderer.draw_3d_sphere_wire(cam3d, sp.center, sp.radius, sp.r, sp.g, sp.b_col, 16u);
        }
    }

    if (!capture.quads.empty() || !has_any_3d) {
        auto& resolved_quads = capture.scratch_quads;
        resolved_quads.assign(capture.quads.begin(), capture.quads.end());
        for (auto& q : resolved_quads) {
            if (q.texture_id != 0u) {
                q.texture_id = resolve_gpu_texture(renderer, capture, q.texture_id);
            }
        }
        renderer.draw_2d_scene(
            capture.camera,
            resolved_quads.empty() ? nullptr : resolved_quads.data(),
            static_cast<u32>(resolved_quads.size()),
            capture.lights.empty() ? nullptr : capture.lights.data(),
            static_cast<u32>(capture.lights.size()),
            capture.ambient_intensity,
            (debug && !capture.debug_boxes.empty()) ? capture.debug_boxes.data() : nullptr,
            debug ? static_cast<u32>(capture.debug_boxes.size()) : 0u,
            capture.occluders.empty() ? nullptr : capture.occluders.data(),
            static_cast<u32>(capture.occluders.size()));
    }
    for (const auto& ln : capture.lines_2d) {
        renderer.draw_2d_line(capture.camera, ln.x0, ln.y0, ln.x1, ln.y1, ln.r, ln.g, ln.b_col);
    }

    draw_captured_ui(renderer, capture.ui_rects, capture.texts);
    if (draw_som) {
        std::vector<SomMark> marks = draw_som_overlay(renderer, capture);
        if (out_som_marks != nullptr) {
            *out_som_marks = std::move(marks);
        }
    }
    if (call_end_frame) {
        renderer.end_frame();
    }
}


}  // namespace geai::agent
