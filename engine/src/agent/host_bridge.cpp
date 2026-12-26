#include "agent/host_bridge.hpp"
#include "agent/agent_common.hpp"

#include "geai/gltf.hpp"
#include "geai/picture.hpp"
#include "geai/world_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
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

void cb_log_msg(void* /*user*/, const char* msg) {
    if (msg) {
        std::cerr << "[module] " << msg << '\n';
    }
}

uint32_t cb_create_texture_rgba8(void* user, uint32_t w, uint32_t h, const uint8_t* rgba, uint32_t pixel_art) {
    if (!user || !rgba || w == 0u || h == 0u || w > 4096u || h > 4096u) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->free_texture_slots.empty() && buf->textures.size() >= 256u) {
        ++buf->anomalies;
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
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->free_texture_slots.empty() && buf->textures.size() >= 256u) {
        ++buf->anomalies;
        return 0u;
    }
    DeferredTexture tex{};
    tex.png_path = path_utf8;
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
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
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
                return 0u;
            }
        }
    } else {
        std::string obj_text;
        std::string io_err;
        if (!read_text_file(path_utf8, obj_text, io_err)) {
            std::vector<u8> pak_bytes;
            if (!try_read_pak(path_utf8, pak_bytes)) {
                return 0u;
            }
            obj_text.assign(reinterpret_cast<const char*>(pak_bytes.data()), pak_bytes.size());
        }
        if (!geai::gpu::load_obj_mesh(obj_text, r, g, b, mesh.verts, mesh.indices, parse_err)) {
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
    if (!user || !pos_xyz || !indices || vert_count == 0u || index_count < 3u ||
        (index_count % 3u) != 0u || vert_count > 500000u || index_count > 3000000u) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        return 0u;
    }
    for (uint32_t i = 0u; i < index_count; ++i) {
        if (indices[i] >= vert_count) {
            ++buf->anomalies;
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

void cb_emit_debug_box_3d(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z, float r, float g, float b) {
    if (!user) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(min_z) ||
        !finite_f32(max_x) || !finite_f32(max_y) || !finite_f32(max_z) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->debug_boxes_3d.size() >= kMaxFrameDebugBoxes) return;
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
    if (buf->decals_3d.size() >= 256u) return;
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
    if (buf->waters_3d.size() >= 8u) return;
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
    if (buf->textures.size() >= 256u) {
        ++buf->anomalies;
        return 0u;
    }
    buf->textures.push_back(std::move(dt));
    return static_cast<uint32_t>(buf->textures.size());
}

void eval_glb_channel(const geai::gltf::GltfAnimChannel& ch,
                      f32 t,
                      f32* out_vals,
                      usize comps,
                      bool is_quat) noexcept {
    if (ch.times.empty() || ch.values.size() < ch.times.size() * comps) {
        return;
    }
    const usize n = ch.times.size();
    if (n == 1u || t <= ch.times[0u]) {
        for (usize k = 0u; k < comps; ++k) out_vals[k] = ch.values[k];
        return;
    }
    if (t >= ch.times[n - 1u]) {
        const usize base = (n - 1u) * comps;
        for (usize k = 0u; k < comps; ++k) out_vals[k] = ch.values[base + k];
        return;
    }
    usize hi = 1u;
    while (hi < n && ch.times[hi] < t) {
        ++hi;
    }
    const usize lo = hi - 1u;
    const f32 span = ch.times[hi] - ch.times[lo];
    const f32 alpha = (span > 1e-6f) ? std::clamp((t - ch.times[lo]) / span, 0.0f, 1.0f) : 0.0f;
    const f32* a = ch.values.data() + lo * comps;
    const f32* b = ch.values.data() + hi * comps;
    if (is_quat && comps == 4u) {
        f32 dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        f32 b_sign = (dot < 0.0f) ? -1.0f : 1.0f;
        dot = std::clamp(dot * b_sign, -1.0f, 1.0f);
        f32 q[4];
        if (dot > 0.9995f) {
            for (usize k = 0u; k < 4u; ++k) q[k] = a[k] + alpha * (b[k] * b_sign - a[k]);
        } else {
            const f32 theta = std::acos(dot);
            const f32 sin_t = std::sin(theta);
            const f32 wa = std::sin((1.0f - alpha) * theta) / sin_t;
            const f32 wb = (std::sin(alpha * theta) / sin_t) * b_sign;
            for (usize k = 0u; k < 4u; ++k) q[k] = wa * a[k] + wb * b[k];
        }
        const f32 len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        const f32 inv = (len > 1e-6f) ? (1.0f / len) : 1.0f;
        for (usize k = 0u; k < 4u; ++k) out_vals[k] = q[k] * inv;
    } else {
        for (usize k = 0u; k < comps; ++k) {
            out_vals[k] = a[k] + alpha * (b[k] - a[k]);
        }
    }
}

geai::gpu::Mat4 make_trs_row_major(const f32 t[3], const f32 q[4], const f32 s[3]) noexcept {
    const f32 x = q[0], y = q[1], z = q[2], w = q[3];
    const f32 xx = x * x, yy = y * y, zz = z * z;
    const f32 xy = x * y, xz = x * z, yz = y * z;
    const f32 wx = w * x, wy = w * y, wz = w * z;

    geai::gpu::Mat4 m = geai::gpu::Mat4::identity();
    // Row-vector convention: v' = v * (S * R * T)
    m.m[0]  = s[0] * (1.0f - 2.0f * (yy + zz));
    m.m[1]  = s[0] * (2.0f * (xy + wz));
    m.m[2]  = s[0] * (2.0f * (xz - wy));
    m.m[3]  = 0.0f;

    m.m[4]  = s[1] * (2.0f * (xy - wz));
    m.m[5]  = s[1] * (1.0f - 2.0f * (xx + zz));
    m.m[6]  = s[1] * (2.0f * (yz + wx));
    m.m[7]  = 0.0f;

    m.m[8]  = s[2] * (2.0f * (xz + wy));
    m.m[9]  = s[2] * (2.0f * (yz - wx));
    m.m[10] = s[2] * (1.0f - 2.0f * (xx + yy));
    m.m[11] = 0.0f;

    m.m[12] = t[0];
    m.m[13] = t[1];
    m.m[14] = t[2];
    m.m[15] = 1.0f;
    return m;
}

}  // namespace

uint32_t cb_load_glb_scene(void* user, const char* path_utf8, GeaiGlbSceneInfo* out_info) {
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf == nullptr || path_utf8 == nullptr || path_utf8[0] == '\0') {
        return 0u;
    }
    if (buf->glb_scenes.size() >= 64u || buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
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
    const auto& skin = scene.skins[0u];
    const auto& clip = scene.animations[anim_index];
    const u32 count = static_cast<u32>(std::min<usize>({skin.joint_nodes.size(), static_cast<usize>(max_bones), 64u}));
    if (count == 0u) {
        return 0u;
    }

    f32 t = time_sec;
    if (clip.duration > 1e-6f) {
        if (loop != 0u) {
            t = std::fmod(t, clip.duration);
            if (t < 0.0f) t += clip.duration;
        } else {
            t = std::clamp(t, 0.0f, clip.duration);
        }
    } else {
        t = 0.0f;
    }

    for (u32 j = 0u; j < count; ++j) {
        const u32 node_id = skin.joint_nodes[j];
        f32 tr[3] = {0.0f, 0.0f, 0.0f};
        f32 rot[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        f32 sc[3] = {1.0f, 1.0f, 1.0f};
        for (const auto& ch : clip.channels) {
            if (ch.target_node != node_id) continue;
            if (ch.path == "translation") {
                eval_glb_channel(ch, t, tr, 3u, false);
            } else if (ch.path == "rotation") {
                eval_glb_channel(ch, t, rot, 4u, true);
            } else if (ch.path == "scale") {
                eval_glb_channel(ch, t, sc, 3u, false);
            }
        }
        const geai::gpu::Mat4 local = make_trs_row_major(tr, rot, sc);
        const geai::gpu::Mat4 final_mat =
            (j < skin.inverse_bind_matrices.size())
                ? geai::gpu::Mat4::multiply(skin.inverse_bind_matrices[j], local)
                : local;
        std::memcpy(out_bone_matrices_16 + static_cast<usize>(j) * 16u, final_mat.m, 16u * sizeof(f32));
    }
    return count;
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
    }
    return dt.gpu_id;
}

void render_captured_frame(geai::gpu::Dx11Renderer& renderer,
                           FrameCaptureBuffer& capture,
                           BuiltinMeshCache& mesh_cache,
                           bool debug,
                           f32 sim_time_sec,
                           bool call_end_frame,
                           bool auto_3d_bloom) {
    for (u32 dead_gpu_id : capture.pending_destroy_gpu_textures) {
        renderer.destroy_texture(dead_gpu_id);
    }
    capture.pending_destroy_gpu_textures.clear();

    geai::gpu::PostProcessConfig pp =
        capture.has_post_process_override ? capture.post_process_override : renderer.post_process();
    const bool has_any_3d = !capture.meshes_3d.empty() || !capture.meshes_3d_pbr.empty() ||
                            !capture.skinned_meshes_3d.empty() || !capture.billboards_3d.empty() ||
                            !capture.decals_3d.empty() || !capture.waters_3d.empty() ||
                            !capture.debug_boxes_3d.empty() ||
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
        std::vector<geai::gpu::MeshInstance3D> sh_batch;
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

        const geai::gpu::PointLight3D* l3d =
            capture.lights_3d.empty() ? nullptr : capture.lights_3d.data();
        const u32 l3d_count = static_cast<u32>(
            std::min<usize>(capture.lights_3d.size(), geai::gpu::kMaxPointLights3D));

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
        std::vector<const GeaiMesh3DPbrInstance*> visible_pbr;
        visible_pbr.reserve(capture.meshes_3d_pbr.size());
        for (const auto& inst : capture.meshes_3d_pbr) {
            if (is_model_visible(inst.model_mat4, inst.mesh_id)) {
                visible_pbr.push_back(&inst);
            } else {
                ++capture.culled_3d_count;
            }
        }
        usize pbr_i = 0u;
        std::vector<geai::gpu::MeshInstance3D> inst_batch;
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

        // 4b. v4.3 Hardware GPU-Skinned 3D Meshes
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
            renderer.draw_3d_mesh_skinned(
                cam3d, base.verts.data(), static_cast<u32>(base.verts.size()),
                base.indices.data(), static_cast<u32>(base.indices.size()),
                sk.bones.empty() ? nullptr : sk.bones.data(), static_cast<u32>(sk.bones.size()),
                mat, sun_dir, l3d, l3d_count, &sk.model);
        }

        // 5. 3D Decals, Animated Water, and Billboard Particles
        if (!capture.decals_3d.empty()) {
            std::vector<geai::gpu::Decal3D> resolved_decals;
            resolved_decals.reserve(capture.decals_3d.size());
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
            std::vector<geai::gpu::Billboard3D> resolved_billboards;
            resolved_billboards.reserve(capture.billboards_3d.size());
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

        // 5b. 3D Debug Wireframe Boxes (when --debug active)
        if (debug && !capture.debug_boxes_3d.empty()) {
            for (const auto& db : capture.debug_boxes_3d) {
                renderer.draw_3d_debug_box(cam3d, db.min_p, db.max_p, db.r, db.g, db.b);
            }
        }
    }

    if (!capture.quads.empty() || !has_any_3d) {
        std::vector<geai::gpu::Quad2D> resolved_quads = capture.quads;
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

    draw_captured_ui(renderer, capture.ui_rects, capture.texts);
    if (call_end_frame) {
        renderer.end_frame();
    }
}


}  // namespace geai::agent
