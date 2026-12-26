#include "agent/host_bridge.hpp"
#include "agent/agent_common.hpp"

#include "geai/gltf.hpp"
#include "geai/picture.hpp"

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
    if (buf->textures.size() >= 256u) {
        ++buf->anomalies;
        return 0u;
    }
    const usize bytes = static_cast<usize>(w) * static_cast<usize>(h) * 4u;
    DeferredTexture tex{};
    tex.w = w;
    tex.h = h;
    tex.rgba.assign(rgba, rgba + bytes);
    tex.pixel_art = (pixel_art != 0u);
    buf->textures.push_back(std::move(tex));
    return static_cast<uint32_t>(buf->textures.size());  // 1-based handle
}

uint32_t cb_load_texture_png(void* user, const char* path_utf8, uint32_t pixel_art) {
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->textures.size() >= 256u) {
        ++buf->anomalies;
        return 0u;
    }
    DeferredTexture tex{};
    tex.png_path = path_utf8;
    tex.pixel_art = (pixel_art != 0u);
    buf->textures.push_back(std::move(tex));
    return static_cast<uint32_t>(buf->textures.size());  // 1-based handle
}

uint32_t cb_load_mesh_obj(void* user, const char* path_utf8, float r, float g, float b) {
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        return 0u;
    }
    BuiltinMesh3D mesh{};
    std::string parse_err;
    const std::string_view psv(path_utf8);
    const bool is_glb = (psv.size() >= 4u &&
                         (psv.substr(psv.size() - 4u) == ".glb" || psv.substr(psv.size() - 4u) == ".GLB"));
    if (is_glb) {
        if (!geai::gltf::load_glb_file(path_utf8, mesh.verts, mesh.indices, parse_err)) {
            return 0u;
        }
    } else {
        std::string obj_text;
        std::string io_err;
        if (!read_text_file(path_utf8, obj_text, io_err)) {
            return 0u;
        }
        if (!geai::gpu::load_obj_mesh(obj_text, r, g, b, mesh.verts, mesh.indices, parse_err)) {
            return 0u;
        }
    }
    buf->custom_meshes.push_back(std::move(mesh));
    return 100u + static_cast<uint32_t>(buf->custom_meshes.size() - 1u);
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
    return cb_load_mesh_obj(user, path_utf8, 1.0f, 1.0f, 1.0f);
}

uint32_t cb_load_wav_clip(void* user, const char* path_utf8) {
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->wav_mixer.clip_count() >= 128u) {
        return 0u;
    }
    geai::audio::wav::AudioClip clip{};
    std::string err;
    if (!geai::audio::wav::load_wav_file(path_utf8, clip, err)) {
        return 0u;
    }
    return buf->wav_mixer.add_clip(std::move(clip)) + 1u;  // 1-based handle
}

void cb_play_wav_clip(void* user, uint32_t clip_id, float volume, float pan) {
    if (!user || clip_id == 0u || !finite_f32(volume) || !finite_f32(pan)) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->wav_mixer.play(clip_id - 1u, std::clamp(volume, 0.0f, 2.0f), std::clamp(pan, -1.0f, 1.0f), 1.0f, false)) {
        ++buf->sfx_events;
    }
}

void mix_wav_clips_into_pcm(FrameCaptureBuffer& capture, std::span<i16> stereo_pcm) noexcept {
    if (stereo_pcm.empty() || capture.wav_mixer.active_voices() == 0u) {
        return;
    }
    i16 chunk[1024]{};
    usize offset = 0u;
    while (offset < stereo_pcm.size()) {
        const usize n = std::min<usize>(stereo_pcm.size() - offset, 1024u);
        const usize aligned = n & ~usize{1u};
        if (aligned == 0u) {
            break;
        }
        std::span<i16> chunk_span(chunk, aligned);
        capture.wav_mixer.render(chunk_span);
        for (usize i = 0u; i < aligned; ++i) {
            const i32 mixed = static_cast<i32>(stereo_pcm[offset + i]) + static_cast<i32>(chunk[i]);
            stereo_pcm[offset + i] = static_cast<i16>(std::clamp(mixed, -32768, 32767));
        }
        offset += aligned;
    }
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
    geai::gpu::PostProcessConfig pp =
        capture.has_post_process_override ? capture.post_process_override : renderer.post_process();
    const bool has_any_3d = !capture.meshes_3d.empty() || !capture.meshes_3d_pbr.empty() || !capture.billboards_3d.empty();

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
        geai::gpu::ShadowConfig3D scfg{};
        scfg.enabled = true;
        scfg.light_dir = sun_dir;
        scfg.focus_pos = cam3d.target;
        scfg.ortho_half_size = 36.0f;
        scfg.near_z = 0.5f;
        scfg.far_z = 140.0f;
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
        renderer.end_shadow_pass();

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

        // 4. v4.2 PBR 3D meshes (auto-batched into GPU Instancing when consecutive meshes share mesh_id + material!)
        usize pbr_i = 0u;
        std::vector<geai::gpu::MeshInstance3D> inst_batch;
        while (pbr_i < capture.meshes_3d_pbr.size()) {
            const auto& first = capture.meshes_3d_pbr[pbr_i];
            usize pbr_end = pbr_i + 1u;
            while (pbr_end < capture.meshes_3d_pbr.size()) {
                const auto& cur = capture.meshes_3d_pbr[pbr_end];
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
                    const auto& src = capture.meshes_3d_pbr[pbr_i + k];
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

        // 5. 3D Billboard Particles
        if (!capture.billboards_3d.empty()) {
            for (auto& bb : capture.billboards_3d) {
                if (bb.texture_id != 0u) {
                    bb.texture_id = resolve_gpu_texture(renderer, capture, bb.texture_id);
                }
            }
            renderer.draw_3d_billboards(cam3d, capture.billboards_3d.data(), static_cast<u32>(capture.billboards_3d.size()));
        }
    }

    if (!capture.quads.empty() || !has_any_3d) {
        for (auto& q : capture.quads) {
            if (q.texture_id != 0u) {
                q.texture_id = resolve_gpu_texture(renderer, capture, q.texture_id);
            }
        }
        renderer.draw_2d_scene(
            capture.camera,
            capture.quads.empty() ? nullptr : capture.quads.data(),
            static_cast<u32>(capture.quads.size()),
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
