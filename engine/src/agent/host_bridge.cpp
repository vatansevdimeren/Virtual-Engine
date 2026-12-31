#include "agent/host_bridge.hpp"
#include "agent/agent_common.hpp"

#include "geai/world_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace geai::agent {

// ============================================================================
// 2D Camera, Quads, Lights, Occluders, Lines, Debug Boxes & UI Rects
// ============================================================================

void cb_set_camera_2d(void* user, float center_x, float center_y, float view_w, float view_h, float ambient) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(center_x) || !finite_f32(center_y) || !finite_f32(view_w) ||
        !finite_f32(view_h) || !finite_f32(ambient) || view_w <= 0.0f || view_h <= 0.0f) {
        record_anomaly(buf, "set_camera_2d", "invalid or non-finite camera parameters");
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
        record_anomaly(buf, "emit_ui_rect", "invalid or non-finite rect parameters");
        return;
    }
    if (buf->ui_rects.size() >= kMaxFrameQuads) {
        record_anomaly(buf, "emit_ui_rect", "ui_rects capacity exceeded");
        return;
    }
    UiRectDraw draw{};
    draw.x = x;
    draw.y = y;
    draw.w = w;
    draw.h = h;
    draw.r = r;
    draw.g = g;
    draw.b = b;
    draw.a = a;
    buf->ui_rects.push_back(draw);
}

void cb_emit_ui_image(void* user, float x, float y, float w, float h,
                      uint32_t texture_id, float u0, float v0, float u1, float v1,
                      float r, float g, float b, float a) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(w) || !finite_f32(h) ||
        !finite_f32(u0) || !finite_f32(v0) || !finite_f32(u1) || !finite_f32(v1) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b) || !finite_f32(a) ||
        w <= 0.0f || h <= 0.0f) {
        record_anomaly(buf, "emit_ui_image", "invalid or non-finite image rect parameters");
        return;
    }
    if (buf->ui_rects.size() >= kMaxFrameQuads) {
        record_anomaly(buf, "emit_ui_image", "ui_rects capacity exceeded");
        return;
    }
    UiRectDraw draw{};
    draw.x = x;
    draw.y = y;
    draw.w = w;
    draw.h = h;
    draw.r = r;
    draw.g = g;
    draw.b = b;
    draw.a = a;
    draw.texture_id = texture_id;
    draw.u0 = u0;
    draw.v0 = v0;
    draw.u1 = u1;
    draw.v1 = v1;
    buf->ui_rects.push_back(draw);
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
        record_anomaly(buf, "emit_quad", "non-finite quad parameters");
        return;
    }
    if (buf->quads.size() >= kMaxFrameQuads) {
        record_anomaly(buf, "emit_quad", "quads capacity exceeded");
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
        record_anomaly(buf, "emit_light", "non-finite light parameters");
        return;
    }
    if (buf->lights.size() >= kMaxFrameLights) {
        record_anomaly(buf, "emit_light", "lights capacity exceeded");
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
        record_anomaly(buf, "emit_debug_box", "non-finite debug box parameters");
        return;
    }
    if (buf->debug_boxes.size() >= kMaxFrameDebugBoxes) {
        record_anomaly(buf, "emit_debug_box", "debug_boxes capacity exceeded");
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
        record_anomaly(buf, "emit_text", "non-finite text parameters");
        return;
    }
    if (buf->texts.size() >= kMaxFrameTexts) {
        record_anomaly(buf, "emit_text", "texts capacity exceeded");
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

void cb_emit_occluder_2d(void* user, float min_x, float min_y, float max_x, float max_y) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(max_x) || !finite_f32(max_y)) {
        record_anomaly(buf, "emit_occluder_2d", "non-finite occluder bounds");
        return;
    }
    if (buf->occluders.size() >= geai::gpu::kMaxOccluders2D) {
        record_anomaly(buf, "emit_occluder_2d", "occluders capacity exceeded");
        return;
    }
    buf->occluders.push_back(geai::gpu::Occluder2D{min_x, min_y, max_x, max_y});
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
        record_anomaly(buf, "emit_line_2d", "non-finite line parameters");
        return;
    }
    if (buf->lines_2d.size() >= kMaxFrameDebugBoxes) {
        record_anomaly(buf, "emit_line_2d", "lines_2d capacity exceeded");
        return;
    }
    buf->lines_2d.push_back(Line2DDraw{x0, y0, x1, y1, r, g, b});
}

// ============================================================================
// 3D Camera, Meshes, PBR v2, Skinning, Billboards, Decals, Water & Lights
// ============================================================================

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
        record_anomaly(buf, "set_camera_3d", "invalid or non-finite 3D camera parameters");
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

void cb_set_viewport_3d(void* user, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (w == 0u || h == 0u) {
        buf->has_viewport_3d = false;
        buf->vp3d_x = 0u;
        buf->vp3d_y = 0u;
        buf->vp3d_w = 0u;
        buf->vp3d_h = 0u;
        return;
    }
    buf->vp3d_x = x;
    buf->vp3d_y = y;
    buf->vp3d_w = w;
    buf->vp3d_h = h;
    buf->has_viewport_3d = true;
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
        record_anomaly(buf, "emit_mesh_3d", "non-finite mesh color or matrix");
        return;
    }
    if (buf->meshes_3d.size() >= kMaxFrameMeshes3D) {
        record_anomaly(buf, "emit_mesh_3d", "meshes_3d capacity exceeded");
        return;
    }
    buf->meshes_3d.push_back(*mesh);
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
        record_anomaly(buf, "emit_mesh_3d_pbr", "non-finite PBR mesh parameters");
        return;
    }
    if (buf->meshes_3d_pbr.size() >= kMaxFrameMeshes3D * 4u) {
        record_anomaly(buf, "emit_mesh_3d_pbr", "meshes_3d_pbr capacity exceeded");
        return;
    }
    buf->meshes_3d_pbr.push_back(*mesh);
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
        record_anomaly(buf, "emit_mesh_3d_pbr_v2", "non-finite PBR v2 mesh parameters");
        return;
    }
    if (buf->meshes_3d_pbr_v2.size() >= kMaxFrameMeshes3D * 4u) {
        record_anomaly(buf, "emit_mesh_3d_pbr_v2", "meshes_3d_pbr_v2 capacity exceeded");
        return;
    }
    buf->meshes_3d_pbr_v2.push_back(*mesh);
}

void cb_emit_mesh_3d_pbr_v3(void* user, const GeaiMesh3DMaterialExt* mesh) {
    if (!user || !mesh) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    const GeaiMesh3DPbrV2Instance& b = mesh->base;
    bool ok = finite_f32(b.r) && finite_f32(b.g) && finite_f32(b.b) && finite_f32(b.a) &&
              finite_f32(b.roughness) && finite_f32(b.metallic) &&
              finite_f32(b.emissive) && finite_f32(b.normal_scale) &&
              finite_f32(b.alpha_cutoff) &&
              finite_f32(mesh->uv_scale_x) && finite_f32(mesh->uv_scale_y) &&
              finite_f32(mesh->uv_offset_x) && finite_f32(mesh->uv_offset_y) &&
              finite_f32(mesh->outline_width);
    for (int i = 0; i < 16 && ok; ++i) {
        if (!finite_f32(b.model_mat4[i])) {
            ok = false;
        }
    }
    if (!ok) {
        record_anomaly(buf, "emit_mesh_3d_pbr_v3", "non-finite PBR v3 mesh parameters");
        return;
    }
    if (buf->meshes_3d_pbr_v3.size() >= kMaxFrameMeshes3D * 4u) {
        record_anomaly(buf, "emit_mesh_3d_pbr_v3", "meshes_3d_pbr_v3 capacity exceeded");
        return;
    }
    Mesh3DDraw draw{};
    draw.base = b;
    draw.uv_scale_x = (mesh->uv_scale_x == 0.0f) ? 1.0f : mesh->uv_scale_x;
    draw.uv_scale_y = (mesh->uv_scale_y == 0.0f) ? 1.0f : mesh->uv_scale_y;
    draw.uv_offset_x = mesh->uv_offset_x;
    draw.uv_offset_y = mesh->uv_offset_y;
    draw.shading_mode = std::min<u32>(mesh->shading_mode, 2u);
    draw.outline_width = std::max(mesh->outline_width, 0.0f);
    buf->meshes_3d_pbr_v3.push_back(draw);
}

void cb_emit_mesh_3d_skinned(void* user, const GeaiSkinnedMesh3DInstance* inst) {
    if (!user || !inst || inst->skinned_mesh_id == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (inst->skinned_mesh_id > buf->skinned_meshes.size() || buf->skinned_meshes_3d.size() >= 256u) {
        record_anomaly(buf, "emit_mesh_3d_skinned", "invalid skinned_mesh_id or capacity exceeded");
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
        record_anomaly(buf, "emit_mesh_3d_skinned", "non-finite skinned mesh parameters or bones");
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
        record_anomaly(buf, "emit_mesh_3d_skinned_pbr_v2", "invalid skinned_mesh_id or capacity exceeded");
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
        record_anomaly(buf, "emit_mesh_3d_skinned_pbr_v2", "non-finite skinned PBR v2 parameters or bones");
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

void cb_emit_light_3d(void* user, const GeaiPointLight3D* light) {
    if (!user || !light) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(light->x) || !finite_f32(light->y) || !finite_f32(light->z) ||
        !finite_f32(light->radius) || !finite_f32(light->r) || !finite_f32(light->g) ||
        !finite_f32(light->b) || !finite_f32(light->intensity)) {
        record_anomaly(buf, "emit_light_3d", "non-finite 3D light parameters");
        return;
    }
    if (buf->lights_3d.size() >= kMaxFrameLights) {
        record_anomaly(buf, "emit_light_3d", "lights_3d capacity exceeded");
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
        record_anomaly(buf, "emit_spot_light_3d", "non-finite 3D spot light parameters");
        return;
    }
    if (buf->spot_lights_3d.size() >= geai::gpu::kMaxSpotLights3D) {
        record_anomaly(buf, "emit_spot_light_3d", "spot_lights_3d capacity exceeded");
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

void cb_emit_billboard_3d(void* user, const GeaiBillboard3D* bb) {
    if (!user || !bb) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(bb->x) || !finite_f32(bb->y) || !finite_f32(bb->z) ||
        !finite_f32(bb->size) || bb->size <= 0.0f ||
        !finite_f32(bb->r) || !finite_f32(bb->g) || !finite_f32(bb->b) || !finite_f32(bb->a) ||
        !finite_f32(bb->emissive)) {
        record_anomaly(buf, "emit_billboard_3d", "invalid or non-finite billboard parameters");
        return;
    }
    if (buf->billboards_3d.size() >= kMaxFrameQuads) {
        record_anomaly(buf, "emit_billboard_3d", "billboards_3d capacity exceeded");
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

void cb_emit_decal_3d(void* user, const GeaiDecal3D* d) {
    if (!user || !d) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(d->x) || !finite_f32(d->y) || !finite_f32(d->z) ||
        !finite_f32(d->width) || !finite_f32(d->depth) || !finite_f32(d->rotation_y) ||
        !finite_f32(d->r) || !finite_f32(d->g) || !finite_f32(d->b) || !finite_f32(d->a)) {
        record_anomaly(buf, "emit_decal_3d", "non-finite decal parameters");
        return;
    }
    if (buf->decals_3d.size() >= 256u) {
        record_anomaly(buf, "emit_decal_3d", "decals_3d capacity exceeded");
        return;
    }
    geai::gpu::Decal3D dec{};
    dec.pos = {d->x, d->y, d->z};
    dec.normal = {0.0f, 1.0f, 0.0f};
    dec.width = d->width;
    dec.depth = d->depth;
    dec.rotation_y = d->rotation_y;
    dec.r = d->r;
    dec.g = d->g;
    dec.b = d->b;
    dec.a = d->a;
    dec.texture_id = d->texture_id;
    buf->decals_3d.push_back(dec);
}

void cb_emit_water_3d(void* user, const GeaiWaterPlane3D* w) {
    if (!user || !w) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(w->cx) || !finite_f32(w->cy) || !finite_f32(w->cz) ||
        !finite_f32(w->width) || !finite_f32(w->depth) || !finite_f32(w->wave_amp) || !finite_f32(w->wave_freq) ||
        !finite_f32(w->shallow_r) || !finite_f32(w->shallow_g) || !finite_f32(w->shallow_b) ||
        !finite_f32(w->deep_r) || !finite_f32(w->deep_g) || !finite_f32(w->deep_b) ||
        !finite_f32(w->alpha) || w->width <= 0.0f || w->depth <= 0.0f) {
        record_anomaly(buf, "emit_water_3d", "invalid or non-finite water parameters");
        return;
    }
    if (buf->waters_3d.size() >= 8u) {
        record_anomaly(buf, "emit_water_3d", "waters_3d capacity exceeded");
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

// ============================================================================
// Post-FX, Atmosphere, Shadows & 3D Debug Gizmos
// ============================================================================

void cb_set_post_process(void* user, const GeaiPostProcess* pp) {
    if (!user || !pp) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(pp->bloom_threshold) || !finite_f32(pp->bloom_intensity) ||
        !finite_f32(pp->exposure) || !finite_f32(pp->vignette)) {
        record_anomaly(buf, "set_post_process", "non-finite post-process parameters");
        return;
    }
    buf->post_process_override.enable_bloom = (pp->enable_bloom != 0u);
    buf->post_process_override.bloom_threshold = std::clamp(pp->bloom_threshold, 0.1f, 4.0f);
    buf->post_process_override.bloom_intensity = std::clamp(pp->bloom_intensity, 0.0f, 2.5f);
    buf->post_process_override.exposure = std::clamp(pp->exposure, 0.2f, 3.0f);
    buf->post_process_override.vignette = std::clamp(pp->vignette, 0.0f, 1.0f);
    buf->has_post_process_override = true;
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
        record_anomaly(buf, "set_post_process_v2", "non-finite post-process v2 parameters");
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

void cb_set_fog_3d(void* user, const GeaiFog3D* fog) {
    if (!user || !fog) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(fog->start) || !finite_f32(fog->end) ||
        !finite_f32(fog->r) || !finite_f32(fog->g) || !finite_f32(fog->b)) {
        record_anomaly(buf, "set_fog_3d", "non-finite fog parameters");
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
        record_anomaly(buf, "set_skybox_3d", "non-finite skybox parameters");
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

void cb_set_shadow_config_3d(void* user, const GeaiShadowConfig3D* scfg) {
    if (!user || !scfg) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(scfg->ortho_half_size) || !finite_f32(scfg->near_z) ||
        !finite_f32(scfg->far_z) || !finite_f32(scfg->bias) || !finite_f32(scfg->strength)) {
        record_anomaly(buf, "set_shadow_config_3d", "non-finite shadow config parameters");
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

void cb_emit_debug_box_3d(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z, float r, float g, float b) {
    if (!user) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(min_z) ||
        !finite_f32(max_x) || !finite_f32(max_y) || !finite_f32(max_z) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b)) {
        record_anomaly(buf, "emit_debug_box_3d", "non-finite 3D debug box parameters");
        return;
    }
    if (buf->debug_boxes_3d.size() >= kMaxFrameDebugBoxes) {
        record_anomaly(buf, "emit_debug_box_3d", "debug_boxes_3d capacity exceeded");
        return;
    }
    buf->debug_boxes_3d.push_back(DebugBox3DDraw{{min_x, min_y, min_z}, {max_x, max_y, max_z}, r, g, b});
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
        record_anomaly(buf, "emit_line_3d", "non-finite 3D line parameters");
        return;
    }
    if (buf->lines_3d.size() >= kMaxFrameDebugBoxes) {
        record_anomaly(buf, "emit_line_3d", "lines_3d capacity exceeded");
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
        record_anomaly(buf, "emit_sphere_wire_3d", "invalid or non-finite wireframe sphere parameters");
        return;
    }
    if (buf->spheres_wire_3d.size() >= kMaxFrameDebugBoxes) {
        record_anomaly(buf, "emit_sphere_wire_3d", "spheres_wire_3d capacity exceeded");
        return;
    }
    buf->spheres_wire_3d.push_back(SphereWire3DDraw{{cx, cy, cz}, radius, r, g, b});
}

// ============================================================================
// ABI v5.2 Instancing, DirLight, BillboardEx, DecalEx, Trail3D, Sharpen & Camera
// ============================================================================

void cb_emit_mesh_3d_instanced(void* user,
                               uint32_t mesh_id,
                               const GeaiMesh3DInstanceData* instances,
                               uint32_t count,
                               uint32_t texture_id,
                               uint32_t cast_shadow) {
    if (!user || !instances || count == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (count > 65536u) {
        record_anomaly(buf, "emit_mesh_3d_instanced", "instance count exceeds 65536 limit");
        return;
    }
    if (buf->instanced_meshes_3d.size() >= 1024u) {
        record_anomaly(buf, "emit_mesh_3d_instanced", "instanced_meshes_3d capacity exceeded");
        return;
    }
    InstancedMeshCmd3D cmd{};
    cmd.mesh_id = mesh_id;
    cmd.texture_id = texture_id;
    cmd.cast_shadow = (cast_shadow != 0u);
    cmd.instances.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        const GeaiMesh3DInstanceData& src = instances[i];
        bool ok = finite_f32(src.r) && finite_f32(src.g) && finite_f32(src.b) && finite_f32(src.a);
        for (int k = 0; k < 16 && ok; ++k) {
            if (!finite_f32(src.model_mat4[k])) {
                ok = false;
            }
        }
        if (!ok) {
            record_anomaly(buf, "emit_mesh_3d_instanced", "non-finite instance matrix or color");
            return;
        }
        geai::gpu::MeshInstance3D dst{};
        std::memcpy(dst.model.m, src.model_mat4, sizeof(dst.model.m));
        dst.r = src.r;
        dst.g = src.g;
        dst.b = src.b;
        dst.a = src.a;
        cmd.instances.push_back(dst);
    }
    buf->instanced_meshes_3d.push_back(std::move(cmd));
}

void cb_set_directional_light_3d(void* user, const GeaiDirectionalLight3D* light) {
    if (!user || !light) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(light->dir_x) || !finite_f32(light->dir_y) || !finite_f32(light->dir_z) ||
        !finite_f32(light->r) || !finite_f32(light->g) || !finite_f32(light->b) ||
        !finite_f32(light->intensity) || !finite_f32(light->ambient)) {
        record_anomaly(buf, "set_directional_light_3d", "non-finite directional light parameters");
        return;
    }
    f32 dx = light->dir_x;
    f32 dy = light->dir_y;
    f32 dz = light->dir_z;
    const f32 len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (len > 1e-6f) {
        const f32 inv = 1.0f / len;
        dx *= inv;
        dy *= inv;
        dz *= inv;
    } else {
        dx = 0.4f;
        dy = 0.8f;
        dz = -0.4f;
    }
    buf->dir_light_3d_override.enabled = true;
    buf->dir_light_3d_override.dir = {dx, dy, dz};
    buf->dir_light_3d_override.r = std::max(light->r, 0.0f);
    buf->dir_light_3d_override.g = std::max(light->g, 0.0f);
    buf->dir_light_3d_override.b = std::max(light->b, 0.0f);
    buf->dir_light_3d_override.intensity = std::max(light->intensity, 0.0f);
    buf->dir_light_3d_override.ambient = std::clamp(light->ambient, 0.0f, 1.0f);
    buf->has_dir_light_3d_override = true;
}

void cb_emit_billboard_3d_ex(void* user, const GeaiBillboard3DEx* bb) {
    if (!user || !bb) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(bb->x) || !finite_f32(bb->y) || !finite_f32(bb->z) ||
        !finite_f32(bb->size) || bb->size <= 0.0f ||
        !finite_f32(bb->r) || !finite_f32(bb->g) || !finite_f32(bb->b) || !finite_f32(bb->a) ||
        !finite_f32(bb->emissive) || !finite_f32(bb->rotation) ||
        !finite_f32(bb->u0) || !finite_f32(bb->v0) ||
        !finite_f32(bb->u1) || !finite_f32(bb->v1) ||
        !finite_f32(bb->soft_fade)) {
        record_anomaly(buf, "emit_billboard_3d_ex", "invalid or non-finite billboard_ex parameters");
        return;
    }
    if (buf->billboards_3d.size() >= kMaxFrameQuads) {
        record_anomaly(buf, "emit_billboard_3d_ex", "billboards_3d capacity exceeded");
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
    out.rotation = bb->rotation;
    out.u0 = bb->u0;
    out.v0 = bb->v0;
    out.u1 = bb->u1;
    out.v1 = bb->v1;
    out.soft_fade = std::max(bb->soft_fade, 0.0f);
    buf->billboards_3d.push_back(out);
}

void cb_emit_decal_3d_ex(void* user, const GeaiDecal3DEx* d) {
    if (!user || !d) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(d->x) || !finite_f32(d->y) || !finite_f32(d->z) ||
        !finite_f32(d->nx) || !finite_f32(d->ny) || !finite_f32(d->nz) ||
        !finite_f32(d->width) || !finite_f32(d->depth) || !finite_f32(d->rotation) ||
        !finite_f32(d->r) || !finite_f32(d->g) || !finite_f32(d->b) || !finite_f32(d->a)) {
        record_anomaly(buf, "emit_decal_3d_ex", "non-finite decal_ex parameters");
        return;
    }
    if (buf->decals_3d.size() >= 256u) {
        record_anomaly(buf, "emit_decal_3d_ex", "decals_3d capacity exceeded");
        return;
    }
    f32 nx = d->nx;
    f32 ny = d->ny;
    f32 nz = d->nz;
    const f32 nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen > 1e-6f) {
        const f32 inv = 1.0f / nlen;
        nx *= inv;
        ny *= inv;
        nz *= inv;
    } else {
        nx = 0.0f;
        ny = 1.0f;
        nz = 0.0f;
    }
    geai::gpu::Decal3D out{};
    out.pos = {d->x, d->y, d->z};
    out.normal = {nx, ny, nz};
    out.width = d->width;
    out.depth = d->depth;
    out.rotation_y = d->rotation;
    out.r = d->r;
    out.g = d->g;
    out.b = d->b;
    out.a = d->a;
    out.texture_id = d->texture_id;
    buf->decals_3d.push_back(out);
}

void cb_emit_trail_3d(void* user,
                      const GeaiTrailPoint3D* points,
                      uint32_t point_count,
                      uint32_t texture_id,
                      uint32_t blend_mode) {
    if (!user || !points || point_count < 2u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (point_count > 4096u) {
        record_anomaly(buf, "emit_trail_3d", "point_count exceeds 4096 limit");
        return;
    }
    if (buf->trails_3d.size() >= 256u) {
        record_anomaly(buf, "emit_trail_3d", "trails_3d capacity exceeded");
        return;
    }
    TrailCmd3D cmd{};
    cmd.texture_id = texture_id;
    cmd.blend = (blend_mode == static_cast<uint32_t>(GEAI_BLEND_ADDITIVE))
                    ? geai::gpu::BlendMode::Additive
                    : geai::gpu::BlendMode::Alpha;
    cmd.points.reserve(point_count);
    for (uint32_t i = 0u; i < point_count; ++i) {
        const GeaiTrailPoint3D& p = points[i];
        if (!finite_f32(p.x) || !finite_f32(p.y) || !finite_f32(p.z) ||
            !finite_f32(p.width) || !finite_f32(p.r) || !finite_f32(p.g) ||
            !finite_f32(p.b) || !finite_f32(p.a)) {
            record_anomaly(buf, "emit_trail_3d", "non-finite trail point parameters");
            return;
        }
        geai::gpu::TrailPoint3D dst{};
        dst.pos = {p.x, p.y, p.z};
        dst.width = std::max(p.width, 0.0f);
        dst.r = p.r;
        dst.g = p.g;
        dst.b = p.b;
        dst.a = p.a;
        cmd.points.push_back(dst);
    }
    buf->trails_3d.push_back(std::move(cmd));
}

void cb_set_post_process_sharpen(void* user, float sharpen_strength) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(sharpen_strength)) {
        record_anomaly(buf, "set_post_process_sharpen", "non-finite sharpen_strength");
        return;
    }
    const f32 clamped = std::clamp(sharpen_strength, 0.0f, 1.0f);
    buf->post_process_override.sharpen_strength = clamped;
    buf->sharpen_override = clamped;
    buf->has_sharpen_override = true;
}

int cb_camera_is_aabb_visible_3d(void* user,
                                 float min_x, float min_y, float min_z,
                                 float max_x, float max_y, float max_z) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!buf->has_camera_3d) {
        return 0;
    }
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(min_z) ||
        !finite_f32(max_x) || !finite_f32(max_y) || !finite_f32(max_z)) {
        record_anomaly(buf, "camera_is_aabb_visible_3d", "non-finite AABB bounds");
        return 0;
    }
    const auto& c = buf->camera_3d;
    const f32 fb_w = (buf->window_info.framebuffer_w > 0u && buf->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(buf->window_info.framebuffer_w)
                         : 640.0f;
    const f32 fb_h = (buf->window_info.framebuffer_w > 0u && buf->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(buf->window_info.framebuffer_h)
                         : 360.0f;
    const f32 aspect = (fb_h > 0.0f) ? (fb_w / fb_h) : std::max(buf->target_aspect, 0.1f);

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

    // Gribb-Hartmann frustum planes for DX LH row-vector convention (z in [0, w])
    const f32 planes[6][4] = {
        {vp[3] + vp[0], vp[7] + vp[4], vp[11] + vp[8],  vp[15] + vp[12]}, // Left
        {vp[3] - vp[0], vp[7] - vp[4], vp[11] - vp[8],  vp[15] - vp[12]}, // Right
        {vp[3] + vp[1], vp[7] + vp[5], vp[11] + vp[9],  vp[15] + vp[13]}, // Bottom
        {vp[3] - vp[1], vp[7] - vp[5], vp[11] - vp[9],  vp[15] - vp[13]}, // Top
        {vp[2],         vp[6],         vp[10],          vp[14]},          // Near
        {vp[3] - vp[2], vp[7] - vp[6], vp[11] - vp[10], vp[15] - vp[14]}, // Far
    };

    const f32 bx0 = std::min(min_x, max_x);
    const f32 bx1 = std::max(min_x, max_x);
    const f32 by0 = std::min(min_y, max_y);
    const f32 by1 = std::max(min_y, max_y);
    const f32 bz0 = std::min(min_z, max_z);
    const f32 bz1 = std::max(min_z, max_z);

    for (u32 i = 0u; i < 6u; ++i) {
        const f32 a = planes[i][0];
        const f32 b = planes[i][1];
        const f32 cc = planes[i][2];
        const f32 d = planes[i][3];
        const f32 px = (a >= 0.0f) ? bx1 : bx0;
        const f32 py = (b >= 0.0f) ? by1 : by0;
        const f32 pz = (cc >= 0.0f) ? bz1 : bz0;
        if (a * px + b * py + cc * pz + d < 0.0f) {
            return 0;
        }
    }
    return 1;
}

int cb_camera_spring_arm_3d(void* user,
                            float pivot_x, float pivot_y, float pivot_z,
                            float desired_x, float desired_y, float desired_z,
                            float probe_radius,
                            uint32_t layer_mask,
                            float* out_x, float* out_y, float* out_z) {
    if (!user) {
        if (out_x) *out_x = desired_x;
        if (out_y) *out_y = desired_y;
        if (out_z) *out_z = desired_z;
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(pivot_x) || !finite_f32(pivot_y) || !finite_f32(pivot_z) ||
        !finite_f32(desired_x) || !finite_f32(desired_y) || !finite_f32(desired_z) ||
        !finite_f32(probe_radius) || probe_radius < 0.0f) {
        record_anomaly(buf, "camera_spring_arm_3d", "invalid or non-finite spring arm arguments");
        if (out_x) *out_x = desired_x;
        if (out_y) *out_y = desired_y;
        if (out_z) *out_z = desired_z;
        return 0;
    }

    const f32 dx = desired_x - pivot_x;
    const f32 dy = desired_y - pivot_y;
    const f32 dz = desired_z - pivot_z;
    const f32 dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dist < 1e-4f) {
        if (out_x) *out_x = desired_x;
        if (out_y) *out_y = desired_y;
        if (out_z) *out_z = desired_z;
        return 0;
    }

    const f32 inv_dist = 1.0f / dist;
    const f32 dir_x = dx * inv_dist;
    const f32 dir_y = dy * inv_dist;
    const f32 dir_z = dz * inv_dist;

    if (buf->physics_3d.capacity() > 0u && buf->physics_3d.active_count() > 0u) {
        const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
        const auto hit = buf->physics_3d.sphere_cast(
            pivot_x, pivot_y, pivot_z, dir_x, dir_y, dir_z, probe_radius, dist, mask);
        if (hit.hit) {
            const f32 safe_dist = std::max(0.0f, hit.distance - 0.05f);
            if (out_x) *out_x = pivot_x + dir_x * safe_dist;
            if (out_y) *out_y = pivot_y + dir_y * safe_dist;
            if (out_z) *out_z = pivot_z + dir_z * safe_dist;
            return 1;
        }
    }

    if (out_x) *out_x = desired_x;
    if (out_y) *out_y = desired_y;
    if (out_z) *out_z = desired_z;
    return 0;
}

// ============================================================================
// ABI v4.11 Host Context Wiring
// ============================================================================

void init_host_context(GeaiHostContext& ctx, FrameCaptureBuffer& capture) noexcept {
    ctx = GeaiHostContext{};
    ctx.api_version = GEAI_MODULE_API_VERSION;
    ctx.struct_size = sizeof(GeaiHostContext);
    ctx.abi_minor = GEAI_MODULE_ABI_MINOR;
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
    /* ABI v5.1 callbacks */
    ctx.physics_3d_get_body_rot = &cb_physics_3d_get_body_rot;
    ctx.physics_3d_set_body_rot = &cb_physics_3d_set_body_rot;
    ctx.physics_3d_get_body_ang_vel = &cb_physics_3d_get_body_ang_vel;
    ctx.physics_3d_set_body_ang_vel = &cb_physics_3d_set_body_ang_vel;
    ctx.physics_3d_apply_impulse_at_point = &cb_physics_3d_apply_impulse_at_point;
    ctx.physics_3d_set_body_sleeping = &cb_physics_3d_set_body_sleeping;
    ctx.physics_3d_is_body_sleeping = &cb_physics_3d_is_body_sleeping;
    ctx.physics_3d_poll_contacts = &cb_physics_3d_poll_contacts;
    ctx.world_to_screen_3d = &cb_world_to_screen_3d;
    ctx.emit_mesh_3d_pbr_v3 = &cb_emit_mesh_3d_pbr_v3;
    ctx.measure_text = &cb_measure_text;
    ctx.emit_text_ex = &cb_emit_text_ex;
    ctx.emit_ui_image = &cb_emit_ui_image;
    /* ABI v5.2 callbacks */
    ctx.update_mesh_3d = &cb_update_mesh_3d;
    ctx.emit_mesh_3d_instanced = &cb_emit_mesh_3d_instanced;
    ctx.set_directional_light_3d = &cb_set_directional_light_3d;
    ctx.emit_billboard_3d_ex = &cb_emit_billboard_3d_ex;
    ctx.emit_decal_3d_ex = &cb_emit_decal_3d_ex;
    ctx.emit_trail_3d = &cb_emit_trail_3d;
    ctx.physics_3d_set_body_material = &cb_physics_3d_set_body_material;
    ctx.physics_3d_set_body_filter = &cb_physics_3d_set_body_filter;
    ctx.physics_3d_add_joint = &cb_physics_3d_add_joint;
    ctx.physics_3d_remove_joint = &cb_physics_3d_remove_joint;
    ctx.physics_3d_raycast_all = &cb_physics_3d_raycast_all;
    ctx.physics_3d_sphere_cast = &cb_physics_3d_sphere_cast;
    ctx.camera_is_aabb_visible_3d = &cb_camera_is_aabb_visible_3d;
    ctx.camera_spring_arm_3d = &cb_camera_spring_arm_3d;
    ctx.emit_ui_rounded_rect = &cb_emit_ui_rounded_rect;
    ctx.emit_ui_circle = &cb_emit_ui_circle;
    ctx.update_wav_voice_3d_ex = &cb_update_wav_voice_3d_ex;
    ctx.set_post_process_sharpen = &cb_set_post_process_sharpen;
    /* ABI v5.3 callbacks */
    ctx.set_viewport_3d = &cb_set_viewport_3d;
    ctx.create_terrain_3d = &cb_create_terrain_3d;
    ctx.terrain_3d_sample_height = &cb_terrain_3d_sample_height;
    ctx.spline_3d_create = &cb_spline_3d_create;
    ctx.spline_3d_sample = &cb_spline_3d_sample;
    ctx.spline_3d_destroy = &cb_spline_3d_destroy;
    ctx.ik_solve_two_bone_3d = &cb_ik_solve_two_bone_3d;
    ctx.physics_3d_get_body_vel = &cb_physics_3d_get_body_vel;
    ctx.physics_3d_set_body_pos = &cb_physics_3d_set_body_pos;
    ctx.physics_3d_add_force = &cb_physics_3d_add_force;
    ctx.physics_3d_add_torque = &cb_physics_3d_add_torque;
    ctx.emit_sfx_material_3d = &cb_emit_sfx_material_3d;
    ctx.audio_3d_add_reverb_zone = &cb_audio_3d_add_reverb_zone;
    ctx.audio_3d_clear_reverb_zones = &cb_audio_3d_clear_reverb_zones;
}

// ============================================================================
// UI Drawing, Set-of-Marks (SoM) Overlay & JSON Serializers
// ============================================================================

void draw_captured_ui(geai::gpu::Dx11Renderer& renderer,
                      FrameCaptureBuffer& capture,
                      const std::vector<UiRectDraw>& ui_rects,
                      const std::vector<geai::gpu::TextDraw>& texts) {
    const f32 sx = static_cast<f32>(renderer.width()) / 640.0f;
    const f32 sy = static_cast<f32>(renderer.height()) / 360.0f;
    const f32 s_uniform = std::min(sx, sy);
    for (const auto& r : ui_rects) {
        if (r.texture_id != 0u) {
            const u32 gpu_tex = resolve_gpu_texture(renderer, capture, r.texture_id);
            renderer.draw_ui_image_screen(r.x * sx, r.y * sy, r.w * sx, r.h * sy,
                                          gpu_tex, r.u0, r.v0, r.u1, r.v1,
                                          r.r, r.g, r.b, r.a);
        } else {
            renderer.draw_ui_rect_screen(r.x * sx, r.y * sy, r.w * sx, r.h * sy, r.r, r.g, r.b, r.a);
        }
    }
    for (const auto& rr : capture.ui_rounded_rects) {
        renderer.draw_ui_rounded_rect_screen(
            rr.x * sx, rr.y * sy, rr.w * sx, rr.h * sy,
            rr.radius * s_uniform, rr.r, rr.g, rr.b, rr.a,
            rr.border_thickness * s_uniform, rr.br, rr.bg, rr.bb, rr.ba);
    }
    for (const auto& c : capture.ui_circles) {
        renderer.draw_ui_circle_screen(
            c.cx * sx, c.cy * sy, c.radius * s_uniform,
            c.r, c.g, c.b, c.a, c.fill_fraction);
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

// ============================================================================
// Captured Frame Renderer (Shadow, Skybox, 3D PBR/Skinned/Instanced, 2D & UI)
// ============================================================================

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
                            !capture.meshes_3d_pbr_v2.empty() || !capture.meshes_3d_pbr_v3.empty() ||
                            !capture.instanced_meshes_3d.empty() ||
                            !capture.skinned_meshes_3d.empty() || !capture.billboards_3d.empty() ||
                            !capture.decals_3d.empty() || !capture.trails_3d.empty() ||
                            !capture.waters_3d.empty() ||
                            !capture.debug_boxes_3d.empty() || !capture.lines_3d.empty() ||
                            !capture.spheres_wire_3d.empty() ||
                            (capture.has_skybox_3d_override && capture.skybox_3d_override.enabled);

    pp.time_sec = sim_time_sec;
    if (auto_3d_bloom && has_any_3d && !capture.has_post_process_override) {
        pp.enable_bloom = true;
    }
    if (capture.has_bloom_user_override) {
        pp.enable_bloom = capture.bloom_user_value;
    }
    if (capture.has_sharpen_override) {
        pp.sharpen_strength = capture.sharpen_override;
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
        if (capture.has_dir_light_3d_override) {
            renderer.set_directional_light_3d(capture.dir_light_3d_override);
        }
        const geai::gpu::Vec3 sun_dir = capture.has_dir_light_3d_override
                                            ? capture.dir_light_3d_override.dir
                                            : (capture.has_skybox_3d_override
                                                   ? capture.skybox_3d_override.sun_dir
                                                   : geai::gpu::Vec3{0.45f, 0.85f, -0.45f});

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
            return resolve_gpu_mesh(capture, mesh_cache, mesh_id);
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
        for (const auto& inst : capture.meshes_3d_pbr_v3) {
            if (inst.base.cast_shadow == 0u || inst.base.alpha_mode == 2u) {
                continue;
            }
            const auto& base = resolve_mesh(inst.base.mesh_id);
            geai::gpu::Mat4 model{};
            std::memcpy(model.m, inst.base.model_mat4, sizeof(model.m));
            renderer.draw_shadow_caster(base.verts.data(), static_cast<u32>(base.verts.size()),
                                        base.indices.data(), static_cast<u32>(base.indices.size()), &model);
        }
        for (const auto& cmd : capture.instanced_meshes_3d) {
            if (!cmd.cast_shadow || cmd.instances.empty()) {
                continue;
            }
            const auto& base = resolve_mesh(cmd.mesh_id);
            renderer.draw_shadow_caster_instanced(
                base.verts.data(), static_cast<u32>(base.verts.size()),
                base.indices.data(), static_cast<u32>(base.indices.size()),
                cmd.instances.data(), static_cast<u32>(cmd.instances.size()));
        }
        for (const auto& sk : capture.skinned_meshes_3d) {
            if (sk.alpha_mode == 2u) continue;
            const auto* base = resolve_gpu_skinned_mesh(capture, sk.skinned_mesh_id);
            if (!base) continue;
            renderer.draw_shadow_caster_skinned(
                base->verts.data(), static_cast<u32>(base->verts.size()),
                base->indices.data(), static_cast<u32>(base->indices.size()),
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
        auto is_bounds_visible = [&](const f32 m[16], const LocalBounds3D& bounds, f32 margin_scale) -> bool {
            const f32 wx = bounds.cx * m[0] + bounds.cy * m[4] + bounds.cz * m[8] + m[12];
            const f32 wy = bounds.cx * m[1] + bounds.cy * m[5] + bounds.cz * m[9] + m[13];
            const f32 wz = bounds.cx * m[2] + bounds.cy * m[6] + bounds.cz * m[10] + m[14];
            const f32 sx = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
            const f32 sy = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
            const f32 sz = std::sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
            const f32 max_scale = std::max({sx, sy, sz, 1e-4f});
            const f32 radius = bounds.radius * max_scale * margin_scale;
            if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz) || !std::isfinite(radius)) {
                return true;
            }
            return geai::world_stream::test_sphere(frustum, wx, wy, wz, radius);
        };
        auto is_model_visible = [&](const f32 m[16], u32 mesh_id) -> bool {
            return is_bounds_visible(m, resolve_mesh(mesh_id).bounds, 1.0f);
        };
        capture.culled_3d_count = 0u;

        // 2. Procedural 3D Skybox Pass (apply custom 3D viewport after shadow pass)
        if (capture.has_viewport_3d) {
            renderer.set_viewport(capture.vp3d_x, capture.vp3d_y, capture.vp3d_w, capture.vp3d_h);
        }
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
                    v.r *= inst.r;
                    v.g *= inst.g;
                    v.b *= inst.b;
                    v.a *= inst.a;
                }
                vptr = mesh_cache.tinted_scratch.data();
            }

            const u32 gpu_tex = resolve_gpu_texture(renderer, capture, inst.texture_id);
            renderer.draw_3d_mesh(
                cam3d, vptr, static_cast<u32>(base.verts.size()),
                base.indices.data(), static_cast<u32>(base.indices.size()),
                sun_dir, l3d, l3d_count, &model, gpu_tex);
        }

        // 3b. v5.2 Explicit GPU-instanced 3D mesh batches
        for (const auto& cmd : capture.instanced_meshes_3d) {
            if (cmd.instances.empty()) {
                continue;
            }
            const auto& base = resolve_mesh(cmd.mesh_id);
            geai::gpu::Material3D mat{};
            mat.albedo_tex_id = (cmd.texture_id != 0u) ? resolve_gpu_texture(renderer, capture, cmd.texture_id) : 0u;
            renderer.draw_3d_mesh_instanced(
                cam3d, base.verts.data(), static_cast<u32>(base.verts.size()),
                base.indices.data(), static_cast<u32>(base.indices.size()),
                cmd.instances.data(), static_cast<u32>(cmd.instances.size()),
                mat, sun_dir, l3d, l3d_count);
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
                    cur.emissive != first.emissive ||
                    cur.normal_scale != first.normal_scale) {
                    break;
                }
                ++pbr_end;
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

        // 4a-v3. v5.1 PBR v3 3D meshes (UV scale/offset, shading_mode, outline_width)
        auto& visible_pbr_v3_opaque = capture.scratch_visible_pbr_v3_opaque;
        auto& visible_pbr_v3_blend = capture.scratch_visible_pbr_v3_blend;
        visible_pbr_v3_opaque.clear();
        visible_pbr_v3_blend.clear();
        for (const auto& inst : capture.meshes_3d_pbr_v3) {
            if (!is_model_visible(inst.base.model_mat4, inst.base.mesh_id)) {
                ++capture.culled_3d_count;
                continue;
            }
            if (inst.base.alpha_mode == 2u) {
                visible_pbr_v3_blend.push_back(&inst);
            } else {
                visible_pbr_v3_opaque.push_back(&inst);
            }
        }
        auto render_pbr_v3_list = [&](const std::vector<const Mesh3DDraw*>& list) {
            for (const Mesh3DDraw* item : list) {
                const auto& first = item->base;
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
                mat.uv_scale_x = item->uv_scale_x;
                mat.uv_scale_y = item->uv_scale_y;
                mat.uv_offset_x = item->uv_offset_x;
                mat.uv_offset_y = item->uv_offset_y;
                mat.shading_mode = static_cast<geai::gpu::ShadingMode3D>(std::min<u32>(item->shading_mode, 2u));
                mat.outline_width = std::max(item->outline_width, 0.0f);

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
        };
        render_pbr_v3_list(visible_pbr_v3_opaque);

        // 4b. v4.3 / v4.8 Hardware GPU-Skinned 3D Meshes
        for (const auto& sk : capture.skinned_meshes_3d) {
            const auto* base = resolve_gpu_skinned_mesh(capture, sk.skinned_mesh_id);
            if (!base) continue;
            if (!is_bounds_visible(sk.model.m, base->bounds, 2.0f)) {
                ++capture.culled_3d_count;
                continue;
            }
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
                cam3d, base->verts.data(), static_cast<u32>(base->verts.size()),
                base->indices.data(), static_cast<u32>(base->indices.size()),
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
        for (const auto& tr : capture.trails_3d) {
            if (tr.points.size() < 2u) {
                continue;
            }
            const u32 gpu_tex = (tr.texture_id != 0u) ? resolve_gpu_texture(renderer, capture, tr.texture_id) : 0u;
            renderer.draw_3d_trail(cam3d, tr.points.data(), static_cast<u32>(tr.points.size()), gpu_tex, tr.blend);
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
        if (visible_pbr_v3_blend.size() > 1u) {
            std::sort(visible_pbr_v3_blend.begin(), visible_pbr_v3_blend.end(),
                      [&](const Mesh3DDraw* a, const Mesh3DDraw* b) noexcept {
                          const f32 dax = a->base.model_mat4[12] - cam3d.pos.x;
                          const f32 day = a->base.model_mat4[13] - cam3d.pos.y;
                          const f32 daz = a->base.model_mat4[14] - cam3d.pos.z;
                          const f32 dbx = b->base.model_mat4[12] - cam3d.pos.x;
                          const f32 dby = b->base.model_mat4[13] - cam3d.pos.y;
                          const f32 dbz = b->base.model_mat4[14] - cam3d.pos.z;
                          return (dax * dax + day * day + daz * daz) > (dbx * dbx + dby * dby + dbz * dbz);
                      });
        }
        render_pbr_v3_list(visible_pbr_v3_blend);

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
        if (capture.has_viewport_3d) {
            renderer.reset_viewport();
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

    draw_captured_ui(renderer, capture, capture.ui_rects, capture.texts);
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
