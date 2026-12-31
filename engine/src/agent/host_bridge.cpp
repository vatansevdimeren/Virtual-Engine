// ============================================================================
// File Purpose & Data-Flow Overview: host_bridge.cpp
// ============================================================================
// Implements the 2D/3D rendering capture callbacks, ABI v5.3 `GeaiHostContext`
// wiring (`init_host_context`), Set-of-Marks (SoM) overlay, and the main
// `render_captured_frame` flush routine:
//   - Gameplay DLL  --[cb_emit_* / cb_set_*]--> FrameCaptureBuffer
//   - FrameCaptureBuffer --[render_captured_frame]--> Dx11Renderer
//     (Shadow -> Skybox -> 3D Opaque/Instanced/Skinned -> Decals/Water/
//      Billboards/Trails -> 3D Blended -> 3D Debug/Gizmos -> 2D -> UI/SoM)
// ============================================================================

#include "agent/host_bridge.hpp"
#include "agent/agent_common.hpp"

#include "geai/world_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace geai::agent {

namespace {

// Builds the DX left-handed row-vector view-projection matrix for `camera`.
// Optionally outputs `proj_xs` / `proj_ys` for screen-space radius projection.
void compute_camera_view_proj_lh(const geai::gpu::Camera3D& camera,
                                 f32 aspect,
                                 f32 out_view_proj[16],
                                 f32* out_proj_xs = nullptr,
                                 f32* out_proj_ys = nullptr) noexcept {
    const f32 forward_x = camera.target.x - camera.pos.x;
    const f32 forward_y = camera.target.y - camera.pos.y;
    const f32 forward_z = camera.target.z - camera.pos.z;
    const f32 forward_len = std::sqrt(forward_x * forward_x + forward_y * forward_y + forward_z * forward_z);
    const f32 axis_z_x = (forward_len > 1e-6f) ? (forward_x / forward_len) : 0.0f;
    const f32 axis_z_y = (forward_len > 1e-6f) ? (forward_y / forward_len) : 0.0f;
    const f32 axis_z_z = (forward_len > 1e-6f) ? (forward_z / forward_len) : 1.0f;

    f32 up_x = camera.up.x;
    f32 up_y = camera.up.y;
    f32 up_z = camera.up.z;
    f32 axis_x_x = up_y * axis_z_z - up_z * axis_z_y;
    f32 axis_x_y = up_z * axis_z_x - up_x * axis_z_z;
    f32 axis_x_z = up_x * axis_z_y - up_y * axis_z_x;
    f32 right_len = std::sqrt(axis_x_x * axis_x_x + axis_x_y * axis_x_y + axis_x_z * axis_x_z);
    if (right_len <= 1e-5f) {
        // Fallback up vector when looking nearly straight up/down along camera.up.
        up_x = 0.0f;
        up_y = (std::fabs(axis_z_y) > 0.98f) ? 0.0f : 1.0f;
        up_z = (std::fabs(axis_z_y) > 0.98f) ? 1.0f : 0.0f;
        axis_x_x = up_y * axis_z_z - up_z * axis_z_y;
        axis_x_y = up_z * axis_z_x - up_x * axis_z_z;
        axis_x_z = up_x * axis_z_y - up_y * axis_z_x;
        right_len = std::sqrt(axis_x_x * axis_x_x + axis_x_y * axis_x_y + axis_x_z * axis_x_z);
    }
    const f32 inv_right_len = (right_len > 1e-6f) ? (1.0f / right_len) : 1.0f;
    axis_x_x *= inv_right_len;
    axis_x_y *= inv_right_len;
    axis_x_z *= inv_right_len;

    const f32 axis_y_x = axis_z_y * axis_x_z - axis_z_z * axis_x_y;
    const f32 axis_y_y = axis_z_z * axis_x_x - axis_z_x * axis_x_z;
    const f32 axis_y_z = axis_z_x * axis_x_y - axis_z_y * axis_x_x;

    const f32 trans_x = -(axis_x_x * camera.pos.x + axis_x_y * camera.pos.y + axis_x_z * camera.pos.z);
    const f32 trans_y = -(axis_y_x * camera.pos.x + axis_y_y * camera.pos.y + axis_y_z * camera.pos.z);
    const f32 trans_z = -(axis_z_x * camera.pos.x + axis_z_y * camera.pos.y + axis_z_z * camera.pos.z);

    const f32 view[16] = {
        axis_x_x, axis_y_x, axis_z_x, 0.0f,
        axis_x_y, axis_y_y, axis_z_y, 0.0f,
        axis_x_z, axis_y_z, axis_z_z, 0.0f,
        trans_x,  trans_y,  trans_z,  1.0f,
    };
    const f32 fov_rad = std::clamp(camera.fov_deg, 10.0f, 150.0f) * 3.1415926535f / 180.0f;
    const f32 proj_ys = 1.0f / std::tan(fov_rad * 0.5f);
    const f32 proj_xs = proj_ys / std::max(aspect, 0.1f);
    if (out_proj_xs) *out_proj_xs = proj_xs;
    if (out_proj_ys) *out_proj_ys = proj_ys;

    const f32 near_z = std::max(camera.near_z, 0.01f);
    const f32 far_z = std::max(camera.far_z, near_z + 1.0f);
    const f32 depth_scale = far_z / (far_z - near_z);
    const f32 proj[16] = {
        proj_xs, 0.0f,    0.0f,                 0.0f,
        0.0f,    proj_ys, 0.0f,                 0.0f,
        0.0f,    0.0f,    depth_scale,          1.0f,
        0.0f,    0.0f,    -near_z * depth_scale, 0.0f,
    };
    for (u32 row = 0u; row < 4u; ++row) {
        for (u32 col = 0u; col < 4u; ++col) {
            out_view_proj[row * 4u + col] =
                view[row * 4u + 0u] * proj[0u * 4u + col] +
                view[row * 4u + 1u] * proj[1u * 4u + col] +
                view[row * 4u + 2u] * proj[2u * 4u + col] +
                view[row * 4u + 3u] * proj[3u * 4u + col];
        }
    }
}

// Extracts Gribb-Hartmann frustum planes for DX LH row-vector convention (z in [0, w]).
void extract_frustum_planes_lh(const f32 view_proj[16], f32 out_planes[6][4]) noexcept {
    // Left
    out_planes[0][0] = view_proj[3] + view_proj[0];
    out_planes[0][1] = view_proj[7] + view_proj[4];
    out_planes[0][2] = view_proj[11] + view_proj[8];
    out_planes[0][3] = view_proj[15] + view_proj[12];
    // Right
    out_planes[1][0] = view_proj[3] - view_proj[0];
    out_planes[1][1] = view_proj[7] - view_proj[4];
    out_planes[1][2] = view_proj[11] - view_proj[8];
    out_planes[1][3] = view_proj[15] - view_proj[12];
    // Bottom
    out_planes[2][0] = view_proj[3] + view_proj[1];
    out_planes[2][1] = view_proj[7] + view_proj[5];
    out_planes[2][2] = view_proj[11] + view_proj[9];
    out_planes[2][3] = view_proj[15] + view_proj[13];
    // Top
    out_planes[3][0] = view_proj[3] - view_proj[1];
    out_planes[3][1] = view_proj[7] - view_proj[5];
    out_planes[3][2] = view_proj[11] - view_proj[9];
    out_planes[3][3] = view_proj[15] - view_proj[13];
    // Near
    out_planes[4][0] = view_proj[2];
    out_planes[4][1] = view_proj[6];
    out_planes[4][2] = view_proj[10];
    out_planes[4][3] = view_proj[14];
    // Far
    out_planes[5][0] = view_proj[3] - view_proj[2];
    out_planes[5][1] = view_proj[7] - view_proj[6];
    out_planes[5][2] = view_proj[11] - view_proj[10];
    out_planes[5][3] = view_proj[15] - view_proj[14];
}

bool is_aabb_inside_frustum(const f32 frustum_planes[6][4],
                            f32 min_x, f32 min_y, f32 min_z,
                            f32 max_x, f32 max_y, f32 max_z) noexcept {
    const f32 bx0 = std::min(min_x, max_x);
    const f32 bx1 = std::max(min_x, max_x);
    const f32 by0 = std::min(min_y, max_y);
    const f32 by1 = std::max(min_y, max_y);
    const f32 bz0 = std::min(min_z, max_z);
    const f32 bz1 = std::max(min_z, max_z);

    for (u32 i = 0u; i < 6u; ++i) {
        const f32 a = frustum_planes[i][0];
        const f32 b = frustum_planes[i][1];
        const f32 c = frustum_planes[i][2];
        const f32 d = frustum_planes[i][3];
        // Pick the positive vertex (furthest along the plane normal) for conservative rejection.
        const f32 px = (a >= 0.0f) ? bx1 : bx0;
        const f32 py = (b >= 0.0f) ? by1 : by0;
        const f32 pz = (c >= 0.0f) ? bz1 : bz0;
        if (a * px + b * py + c * pz + d < 0.0f) {
            return false;
        }
    }
    return true;
}

}  // namespace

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

void cb_emit_quad(void* user, const GeaiDrawQuad* quad) {
    if (!user || !quad) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(quad->x) || !finite_f32(quad->y) || !finite_f32(quad->w) || !finite_f32(quad->h) ||
        !finite_f32(quad->rot) || !finite_f32(quad->r) || !finite_f32(quad->g) || !finite_f32(quad->b) ||
        !finite_f32(quad->a) || !finite_f32(quad->emissive) ||
        !finite_f32(quad->u0) || !finite_f32(quad->v0) || !finite_f32(quad->u1) || !finite_f32(quad->v1)) {
        record_anomaly(frame_buffer, "emit_quad", "non-finite quad parameters");
        return;
    }
    if (frame_buffer->quads.size() >= kMaxFrameQuads) {
        record_anomaly(frame_buffer, "emit_quad", "quads capacity exceeded");
        return;
    }
    geai::gpu::Quad2D out{};
    out.x = quad->x;
    out.y = quad->y;
    out.w = quad->w;
    out.h = quad->h;
    out.rotation = quad->rot;
    out.r = quad->r;
    out.g = quad->g;
    out.b = quad->b;
    out.a = quad->a;
    out.emissive = quad->emissive;
    out.texture_id = quad->texture_id;
    out.u0 = quad->u0;
    out.v0 = quad->v0;
    out.u1 = quad->u1;
    out.v1 = quad->v1;
    out.blend = (quad->blend_mode == static_cast<uint32_t>(GEAI_BLEND_ADDITIVE))
                    ? geai::gpu::BlendMode::Additive
                    : geai::gpu::BlendMode::Alpha;
    frame_buffer->quads.push_back(out);
}

void cb_emit_light(void* user, const GeaiPointLight* light) {
    if (!user || !light) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(light->x) || !finite_f32(light->y) || !finite_f32(light->radius) ||
        !finite_f32(light->intensity) || !finite_f32(light->r) || !finite_f32(light->g) || !finite_f32(light->b)) {
        record_anomaly(frame_buffer, "emit_light", "non-finite light parameters");
        return;
    }
    if (frame_buffer->lights.size() >= kMaxFrameLights) {
        record_anomaly(frame_buffer, "emit_light", "lights capacity exceeded");
        return;
    }
    geai::gpu::PointLight2D out{};
    out.x = light->x;
    out.y = light->y;
    out.radius = light->radius;
    out.intensity = light->intensity;
    out.r = light->r;
    out.g = light->g;
    out.b = light->b;
    frame_buffer->lights.push_back(out);
}

void cb_emit_debug_box(void* user, const GeaiDebugBox* box) {
    if (!user || !box) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(box->min_x) || !finite_f32(box->min_y) || !finite_f32(box->max_x) || !finite_f32(box->max_y) ||
        !finite_f32(box->r) || !finite_f32(box->g) || !finite_f32(box->b)) {
        record_anomaly(frame_buffer, "emit_debug_box", "non-finite debug box parameters");
        return;
    }
    if (frame_buffer->debug_boxes.size() >= kMaxFrameDebugBoxes) {
        record_anomaly(frame_buffer, "emit_debug_box", "debug_boxes capacity exceeded");
        return;
    }
    geai::gpu::DebugBox2D out{};
    out.min_x = box->min_x;
    out.min_y = box->min_y;
    out.max_x = box->max_x;
    out.max_y = box->max_y;
    out.r = box->r;
    out.g = box->g;
    out.b = box->b;
    frame_buffer->debug_boxes.push_back(out);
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

void cb_set_camera_3d(void* user, const GeaiCamera3D* camera) {
    if (!user || !camera) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(camera->px) || !finite_f32(camera->py) || !finite_f32(camera->pz) ||
        !finite_f32(camera->tx) || !finite_f32(camera->ty) || !finite_f32(camera->tz) ||
        !finite_f32(camera->ux) || !finite_f32(camera->uy) || !finite_f32(camera->uz) ||
        !finite_f32(camera->fov_deg) || !finite_f32(camera->near_z) || !finite_f32(camera->far_z) ||
        camera->fov_deg <= 0.0f || camera->fov_deg >= 179.0f || camera->near_z <= 0.0f || camera->far_z <= camera->near_z) {
        record_anomaly(frame_buffer, "set_camera_3d", "invalid or non-finite 3D camera parameters");
        return;
    }
    frame_buffer->camera_3d.pos = {camera->px, camera->py, camera->pz};
    frame_buffer->camera_3d.target = {camera->tx, camera->ty, camera->tz};
    frame_buffer->camera_3d.up = {camera->ux, camera->uy, camera->uz};
    frame_buffer->camera_3d.fov_deg = camera->fov_deg;
    frame_buffer->camera_3d.near_z = camera->near_z;
    frame_buffer->camera_3d.far_z = camera->far_z;
    frame_buffer->has_camera_3d = true;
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
    draw.shading_mode = std::min<u32>(mesh->shading_mode, 4u);
    draw.outline_width = std::max(mesh->outline_width, 0.0f);
    buf->meshes_3d_pbr_v3.push_back(draw);
}

// ============================================================================
// ABI v5.6 Mesh LOD Groups + Automatic Frustum Culling
// ============================================================================

uint32_t cb_mesh_lod_group_create(void* user, const GeaiMeshLodGroup3D* desc) {
    if (!user || !desc) {
        return 0u;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (desc->lod_count < 1u || desc->lod_count > 4u) {
        record_anomaly(frame_buffer, "mesh_lod_group_create", "lod_count out of range [1..4]");
        set_host_error(frame_buffer, "mesh_lod_group_create: lod_count out of range [1..4]");
        return 0u;
    }
    if (!finite_f32(desc->hysteresis) || desc->hysteresis < 0.0f) {
        record_anomaly(frame_buffer, "mesh_lod_group_create", "invalid hysteresis");
        set_host_error(frame_buffer, "mesh_lod_group_create: invalid hysteresis");
        return 0u;
    }
    for (u32 i = 0u; i < desc->lod_count; ++i) {
        if (!finite_f32(desc->lod_distances[i]) || desc->lod_distances[i] < 0.0f) {
            record_anomaly(frame_buffer, "mesh_lod_group_create", "invalid lod_distances");
            set_host_error(frame_buffer, "mesh_lod_group_create: invalid lod_distances");
            return 0u;
        }
    }

    u32 slot_idx = 0xFFFFFFFFu;
    for (u32 i = 0u; i < static_cast<u32>(frame_buffer->mesh_lod_groups_3d.size()); ++i) {
        if (!frame_buffer->mesh_lod_groups_3d[i].active) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == 0xFFFFFFFFu) {
        if (frame_buffer->mesh_lod_groups_3d.size() >= kMaxMeshLodGroups3D) {
            set_host_error(frame_buffer, "mesh_lod_group_create: LOD group limit (64) reached");
            return 0u;
        }
        slot_idx = static_cast<u32>(frame_buffer->mesh_lod_groups_3d.size());
        frame_buffer->mesh_lod_groups_3d.emplace_back();
    }

    MeshLodGroup3DSlot slot{};
    slot.active = true;
    slot.prev_lod = 0u;
    slot.thresholds.lod_count = desc->lod_count;
    slot.thresholds.hysteresis = (desc->hysteresis > 0.0f) ? desc->hysteresis : 1.5f;
    for (u32 i = 0u; i < 4u; ++i) {
        slot.lod_mesh_ids[i] = desc->lod_mesh_ids[i];
        slot.thresholds.dist[i] = (i < desc->lod_count) ? desc->lod_distances[i] : 1e9f;
    }
    frame_buffer->mesh_lod_groups_3d[slot_idx] = slot;
    clear_host_error(frame_buffer);
    return slot_idx + 1u;
}

int cb_emit_mesh_3d_lod(void* user,
                        uint32_t lod_group_id,
                        const GeaiMesh3DMaterialExt* mesh,
                        float bounding_radius,
                        uint32_t* out_selected_lod) {
    if (!user || !mesh || lod_group_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (lod_group_id > frame_buffer->mesh_lod_groups_3d.size() ||
        !frame_buffer->mesh_lod_groups_3d[lod_group_id - 1u].active) {
        set_host_error(frame_buffer, "emit_mesh_3d_lod: invalid or inactive lod_group_id");
        return 0;
    }
    if (!finite_f32(bounding_radius)) {
        record_anomaly(frame_buffer, "emit_mesh_3d_lod", "non-finite bounding_radius");
        return 0;
    }
    const f32 wx = mesh->base.model_mat4[12];
    const f32 wy = mesh->base.model_mat4[13];
    const f32 wz = mesh->base.model_mat4[14];
    if (!finite_f32(wx) || !finite_f32(wy) || !finite_f32(wz)) {
        record_anomaly(frame_buffer, "emit_mesh_3d_lod", "non-finite mesh world position");
        return 0;
    }

    MeshLodGroup3DSlot& slot = frame_buffer->mesh_lod_groups_3d[lod_group_id - 1u];
    u32 selected_lod = slot.prev_lod;

    if (frame_buffer->has_camera_3d) {
        const f32 fb_w = (frame_buffer->window_info.framebuffer_w > 0u && frame_buffer->window_info.framebuffer_h > 0u)
                             ? static_cast<f32>(frame_buffer->window_info.framebuffer_w)
                             : 640.0f;
        const f32 fb_h = (frame_buffer->window_info.framebuffer_w > 0u && frame_buffer->window_info.framebuffer_h > 0u)
                             ? static_cast<f32>(frame_buffer->window_info.framebuffer_h)
                             : 360.0f;
        const f32 aspect = (fb_h > 0.0f) ? (fb_w / fb_h) : std::max(frame_buffer->target_aspect, 0.1f);
        f32 view_proj[16]{};
        compute_camera_view_proj_lh(frame_buffer->camera_3d, aspect, view_proj);
        const geai::world_stream::Frustum3D frustum = geai::world_stream::extract_frustum_lh(view_proj);
        const f32 safe_radius = std::max(bounding_radius, 0.25f);
        if (!geai::world_stream::test_sphere(frustum, wx, wy, wz, safe_radius)) {
            ++frame_buffer->culled_3d_count;
            return 0;
        }
        const f32 dx = wx - frame_buffer->camera_3d.pos.x;
        const f32 dy = wy - frame_buffer->camera_3d.pos.y;
        const f32 dz = wz - frame_buffer->camera_3d.pos.z;
        const f32 dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        selected_lod = geai::world_stream::select_lod(dist, slot.prev_lod, slot.thresholds);
        slot.prev_lod = selected_lod;
    } else {
        selected_lod = std::min<u32>(slot.prev_lod, std::max<u32>(slot.thresholds.lod_count, 1u) - 1u);
    }

    GeaiMesh3DMaterialExt resolved = *mesh;
    resolved.base.mesh_id = slot.lod_mesh_ids[selected_lod];
    cb_emit_mesh_3d_pbr_v3(user, &resolved);
    if (out_selected_lod != nullptr) {
        *out_selected_lod = selected_lod;
    }
    return 1;
}

int cb_mesh_lod_group_destroy(void* user, uint32_t lod_group_id) {
    if (!user || lod_group_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (lod_group_id > frame_buffer->mesh_lod_groups_3d.size() ||
        !frame_buffer->mesh_lod_groups_3d[lod_group_id - 1u].active) {
        return 0;
    }
    frame_buffer->mesh_lod_groups_3d[lod_group_id - 1u] = MeshLodGroup3DSlot{};
    return 1;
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

void cb_emit_billboard_3d(void* user, const GeaiBillboard3D* billboard) {
    if (!user || !billboard) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(billboard->x) || !finite_f32(billboard->y) || !finite_f32(billboard->z) ||
        !finite_f32(billboard->size) || billboard->size <= 0.0f ||
        !finite_f32(billboard->r) || !finite_f32(billboard->g) || !finite_f32(billboard->b) || !finite_f32(billboard->a) ||
        !finite_f32(billboard->emissive)) {
        record_anomaly(frame_buffer, "emit_billboard_3d", "invalid or non-finite billboard parameters");
        return;
    }
    if (frame_buffer->billboards_3d.size() >= kMaxFrameQuads) {
        record_anomaly(frame_buffer, "emit_billboard_3d", "billboards_3d capacity exceeded");
        return;
    }
    geai::gpu::Billboard3D out{};
    out.pos = {billboard->x, billboard->y, billboard->z};
    out.size = billboard->size;
    out.r = billboard->r;
    out.g = billboard->g;
    out.b = billboard->b;
    out.a = billboard->a;
    out.emissive = billboard->emissive;
    out.texture_id = billboard->texture_id;
    out.blend = (billboard->blend_mode == static_cast<uint32_t>(GEAI_BLEND_ADDITIVE))
                    ? geai::gpu::BlendMode::Additive
                    : geai::gpu::BlendMode::Alpha;
    frame_buffer->billboards_3d.push_back(out);
}

void cb_emit_decal_3d(void* user, const GeaiDecal3D* decal) {
    if (!user || !decal) return;
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(decal->x) || !finite_f32(decal->y) || !finite_f32(decal->z) ||
        !finite_f32(decal->width) || !finite_f32(decal->depth) || !finite_f32(decal->rotation_y) ||
        !finite_f32(decal->r) || !finite_f32(decal->g) || !finite_f32(decal->b) || !finite_f32(decal->a)) {
        record_anomaly(frame_buffer, "emit_decal_3d", "non-finite decal parameters");
        return;
    }
    if (frame_buffer->decals_3d.size() >= 256u) {
        record_anomaly(frame_buffer, "emit_decal_3d", "decals_3d capacity exceeded");
        return;
    }
    geai::gpu::Decal3D out{};
    out.pos = {decal->x, decal->y, decal->z};
    out.normal = {0.0f, 1.0f, 0.0f};
    out.width = decal->width;
    out.depth = decal->depth;
    out.rotation_y = decal->rotation_y;
    out.r = decal->r;
    out.g = decal->g;
    out.b = decal->b;
    out.a = decal->a;
    out.texture_id = decal->texture_id;
    frame_buffer->decals_3d.push_back(out);
}

void cb_emit_water_3d(void* user, const GeaiWaterPlane3D* water) {
    if (!user || !water) return;
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(water->cx) || !finite_f32(water->cy) || !finite_f32(water->cz) ||
        !finite_f32(water->width) || !finite_f32(water->depth) || !finite_f32(water->wave_amp) || !finite_f32(water->wave_freq) ||
        !finite_f32(water->shallow_r) || !finite_f32(water->shallow_g) || !finite_f32(water->shallow_b) ||
        !finite_f32(water->deep_r) || !finite_f32(water->deep_g) || !finite_f32(water->deep_b) ||
        !finite_f32(water->alpha) || water->width <= 0.0f || water->depth <= 0.0f) {
        record_anomaly(frame_buffer, "emit_water_3d", "invalid or non-finite water parameters");
        return;
    }
    if (frame_buffer->waters_3d.size() >= 8u) {
        record_anomaly(frame_buffer, "emit_water_3d", "waters_3d capacity exceeded");
        return;
    }
    geai::gpu::WaterPlane3D water_plane{};
    water_plane.center = {water->cx, water->cy, water->cz};
    water_plane.width = water->width; water_plane.depth = water->depth;
    water_plane.wave_amp = water->wave_amp; water_plane.wave_freq = water->wave_freq;
    water_plane.shallow_r = water->shallow_r; water_plane.shallow_g = water->shallow_g; water_plane.shallow_b = water->shallow_b;
    water_plane.deep_r = water->deep_r; water_plane.deep_g = water->deep_g; water_plane.deep_b = water->deep_b;
    water_plane.alpha = water->alpha;
    frame_buffer->waters_3d.push_back(water_plane);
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

void cb_set_post_process_v3(void* user, const GeaiPostProcessV3* cfg) {
    if (!user || !cfg) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cfg->sharpen_strength) || !finite_f32(cfg->dof_focus_dist) ||
        !finite_f32(cfg->dof_aperture) || !finite_f32(cfg->god_rays_intensity)) {
        record_anomaly(frame_buffer, "set_post_process_v3", "non-finite post-process v3 parameters");
        return;
    }
    GeaiPostProcessV3 sanitized{};
    sanitized.tonemap_mode = std::min<u32>(cfg->tonemap_mode, 2u);
    sanitized.sharpen_strength = std::clamp(cfg->sharpen_strength, 0.0f, 1.0f);
    sanitized.dof_focus_dist = std::max(cfg->dof_focus_dist, 0.0f);
    sanitized.dof_aperture = std::clamp(cfg->dof_aperture, 0.0f, 1.0f);
    sanitized.god_rays_intensity = std::clamp(cfg->god_rays_intensity, 0.0f, 1.0f);
    frame_buffer->post_v3_override = sanitized;
    frame_buffer->has_post_v3_override = true;
}

// ============================================================================
// ABI v5.5 PostProcessV4, CameraRig3D & Time-of-Day / Atmosphere Callbacks
// ============================================================================

void cb_set_post_process_v4(void* user, const GeaiPostProcessV4* cfg) {
    if (!user || !cfg) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cfg->base.sharpen_strength) || !finite_f32(cfg->base.dof_focus_dist) ||
        !finite_f32(cfg->base.dof_aperture) || !finite_f32(cfg->base.god_rays_intensity) ||
        !finite_f32(cfg->ssr_intensity) || !finite_f32(cfg->ssr_max_distance) ||
        !finite_f32(cfg->ssr_thickness) || !finite_f32(cfg->ssr_roughness_fade) ||
        !finite_f32(cfg->toon_outline_r) || !finite_f32(cfg->toon_outline_g) ||
        !finite_f32(cfg->toon_outline_b)) {
        record_anomaly(frame_buffer, "set_post_process_v4", "non-finite post-process v4 parameters");
        return;
    }
    GeaiPostProcessV4 sanitized{};
    sanitized.base.tonemap_mode = std::min<u32>(cfg->base.tonemap_mode, 2u);
    sanitized.base.sharpen_strength = std::clamp(cfg->base.sharpen_strength, 0.0f, 1.0f);
    sanitized.base.dof_focus_dist = std::max(cfg->base.dof_focus_dist, 0.0f);
    sanitized.base.dof_aperture = std::clamp(cfg->base.dof_aperture, 0.0f, 1.0f);
    sanitized.base.god_rays_intensity = std::clamp(cfg->base.god_rays_intensity, 0.0f, 1.0f);
    sanitized.ssr_intensity = std::clamp(cfg->ssr_intensity, 0.0f, 1.0f);
    sanitized.ssr_max_distance = (cfg->ssr_max_distance > 0.0f)
                                     ? std::clamp(cfg->ssr_max_distance, 1.0f, 100.0f)
                                     : 18.0f;
    sanitized.ssr_thickness = (cfg->ssr_thickness > 0.0f)
                                  ? std::clamp(cfg->ssr_thickness, 0.005f, 2.0f)
                                  : 0.08f;
    sanitized.ssr_roughness_fade = std::clamp(cfg->ssr_roughness_fade, 0.0f, 1.0f);
    sanitized.toon_outline_r = std::clamp(cfg->toon_outline_r, 0.0f, 1.0f);
    sanitized.toon_outline_g = std::clamp(cfg->toon_outline_g, 0.0f, 1.0f);
    sanitized.toon_outline_b = std::clamp(cfg->toon_outline_b, 0.0f, 1.0f);
    sanitized.spot_shadow_enabled = (cfg->spot_shadow_enabled != 0u) ? 1u : 0u;

    frame_buffer->post_v3_override = sanitized.base;
    frame_buffer->has_post_v3_override = true;
    frame_buffer->post_v4_override = sanitized;
    frame_buffer->has_post_v4_override = true;
}

uint32_t cb_camera_rig_3d_create(void* user, const GeaiCameraRig3DConfig* cfg) {
    if (!user) {
        return 0u;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    u32 slot_idx = 0xFFFFFFFFu;
    for (u32 i = 0u; i < static_cast<u32>(frame_buffer->camera_rigs_3d.size()); ++i) {
        if (!frame_buffer->camera_rigs_3d[i].active) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == 0xFFFFFFFFu) {
        if (frame_buffer->camera_rigs_3d.size() >= kMaxCameraRigs3D) {
            set_host_error(frame_buffer, "camera_rig_3d_create: camera rig slot limit (16) reached");
            return 0u;
        }
        slot_idx = static_cast<u32>(frame_buffer->camera_rigs_3d.size());
        frame_buffer->camera_rigs_3d.emplace_back();
    }

    CameraRig3DSlot slot{};
    slot.active = true;
    slot.base_fov_deg = 60.0f;
    slot.fov_kick_deg = 0.0f;
    if (cfg != nullptr) {
        auto& rig = slot.rig;
        if (finite_f32(cfg->follow_stiffness) && cfg->follow_stiffness > 0.0f) {
            rig.follow_stiffness = cfg->follow_stiffness;
        }
        if (finite_f32(cfg->follow_damping) && cfg->follow_damping > 0.0f) {
            rig.follow_damping = cfg->follow_damping;
        }
        if (finite_f32(cfg->orbit_stiffness) && cfg->orbit_stiffness > 0.0f) {
            rig.orbit_stiffness = cfg->orbit_stiffness;
        }
        if (finite_f32(cfg->orbit_damping) && cfg->orbit_damping > 0.0f) {
            rig.orbit_damping = cfg->orbit_damping;
        }
        if (finite_f32(cfg->min_pitch) && finite_f32(cfg->max_pitch) && cfg->max_pitch > cfg->min_pitch) {
            rig.min_pitch = std::clamp(cfg->min_pitch, -1.55f, 1.55f);
            rig.max_pitch = std::clamp(cfg->max_pitch, -1.55f, 1.55f);
        }
        if (finite_f32(cfg->min_distance) && cfg->min_distance > 0.0f) {
            rig.min_distance = cfg->min_distance;
        }
        if (finite_f32(cfg->max_distance) && cfg->max_distance > rig.min_distance) {
            rig.max_distance = cfg->max_distance;
        }
        if (finite_f32(cfg->trauma_decay) && cfg->trauma_decay > 0.0f) {
            rig.trauma_decay = cfg->trauma_decay;
        }
        if (finite_f32(cfg->max_shake_pos) && cfg->max_shake_pos > 0.0f) {
            rig.max_shake_pos = cfg->max_shake_pos;
        }
        if (finite_f32(cfg->max_shake_roll_rad) && cfg->max_shake_roll_rad > 0.0f) {
            rig.max_shake_roll_rad = cfg->max_shake_roll_rad;
        }
        if (finite_f32(cfg->base_fov_deg) && cfg->base_fov_deg >= 20.0f && cfg->base_fov_deg <= 120.0f) {
            slot.base_fov_deg = cfg->base_fov_deg;
        }
    }
    frame_buffer->camera_rigs_3d[slot_idx] = slot;
    clear_host_error(frame_buffer);
    return slot_idx + 1u;
}

int cb_camera_rig_3d_update(void* user,
                            uint32_t rig_id,
                            float target_x, float target_y, float target_z,
                            float desired_yaw, float desired_pitch, float desired_dist,
                            float dt,
                            uint32_t apply_to_camera,
                            GeaiCameraRig3DState* out_state) {
    if (!user || rig_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (rig_id > frame_buffer->camera_rigs_3d.size() || !frame_buffer->camera_rigs_3d[rig_id - 1u].active) {
        set_host_error(frame_buffer, "camera_rig_3d_update: invalid or inactive rig_id");
        return 0;
    }
    if (!finite_f32(target_x) || !finite_f32(target_y) || !finite_f32(target_z) ||
        !finite_f32(desired_yaw) || !finite_f32(desired_pitch) || !finite_f32(desired_dist) ||
        !finite_f32(dt) || dt < 0.0f) {
        record_anomaly(frame_buffer, "camera_rig_3d_update", "invalid or non-finite camera rig update parameters");
        set_host_error(frame_buffer, "camera_rig_3d_update: invalid or non-finite parameters");
        return 0;
    }

    CameraRig3DSlot& slot = frame_buffer->camera_rigs_3d[rig_id - 1u];
    const geai::cam::CameraPose3D pose = slot.rig.update(
        {target_x, target_y, target_z}, desired_yaw, desired_pitch, desired_dist, dt);
    slot.fov_kick_deg *= std::exp(-6.0f * std::min(dt, 0.25f));
    if (std::fabs(slot.fov_kick_deg) < 1e-4f) {
        slot.fov_kick_deg = 0.0f;
    }
    const f32 effective_fov = std::clamp(slot.base_fov_deg + slot.fov_kick_deg, 20.0f, 120.0f);

    if (apply_to_camera != 0u) {
        const f32 fx = pose.look_at.x - pose.pos.x;
        const f32 fy = pose.look_at.y - pose.pos.y;
        const f32 fz = pose.look_at.z - pose.pos.z;
        const f32 flen = std::sqrt(fx * fx + fy * fy + fz * fz);
        f32 ux = 0.0f;
        f32 uy = 1.0f;
        f32 uz = 0.0f;
        if (flen > 1e-5f && std::fabs(pose.roll_rad) > 1e-6f) {
            const f32 fdx = fx / flen;
            const f32 fdy = fy / flen;
            const f32 fdz = fz / flen;
            // Rodrigues' rotation formula for world up (0, 1, 0) around forward axis by roll_rad.
            const f32 cos_r = std::cos(pose.roll_rad);
            const f32 sin_r = std::sin(pose.roll_rad);
            const f32 dot_fu = fdy;
            const f32 cross_x = -fdz;
            const f32 cross_y = 0.0f;
            const f32 cross_z = fdx;
            ux = cross_x * sin_r + fdx * dot_fu * (1.0f - cos_r);
            uy = cos_r + cross_y * sin_r + fdy * dot_fu * (1.0f - cos_r);
            uz = cross_z * sin_r + fdz * dot_fu * (1.0f - cos_r);
        }
        frame_buffer->camera_3d.pos = {pose.pos.x, pose.pos.y, pose.pos.z};
        frame_buffer->camera_3d.target = {pose.look_at.x, pose.look_at.y, pose.look_at.z};
        frame_buffer->camera_3d.up = {ux, uy, uz};
        frame_buffer->camera_3d.fov_deg = effective_fov;
        frame_buffer->has_camera_3d = true;
    }

    if (out_state != nullptr) {
        out_state->pos_x = pose.pos.x;
        out_state->pos_y = pose.pos.y;
        out_state->pos_z = pose.pos.z;
        out_state->look_x = pose.look_at.x;
        out_state->look_y = pose.look_at.y;
        out_state->look_z = pose.look_at.z;
        out_state->roll_rad = pose.roll_rad;
        out_state->fov_deg = effective_fov;
        out_state->trauma = slot.rig.trauma;
    }
    clear_host_error(frame_buffer);
    return 1;
}

int cb_camera_rig_3d_add_trauma(void* user, uint32_t rig_id, float trauma, float fov_kick_deg) {
    if (!user || rig_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (rig_id > frame_buffer->camera_rigs_3d.size() || !frame_buffer->camera_rigs_3d[rig_id - 1u].active) {
        set_host_error(frame_buffer, "camera_rig_3d_add_trauma: invalid or inactive rig_id");
        return 0;
    }
    if (!finite_f32(trauma) || !finite_f32(fov_kick_deg)) {
        record_anomaly(frame_buffer, "camera_rig_3d_add_trauma", "non-finite trauma or fov_kick_deg");
        return 0;
    }
    CameraRig3DSlot& slot = frame_buffer->camera_rigs_3d[rig_id - 1u];
    slot.rig.add_trauma(trauma);
    slot.fov_kick_deg = std::clamp(slot.fov_kick_deg + fov_kick_deg, -30.0f, 35.0f);
    clear_host_error(frame_buffer);
    return 1;
}

int cb_camera_rig_3d_destroy(void* user, uint32_t rig_id) {
    if (!user || rig_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (rig_id > frame_buffer->camera_rigs_3d.size() || !frame_buffer->camera_rigs_3d[rig_id - 1u].active) {
        return 0;
    }
    frame_buffer->camera_rigs_3d[rig_id - 1u] = CameraRig3DSlot{};
    return 1;
}

int cb_set_time_of_day_3d(void* user, const GeaiTimeOfDay3D* tod, GeaiAtmosphereOut3D* out_atmo) {
    if (!user || !tod) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(tod->hour_of_day) || !finite_f32(tod->wind_angle_rad)) {
        record_anomaly(frame_buffer, "set_time_of_day_3d", "non-finite hour_of_day or wind_angle_rad");
        set_host_error(frame_buffer, "set_time_of_day_3d: non-finite input");
        return 0;
    }
    const u32 clamped_weather = std::min<u32>(tod->weather_type, geai::atmo::kWeatherTypeCount - 1u);
    frame_buffer->atmosphere_3d.set_time_of_day(tod->hour_of_day);
    frame_buffer->atmosphere_3d.set_weather(static_cast<geai::atmo::WeatherType>(clamped_weather), 0.0f);
    frame_buffer->atmosphere_3d.set_wind_direction(tod->wind_angle_rad);
    const geai::atmo::AtmosphereSnapshot& snap = frame_buffer->atmosphere_3d.snapshot();

    if (tod->apply_to_scene != 0u) {
        frame_buffer->skybox_3d_override.enabled = true;
        frame_buffer->skybox_3d_override.zenith_r = snap.zenith_r;
        frame_buffer->skybox_3d_override.zenith_g = snap.zenith_g;
        frame_buffer->skybox_3d_override.zenith_b = snap.zenith_b;
        frame_buffer->skybox_3d_override.horizon_r = snap.horizon_r;
        frame_buffer->skybox_3d_override.horizon_g = snap.horizon_g;
        frame_buffer->skybox_3d_override.horizon_b = snap.horizon_b;
        frame_buffer->skybox_3d_override.sun_dir = snap.sun_dir;
        frame_buffer->skybox_3d_override.sun_r = snap.sun_r;
        frame_buffer->skybox_3d_override.sun_g = snap.sun_g;
        frame_buffer->skybox_3d_override.sun_b = snap.sun_b;
        frame_buffer->skybox_3d_override.sun_intensity = snap.sun_intensity;
        frame_buffer->has_skybox_3d_override = true;

        frame_buffer->dir_light_3d_override.enabled = true;
        frame_buffer->dir_light_3d_override.dir = {-snap.sun_dir.x, -snap.sun_dir.y, -snap.sun_dir.z};
        frame_buffer->dir_light_3d_override.r = snap.sun_r;
        frame_buffer->dir_light_3d_override.g = snap.sun_g;
        frame_buffer->dir_light_3d_override.b = snap.sun_b;
        frame_buffer->dir_light_3d_override.intensity = snap.sun_intensity;
        frame_buffer->dir_light_3d_override.ambient = std::clamp(snap.ambient_intensity, 0.0f, 1.0f);
        frame_buffer->has_dir_light_3d_override = true;

        frame_buffer->fog_3d_override = snap.fog;
        frame_buffer->has_fog_3d_override = true;
    }

    if (out_atmo != nullptr) {
        out_atmo->sun_dir_x = snap.sun_dir.x;
        out_atmo->sun_dir_y = snap.sun_dir.y;
        out_atmo->sun_dir_z = snap.sun_dir.z;
        out_atmo->sun_r = snap.sun_r;
        out_atmo->sun_g = snap.sun_g;
        out_atmo->sun_b = snap.sun_b;
        out_atmo->sun_intensity = snap.sun_intensity;
        out_atmo->ambient_intensity = snap.ambient_intensity;
        out_atmo->wind_x = snap.wind_vel.x;
        out_atmo->wind_y = snap.wind_vel.y;
        out_atmo->wind_z = snap.wind_vel.z;
        out_atmo->precipitation = snap.precipitation_intensity;
        out_atmo->lightning_flash = snap.lightning_flash;
    }
    clear_host_error(frame_buffer);
    return 1;
}

int cb_step_atmosphere_3d(void* user,
                          float dt,
                          float day_length_sec,
                          uint32_t target_weather,
                          float weather_blend_sec,
                          uint32_t apply_to_scene,
                          GeaiAtmosphereOut3D* out_atmo) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(dt) || !finite_f32(day_length_sec) || !finite_f32(weather_blend_sec) || dt < 0.0f) {
        record_anomaly(frame_buffer, "step_atmosphere_3d", "invalid or non-finite atmosphere step arguments");
        set_host_error(frame_buffer, "step_atmosphere_3d: invalid or non-finite arguments");
        return 0;
    }
    if (day_length_sec >= 0.0f) {
        frame_buffer->atmosphere_3d.set_day_length_seconds(day_length_sec);
    }
    const u32 clamped_weather_idx = std::min<u32>(target_weather, geai::atmo::kWeatherTypeCount - 1u);
    const auto clamped_weather = static_cast<geai::atmo::WeatherType>(clamped_weather_idx);
    if (frame_buffer->atmosphere_3d.target_weather() != clamped_weather) {
        const f32 blend_sec = std::max(weather_blend_sec, 0.0f);
        frame_buffer->atmosphere_3d.set_weather(clamped_weather, blend_sec);
    }
    const geai::atmo::AtmosphereSnapshot snap =
        frame_buffer->atmosphere_3d.update(dt, frame_buffer->atmosphere_rng);
    frame_buffer->env_time_sec += std::max(0.0f, dt);

    if (apply_to_scene != 0u) {
        frame_buffer->skybox_3d_override.enabled = true;
        frame_buffer->skybox_3d_override.zenith_r = snap.zenith_r;
        frame_buffer->skybox_3d_override.zenith_g = snap.zenith_g;
        frame_buffer->skybox_3d_override.zenith_b = snap.zenith_b;
        frame_buffer->skybox_3d_override.horizon_r = snap.horizon_r;
        frame_buffer->skybox_3d_override.horizon_g = snap.horizon_g;
        frame_buffer->skybox_3d_override.horizon_b = snap.horizon_b;
        frame_buffer->skybox_3d_override.sun_dir = snap.sun_dir;
        frame_buffer->skybox_3d_override.sun_r = snap.sun_r;
        frame_buffer->skybox_3d_override.sun_g = snap.sun_g;
        frame_buffer->skybox_3d_override.sun_b = snap.sun_b;
        frame_buffer->skybox_3d_override.sun_intensity = snap.sun_intensity;
        frame_buffer->has_skybox_3d_override = true;

        frame_buffer->dir_light_3d_override.enabled = true;
        frame_buffer->dir_light_3d_override.dir = {-snap.sun_dir.x, -snap.sun_dir.y, -snap.sun_dir.z};
        frame_buffer->dir_light_3d_override.r = snap.sun_r;
        frame_buffer->dir_light_3d_override.g = snap.sun_g;
        frame_buffer->dir_light_3d_override.b = snap.sun_b;
        frame_buffer->dir_light_3d_override.intensity = snap.sun_intensity;
        frame_buffer->dir_light_3d_override.ambient = std::clamp(snap.ambient_intensity, 0.0f, 1.0f);
        frame_buffer->has_dir_light_3d_override = true;

        frame_buffer->fog_3d_override = snap.fog;
        frame_buffer->has_fog_3d_override = true;
    }

    if (out_atmo != nullptr) {
        out_atmo->sun_dir_x = snap.sun_dir.x;
        out_atmo->sun_dir_y = snap.sun_dir.y;
        out_atmo->sun_dir_z = snap.sun_dir.z;
        out_atmo->sun_r = snap.sun_r;
        out_atmo->sun_g = snap.sun_g;
        out_atmo->sun_b = snap.sun_b;
        out_atmo->sun_intensity = snap.sun_intensity;
        out_atmo->ambient_intensity = snap.ambient_intensity;
        out_atmo->wind_x = snap.wind_vel.x;
        out_atmo->wind_y = snap.wind_vel.y;
        out_atmo->wind_z = snap.wind_vel.z;
        out_atmo->precipitation = snap.precipitation_intensity;
        out_atmo->lightning_flash = snap.lightning_flash;
    }
    clear_host_error(frame_buffer);
    return 1;
}
// ============================================================================

namespace {

inline u32 particle_xorshift32(u32& state) noexcept {
    u32 x = (state == 0u) ? 0x9E3779B9u : state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

inline f32 particle_rand_unit(u32& state) noexcept {
    return static_cast<f32>(particle_xorshift32(state) & 0x00FFFFFFu) / static_cast<f32>(0x01000000u);
}

inline f32 particle_lerp(f32 a, f32 b, f32 t) noexcept {
    return a + (b - a) * t;
}

void spawn_particle_from_emitter(FrameCaptureBuffer& frame_buffer, ParticleEmitter3DSlot& emitter) {
    if (frame_buffer.particles_3d.size() >= kMaxLiveParticles3D) {
        return;
    }
    const GeaiParticleEmitter3DDesc& desc = emitter.desc;

    // Normalize emitter forward direction with +Y fallback for degenerate vectors.
    f32 dx = desc.dir_x;
    f32 dy = desc.dir_y;
    f32 dz = desc.dir_z;
    const f32 dir_len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dir_len > 1e-6f) {
        const f32 inv_len = 1.0f / dir_len;
        dx *= inv_len;
        dy *= inv_len;
        dz *= inv_len;
    } else {
        dx = 0.0f;
        dy = 1.0f;
        dz = 0.0f;
    }

    // Build orthonormal tangent basis around emitter direction for cone sampling.
    const f32 ref_x = (std::fabs(dy) > 0.9f) ? 1.0f : 0.0f;
    const f32 ref_y = (std::fabs(dy) > 0.9f) ? 0.0f : 1.0f;
    const f32 ref_z = 0.0f;
    f32 tx = ref_y * dz - ref_z * dy;
    f32 ty = ref_z * dx - ref_x * dz;
    f32 tz = ref_x * dy - ref_y * dx;
    const f32 t_len = std::sqrt(tx * tx + ty * ty + tz * tz);
    if (t_len > 1e-6f) {
        const f32 inv_t = 1.0f / t_len;
        tx *= inv_t;
        ty *= inv_t;
        tz *= inv_t;
    }
    const f32 bx = dy * tz - dz * ty;
    const f32 by = dz * tx - dx * tz;
    const f32 bz = dx * ty - dy * tx;

    // Sample direction uniformly inside cone half-angle `spread_rad`.
    constexpr f32 kPi = 3.1415926535f;
    const f32 spread = std::clamp(desc.spread_rad, 0.0f, kPi);
    const f32 cos_max = std::cos(spread);
    const f32 cos_theta = particle_lerp(cos_max, 1.0f, particle_rand_unit(emitter.rng_state));
    const f32 sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
    const f32 phi = particle_rand_unit(emitter.rng_state) * (2.0f * kPi);
    const f32 cos_phi = std::cos(phi);
    const f32 sin_phi = std::sin(phi);

    const f32 vx_dir = dx * cos_theta + (tx * cos_phi + bx * sin_phi) * sin_theta;
    const f32 vy_dir = dy * cos_theta + (ty * cos_phi + by * sin_phi) * sin_theta;
    const f32 vz_dir = dz * cos_theta + (tz * cos_phi + bz * sin_phi) * sin_theta;

    const f32 speed_lo = std::min(desc.speed_min, desc.speed_max);
    const f32 speed_hi = std::max(desc.speed_min, desc.speed_max);
    const f32 speed = particle_lerp(speed_lo, speed_hi, particle_rand_unit(emitter.rng_state));

    const f32 life_lo = std::max(0.01f, std::min(desc.life_min, desc.life_max));
    const f32 life_hi = std::max(life_lo, std::max(desc.life_min, desc.life_max));
    const f32 max_life = particle_lerp(life_lo, life_hi, particle_rand_unit(emitter.rng_state));

    Particle3DItem particle{};
    particle.px = desc.x;
    particle.py = desc.y;
    particle.pz = desc.z;
    particle.vx = vx_dir * speed;
    particle.vy = vy_dir * speed;
    particle.vz = vz_dir * speed;
    if (desc.mesh_id != 0xFFFFFFFFu) {
        // Assign deterministic tumbling angular velocity for 3D mesh debris particles.
        particle.avx = (particle_rand_unit(emitter.rng_state) * 2.0f - 1.0f) * 6.0f;
        particle.avy = (particle_rand_unit(emitter.rng_state) * 2.0f - 1.0f) * 6.0f;
        particle.avz = (particle_rand_unit(emitter.rng_state) * 2.0f - 1.0f) * 6.0f;
    }
    particle.age = 0.0f;
    particle.max_life = max_life;
    particle.size_start = std::max(desc.size_start, 0.0f);
    particle.size_end = std::max(desc.size_end, 0.0f);
    particle.gravity_y = desc.gravity_y;
    particle.start_r = desc.start_r;
    particle.start_g = desc.start_g;
    particle.start_b = desc.start_b;
    particle.start_a = desc.start_a;
    particle.end_r = desc.end_r;
    particle.end_g = desc.end_g;
    particle.end_b = desc.end_b;
    particle.end_a = desc.end_a;
    particle.texture_id = desc.texture_id;
    particle.blend_mode = desc.blend_mode;
    particle.mesh_id = desc.mesh_id;
    frame_buffer.particles_3d.push_back(particle);
}

}  // namespace

uint32_t cb_particle_3d_create_emitter(void* user, const GeaiParticleEmitter3DDesc* desc) {
    if (!user || !desc) {
        return 0u;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(desc->x) || !finite_f32(desc->y) || !finite_f32(desc->z) ||
        !finite_f32(desc->dir_x) || !finite_f32(desc->dir_y) || !finite_f32(desc->dir_z) ||
        !finite_f32(desc->spread_rad) || !finite_f32(desc->speed_min) || !finite_f32(desc->speed_max) ||
        !finite_f32(desc->life_min) || !finite_f32(desc->life_max) ||
        !finite_f32(desc->size_start) || !finite_f32(desc->size_end) || !finite_f32(desc->gravity_y) ||
        !finite_f32(desc->start_r) || !finite_f32(desc->start_g) || !finite_f32(desc->start_b) || !finite_f32(desc->start_a) ||
        !finite_f32(desc->end_r) || !finite_f32(desc->end_g) || !finite_f32(desc->end_b) || !finite_f32(desc->end_a) ||
        !finite_f32(desc->emit_rate)) {
        record_anomaly(frame_buffer, "particle_3d_create_emitter", "non-finite emitter descriptor");
        set_host_error(frame_buffer, "particle_3d_create_emitter: non-finite emitter descriptor");
        return 0u;
    }
    for (u32 i = 0u; i < static_cast<u32>(frame_buffer->particle_emitters_3d.size()); ++i) {
        if (!frame_buffer->particle_emitters_3d[i].active) {
            auto& emitter = frame_buffer->particle_emitters_3d[i];
            emitter.active = true;
            emitter.desc = *desc;
            emitter.desc.emit_rate = std::max(desc->emit_rate, 0.0f);
            emitter.emit_accum = 0.0f;
            emitter.rng_state = 0x9E3779B9u ^ ((i + 1u) * 0x85EBCA6Bu);
            clear_host_error(frame_buffer);
            return i + 1u;
        }
    }
    if (frame_buffer->particle_emitters_3d.size() >= kMaxParticleEmitters3D) {
        record_anomaly(frame_buffer, "particle_3d_create_emitter", "emitter capacity exceeded");
        set_host_error(frame_buffer, "particle_3d_create_emitter: emitter capacity exceeded (64)");
        return 0u;
    }
    const u32 slot_index = static_cast<u32>(frame_buffer->particle_emitters_3d.size());
    ParticleEmitter3DSlot emitter{};
    emitter.active = true;
    emitter.desc = *desc;
    emitter.desc.emit_rate = std::max(desc->emit_rate, 0.0f);
    emitter.emit_accum = 0.0f;
    emitter.rng_state = 0x9E3779B9u ^ ((slot_index + 1u) * 0x85EBCA6Bu);
    frame_buffer->particle_emitters_3d.push_back(emitter);
    clear_host_error(frame_buffer);
    return slot_index + 1u;
}

int cb_particle_3d_update_emitter(void* user,
                                  uint32_t emitter_id,
                                  float x, float y, float z,
                                  float dir_x, float dir_y, float dir_z,
                                  float emit_rate) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (emitter_id == 0u || emitter_id > frame_buffer->particle_emitters_3d.size() ||
        !frame_buffer->particle_emitters_3d[emitter_id - 1u].active) {
        set_host_error(frame_buffer, "particle_3d_update_emitter: invalid or inactive emitter id");
        return 0;
    }
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(dir_x) || !finite_f32(dir_y) || !finite_f32(dir_z) ||
        !finite_f32(emit_rate)) {
        record_anomaly(frame_buffer, "particle_3d_update_emitter", "non-finite emitter update arguments");
        set_host_error(frame_buffer, "particle_3d_update_emitter: non-finite arguments");
        return 0;
    }
    auto& emitter = frame_buffer->particle_emitters_3d[emitter_id - 1u];
    emitter.desc.x = x;
    emitter.desc.y = y;
    emitter.desc.z = z;
    emitter.desc.dir_x = dir_x;
    emitter.desc.dir_y = dir_y;
    emitter.desc.dir_z = dir_z;
    emitter.desc.emit_rate = std::max(emit_rate, 0.0f);
    clear_host_error(frame_buffer);
    return 1;
}

int cb_particle_3d_burst(void* user, uint32_t emitter_id, uint32_t count) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (emitter_id == 0u || emitter_id > frame_buffer->particle_emitters_3d.size() ||
        !frame_buffer->particle_emitters_3d[emitter_id - 1u].active) {
        set_host_error(frame_buffer, "particle_3d_burst: invalid or inactive emitter id");
        return 0;
    }
    auto& emitter = frame_buffer->particle_emitters_3d[emitter_id - 1u];
    const u32 burst_limit = std::min<u32>(count, kMaxLiveParticles3D);
    for (u32 i = 0u; i < burst_limit && frame_buffer->particles_3d.size() < kMaxLiveParticles3D; ++i) {
        spawn_particle_from_emitter(*frame_buffer, emitter);
    }
    clear_host_error(frame_buffer);
    return 1;
}

void cb_particle_3d_step(void* user, float dt) {
    if (!user) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(dt) || dt < 0.0f) {
        record_anomaly(frame_buffer, "particle_3d_step", "invalid or non-finite dt");
        return;
    }
    const f32 clamped_dt = std::clamp(dt, 0.0f, 0.1f);
    if (clamped_dt == 0.0f) {
        return;
    }
    // Emit new particles from each active emitter according to its emit_rate.
    for (auto& emitter : frame_buffer->particle_emitters_3d) {
        if (!emitter.active || emitter.desc.emit_rate <= 0.0f) {
            continue;
        }
        emitter.emit_accum += emitter.desc.emit_rate * clamped_dt;
        while (emitter.emit_accum >= 1.0f && frame_buffer->particles_3d.size() < kMaxLiveParticles3D) {
            emitter.emit_accum -= 1.0f;
            spawn_particle_from_emitter(*frame_buffer, emitter);
        }
        if (emitter.emit_accum >= 1.0f) {
            emitter.emit_accum = std::fmod(emitter.emit_accum, 1.0f);
        }
    }
    // Integrate live particles and compact expired items in-place.
    usize write_idx = 0u;
    auto& particles = frame_buffer->particles_3d;
    for (usize read_idx = 0u; read_idx < particles.size(); ++read_idx) {
        Particle3DItem particle = particles[read_idx];
        particle.age += clamped_dt;
        if (particle.age >= particle.max_life) {
            continue;
        }
        particle.vy += particle.gravity_y * clamped_dt;
        particle.px += particle.vx * clamped_dt;
        particle.py += particle.vy * clamped_dt;
        particle.pz += particle.vz * clamped_dt;
        particle.rx += particle.avx * clamped_dt;
        particle.ry += particle.avy * clamped_dt;
        particle.rz += particle.avz * clamped_dt;
        particles[write_idx++] = particle;
    }
    particles.resize(write_idx);
}

int cb_particle_3d_destroy_emitter(void* user, uint32_t emitter_id) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (emitter_id == 0u || emitter_id > frame_buffer->particle_emitters_3d.size() ||
        !frame_buffer->particle_emitters_3d[emitter_id - 1u].active) {
        set_host_error(frame_buffer, "particle_3d_destroy_emitter: invalid or inactive emitter id");
        return 0;
    }
    frame_buffer->particle_emitters_3d[emitter_id - 1u].active = false;
    frame_buffer->particle_emitters_3d[emitter_id - 1u].emit_accum = 0.0f;
    clear_host_error(frame_buffer);
    return 1;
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

void cb_emit_billboard_3d_ex(void* user, const GeaiBillboard3DEx* billboard) {
    if (!user || !billboard) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(billboard->x) || !finite_f32(billboard->y) || !finite_f32(billboard->z) ||
        !finite_f32(billboard->size) || billboard->size <= 0.0f ||
        !finite_f32(billboard->r) || !finite_f32(billboard->g) || !finite_f32(billboard->b) || !finite_f32(billboard->a) ||
        !finite_f32(billboard->emissive) || !finite_f32(billboard->rotation) ||
        !finite_f32(billboard->u0) || !finite_f32(billboard->v0) ||
        !finite_f32(billboard->u1) || !finite_f32(billboard->v1) ||
        !finite_f32(billboard->soft_fade)) {
        record_anomaly(frame_buffer, "emit_billboard_3d_ex", "invalid or non-finite billboard_ex parameters");
        return;
    }
    if (frame_buffer->billboards_3d.size() >= kMaxFrameQuads) {
        record_anomaly(frame_buffer, "emit_billboard_3d_ex", "billboards_3d capacity exceeded");
        return;
    }
    geai::gpu::Billboard3D out{};
    out.pos = {billboard->x, billboard->y, billboard->z};
    out.size = billboard->size;
    out.r = billboard->r;
    out.g = billboard->g;
    out.b = billboard->b;
    out.a = billboard->a;
    out.emissive = billboard->emissive;
    out.texture_id = billboard->texture_id;
    out.blend = (billboard->blend_mode == static_cast<uint32_t>(GEAI_BLEND_ADDITIVE))
                    ? geai::gpu::BlendMode::Additive
                    : geai::gpu::BlendMode::Alpha;
    out.rotation = billboard->rotation;
    out.u0 = billboard->u0;
    out.v0 = billboard->v0;
    out.u1 = billboard->u1;
    out.v1 = billboard->v1;
    out.soft_fade = std::max(billboard->soft_fade, 0.0f);
    frame_buffer->billboards_3d.push_back(out);
}

void cb_emit_decal_3d_ex(void* user, const GeaiDecal3DEx* decal) {
    if (!user || !decal) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(decal->x) || !finite_f32(decal->y) || !finite_f32(decal->z) ||
        !finite_f32(decal->nx) || !finite_f32(decal->ny) || !finite_f32(decal->nz) ||
        !finite_f32(decal->width) || !finite_f32(decal->depth) || !finite_f32(decal->rotation) ||
        !finite_f32(decal->r) || !finite_f32(decal->g) || !finite_f32(decal->b) || !finite_f32(decal->a)) {
        record_anomaly(frame_buffer, "emit_decal_3d_ex", "non-finite decal_ex parameters");
        return;
    }
    if (frame_buffer->decals_3d.size() >= 256u) {
        record_anomaly(frame_buffer, "emit_decal_3d_ex", "decals_3d capacity exceeded");
        return;
    }
    f32 nx = decal->nx;
    f32 ny = decal->ny;
    f32 nz = decal->nz;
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
    out.pos = {decal->x, decal->y, decal->z};
    out.normal = {nx, ny, nz};
    out.width = decal->width;
    out.depth = decal->depth;
    out.rotation_y = decal->rotation;
    out.r = decal->r;
    out.g = decal->g;
    out.b = decal->b;
    out.a = decal->a;
    out.texture_id = decal->texture_id;
    frame_buffer->decals_3d.push_back(out);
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
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!frame_buffer->has_camera_3d) {
        return 0;
    }
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(min_z) ||
        !finite_f32(max_x) || !finite_f32(max_y) || !finite_f32(max_z)) {
        record_anomaly(frame_buffer, "camera_is_aabb_visible_3d", "non-finite AABB bounds");
        return 0;
    }
    const f32 fb_w = (frame_buffer->window_info.framebuffer_w > 0u && frame_buffer->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(frame_buffer->window_info.framebuffer_w)
                         : 640.0f;
    const f32 fb_h = (frame_buffer->window_info.framebuffer_w > 0u && frame_buffer->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(frame_buffer->window_info.framebuffer_h)
                         : 360.0f;
    const f32 aspect = (fb_h > 0.0f) ? (fb_w / fb_h) : std::max(frame_buffer->target_aspect, 0.1f);

    f32 view_proj[16]{};
    compute_camera_view_proj_lh(frame_buffer->camera_3d, aspect, view_proj);

    f32 frustum_planes[6][4]{};
    extract_frustum_planes_lh(view_proj, frustum_planes);

    return is_aabb_inside_frustum(frustum_planes, min_x, min_y, min_z, max_x, max_y, max_z) ? 1 : 0;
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
    /* ABI v5.4 callbacks */
    ctx.set_post_process_v3 = &cb_set_post_process_v3;
    ctx.physics_3d_set_terrain = &cb_physics_3d_set_terrain;
    ctx.physics_3d_set_body_flags = &cb_physics_3d_set_body_flags;
    ctx.physics_3d_add_joint_ex = &cb_physics_3d_add_joint_ex;
    ctx.physics_3d_debug_draw = &cb_physics_3d_debug_draw;
    ctx.particle_3d_create_emitter = &cb_particle_3d_create_emitter;
    ctx.particle_3d_update_emitter = &cb_particle_3d_update_emitter;
    ctx.particle_3d_burst = &cb_particle_3d_burst;
    ctx.particle_3d_step = &cb_particle_3d_step;
    ctx.particle_3d_destroy_emitter = &cb_particle_3d_destroy_emitter;
    /* ABI v5.5 callbacks */
    ctx.set_post_process_v4 = &cb_set_post_process_v4;
    ctx.vehicle_3d_create = &cb_vehicle_3d_create;
    ctx.vehicle_3d_step = &cb_vehicle_3d_step;
    ctx.vehicle_3d_get_state = &cb_vehicle_3d_get_state;
    ctx.vehicle_3d_destroy = &cb_vehicle_3d_destroy;
    ctx.camera_rig_3d_create = &cb_camera_rig_3d_create;
    ctx.camera_rig_3d_update = &cb_camera_rig_3d_update;
    ctx.camera_rig_3d_add_trauma = &cb_camera_rig_3d_add_trauma;
    ctx.camera_rig_3d_destroy = &cb_camera_rig_3d_destroy;
    ctx.ik_solve_fabrik_3d = &cb_ik_solve_fabrik_3d;
    ctx.set_time_of_day_3d = &cb_set_time_of_day_3d;
    ctx.audio_set_bus_lowpass = &cb_audio_set_bus_lowpass;
    /* ABI v5.6 callbacks */
    ctx.mesh_lod_group_create = &cb_mesh_lod_group_create;
    ctx.emit_mesh_3d_lod = &cb_emit_mesh_3d_lod;
    ctx.mesh_lod_group_destroy = &cb_mesh_lod_group_destroy;
    ctx.verlet_chain_3d_create = &cb_verlet_chain_3d_create;
    ctx.verlet_chain_3d_set_pin = &cb_verlet_chain_3d_set_pin;
    ctx.verlet_chain_3d_step = &cb_verlet_chain_3d_step;
    ctx.verlet_chain_3d_destroy = &cb_verlet_chain_3d_destroy;
    ctx.step_atmosphere_3d = &cb_step_atmosphere_3d;
    ctx.net_udp_bind = &cb_net_udp_bind;
    ctx.net_udp_send = &cb_net_udp_send;
    ctx.net_udp_recv = &cb_net_udp_recv;
    ctx.net_udp_close = &cb_net_udp_close;
    ctx.net_rollback_create = &cb_net_rollback_create;
    ctx.net_rollback_submit_input = &cb_net_rollback_submit_input;
    ctx.net_rollback_step = &cb_net_rollback_step;
    ctx.net_rollback_destroy = &cb_net_rollback_destroy;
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
    for (const auto& rect : ui_rects) {
        if (rect.texture_id != 0u) {
            const u32 gpu_tex = resolve_gpu_texture(renderer, capture, rect.texture_id);
            renderer.draw_ui_image_screen(rect.x * sx, rect.y * sy, rect.w * sx, rect.h * sy,
                                          gpu_tex, rect.u0, rect.v0, rect.u1, rect.v1,
                                          rect.r, rect.g, rect.b, rect.a);
        } else {
            renderer.draw_ui_rect_screen(rect.x * sx, rect.y * sy, rect.w * sx, rect.h * sy, rect.r, rect.g, rect.b, rect.a);
        }
    }
    for (const auto& rounded_rect : capture.ui_rounded_rects) {
        renderer.draw_ui_rounded_rect_screen(
            rounded_rect.x * sx, rounded_rect.y * sy, rounded_rect.w * sx, rounded_rect.h * sy,
            rounded_rect.radius * s_uniform, rounded_rect.r, rounded_rect.g, rounded_rect.b, rounded_rect.a,
            rounded_rect.border_thickness * s_uniform, rounded_rect.br, rounded_rect.bg, rounded_rect.bb, rounded_rect.ba);
    }
    for (const auto& circle : capture.ui_circles) {
        renderer.draw_ui_circle_screen(
            circle.cx * sx, circle.cy * sy, circle.radius * s_uniform,
            circle.r, circle.g, circle.b, circle.a, circle.fill_fraction);
    }
    for (const auto& text_draw : texts) {
        renderer.draw_text_screen(text_draw.x * sx, text_draw.y * sy, text_draw.scale * s_uniform,
                                  text_draw.r, text_draw.g, text_draw.b, text_draw.a, text_draw.text);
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
    f32 view_proj[16]{};
    f32 proj_xs = 1.0f;
    f32 proj_ys = 1.0f;
    const f32 aspect = static_cast<f32>(renderer.width()) / static_cast<f32>(renderer.height());
    if (capture.has_camera_3d) {
        compute_camera_view_proj_lh(capture.camera_3d, aspect, view_proj, &proj_xs, &proj_ys);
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
            const f32 cx = e.x * view_proj[0] + e.y * view_proj[4] + e.z * view_proj[8] + view_proj[12];
            const f32 cy = e.x * view_proj[1] + e.y * view_proj[5] + e.z * view_proj[9] + view_proj[13];
            const f32 cz = e.x * view_proj[2] + e.y * view_proj[6] + e.z * view_proj[10] + view_proj[14];
            const f32 cw = e.x * view_proj[3] + e.y * view_proj[7] + e.z * view_proj[11] + view_proj[15];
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
                            !capture.particles_3d.empty() ||
                            (capture.physics_3d_debug_draw && capture.has_camera_3d && capture.physics_3d.capacity() > 0u) ||
                            (capture.has_skybox_3d_override && capture.skybox_3d_override.enabled);

    pp.time_sec = sim_time_sec;
    pp.env_time_sec = (capture.env_time_sec > 0.0f) ? capture.env_time_sec : sim_time_sec;
    {
        const geai::atmo::AtmosphereSnapshot& atmo_snap = capture.atmosphere_3d.snapshot();
        const f32 wind_mag = std::sqrt(atmo_snap.wind_vel.x * atmo_snap.wind_vel.x +
                                       atmo_snap.wind_vel.z * atmo_snap.wind_vel.z);
        if (wind_mag > 1e-4f) {
            pp.wind_dir_x = atmo_snap.wind_vel.x / wind_mag;
            pp.wind_dir_z = atmo_snap.wind_vel.z / wind_mag;
            pp.wind_strength = std::clamp(wind_mag * 0.12f, 0.0f, 5.0f);
        }
    }
    if (auto_3d_bloom && has_any_3d && !capture.has_post_process_override) {
        pp.enable_bloom = true;
    }
    if (capture.has_bloom_user_override) {
        pp.enable_bloom = capture.bloom_user_value;
    }
    if (capture.has_sharpen_override) {
        pp.sharpen_strength = capture.sharpen_override;
    }
    if (capture.has_post_v3_override) {
        const GeaiPostProcessV3& v3 = capture.post_v3_override;
        pp.tonemap_mode = static_cast<geai::gpu::TonemapMode>(std::min<u32>(v3.tonemap_mode, 2u));
        pp.sharpen_strength = std::clamp(v3.sharpen_strength, 0.0f, 1.0f);
        pp.dof_focus_dist = std::max(v3.dof_focus_dist, 0.0f);
        pp.dof_aperture = std::clamp(v3.dof_aperture, 0.0f, 1.0f);
        pp.god_rays_intensity = std::clamp(v3.god_rays_intensity, 0.0f, 1.0f);
    }
    if (capture.has_post_v4_override) {
        const GeaiPostProcessV4& v4 = capture.post_v4_override;
        pp.ssr_intensity = v4.ssr_intensity;
        pp.ssr_max_distance = v4.ssr_max_distance;
        pp.ssr_thickness = v4.ssr_thickness;
        pp.ssr_roughness_fade = v4.ssr_roughness_fade;
        pp.toon_outline_r = v4.toon_outline_r;
        pp.toon_outline_g = v4.toon_outline_g;
        pp.toon_outline_b = v4.toon_outline_b;
        pp.spot_shadow_enabled = (v4.spot_shadow_enabled != 0u);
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
        const f32 frustum_aspect = (renderer.height() > 0u)
                                       ? (static_cast<f32>(renderer.width()) / static_cast<f32>(renderer.height()))
                                       : capture.target_aspect;
        f32 frustum_vp[16]{};
        compute_camera_view_proj_lh(cam3d, frustum_aspect, frustum_vp);
        const geai::world_stream::Frustum3D frustum = geai::world_stream::extract_frustum_lh(frustum_vp);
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
                mat.shading_mode = static_cast<geai::gpu::ShadingMode3D>(std::min<u32>(item->shading_mode, 4u));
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
        if (!capture.billboards_3d.empty() || !capture.particles_3d.empty()) {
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
            // Emit persistent 3D particle items: billboards vs. spinning 3D mesh debris.
            for (const auto& particle : capture.particles_3d) {
                const f32 life_t = std::clamp(particle.age / std::max(particle.max_life, 0.001f), 0.0f, 1.0f);
                const f32 size = particle_lerp(particle.size_start, particle.size_end, life_t);
                if (size <= 0.0001f) {
                    continue;
                }
                const f32 cr = particle_lerp(particle.start_r, particle.end_r, life_t);
                const f32 cg = particle_lerp(particle.start_g, particle.end_g, life_t);
                const f32 cb = particle_lerp(particle.start_b, particle.end_b, life_t);
                const f32 ca = particle_lerp(particle.start_a, particle.end_a, life_t);
                if (particle.mesh_id == 0xFFFFFFFFu) {
                    const f32 bb_r = size * 0.75f + 1.0f;
                    if (!geai::world_stream::test_sphere(frustum, particle.px, particle.py, particle.pz, bb_r)) {
                        ++capture.culled_3d_count;
                        continue;
                    }
                    geai::gpu::Billboard3D bb{};
                    bb.pos = {particle.px, particle.py, particle.pz};
                    bb.size = size;
                    bb.r = cr;
                    bb.g = cg;
                    bb.b = cb;
                    bb.a = ca;
                    bb.emissive = (particle.blend_mode == static_cast<u32>(GEAI_BLEND_ADDITIVE)) ? 1.0f : 0.0f;
                    bb.texture_id = (particle.texture_id != 0u) ? resolve_gpu_texture(renderer, capture, particle.texture_id) : 0u;
                    bb.blend = (particle.blend_mode == static_cast<u32>(GEAI_BLEND_ADDITIVE))
                                   ? geai::gpu::BlendMode::Additive
                                   : geai::gpu::BlendMode::Alpha;
                    resolved_billboards.push_back(bb);
                } else {
                    const auto& base = resolve_mesh(particle.mesh_id);
                    const f32 debris_r = base.bounds.radius * size + 0.5f;
                    if (!geai::world_stream::test_sphere(frustum, particle.px, particle.py, particle.pz, debris_r)) {
                        ++capture.culled_3d_count;
                        continue;
                    }
                    const geai::gpu::Mat4 rot_xy = geai::gpu::Mat4::multiply(
                        geai::gpu::Mat4::rotation_y(particle.ry),
                        geai::gpu::Mat4::rotation_x(particle.rx));
                    const geai::gpu::Mat4 rot_xyz = geai::gpu::Mat4::multiply(
                        geai::gpu::Mat4::rotation_z(particle.rz), rot_xy);
                    const geai::gpu::Mat4 rs = geai::gpu::Mat4::multiply(
                        geai::gpu::Mat4::scale(size, size, size), rot_xyz);
                    const geai::gpu::Mat4 model = geai::gpu::Mat4::multiply(
                        rs, geai::gpu::Mat4::translation(particle.px, particle.py, particle.pz));
                    mesh_cache.tinted_scratch = base.verts;
                    for (auto& v : mesh_cache.tinted_scratch) {
                        v.r *= cr;
                        v.g *= cg;
                        v.b *= cb;
                        v.a *= ca;
                    }
                    geai::gpu::Material3D mat{};
                    mat.roughness = 0.55f;
                    mat.metallic = 0.1f;
                    mat.albedo_tex_id = (particle.texture_id != 0u) ? resolve_gpu_texture(renderer, capture, particle.texture_id) : 0u;
                    if (ca < 0.99f) {
                        mat.alpha_mode = geai::gpu::AlphaMode3D::Blend;
                    }
                    renderer.draw_3d_mesh_pbr(
                        cam3d, mesh_cache.tinted_scratch.data(), static_cast<u32>(base.verts.size()),
                        base.indices.data(), static_cast<u32>(base.indices.size()),
                        mat, sun_dir, l3d, l3d_count, &model);
                }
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
        // 5c. Physics 3D Debug Draw (bodies, active joints, last-step contacts)
        if (capture.physics_3d_debug_draw && capture.has_camera_3d && capture.physics_3d.capacity() > 0u) {
            const auto& phys = capture.physics_3d;
            for (u32 body_id = 0u; body_id < phys.capacity(); ++body_id) {
                if (!phys.is_active(body_id)) {
                    continue;
                }
                f32 cr = 0.15f, cg = 0.95f, cb = 1.0f;  // cyan = dynamic
                if (phys.is_trigger_body(body_id)) {
                    cr = 1.0f; cg = 0.92f; cb = 0.15f;  // yellow = trigger
                } else if (phys.is_kinematic(body_id)) {
                    cr = 1.0f; cg = 0.25f; cb = 0.95f;  // magenta = kinematic
                } else if (body_id < capture.physics_3d_bodies.size() && capture.physics_3d_bodies[body_id].is_static != 0u) {
                    cr = 0.20f; cg = 1.0f; cb = 0.25f;  // green = static
                }
                const geai::physics3d::Vec3 pos = phys.position(body_id);
                const geai::physics3d::ShapeType shape = phys.body_shape(body_id);
                if (shape == geai::physics3d::ShapeType::Sphere) {
                    const f32 rad = phys.body_radius(body_id);
                    renderer.draw_3d_sphere_wire(cam3d, {pos.x, pos.y, pos.z}, rad, cr, cg, cb, 14u);
                } else if (shape == geai::physics3d::ShapeType::Capsule) {
                    const f32 rad = phys.body_radius(body_id);
                    const f32 hh = phys.body_half_height(body_id);
                    const geai::gpu::Vec3 top{pos.x, pos.y + hh, pos.z};
                    const geai::gpu::Vec3 bot{pos.x, pos.y - hh, pos.z};
                    renderer.draw_3d_sphere_wire(cam3d, top, rad, cr, cg, cb, 12u);
                    renderer.draw_3d_sphere_wire(cam3d, bot, rad, cr, cg, cb, 12u);
                    renderer.draw_3d_line(cam3d, {pos.x + rad, pos.y - hh, pos.z}, {pos.x + rad, pos.y + hh, pos.z}, cr, cg, cb);
                    renderer.draw_3d_line(cam3d, {pos.x - rad, pos.y - hh, pos.z}, {pos.x - rad, pos.y + hh, pos.z}, cr, cg, cb);
                    renderer.draw_3d_line(cam3d, {pos.x, pos.y - hh, pos.z + rad}, {pos.x, pos.y + hh, pos.z + rad}, cr, cg, cb);
                    renderer.draw_3d_line(cam3d, {pos.x, pos.y - hh, pos.z - rad}, {pos.x, pos.y + hh, pos.z - rad}, cr, cg, cb);
                } else {
                    f32 hx = 0.5f, hy = 0.5f, hz = 0.5f;
                    phys.get_body_extents(body_id, hx, hy, hz);
                    renderer.draw_3d_debug_box(
                        cam3d,
                        {pos.x - hx, pos.y - hy, pos.z - hz},
                        {pos.x + hx, pos.y + hy, pos.z + hz},
                        cr, cg, cb);
                }
            }
            for (u32 j_idx = 0u; j_idx < phys.max_joints(); ++j_idx) {
                const geai::physics3d::Joint3D* joint_ptr = phys.joint_at(j_idx);
                if (!joint_ptr || !joint_ptr->active ||
                    !phys.is_active(joint_ptr->body_a) || !phys.is_active(joint_ptr->body_b)) {
                    continue;
                }
                const geai::physics3d::Joint3D& joint = *joint_ptr;
                const geai::physics3d::Vec3 pos_a = phys.position(joint.body_a);
                const geai::physics3d::Vec3 pos_b = phys.position(joint.body_b);
                const geai::physics3d::Quat rot_a = phys.orientation(joint.body_a);
                const geai::physics3d::Quat rot_b = phys.orientation(joint.body_b);
                const geai::physics3d::Vec3 anchor_a = pos_a + rot_a.rotate_vec({joint.anchor_a[0], joint.anchor_a[1], joint.anchor_a[2]});
                const geai::physics3d::Vec3 anchor_b = pos_b + rot_b.rotate_vec({joint.anchor_b[0], joint.anchor_b[1], joint.anchor_b[2]});
                renderer.draw_3d_line(
                    cam3d,
                    {anchor_a.x, anchor_a.y, anchor_a.z},
                    {anchor_b.x, anchor_b.y, anchor_b.z},
                    1.0f, 0.15f, 0.15f);
            }
            geai::physics3d::Contact3D contacts[geai::physics3d::PhysicsWorld3D::kMaxLastStepContacts]{};
            const u32 contact_count = phys.poll_contacts(contacts, geai::physics3d::PhysicsWorld3D::kMaxLastStepContacts);
            constexpr f32 kCrossHalf = 0.15f;
            for (u32 c_idx = 0u; c_idx < contact_count; ++c_idx) {
                const auto& pt = contacts[c_idx].point;
                renderer.draw_3d_line(cam3d, {pt.x - kCrossHalf, pt.y, pt.z}, {pt.x + kCrossHalf, pt.y, pt.z}, 1.0f, 0.55f, 0.10f);
                renderer.draw_3d_line(cam3d, {pt.x, pt.y - kCrossHalf, pt.z}, {pt.x, pt.y + kCrossHalf, pt.z}, 1.0f, 0.55f, 0.10f);
                renderer.draw_3d_line(cam3d, {pt.x, pt.y, pt.z - kCrossHalf}, {pt.x, pt.y, pt.z + kCrossHalf}, 1.0f, 0.55f, 0.10f);
            }
        }
        // Restore the full framebuffer viewport before Pass 2D / UI so HUD rects
        // and Set-of-Marks overlays are never clipped to a sub-viewport from set_viewport_3d.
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
