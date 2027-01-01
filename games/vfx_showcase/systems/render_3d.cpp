// ============================================================================
// PyroForge VFX Showcase — System: render_3d (Phase: render)
// ============================================================================

#include "../vfx_showcase_state.hpp"

#include <cstdio>

namespace vfx_showcase {

namespace {

void emit_pbr_mesh(const GeaiHostContext* ctx,
                   uint32_t mesh_id,
                   const Mat4& model,
                   float r, float g, float b, float a,
                   float roughness, float metallic, float emissive) noexcept {
    if (!ctx) return;
    if (ctx->emit_mesh_3d_pbr) {
        GeaiMesh3DPbrInstance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model.m, sizeof(inst.model_mat4));
        inst.r = r; inst.g = g; inst.b = b; inst.a = a;
        inst.roughness = roughness;
        inst.metallic = metallic;
        inst.emissive = emissive;
        inst.normal_scale = 1.0f;
        inst.cast_shadow = 0u;
        ctx->emit_mesh_3d_pbr(ctx->render_user, &inst);
    } else if (ctx->emit_mesh_3d) {
        GeaiMesh3DInstance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model.m, sizeof(inst.model_mat4));
        inst.r = r; inst.g = g; inst.b = b; inst.a = a;
        ctx->emit_mesh_3d(ctx->render_user, &inst);
    }
}

void emit_pt_light(const GeaiHostContext* ctx,
                   float x, float y, float z,
                   float radius,
                   float r, float g, float b,
                   float intensity) noexcept {
    if (!ctx || !ctx->emit_light_3d) return;
    GeaiPointLight3D l{};
    l.x = x; l.y = y; l.z = z;
    l.radius = radius;
    l.r = r; l.g = g; l.b = b;
    l.intensity = intensity;
    ctx->emit_light_3d(ctx->render_user, &l);
}

void emit_hud_rect(const GeaiHostContext* ctx,
                   float x, float y, float w, float h,
                   float r, float g, float b, float a) noexcept {
    if (!ctx || !ctx->emit_ui_rect) return;
    ctx->emit_ui_rect(ctx->render_user, x, y, w, h, r, g, b, a);
}

void emit_hud_text(const GeaiHostContext* ctx,
                   float x, float y, float scale,
                   float r, float g, float b, float a,
                   const char* text) noexcept {
    if (!ctx || !ctx->emit_text || !text) return;
    GeaiDrawText t{};
    t.x = x; t.y = y; t.scale = scale;
    t.r = r; t.g = g; t.b = b; t.a = a;
    t.text = text;
    ctx->emit_text(ctx->render_user, &t);
}

} // namespace

int vs_tick_render_3d(GeaiHostContext* ctx) {
    const VfxShowcaseState* s = get_const_state(ctx);
    if (!s) return -1;

    const float t = static_cast<float>(s->tick) / 60.0f;
    const bool vfx_on = (s->vfx_enabled != 0u);

    // 1. Dark Obsidian Studio Atmosphere
    if (ctx->set_skybox_3d) {
        GeaiSkybox3D sky{};
        sky.enabled = 1u;
        sky.zenith_r = 0.012f; sky.zenith_g = 0.016f; sky.zenith_b = 0.032f;
        sky.horizon_r = 0.035f; sky.horizon_g = 0.044f; sky.horizon_b = 0.072f;
        sky.ground_r = 0.012f; sky.ground_g = 0.015f; sky.ground_b = 0.025f;
        sky.sun_dir_x = 0.40f; sky.sun_dir_y = 0.72f; sky.sun_dir_z = -0.56f;
        sky.sun_r = 0.90f; sky.sun_g = 0.92f; sky.sun_b = 1.0f;
        sky.sun_intensity = 0.85f;
        ctx->set_skybox_3d(ctx->render_user, &sky);
    }
    if (ctx->set_fog_3d) {
        GeaiFog3D fog{};
        fog.enabled = 1u;
        fog.start = 15.0f;
        fog.end = 42.0f;
        fog.r = 0.025f; fog.g = 0.032f; fog.b = 0.055f;
        ctx->set_fog_3d(ctx->render_user, &fog);
    }
    if (ctx->set_post_process) {
        GeaiPostProcess pp{};
        pp.enable_bloom = 1u;
        pp.bloom_threshold = 0.82f;
        pp.bloom_intensity = vfx_on ? 0.62f : 0.30f;
        pp.exposure = 1.06f;
        pp.vignette = 0.25f;
        ctx->set_post_process(ctx->render_user, &pp);
    }

    // 2. Hero 3/4 Camera framing all 4 elemental VFX stations & combat ring
    if (ctx->set_camera_3d) {
        GeaiCamera3D cam{};
        const float sway_x = std::sin(t * 0.28f) * 1.15f;
        cam.px = sway_x;
        cam.py = 6.2f;
        cam.pz = -10.8f;
        cam.tx = 0.0f;
        cam.ty = 1.1f;
        cam.tz = 0.2f;
        cam.ux = 0.0f; cam.uy = 1.0f; cam.uz = 0.0f;
        cam.fov_deg = 48.0f;
        cam.near_z = 0.2f;
        cam.far_z = 120.0f;
        ctx->set_camera_3d(ctx->render_user, &cam);
    }

    // 3. Arena Lighting (subtle studio baseline + lively VFX point lights when ON)
    emit_pt_light(ctx, 0.0f, 7.5f, -4.5f, 24.0f, 0.72f, 0.80f, 0.96f, 1.55f);
    if (vfx_on) {
        const float flicker = 0.88f + 0.16f * std::sin(t * 13.0f);
        emit_pt_light(ctx, kStationPos[0].x, 2.0f, kStationPos[0].z, 11.0f, 1.0f, 0.48f, 0.12f, 2.4f * flicker);
        emit_pt_light(ctx, kStationPos[1].x, 2.2f, kStationPos[1].z, 11.0f, 0.22f, 0.82f, 1.0f, 2.3f);
        emit_pt_light(ctx, kStationPos[2].x, 1.8f, kStationPos[2].z, 9.5f, 1.0f, 0.76f, 0.28f, 1.9f * flicker);
        if (s->blast_light_timer > 0.0f) {
            const float k = s->blast_light_timer / 0.55f;
            emit_pt_light(ctx, s->blast_x, s->blast_y + 0.4f, s->blast_z, 14.0f, 1.0f, 0.55f, 0.14f, 4.2f * k);
        }
    }

    // 4. Arena Floor & Subtle Rim Trim
    emit_pbr_mesh(ctx, GEAI_MESH_PLANE,
                  mat4_srt(18.0f, 1.0f, 14.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f),
                  0.10f, 0.12f, 0.16f, 1.0f, 0.82f, 0.12f, 0.0f);

    // Central combat ring marker (flat on XZ arena floor)
    emit_pbr_mesh(ctx, GEAI_MESH_TORUS,
                  mat4_srt(5.8f, 0.16f, 5.8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.04f, 0.0f),
                  vfx_on ? 0.14f : 0.22f,
                  vfx_on ? 0.72f : 0.26f,
                  vfx_on ? 0.95f : 0.34f,
                  1.0f, 0.42f, 0.55f, vfx_on ? 0.28f : 0.0f);

    // 4 Elemental Pedestals (color-coded tops)
    const float accent_rgb[kStationCount][3] = {
        { 1.00f, 0.42f, 0.08f }, // Fire
        { 0.16f, 0.84f, 1.00f }, // Portal
        { 1.00f, 0.74f, 0.18f }, // Sparks
        { 0.64f, 0.68f, 0.74f }  // Smoke
    };
    for (uint32_t i = 0u; i < kStationCount; ++i) {
        const Vec3& p = kStationPos[i];
        emit_pbr_mesh(ctx, GEAI_MESH_CYLINDER,
                      mat4_srt(1.85f, 0.65f, 1.85f, 0.0f, 0.0f, 0.0f, p.x, 0.325f, p.z),
                      0.18f, 0.20f, 0.26f, 1.0f, 0.62f, 0.35f, 0.0f);
        emit_pbr_mesh(ctx, GEAI_MESH_CYLINDER,
                      mat4_srt(1.42f, 0.14f, 1.42f, 0.0f, 0.0f, 0.0f, p.x, 0.70f, p.z),
                      accent_rgb[i][0], accent_rgb[i][1], accent_rgb[i][2], 1.0f,
                      0.38f, 0.20f, vfx_on ? 0.42f : 0.08f);
    }

    // 5. Player Forge-Knight
    const float bob = std::sin(s->bob_phase) * 0.06f;
    emit_pbr_mesh(ctx, GEAI_MESH_CAPSULE,
                  mat4_srt(0.85f, 0.95f, 0.85f, 0.0f, s->yaw, 0.0f, s->px, 0.85f + bob, s->pz),
                  0.22f, 0.68f, 0.96f, 1.0f, 0.35f, 0.65f, 0.18f);
    emit_pbr_mesh(ctx, GEAI_MESH_CUBE,
                  mat4_srt(0.46f, 0.16f, 0.48f, 0.0f, s->yaw, 0.0f,
                           s->px + std::sin(s->yaw) * 0.32f, 1.25f + bob, s->pz + std::cos(s->yaw) * 0.32f),
                  0.98f, 0.96f, 1.0f, 1.0f, 0.2f, 0.2f, 1.0f);

    // 6. Orbiting Target Drones
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        const Drone& d = s->drones[i];
        if (!d.alive) continue;
        emit_pbr_mesh(ctx, GEAI_MESH_SPHERE,
                      mat4_srt(0.82f, 0.82f, 0.82f, 0.0f, t * 1.8f, 0.0f, d.x, d.y, d.z),
                      0.96f, 0.26f, 0.32f, 1.0f, 0.30f, 0.60f, 0.45f);
        emit_pbr_mesh(ctx, GEAI_MESH_TORUS,
                      mat4_srt(1.05f, 0.26f, 1.05f, t * 2.1f, t * 1.4f, 0.0f, d.x, d.y, d.z),
                      1.0f, 0.58f, 0.18f, 1.0f, 0.25f, 0.72f, 0.55f);
    }

    // 7. Active Plasma Bolts
    for (uint32_t i = 0u; i < kMaxBolts; ++i) {
        const Bolt& b = s->bolts[i];
        if (!b.active) continue;
        emit_pbr_mesh(ctx, GEAI_MESH_SPHERE,
                      mat4_srt(0.38f, 0.38f, 0.38f, 0.0f, 0.0f, 0.0f, b.x, b.y, b.z),
                      0.25f, 0.96f, 1.0f, 1.0f, 0.2f, 0.1f, 1.6f);
    }

    // 8. Clear BEFORE vs AFTER HUD Banner (virtual 640x360 coordinates)
    if (vfx_on) {
        emit_hud_rect(ctx, 10.0f, 8.0f, 430.0f, 34.0f, 0.03f, 0.10f, 0.14f, 0.88f);
        emit_hud_rect(ctx, 10.0f, 8.0f, 6.0f, 34.0f, 0.20f, 0.95f, 0.62f, 1.0f);
        emit_hud_text(ctx, 24.0f, 15.0f, 1.65f, 0.32f, 1.0f, 0.72f, 1.0f,
                      "AFTER: PARTICLE LAB VFX ON");
    } else {
        emit_hud_rect(ctx, 10.0f, 8.0f, 430.0f, 34.0f, 0.12f, 0.05f, 0.06f, 0.88f);
        emit_hud_rect(ctx, 10.0f, 8.0f, 6.0f, 34.0f, 1.0f, 0.36f, 0.30f, 1.0f);
        emit_hud_text(ctx, 24.0f, 15.0f, 1.65f, 1.0f, 0.62f, 0.54f, 1.0f,
                      "BEFORE: RAW GEOMETRY (VFX OFF)");
    }

    char hud_stats[128];
    std::snprintf(hud_stats, sizeof(hud_stats), "SCORE:%u  BLASTS:%u  [V] VFX  [E] BLAST",
                  static_cast<unsigned int>(s->score),
                  static_cast<unsigned int>(s->blast_count));
    emit_hud_rect(ctx, 10.0f, 45.0f, 430.0f, 22.0f, 0.02f, 0.03f, 0.06f, 0.78f);
    emit_hud_text(ctx, 20.0f, 50.0f, 1.25f, 0.88f, 0.94f, 1.0f, 1.0f, hud_stats);

    return 0;
}

} // namespace vfx_showcase
