#include "../aegis_bastion_state.hpp"

#include <cmath>

namespace aegis_bastion {

int ab_tick_world_render(GeaiHostContext* ctx) {
    AegisState* st = get_state(ctx);
    if (st == nullptr) return 1;

    // 1. Compute dynamic third-person or elevated tactical camera
    const float shake_x = (st->camera_shake > 0.0f) ? (std::sin(st->time_sec * 57.0f) * st->camera_shake * 0.25f) : 0.0f;
    const float shake_y = (st->camera_shake > 0.0f) ? (std::cos(st->time_sec * 49.0f) * st->camera_shake * 0.20f) : 0.0f;

    if (st->third_person) {
        const float fx = std::sin(st->pyaw);
        const float fz = std::cos(st->pyaw);
        st->cam_x = st->px - fx * 9.5f + shake_x;
        st->cam_y = st->py + 5.8f + shake_y;
        st->cam_z = st->pz - fz * 9.5f;
        st->cam_tx = st->px + fx * 6.0f;
        st->cam_ty = st->py + 1.0f;
        st->cam_tz = st->pz + fz * 6.0f;
    } else {
        st->cam_x = st->px + shake_x;
        st->cam_y = st->py + 0.65f + shake_y;
        st->cam_z = st->pz;
        st->cam_tx = st->cam_x + std::sin(st->pyaw) * std::cos(st->ppitch) * 10.0f;
        st->cam_ty = st->cam_y + std::sin(st->ppitch) * 10.0f;
        st->cam_tz = st->cam_z + std::cos(st->pyaw) * std::cos(st->ppitch) * 10.0f;
    }

    if (ctx->set_camera_3d != nullptr) {
        GeaiCamera3D cam{};
        cam.px = st->cam_x; cam.py = st->cam_y; cam.pz = st->cam_z;
        cam.tx = st->cam_tx; cam.ty = st->cam_ty; cam.tz = st->cam_tz;
        cam.ux = 0.0f; cam.uy = 1.0f; cam.uz = 0.0f;
        cam.fov_deg = 64.0f;
        cam.near_z = 0.25f;
        cam.far_z = 220.0f;
        ctx->set_camera_3d(ctx->render_user, &cam);
    }

    // 2. Skybox, Fog, PCF Shadows & Post-FX v2 (HDR Bloom + SSAO + CAS default)
    if (GEAI_HOST_HAS(ctx, set_skybox_3d) && ctx->set_skybox_3d != nullptr) {
        GeaiSkybox3D sky{};
        sky.enabled = 1u;
        sky.zenith_r = 0.09f; sky.zenith_g = 0.22f; sky.zenith_b = 0.48f;
        sky.horizon_r = 0.72f; sky.horizon_g = 0.66f; sky.horizon_b = 0.62f;
        sky.ground_r = 0.14f; sky.ground_g = 0.18f; sky.ground_b = 0.24f;
        sky.sun_dir_x = 0.52f; sky.sun_dir_y = 0.62f; sky.sun_dir_z = -0.58f;
        sky.sun_r = 1.0f; sky.sun_g = 0.88f; sky.sun_b = 0.68f;
        sky.sun_intensity = 2.6f;
        ctx->set_skybox_3d(ctx->render_user, &sky);
    }
    if (GEAI_HOST_HAS(ctx, set_fog_3d) && ctx->set_fog_3d != nullptr) {
        GeaiFog3D fog{};
        fog.enabled = 1u;
        fog.start = 28.0f;
        fog.end = 135.0f;
        fog.r = 0.42f; fog.g = 0.48f; fog.b = 0.56f;
        ctx->set_fog_3d(ctx->render_user, &fog);
    }
    if (GEAI_HOST_HAS(ctx, set_shadow_config_3d) && ctx->set_shadow_config_3d != nullptr) {
        GeaiShadowConfig3D scfg{};
        scfg.enabled = 1u;
        scfg.ortho_half_size = 28.0f;
        scfg.near_z = 0.5f;
        scfg.far_z = 95.0f;
        scfg.bias = 0.0028f;
        scfg.strength = 0.72f;
        ctx->set_shadow_config_3d(ctx->render_user, &scfg);
    }
    if (GEAI_HOST_HAS(ctx, set_post_process_v2) && ctx->set_post_process_v2 != nullptr) {
        GeaiPostProcessV2 pp{};
        pp.enable_bloom = 1u;
        pp.bloom_threshold = 0.78f;
        pp.bloom_intensity = 0.68f;
        pp.exposure = 1.18f;
        pp.vignette = 0.22f;
        pp.ssao_strength = 0.42f;
        pp.saturation = 1.12f;
        pp.contrast = 1.06f;
        pp.temperature = 0.06f;
        pp.chromatic_aberration = st->damage_flash * 0.6f;
        pp.film_grain = 0.02f;
        ctx->set_post_process_v2(ctx->render_user, &pp);
    }

    // 3. Surrounding animated Gerstner ocean water
    if (GEAI_HOST_HAS(ctx, emit_water_3d) && ctx->emit_water_3d != nullptr) {
        GeaiWaterPlane3D water{};
        water.cx = 0.0f; water.cy = kWaterLevel; water.cz = 0.0f;
        water.width = 180.0f; water.depth = 180.0f;
        water.wave_amp = 0.34f; water.wave_freq = 0.38f;
        water.shallow_r = 0.08f; water.shallow_g = 0.52f; water.shallow_b = 0.68f;
        water.deep_r = 0.02f; water.deep_g = 0.14f; water.deep_b = 0.28f;
        water.alpha = 0.90f;
        ctx->emit_water_3d(ctx->render_user, &water);
    }

    // 4. Citadel Deck, Walls, Dais & Pillars (PBR v2)
    float m[16]{};
    // Main concrete/steel citadel deck
    make_trs(m, 0.0f, -1.0f, 0.0f, 0.0f, kArenaHalf * 2.0f, 2.0f, kArenaHalf * 2.0f);
    emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.26f, 0.30f, 0.35f, 1.0f, 0.72f, 0.22f, 0.0f, 0u);

    // Subtle glowing tactical floor trim grid
    make_trs(m, 0.0f, 0.015f, 0.0f, 0.0f, 0.28f, 0.04f, kArenaHalf * 1.92f);
    emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.12f, 0.80f, 0.95f, 1.0f, 0.3f, 0.4f, 0.9f, 0u);
    make_trs(m, 0.0f, 0.015f, 0.0f, 0.0f, kArenaHalf * 1.92f, 0.04f, 0.28f);
    emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.12f, 0.80f, 0.95f, 1.0f, 0.3f, 0.4f, 0.9f, 0u);

    // Perimeter battlements
    const float wlen = kArenaHalf * 2.0f + 1.4f;
    make_trs(m, 0.0f, 0.9f, -kArenaHalf, 0.0f, wlen, 1.8f, 1.4f);
    emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.34f, 0.38f, 0.43f, 1.0f, 0.65f, 0.35f, 0.0f, 1u);
    make_trs(m, 0.0f, 0.9f,  kArenaHalf, 0.0f, wlen, 1.8f, 1.4f);
    emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.34f, 0.38f, 0.43f, 1.0f, 0.65f, 0.35f, 0.0f, 1u);
    make_trs(m, -kArenaHalf, 0.9f, 0.0f, 0.0f, 1.4f, 1.8f, wlen);
    emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.34f, 0.38f, 0.43f, 1.0f, 0.65f, 0.35f, 0.0f, 1u);
    make_trs(m,  kArenaHalf, 0.9f, 0.0f, 0.0f, 1.4f, 1.8f, wlen);
    emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.34f, 0.38f, 0.43f, 1.0f, 0.65f, 0.35f, 0.0f, 1u);

    // Central Bastion Core Dais + Rotating Energy Spire
    make_trs(m, 0.0f, 0.35f, 0.0f, 0.0f, 7.2f, 0.7f, 7.2f);
    emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.22f, 0.26f, 0.32f, 1.0f, 0.45f, 0.65f, 0.0f, 1u);
    make_trs(m, 0.0f, 3.2f, 0.0f, st->turret_angle, 1.35f, 1.35f, 1.35f);
    emit_pbr(ctx, GEAI_MESH_SPHERE, m, 0.18f, 0.90f, 1.0f, 1.0f, 0.18f, 0.85f, 2.2f, 0u);
    make_trs(m, 0.0f, 5.2f, 0.0f, 0.0f, 0.65f, 3.4f, 0.65f);
    emit_pbr(ctx, GEAI_MESH_CYLINDER, m, 0.38f, 0.44f, 0.52f, 1.0f, 0.35f, 0.85f, 0.0f, 1u);

    // Eight architectural pillars with glowing cap bands
    for (uint32_t i = 0u; i < kArenaPillars; ++i) {
        const PillarDef& p = kPillars[i];
        make_trs(m, p.x, p.height * 0.5f, p.z, 0.0f, p.half_w * 2.0f, p.height, p.half_w * 2.0f);
        emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.36f, 0.40f, 0.46f, 1.0f, 0.58f, 0.38f, 0.0f, 1u);
        make_trs(m, p.x, p.height - 0.35f, p.z, 0.0f, p.half_w * 2.15f, 0.32f, p.half_w * 2.15f);
        emit_pbr(ctx, GEAI_MESH_CUBE, m, 1.0f, 0.55f, 0.15f, 1.0f, 0.28f, 0.55f, 1.5f, 0u);
    }

    // 4 Corner amber beacon towers
    const float corners[4][2] = {{-16.0f, -16.0f}, {16.0f, -16.0f}, {-16.0f, 16.0f}, {16.0f, 16.0f}};
    for (int c = 0; c < 4; ++c) {
        make_trs(m, corners[c][0], 1.8f, corners[c][1], 0.0f, 0.9f, 3.6f, 0.9f);
        emit_pbr(ctx, GEAI_MESH_CYLINDER, m, 0.28f, 0.31f, 0.36f, 1.0f, 0.4f, 0.7f, 0.0f, 1u);
        make_trs(m, corners[c][0], 3.9f, corners[c][1], 0.0f, 0.85f, 0.85f, 0.85f);
        emit_pbr(ctx, GEAI_MESH_SPHERE, m, 1.0f, 0.60f, 0.20f, 1.0f, 0.2f, 0.2f, 2.4f, 0u);
    }

    // 5. Dynamic Physics Crates & Volatile Fuel Barrels
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        const DynamicProp& pr = st->props[i];
        if (!pr.active) continue;
        const float s = pr.half_ext * 2.0f;
        make_trs(m, pr.x, pr.y, pr.z, 0.0f, s, s, s);
        if (pr.kind == 1u) {
            emit_pbr(ctx, GEAI_MESH_CYLINDER, m,
                     0.88f + pr.flash * 0.12f, 0.20f + pr.flash * 0.6f, 0.12f, 1.0f,
                     0.38f, 0.55f, pr.flash * 1.4f, 1u);
        } else {
            emit_pbr(ctx, GEAI_MESH_CUBE, m,
                     0.58f + pr.flash * 0.3f, 0.46f + pr.flash * 0.3f, 0.30f, 1.0f,
                     0.72f, 0.15f, 0.0f, 1u);
        }
    }

    // 6. Active Plasma Grenades
    for (uint32_t i = 0u; i < kMaxGrenades; ++i) {
        const Grenade& g = st->grenades[i];
        if (!g.active) continue;
        make_trs(m, g.x, g.y, g.z, 0.0f, 0.48f, 0.48f, 0.48f);
        emit_pbr(ctx, GEAI_MESH_SPHERE, m, 0.2f, 0.95f, 1.0f, 1.0f, 0.15f, 0.9f, 2.8f, 0u);
        if (GEAI_HOST_HAS(ctx, emit_sphere_wire_3d) && ctx->emit_sphere_wire_3d != nullptr) {
            ctx->emit_sphere_wire_3d(ctx->render_user, g.x, g.y, g.z, 0.7f, 0.2f, 0.95f, 1.0f);
        }
    }

    // 7. Player Avatar (visible in third-person mode)
    if (st->third_person) {
        make_trs(m, st->px, st->py, st->pz, st->pyaw, 1.05f, 1.85f, 0.85f);
        emit_pbr(ctx, GEAI_MESH_CYLINDER, m, 0.22f, 0.68f, 0.95f, 1.0f, 0.32f, 0.72f, 0.15f, 1u);
        make_trs(m, st->px, st->py + 1.05f, st->pz, st->pyaw, 0.68f, 0.68f, 0.68f);
        emit_pbr(ctx, GEAI_MESH_SPHERE, m, 0.88f, 0.92f, 0.96f, 1.0f, 0.25f, 0.80f, 0.25f, 1u);
    }

    // 8. Multi-Archetype Enemies
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        const Enemy& e = st->enemies[i];
        if (!e.active) continue;
        const float f = e.hit_flash;
        if (e.archetype == kArchetypeScout) {
            make_trs(m, e.x, e.y, e.z, e.yaw, 1.2f, 0.75f, 1.2f);
            emit_pbr(ctx, GEAI_MESH_SPHERE, m, 0.95f, 0.68f + f * 0.3f, 0.18f + f * 0.6f, 1.0f, 0.25f, 0.82f, 0.8f + f * 1.5f, 1u);
        } else if (e.archetype == kArchetypeHeavy) {
            make_trs(m, e.x, e.y, e.z, e.yaw, 1.9f, 2.3f, 1.7f);
            emit_pbr(ctx, GEAI_MESH_CUBE, m, 0.82f + f * 0.18f, 0.16f + f * 0.6f, 0.20f + f * 0.5f, 1.0f, 0.36f, 0.78f, 0.35f + f * 1.2f, 1u);
            make_trs(m, e.x, e.y + 1.1f, e.z, e.yaw, 1.05f, 0.35f, 1.05f);
            emit_pbr(ctx, GEAI_MESH_CUBE, m, 1.0f, 0.30f, 0.15f, 1.0f, 0.2f, 0.6f, 2.0f, 0u);
        } else {
            make_trs(m, e.x, e.y, e.z, e.yaw, 1.1f, 1.85f, 1.1f);
            emit_pbr(ctx, GEAI_MESH_CYLINDER, m, 0.75f + f * 0.25f, 0.22f + f * 0.6f, 0.65f + f * 0.3f, 1.0f, 0.40f, 0.62f, 0.25f + f * 1.0f, 1u);
        }
    }

    return 0;
}

} // namespace aegis_bastion
