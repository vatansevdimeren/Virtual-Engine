// ============================================================================
// Bastion Cove 3D — World Renderer, Cameras, Ocean, Landmarks & Skinned Actors
// ============================================================================

#include "../bastion_cove_state.hpp"
#include "cove_models.hpp"

#include <cmath>

namespace bastion_cove {

namespace {

inline void emit_pbr(GeaiHostContext* ctx,
                     uint32_t mesh_id,
                     const float model_mat4[16],
                     float r, float g, float b, float a,
                     float roughness, float metallic, float emissive,
                     uint32_t albedo_tex_id,
                     float uv_scale_x, float uv_scale_y,
                     uint32_t cast_shadow,
                     uint32_t shading_mode,
                     uint32_t double_sided = 0u) noexcept {
    if (ctx == nullptr || mesh_id == 0u) return;

    if (GEAI_HOST_HAS(ctx, emit_mesh_3d_pbr_v3) && ctx->emit_mesh_3d_pbr_v3 != nullptr) {
        GeaiMesh3DMaterialExt inst{};
        inst.base.mesh_id = mesh_id;
        std::memcpy(inst.base.model_mat4, model_mat4, 16u * sizeof(float));
        inst.base.r = r;
        inst.base.g = g;
        inst.base.b = b;
        inst.base.a = a;
        inst.base.roughness = roughness;
        inst.base.metallic = metallic;
        inst.base.emissive = emissive;
        inst.base.normal_scale = 1.0f;
        inst.base.albedo_tex_id = albedo_tex_id;
        inst.base.normal_tex_id = 0u;
        inst.base.orm_tex_id = 0u;
        inst.base.emissive_tex_id = 0u;
        inst.base.cast_shadow = cast_shadow;
        inst.base.alpha_mode = (a < 0.99f) ? 2u : 0u;
        inst.base.alpha_cutoff = 0.5f;
        inst.base.double_sided = double_sided;
        inst.uv_scale_x = (uv_scale_x > 0.001f) ? uv_scale_x : 1.0f;
        inst.uv_scale_y = (uv_scale_y > 0.001f) ? uv_scale_y : 1.0f;
        inst.uv_offset_x = 0.0f;
        inst.uv_offset_y = 0.0f;
        inst.shading_mode = shading_mode;
        inst.outline_width = 0.0f;
        ctx->emit_mesh_3d_pbr_v3(ctx->render_user, &inst);
        return;
    }

    if (ctx->emit_mesh_3d_pbr_v2 != nullptr) {
        GeaiMesh3DPbrV2Instance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model_mat4, 16u * sizeof(float));
        inst.r = r;
        inst.g = g;
        inst.b = b;
        inst.a = a;
        inst.roughness = roughness;
        inst.metallic = metallic;
        inst.emissive = emissive;
        inst.normal_scale = 1.0f;
        inst.albedo_tex_id = albedo_tex_id;
        inst.cast_shadow = cast_shadow;
        inst.alpha_mode = (a < 0.99f) ? 2u : 0u;
        inst.alpha_cutoff = 0.5f;
        inst.double_sided = double_sided;
        ctx->emit_mesh_3d_pbr_v2(ctx->render_user, &inst);
        return;
    }

    if (ctx->emit_mesh_3d_pbr != nullptr) {
        GeaiMesh3DPbrInstance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model_mat4, 16u * sizeof(float));
        inst.r = r;
        inst.g = g;
        inst.b = b;
        inst.a = a;
        inst.roughness = roughness;
        inst.metallic = metallic;
        inst.emissive = emissive;
        inst.normal_scale = 1.0f;
        inst.albedo_tex_id = albedo_tex_id;
        inst.cast_shadow = cast_shadow;
        ctx->emit_mesh_3d_pbr(ctx->render_user, &inst);
        return;
    }

    if (ctx->emit_mesh_3d != nullptr) {
        GeaiMesh3DInstance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model_mat4, 16u * sizeof(float));
        inst.r = r;
        inst.g = g;
        inst.b = b;
        inst.a = a;
        inst.texture_id = albedo_tex_id;
        ctx->emit_mesh_3d(ctx->render_user, &inst);
    }
}

inline void emit_skinned(GeaiHostContext* ctx,
                         uint32_t skinned_mesh_id,
                         const float model_mat4[16],
                         const float* bone_mats,
                         uint32_t bone_count,
                         float roughness,
                         float metallic,
                         float emissive,
                         uint32_t albedo_tex_id) noexcept {
    if (ctx == nullptr || skinned_mesh_id == 0u) return;

    if (ctx->emit_mesh_3d_skinned_pbr_v2 != nullptr) {
        GeaiSkinnedMesh3DPbrV2Instance inst{};
        inst.skinned_mesh_id = skinned_mesh_id;
        std::memcpy(inst.model_mat4, model_mat4, 16u * sizeof(float));
        inst.bone_matrices_16 = bone_mats;
        inst.bone_count = bone_count;
        inst.roughness = roughness;
        inst.metallic = metallic;
        inst.emissive = emissive;
        inst.normal_scale = 1.0f;
        inst.albedo_tex_id = albedo_tex_id;
        inst.normal_tex_id = 0u;
        inst.orm_tex_id = 0u;
        inst.emissive_tex_id = 0u;
        inst.alpha_mode = 0u;
        inst.alpha_cutoff = 0.5f;
        inst.double_sided = 0u;
        ctx->emit_mesh_3d_skinned_pbr_v2(ctx->render_user, &inst);
        return;
    }

    if (ctx->emit_mesh_3d_skinned != nullptr) {
        GeaiSkinnedMesh3DInstance inst{};
        inst.skinned_mesh_id = skinned_mesh_id;
        std::memcpy(inst.model_mat4, model_mat4, 16u * sizeof(float));
        inst.bone_matrices_16 = bone_mats;
        inst.bone_count = bone_count;
        inst.roughness = roughness;
        inst.metallic = metallic;
        inst.emissive = emissive;
        inst.normal_scale = 1.0f;
        inst.albedo_tex_id = albedo_tex_id;
        ctx->emit_mesh_3d_skinned(ctx->render_user, &inst);
    }
}

inline void configure_environment(GeaiHostContext* ctx, const CoveState& st) noexcept {
    float sun_dx = 0.46f, sun_dy = 0.78f, sun_dz = 0.42f;
    float sun_r = 1.0f, sun_g = 0.95f, sun_b = 0.84f;
    float sun_intensity = 1.42f;
    float ambient = 0.34f;

    float zen_r = 0.10f, zen_g = 0.40f, zen_b = 0.84f;
    float hor_r = 0.44f, hor_g = 0.78f, hor_b = 0.92f;
    float gnd_r = 0.12f, gnd_g = 0.40f, gnd_b = 0.50f;

    float fog_r = 0.48f, fog_g = 0.78f, fog_b = 0.90f;
    float fog_start = 52.0f, fog_end = 190.0f;

    float exposure = 0.90f;
    float saturation = 1.18f;
    float contrast = 1.10f;
    float temperature = 0.04f;
    float vignette = 0.10f;
    float bloom_intensity = 0.08f;

    if (st.time_of_day == kTodSunset) {
        sun_dx = -0.78f; sun_dy = 0.28f; sun_dz = -0.56f;
        sun_r = 1.0f; sun_g = 0.64f; sun_b = 0.30f;
        sun_intensity = 2.25f;
        ambient = 0.34f;
        zen_r = 0.24f; zen_g = 0.20f; zen_b = 0.46f;
        hor_r = 0.98f; hor_g = 0.54f; hor_b = 0.28f;
        gnd_r = 0.22f; gnd_g = 0.24f; gnd_b = 0.34f;
        fog_r = 0.88f; fog_g = 0.54f; fog_b = 0.34f;
        fog_start = 38.0f; fog_end = 155.0f;
        exposure = 1.02f;
        saturation = 1.12f;
        contrast = 1.06f;
        temperature = 0.16f;
        vignette = 0.14f;
        bloom_intensity = 0.18f;
    } else if (st.time_of_day == kTodTwilight) {
        sun_dx = 0.38f; sun_dy = 0.68f; sun_dz = -0.62f;
        sun_r = 0.58f; sun_g = 0.72f; sun_b = 1.0f;
        sun_intensity = 0.95f;
        ambient = 0.22f;
        zen_r = 0.03f; zen_g = 0.07f; zen_b = 0.20f;
        hor_r = 0.12f; hor_g = 0.24f; hor_b = 0.44f;
        gnd_r = 0.03f; gnd_g = 0.08f; gnd_b = 0.16f;
        fog_r = 0.10f; fog_g = 0.20f; fog_b = 0.36f;
        fog_start = 32.0f; fog_end = 135.0f;
        exposure = 1.08f;
        saturation = 1.04f;
        contrast = 1.08f;
        temperature = -0.10f;
        vignette = 0.18f;
        bloom_intensity = 0.22f;
    }

    if (ctx->set_skybox_3d != nullptr) {
        GeaiSkybox3D sky{};
        sky.enabled = 1u;
        sky.zenith_r = zen_r;   sky.zenith_g = zen_g;   sky.zenith_b = zen_b;
        sky.horizon_r = hor_r;  sky.horizon_g = hor_g;  sky.horizon_b = hor_b;
        sky.ground_r = gnd_r;   sky.ground_g = gnd_g;   sky.ground_b = gnd_b;
        sky.sun_dir_x = sun_dx; sky.sun_dir_y = sun_dy; sky.sun_dir_z = sun_dz;
        sky.sun_r = sun_r;      sky.sun_g = sun_g;      sky.sun_b = sun_b;
        sky.sun_intensity = sun_intensity;
        ctx->set_skybox_3d(ctx->render_user, &sky);
    }

    if (GEAI_HOST_HAS(ctx, set_directional_light_3d) && ctx->set_directional_light_3d != nullptr) {
        GeaiDirectionalLight3D dl{};
        dl.dir_x = sun_dx;
        dl.dir_y = sun_dy;
        dl.dir_z = sun_dz;
        dl.r = sun_r;
        dl.g = sun_g;
        dl.b = sun_b;
        dl.intensity = sun_intensity;
        dl.ambient = ambient;
        ctx->set_directional_light_3d(ctx->render_user, &dl);
    }

    if (ctx->set_fog_3d != nullptr) {
        GeaiFog3D fog{};
        fog.enabled = 1u;
        fog.start = fog_start;
        fog.end = fog_end;
        fog.r = fog_r;
        fog.g = fog_g;
        fog.b = fog_b;
        ctx->set_fog_3d(ctx->render_user, &fog);
    }

    if (ctx->set_shadow_config_3d != nullptr) {
        GeaiShadowConfig3D scfg{};
        scfg.enabled = 1u;
        scfg.ortho_half_size = 34.0f;
        scfg.near_z = 0.5f;
        scfg.far_z = 125.0f;
        scfg.bias = 0.0024f;
        scfg.strength = (st.time_of_day == kTodTwilight) ? 0.45f : 0.68f;
        ctx->set_shadow_config_3d(ctx->render_user, &scfg);
    }

    if (ctx->set_post_process_v2 != nullptr) {
        GeaiPostProcessV2 pp{};
        pp.enable_bloom = 1u;
        pp.bloom_threshold = 0.92f;
        pp.bloom_intensity = bloom_intensity;
        pp.exposure = exposure;
        pp.vignette = vignette + st.hit_vignette * 0.25f;
        pp.ssao_strength = 0.36f;
        pp.saturation = saturation;
        pp.contrast = contrast;
        pp.temperature = temperature;
        pp.chromatic_aberration = st.hit_vignette * 0.22f;
        pp.film_grain = 0.01f;
        ctx->set_post_process_v2(ctx->render_user, &pp);
    } else if (ctx->set_post_process != nullptr) {
        GeaiPostProcess pp{};
        pp.enable_bloom = 1u;
        pp.bloom_threshold = 0.92f;
        pp.bloom_intensity = bloom_intensity;
        pp.exposure = exposure;
        pp.vignette = vignette;
        ctx->set_post_process(ctx->render_user, &pp);
    }
}

inline void update_camera(GeaiHostContext* ctx, CoveState& st) noexcept {
    // Unobstructed heroic 3/4 siege camera clamped forward of the lighthouse & watchtowers
    float target_px = clampf(st.hx + 3.8f, -6.5f, 6.5f);
    float target_py = clampf(st.hy + 4.4f, 6.4f, 10.5f);
    float target_pz = clampf(st.hz + 4.2f, -4.0f, 10.6f);
    float target_tx = st.hx * 0.35f - 2.6f;
    float target_ty = 1.2f;
    float target_tz = -11.5f;

    if (st.camera_mode == kCamTactical) {
        target_px = 16.0f;
        target_py = 19.0f;
        target_pz = 20.0f;
        target_tx = -1.0f;
        target_ty = 1.0f;
        target_tz = -6.0f;
    } else if (st.camera_mode == kCamBayVista) {
        target_px = -22.0f;
        target_py = 9.5f;
        target_pz = -14.0f;
        target_tx = 0.0f;
        target_ty = 3.5f;
        target_tz = 6.0f;
    }

    if (st.cam_init == 0u) {
        st.cam_x = target_px;
        st.cam_y = target_py;
        st.cam_z = target_pz;
        st.cam_tx = target_tx;
        st.cam_ty = target_ty;
        st.cam_tz = target_tz;
        st.cam_init = 1u;
    } else {
        const float k = 0.14f;
        st.cam_x = lerpf(st.cam_x, target_px, k);
        st.cam_y = lerpf(st.cam_y, target_py, k);
        st.cam_z = lerpf(st.cam_z, target_pz, k);
        st.cam_tx = lerpf(st.cam_tx, target_tx, k);
        st.cam_ty = lerpf(st.cam_ty, target_ty, k);
        st.cam_tz = lerpf(st.cam_tz, target_tz, k);
    }

    const float shake_x = (st.camera_shake > 0.001f)
                              ? (std::sin(st.time_sec * 57.0f) * st.camera_shake * 0.28f)
                              : 0.0f;
    const float shake_y = (st.camera_shake > 0.001f)
                              ? (std::cos(st.time_sec * 49.0f) * st.camera_shake * 0.22f)
                              : 0.0f;

    if (ctx->set_camera_3d != nullptr) {
        GeaiCamera3D cam{};
        cam.px = st.cam_x + shake_x;
        cam.py = st.cam_y + shake_y;
        cam.pz = st.cam_z;
        cam.tx = st.cam_tx;
        cam.ty = st.cam_ty;
        cam.tz = st.cam_tz;
        cam.ux = 0.0f;
        cam.uy = 1.0f;
        cam.uz = 0.0f;
        cam.fov_deg = 54.0f;
        cam.near_z = 0.35f;
        cam.far_z = 260.0f;
        ctx->set_camera_3d(ctx->render_user, &cam);
    }
}

inline void render_hero(GeaiHostContext* ctx, const CoveState& st) noexcept {
    const float hspd = std::sqrt(st.hvx * st.hvx + st.hvz * st.hvz);
    const float move_amt = clampf(hspd / kHeroSpeed, 0.0f, 1.0f);
    const float stride = std::sin(st.run_phase) * move_amt;
    const float bob = std::fabs(std::sin(st.run_phase)) * 0.07f * move_amt +
                      std::sin(st.time_sec * 2.6f) * 0.02f;
    const float recoil = clampf(st.recoil_timer * 4.5f, 0.0f, 1.0f);
    const float dash_lean = (st.dash_timer > 0.0f) ? 0.32f : 0.0f;

    // 8 animated bones matching cove_models.hpp exact pivots:
    // 0 torso, 1 head/tricorn, 2 L-upper-arm, 3 L-forearm/cutlass,
    // 4 R-upper-arm, 5 R-forearm/blunderbuss, 6 L-leg, 7 R-leg
    float bones[8][16]{};
    // 0: torso / coat / sash / baldric
    make_bone_pivot(bones[0], 0.0f, 0.90f, 0.0f, 0.08f * move_amt + dash_lean - recoil * 0.22f, stride * 0.14f, 0.0f, 0.0f, bob, 0.0f);
    // 1: head / beard / tricorn hat / plume
    make_bone_pivot(bones[1], 0.0f, 1.38f, 0.0f, -recoil * 0.10f, -stride * 0.08f, std::sin(st.time_sec * 1.9f) * 0.03f, 0.0f, bob, 0.0f);
    // 2: left upper arm / pauldron
    make_bone_pivot(bones[2], -0.30f, 1.24f, 0.0f, -stride * 0.55f + 0.08f, 0.0f, 0.06f, 0.0f, bob, 0.0f);
    // 3: left forearm / cuff / cutlass
    make_bone_pivot(bones[3], -0.33f, 1.01f, 0.02f, -stride * 0.65f + 0.16f, 0.0f, 0.08f, 0.0f, bob, 0.0f);
    // 4: right upper arm / pauldron
    make_bone_pivot(bones[4], 0.30f, 1.24f, 0.0f, -0.22f - recoil * 0.55f + stride * 0.14f, 0.0f, -0.04f, 0.0f, bob, -recoil * 0.10f);
    // 5: right forearm / blunderbuss (recoil kick)
    make_bone_pivot(bones[5], 0.33f, 1.01f, 0.04f, -0.28f - recoil * 0.72f + stride * 0.18f, 0.0f, -0.05f, 0.0f, bob, -recoil * 0.18f);
    // 6: left leg / boot
    make_bone_pivot(bones[6], -0.13f, 0.72f, 0.0f, stride * 0.72f, 0.0f, 0.0f, 0.0f, bob * 0.3f, 0.0f);
    // 7: right leg / boot
    make_bone_pivot(bones[7], 0.13f, 0.72f, 0.0f, -stride * 0.72f, 0.0f, 0.0f, 0.0f, bob * 0.3f, 0.0f);

    float model[16]{};
    const float feet_y = st.hy - kHeroHalfHeight - kHeroRadius;
    make_trs_yaw(model, st.hx, feet_y, st.hz, st.hyaw, 1.08f, 1.08f, 1.08f);

    if (st.mesh_hero_skinned != 0u &&
        (ctx->emit_mesh_3d_skinned_pbr_v2 != nullptr || ctx->emit_mesh_3d_skinned != nullptr)) {
        emit_skinned(ctx, st.mesh_hero_skinned, model, &bones[0][0], 8u, 0.56f, 0.18f, 0.0f, 0u);
    } else if (st.mesh_brass_cannon != 0u) {
        // Non-primitive static silhouette fallback if skinned callback is unavailable
        float cannon_m[16]{};
        make_trs_yaw(cannon_m, st.hx, feet_y + 0.35f, st.hz, st.hyaw, 0.95f, 0.95f, 0.95f);
        emit_pbr(ctx, st.mesh_brass_cannon, cannon_m, 1.0f, 1.0f, 1.0f, 1.0f, 0.38f, 0.72f, 0.0f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
    }
}

inline void render_raiders(GeaiHostContext* ctx, const CoveState& st) noexcept {
    const bool has_skinned_cb = (ctx->emit_mesh_3d_skinned_pbr_v2 != nullptr || ctx->emit_mesh_3d_skinned != nullptr);

    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        const Raider3D& r = st.raiders[i];
        if (!r.active) continue;

        const float scale = (r.kind == kRaiderBrute) ? 1.28f : ((r.kind == kRaiderSapper) ? 0.94f : 1.0f);
        const float swing = std::sin(r.anim_phase);
        const float shamble_bob = std::fabs(swing) * 0.06f;
        const float attack_chop = (r.attack_cd > 0.65f) ? -1.15f : (-0.35f + std::sin(r.anim_phase * 2.0f) * 0.25f);

        // 6 animated bones matching cove_models.hpp exact pivots:
        // 0 pelvis/torso, 1 skull/bandana, 2 L-arm/hook, 3 R-arm/cutlass, 4 L-leg, 5 R-leg
        float bones[6][16]{};
        make_bone_pivot(bones[0], 0.0f, 0.85f, 0.0f, 0.12f, swing * 0.14f, std::sin(r.anim_phase * 0.5f) * 0.05f, 0.0f, shamble_bob, 0.0f);
        make_bone_pivot(bones[1], 0.0f, 1.32f, 0.0f, -0.06f, -swing * 0.12f, std::sin(r.anim_phase * 1.4f) * 0.08f, 0.0f, shamble_bob, 0.0f);
        make_bone_pivot(bones[2], -0.27f, 1.22f, 0.0f, -0.58f + swing * 0.32f, 0.0f, 0.08f, 0.0f, shamble_bob, 0.0f);
        make_bone_pivot(bones[3], 0.27f, 1.22f, 0.0f, attack_chop, 0.0f, -0.10f, 0.0f, shamble_bob, 0.0f);
        make_bone_pivot(bones[4], -0.12f, 0.72f, 0.0f, swing * 0.58f, 0.0f, 0.0f, 0.0f, shamble_bob * 0.25f, 0.0f);
        make_bone_pivot(bones[5], 0.12f, 0.72f, 0.0f, -swing * 0.58f, 0.0f, 0.0f, 0.0f, shamble_bob * 0.25f, 0.0f);

        float model[16]{};
        make_trs_yaw(model, r.x, r.y, r.z, r.yaw, scale, scale, scale);

        const float emissive = clampf(r.hit_flash * 1.45f, 0.0f, 1.8f);
        if (st.mesh_raider_skinned != 0u && has_skinned_cb) {
            emit_skinned(ctx, st.mesh_raider_skinned, model, &bones[0][0], 6u, 0.68f, 0.12f, emissive, 0u);
        } else if (st.mesh_powder_keg != 0u) {
            // Non-primitive fallback if skinned callback is unavailable
            const float tint_r = (r.kind == kRaiderBrute) ? 0.92f : 0.85f;
            const float tint_g = (r.kind == kRaiderSapper) ? 0.45f : 0.82f;
            const float tint_b = 0.72f;
            emit_pbr(ctx, st.mesh_powder_keg, model, tint_r, tint_g, tint_b, 1.0f, 0.68f, 0.10f, emissive, st.tex_keg_wood, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
        }
    }
}

inline void render_landmarks_and_props(GeaiHostContext* ctx, const CoveState& st) noexcept {
    float m[16]{};
    const float t = st.time_sec;

    // 1. Island Terrain & Fortress Stone Courtyard (cove_models.hpp already bakes world-scale UVs)
    make_trs_yaw(m, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_island_terrain, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.88f, 0.02f, 0.0f, st.tex_sand, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
    emit_pbr(ctx, st.mesh_fortress_courtyard, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.82f, 0.06f, 0.0f, st.tex_cobble, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);

    // 2. Bastion Lighthouse Keep + Rotating Lantern Room (socket at local y = 8.42f)
    make_trs_yaw(m, kLighthouseX, kLighthouseY, kLighthouseZ, 0.0f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_lighthouse, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.78f, 0.05f, 0.0f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);

    const float lantern_emissive = (st.time_of_day == kTodTwilight) ? 1.85f : ((st.time_of_day == kTodSunset) ? 1.15f : 0.72f);
    make_trs_yaw(m, kLighthouseX, kLighthouseY + 8.42f, kLighthouseZ, st.beacon_angle - 0.42f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_lighthouse_lantern, m, 1.0f, 0.94f, 0.74f, 1.0f, 0.25f, 0.35f, lantern_emissive, 0u, 1.0f, 1.0f, 0u, GEAI_SHADING_PBR);

    // 3. Flanking Fortress Watchtowers
    make_trs_yaw(m, -9.0f, kCourtyardY, 13.2f, 0.12f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_watchtower, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.80f, 0.05f, 0.0f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
    make_trs_yaw(m, 9.0f, kCourtyardY, 13.2f, -0.12f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_watchtower, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.80f, 0.05f, 0.0f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);

    // 4. Wooden Pier extending into turquoise bay
    make_trs_yaw(m, 0.0f, 0.0f, -18.75f, 0.0f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_wooden_pier, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.78f, 0.04f, 0.0f, st.tex_wood_plank, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);

    // 5. Anchored Pirate Galleon Ship gently bobbing & pitching on waves (broadside toward cove!)
    const float ship_bob = std::sin(t * 1.4f) * 0.18f;
    const float ship_pitch = std::sin(t * 1.15f) * 0.032f;
    const float ship_roll = std::cos(t * 0.90f) * 0.042f;
    make_trs(m, -12.5f, kWaterY + 0.15f + ship_bob, -22.5f, ship_pitch, kPi * 0.42f, ship_roll, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_galleon_ship, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.70f, 0.08f, 0.0f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR, 1u);

    // 6. Flanking Fortress Brass Cannons facing the cove
    make_trs_yaw(m, -6.0f, kCourtyardY, 7.6f, kPi + 0.14f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_brass_cannon, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.36f, 0.76f, 0.0f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
    make_trs_yaw(m, 6.0f, kCourtyardY, 7.6f, kPi - 0.14f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_brass_cannon, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.36f, 0.76f, 0.0f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);

    // 7. Twin Fortress Braziers flanking ramp top
    const float brazier_pulse = 0.55f + std::sin(t * 7.5f) * 0.14f;
    make_trs_yaw(m, -4.6f, kCourtyardY, 5.8f, 0.0f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_brazier, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.52f, 0.58f, brazier_pulse, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
    make_trs_yaw(m, 4.6f, kCourtyardY, 5.8f, 0.0f, 1.0f, 1.0f, 1.0f);
    emit_pbr(ctx, st.mesh_brazier, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.52f, 0.58f, brazier_pulse, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);

    // 8. Six Swaying Palm Trees framing beach coves & courtyard corners
    struct PalmPlacement {
        float x, y, z, yaw, scale, phase;
    };
    static constexpr PalmPlacement kPalms[6] = {
        { -12.8f, kBeachY,      -2.5f, 0.45f, 1.08f, 0.0f },
        {  12.6f, kBeachY,      -2.8f, 2.10f, 0.98f, 1.2f },
        { -13.2f, kBeachY,     -10.8f, 1.30f, 1.15f, 2.4f },
        {  13.0f, kBeachY,     -11.2f, 3.85f, 1.02f, 3.5f },
        { -10.2f, kCourtyardY,   8.8f, 0.95f, 0.90f, 4.7f },
        {  10.2f, kCourtyardY,   8.8f, 4.60f, 0.94f, 5.8f },
    };
    for (uint32_t i = 0u; i < 6u; ++i) {
        const PalmPlacement& p = kPalms[i];
        const float sway_x = std::sin(t * 1.65f + p.phase) * 0.038f;
        const float sway_z = std::cos(t * 1.25f + p.phase * 1.3f) * 0.032f;
        make_trs(m, p.x, p.y, p.z, sway_x, p.yaw, sway_z, p.scale, p.scale, p.scale);
        emit_pbr(ctx, st.mesh_palm_tree, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.72f, 0.04f, 0.0f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR, 1u);
    }

    // 9. Coastal Sea-Stack Rock Clusters poking out of turquoise ocean
    struct RockPlacement {
        float x, y, z, yaw, sx, sy, sz;
    };
    static constexpr RockPlacement kRocks[5] = {
        { -23.0f, kWaterY - 0.15f, -12.0f, 0.4f, 1.50f, 1.35f, 1.40f },
        {  22.5f, kWaterY - 0.15f, -14.5f, 1.9f, 1.65f, 1.45f, 1.50f },
        { -26.0f, kWaterY - 0.15f, -31.0f, 3.2f, 2.00f, 1.85f, 1.70f },
        {  18.5f, kWaterY - 0.15f, -34.0f, 4.7f, 1.75f, 1.55f, 1.60f },
        {  15.5f, kWaterY - 0.15f,  14.0f, 2.5f, 1.40f, 1.30f, 1.40f },
    };
    for (uint32_t i = 0u; i < 5u; ++i) {
        const RockPlacement& rk = kRocks[i];
        make_trs_yaw(m, rk.x, rk.y, rk.z, rk.yaw, rk.sx, rk.sy, rk.sz);
        emit_pbr(ctx, st.mesh_rock_cluster, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.88f, 0.03f, 0.0f, st.tex_stone_wall, 1.5f, 1.5f, 1u, GEAI_SHADING_PBR);
    }

    // 10. Drifting Caribbean Sky Clouds (Unlit, shadowless)
    float cr = 0.99f, cg = 0.98f, cb = 0.96f;
    if (st.time_of_day == kTodSunset) {
        cr = 1.0f; cg = 0.80f; cb = 0.64f;
    } else if (st.time_of_day == kTodTwilight) {
        cr = 0.30f; cg = 0.40f; cb = 0.58f;
    }
    struct CloudPlacement {
        float base_x, y, z, speed, sx, sy, sz;
    };
    static constexpr CloudPlacement kClouds[5] = {
        { -34.0f, 26.0f, -52.0f, 0.85f, 2.4f, 1.4f, 1.8f },
        {  -6.0f, 30.0f, -64.0f, 0.65f, 3.0f, 1.6f, 2.1f },
        {  28.0f, 24.5f, -46.0f, 0.95f, 2.2f, 1.3f, 1.7f },
        { -48.0f, 28.0f, -34.0f, 0.72f, 2.6f, 1.5f, 1.9f },
        {  18.0f, 32.0f, -72.0f, 0.58f, 3.4f, 1.8f, 2.3f },
    };
    for (uint32_t i = 0u; i < 5u; ++i) {
        const CloudPlacement& cl = kClouds[i];
        float cx = cl.base_x + std::fmod(t * cl.speed + 60.0f, 120.0f) - 60.0f;
        if (cx > 60.0f) cx -= 120.0f;
        make_trs_yaw(m, cx, cl.y, cl.z, static_cast<float>(i) * 0.7f, cl.sx, cl.sy, cl.sz);
        emit_pbr(ctx, st.mesh_cloud, m, cr, cg, cb, 0.96f, 1.0f, 0.0f, 0.0f, 0u, 1.0f, 1.0f, 0u, GEAI_SHADING_UNLIT);
    }

    // 11. Destructible Physics Props (real quaternion orientation!)
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        const DestructProp3D& p = st.props[i];
        if (!p.active) continue;
        make_trs_quat(m, p.x, p.y, p.z, p.qx, p.qy, p.qz, p.qw, 1.0f, 1.0f, 1.0f);
        const float flash_em = clampf(p.hit_flash * 1.1f, 0.0f, 1.6f);
        switch (p.kind) {
        case kPropPowderKeg:
            emit_pbr(ctx, st.mesh_powder_keg, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.66f, 0.14f, flash_em, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
            break;
        case kPropMerlon:
            emit_pbr(ctx, st.mesh_stone_merlon, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.84f, 0.05f, flash_em, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
            break;
        case kPropChest:
            emit_pbr(ctx, st.mesh_treasure_chest, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.48f, 0.35f, flash_em + 0.08f, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
            break;
        default: // kPropCrate
            emit_pbr(ctx, st.mesh_crate, m, 1.0f, 1.0f, 1.0f, 1.0f, 0.78f, 0.06f, flash_em, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
            break;
        }
    }

    // 12. Cannonball & Mortar Projectiles (sculpted mesh, zero raw spheres!)
    for (uint32_t i = 0u; i < kMaxProjectiles; ++i) {
        const Projectile3D& pr = st.projectiles[i];
        if (!pr.active) continue;
        const float sc = pr.is_mortar ? 1.48f : 1.0f;
        make_trs_yaw(m, pr.x, pr.y, pr.z, t * 5.0f + static_cast<float>(i), sc, sc, sc);
        const float em = pr.is_mortar ? 0.95f : 0.12f;
        emit_pbr(ctx, st.mesh_cannonball, m, 1.0f, pr.is_mortar ? 0.65f : 1.0f, pr.is_mortar ? 0.30f : 1.0f, 1.0f, 0.32f, 0.85f, em, 0u, 1.0f, 1.0f, 1u, GEAI_SHADING_PBR);
    }
}

inline void render_decals_and_particles(GeaiHostContext* ctx, const CoveState& st) noexcept {
    // Scorch Decals
    if (ctx->emit_decal_3d != nullptr) {
        for (uint32_t i = 0u; i < kMaxDecals; ++i) {
            const ScorchDecal3D& d = st.decals[i];
            if (!d.active || d.size <= 0.01f || d.alpha <= 0.01f) continue;
            GeaiDecal3D dec{};
            dec.x = d.x;
            dec.y = d.y;
            dec.z = d.z;
            dec.width = d.size;
            dec.depth = d.size;
            dec.rotation_y = d.rot_y;
            dec.r = 1.0f;
            dec.g = 1.0f;
            dec.b = 1.0f;
            dec.a = clampf(d.alpha, 0.0f, 1.0f);
            dec.texture_id = st.tex_scorch_decal;
            ctx->emit_decal_3d(ctx->render_user, &dec);
        }
    }

    // Spinning Textured Particles
    const bool use_ex = GEAI_HOST_HAS(ctx, emit_billboard_3d_ex) && (ctx->emit_billboard_3d_ex != nullptr);
    const bool use_std = (ctx->emit_billboard_3d != nullptr);
    if (!use_ex && !use_std) return;

    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        const Particle3D& p = st.particles[i];
        if (!p.active || p.size <= 0.01f || p.max_life <= 0.001f) continue;
        const float life_t = clampf(p.life / p.max_life, 0.0f, 1.0f);

        uint32_t tex = st.tex_particle_smoke;
        uint32_t blend = GEAI_BLEND_ALPHA;
        float emissive = 0.0f;
        float alpha = life_t;

        switch (p.kind) {
        case kPartFire:
            tex = st.tex_particle_smoke;
            blend = GEAI_BLEND_ADDITIVE;
            emissive = 1.95f;
            alpha = life_t * 0.92f;
            break;
        case kPartSpark:
            tex = st.tex_particle_spark;
            blend = GEAI_BLEND_ADDITIVE;
            emissive = 2.40f;
            alpha = life_t;
            break;
        case kPartSmoke:
            tex = st.tex_particle_smoke;
            blend = GEAI_BLEND_ALPHA;
            emissive = 0.0f;
            alpha = life_t * 0.72f;
            break;
        case kPartSplash:
            tex = st.tex_particle_smoke;
            blend = GEAI_BLEND_ALPHA;
            emissive = 0.10f;
            alpha = life_t * 0.78f;
            break;
        case kPartGold:
            tex = st.tex_particle_spark;
            blend = GEAI_BLEND_ALPHA;
            emissive = 0.85f;
            alpha = life_t;
            break;
        default: // Wood, Stone, Bone
            tex = st.tex_particle_spark;
            blend = GEAI_BLEND_ALPHA;
            emissive = 0.0f;
            alpha = clampf(life_t * 1.4f, 0.0f, 1.0f);
            break;
        }

        if (use_ex) {
            GeaiBillboard3DEx bb{};
            bb.x = p.x;
            bb.y = p.y;
            bb.z = p.z;
            bb.size = p.size;
            bb.r = p.r;
            bb.g = p.g;
            bb.b = p.b;
            bb.a = alpha;
            bb.emissive = emissive;
            bb.texture_id = tex;
            bb.blend_mode = blend;
            bb.rotation = p.rot;
            bb.u0 = 0.0f;
            bb.v0 = 0.0f;
            bb.u1 = 1.0f;
            bb.v1 = 1.0f;
            ctx->emit_billboard_3d_ex(ctx->render_user, &bb);
        } else {
            GeaiBillboard3D bb{};
            bb.x = p.x;
            bb.y = p.y;
            bb.z = p.z;
            bb.size = p.size;
            bb.r = p.r;
            bb.g = p.g;
            bb.b = p.b;
            bb.a = alpha;
            bb.emissive = emissive;
            bb.texture_id = tex;
            bb.blend_mode = blend;
            ctx->emit_billboard_3d(ctx->render_user, &bb);
        }
    }
}

inline void report_semantic_entities(GeaiHostContext* ctx, const CoveState& st) noexcept {
    if (ctx->report_entity_meta == nullptr) return;

    GeaiEntityMeta hero{};
    hero.entity_id = 1u;
    hero.name = "CorsairCaptain";
    hero.tag = "player";
    hero.x = st.hx;
    hero.y = st.hy;
    hero.z = st.hz;
    hero.radius = kHeroRadius;
    hero.health = st.hp;
    hero.flags = 1u;
    ctx->report_entity_meta(ctx->render_user, &hero);

    GeaiEntityMeta lighthouse{};
    lighthouse.entity_id = 2u;
    lighthouse.name = "BastionLighthouse";
    lighthouse.tag = "objective";
    lighthouse.x = kLighthouseX;
    lighthouse.y = kLighthouseY + 4.5f;
    lighthouse.z = kLighthouseZ;
    lighthouse.radius = 2.6f;
    lighthouse.health = st.lighthouse_hp;
    lighthouse.flags = 2u;
    ctx->report_entity_meta(ctx->render_user, &lighthouse);

    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        const Raider3D& r = st.raiders[i];
        if (!r.active) continue;
        GeaiEntityMeta em{};
        em.entity_id = 100u + i;
        em.name = (r.kind == kRaiderBrute) ? "SkeletonBrute" :
                  (r.kind == kRaiderSapper) ? "PowderSapper" : "SkeletonDeckhand";
        em.tag = "enemy";
        em.x = r.x;
        em.y = r.y;
        em.z = r.z;
        em.radius = (r.kind == kRaiderBrute) ? 0.65f : 0.45f;
        em.health = r.hp;
        em.flags = static_cast<uint32_t>(r.kind);
        ctx->report_entity_meta(ctx->render_user, &em);
    }
}

} // namespace

int bc_tick_world_render(GeaiHostContext* ctx) {
    CoveState* st = get_state(ctx);
    if (st == nullptr) return -1;

    ensure_cove_assets_built(ctx, *st);

    update_camera(ctx, *st);
    configure_environment(ctx, *st);

    // Animated Turquoise Caribbean Gerstner Ocean
    if (ctx->emit_water_3d != nullptr) {
        GeaiWaterPlane3D water{};
        water.cx = 0.0f;
        water.cy = kWaterY;
        water.cz = -6.0f;
        water.width = 180.0f;
        water.depth = 180.0f;
        water.wave_amp = 0.28f;
        water.wave_freq = 0.55f;
        if (st->time_of_day == kTodTwilight) {
            water.shallow_r = 0.05f; water.shallow_g = 0.30f; water.shallow_b = 0.42f;
            water.deep_r = 0.01f;    water.deep_g = 0.09f;    water.deep_b = 0.22f;
        } else if (st->time_of_day == kTodSunset) {
            water.shallow_r = 0.16f; water.shallow_g = 0.56f; water.shallow_b = 0.58f;
            water.deep_r = 0.05f;    water.deep_g = 0.18f;    water.deep_b = 0.36f;
        } else {
            water.shallow_r = 0.14f; water.shallow_g = 0.72f; water.shallow_b = 0.74f;
            water.deep_r = 0.04f;    water.deep_g = 0.26f;    water.deep_b = 0.46f;
        }
        water.alpha = 0.88f;
        ctx->emit_water_3d(ctx->render_user, &water);
    }

    render_landmarks_and_props(ctx, *st);
    render_hero(ctx, *st);
    render_raiders(ctx, *st);
    render_decals_and_particles(ctx, *st);
    report_semantic_entities(ctx, *st);

    return 0;
}

} // namespace bastion_cove
