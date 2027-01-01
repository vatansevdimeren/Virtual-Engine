#include "solaris_citadel_state.hpp"
#include "citadel_models.hpp"

namespace solaris {

namespace {

struct SkyKey {
    float hour;
    float zenith[3];
    float horizon[3];
    float ground[3];
    float sun_dir[3];
    float sun_col[3];
    float sun_int;
    float ambient;
    float fog_col[3];
    float fog_start;
    float fog_end;
    float exposure;
    float bloom;
    float contrast;
    float saturation;
    float temperature;
    float vignette;
};

static void lerp3(float out[3], const float a[3], const float b[3], float t) {
    out[0] = lerpf(a[0], b[0], t);
    out[1] = lerpf(a[1], b[1], t);
    out[2] = lerpf(a[2], b[2], t);
}

static SkyKey sample_atmosphere(float hour_raw) {
    float h = hour_raw;
    while (h < 0.0f) h += 24.0f;
    while (h >= 24.0f) h -= 24.0f;

    static const SkyKey kKeys[] = {
        // Starlit Twilight (0 / 24 wrap)
        { 0.0f,
          { 0.03f, 0.06f, 0.16f }, { 0.09f, 0.14f, 0.28f }, { 0.03f, 0.05f, 0.09f },
          { -0.45f, 0.55f, -0.70f }, { 0.62f, 0.74f, 0.98f }, 0.95f, 0.08f,
          { 0.08f, 0.12f, 0.22f }, 52.0f, 185.0f,
          1.00f, 0.07f, 1.24f, 1.06f, -0.14f, 0.28f },
        // Dawn (6.5)
        { 6.5f,
          { 0.12f, 0.26f, 0.58f }, { 0.88f, 0.54f, 0.34f }, { 0.22f, 0.16f, 0.14f },
          { -0.82f, 0.30f, -0.48f }, { 1.00f, 0.70f, 0.42f }, 1.62f, 0.10f,
          { 0.74f, 0.54f, 0.42f }, 56.0f, 200.0f,
          0.92f, 0.05f, 1.24f, 1.10f, 0.18f, 0.24f },
        // Golden Morning (10.5 - default!)
        { 10.5f,
          { 0.06f, 0.22f, 0.58f }, { 0.62f, 0.74f, 0.88f }, { 0.10f, 0.14f, 0.20f },
          { -0.68f, 0.48f, -0.55f }, { 1.00f, 0.90f, 0.74f }, 1.68f, 0.11f,
          { 0.54f, 0.66f, 0.80f }, 68.0f, 230.0f,
          0.90f, 0.035f, 1.24f, 1.08f, 0.10f, 0.22f },
        // Bright High Noon (13.5)
        { 13.5f,
          { 0.06f, 0.24f, 0.62f }, { 0.60f, 0.75f, 0.90f }, { 0.12f, 0.18f, 0.24f },
          { 0.32f, 0.78f, -0.54f }, { 1.00f, 0.95f, 0.86f }, 1.72f, 0.13f,
          { 0.56f, 0.70f, 0.84f }, 70.0f, 235.0f,
          0.88f, 0.03f, 1.22f, 1.08f, 0.04f, 0.20f },
        // Mediterranean Sunset (17.5)
        { 17.5f,
          { 0.14f, 0.20f, 0.48f }, { 0.92f, 0.44f, 0.22f }, { 0.16f, 0.10f, 0.09f },
          { 0.84f, 0.28f, -0.46f }, { 1.00f, 0.56f, 0.28f }, 1.66f, 0.10f,
          { 0.76f, 0.44f, 0.28f }, 54.0f, 195.0f,
          0.92f, 0.06f, 1.26f, 1.12f, 0.24f, 0.26f },
        // Starlit Twilight (21.5)
        { 21.5f,
          { 0.03f, 0.06f, 0.16f }, { 0.10f, 0.15f, 0.30f }, { 0.03f, 0.05f, 0.10f },
          { -0.42f, 0.58f, -0.70f }, { 0.62f, 0.74f, 0.98f }, 0.98f, 0.08f,
          { 0.09f, 0.13f, 0.24f }, 50.0f, 180.0f,
          1.00f, 0.07f, 1.24f, 1.06f, -0.14f, 0.28f },
        // Wrap back to 24.0
        { 24.0f,
          { 0.03f, 0.06f, 0.16f }, { 0.09f, 0.14f, 0.28f }, { 0.03f, 0.05f, 0.09f },
          { -0.45f, 0.55f, -0.70f }, { 0.62f, 0.74f, 0.98f }, 0.95f, 0.08f,
          { 0.08f, 0.12f, 0.22f }, 52.0f, 185.0f,
          1.00f, 0.07f, 1.24f, 1.06f, -0.14f, 0.28f }
    };

    constexpr uint32_t kKeyCount = static_cast<uint32_t>(sizeof(kKeys) / sizeof(kKeys[0]));
    uint32_t idx = 0u;
    for (uint32_t i = 0u; i + 1u < kKeyCount; ++i) {
        if (h >= kKeys[i].hour && h <= kKeys[i + 1u].hour) {
            idx = i;
            break;
        }
    }
    const SkyKey& a = kKeys[idx];
    const SkyKey& b = kKeys[idx + 1u];
    const float span = (b.hour - a.hour > 0.001f) ? (b.hour - a.hour) : 1.0f;
    const float t = clampf((h - a.hour) / span, 0.0f, 1.0f);
    // Smoothstep curve for graceful transitions
    const float s = t * t * (3.0f - 2.0f * t);

    SkyKey out{};
    out.hour = h;
    lerp3(out.zenith,  a.zenith,  b.zenith,  s);
    lerp3(out.horizon, a.horizon, b.horizon, s);
    lerp3(out.ground,  a.ground,  b.ground,  s);
    lerp3(out.sun_dir, a.sun_dir, b.sun_dir, s);
    const float dl = std::sqrt(out.sun_dir[0] * out.sun_dir[0] +
                               out.sun_dir[1] * out.sun_dir[1] +
                               out.sun_dir[2] * out.sun_dir[2]);
    if (dl > 1e-4f) {
        out.sun_dir[0] /= dl;
        out.sun_dir[1] /= dl;
        out.sun_dir[2] /= dl;
    }
    lerp3(out.sun_col, a.sun_col, b.sun_col, s);
    out.sun_int    = lerpf(a.sun_int,    b.sun_int,    s);
    out.ambient    = lerpf(a.ambient,    b.ambient,    s);
    lerp3(out.fog_col, a.fog_col, b.fog_col, s);
    out.fog_start  = lerpf(a.fog_start,  b.fog_start,  s);
    out.fog_end    = lerpf(a.fog_end,    b.fog_end,    s);
    out.exposure   = lerpf(a.exposure,   b.exposure,   s);
    out.bloom      = lerpf(a.bloom,      b.bloom,      s);
    out.contrast   = lerpf(a.contrast,   b.contrast,   s);
    out.saturation = lerpf(a.saturation, b.saturation, s);
    out.temperature= lerpf(a.temperature,b.temperature,s);
    out.vignette   = lerpf(a.vignette,   b.vignette,   s);
    return out;
}

static void emit_mesh_v3(GeaiHostContext* ctx,
                         const SolarisState* st,
                         uint32_t mesh_id,
                         const float model[16],
                         float r, float g, float b, float a,
                         float roughness, float metallic, float emissive,
                         float normal_scale,
                         uint32_t albedo_tex, uint32_t normal_tex, uint32_t orm_tex,
                         uint32_t cast_shadow,
                         float uv_sx = 1.0f, float uv_sy = 1.0f,
                         uint32_t double_sided = 0u) {
    if (!ctx || mesh_id == 0u) return;
    if (GEAI_HOST_HAS(ctx, emit_mesh_3d_pbr_v3) && ctx->emit_mesh_3d_pbr_v3) {
        GeaiMesh3DMaterialExt m{};
        m.base.mesh_id = mesh_id;
        std::memcpy(m.base.model_mat4, model, sizeof(m.base.model_mat4));
        m.base.r = r; m.base.g = g; m.base.b = b; m.base.a = a;
        m.base.roughness = roughness;
        m.base.metallic = metallic;
        m.base.emissive = emissive;
        m.base.normal_scale = normal_scale;
        m.base.albedo_tex_id = albedo_tex;
        m.base.normal_tex_id = normal_tex;
        m.base.orm_tex_id = orm_tex;
        m.base.emissive_tex_id = 0u;
        m.base.cast_shadow = cast_shadow;
        m.base.alpha_mode = 0u;
        m.base.alpha_cutoff = 0.5f;
        m.base.double_sided = double_sided;
        m.uv_scale_x = uv_sx;
        m.uv_scale_y = uv_sy;
        m.uv_offset_x = 0.0f;
        m.uv_offset_y = 0.0f;
        m.shading_mode = st ? st->shading_mode : GEAI_SHADING_PBR;
        m.outline_width = 0.0f;
        ctx->emit_mesh_3d_pbr_v3(ctx->render_user, &m);
    } else if (ctx->emit_mesh_3d_pbr_v2) {
        GeaiMesh3DPbrV2Instance m{};
        m.mesh_id = mesh_id;
        std::memcpy(m.model_mat4, model, sizeof(m.model_mat4));
        m.r = r; m.g = g; m.b = b; m.a = a;
        m.roughness = roughness;
        m.metallic = metallic;
        m.emissive = emissive;
        m.normal_scale = normal_scale;
        m.albedo_tex_id = albedo_tex;
        m.normal_tex_id = normal_tex;
        m.orm_tex_id = orm_tex;
        m.emissive_tex_id = 0u;
        m.cast_shadow = cast_shadow;
        m.alpha_mode = 0u;
        m.alpha_cutoff = 0.5f;
        m.double_sided = double_sided;
        ctx->emit_mesh_3d_pbr_v2(ctx->render_user, &m);
    } else if (ctx->emit_mesh_3d_pbr) {
        GeaiMesh3DPbrInstance m{};
        m.mesh_id = mesh_id;
        std::memcpy(m.model_mat4, model, sizeof(m.model_mat4));
        m.r = r; m.g = g; m.b = b; m.a = a;
        m.roughness = roughness;
        m.metallic = metallic;
        m.emissive = emissive;
        m.normal_scale = normal_scale;
        m.albedo_tex_id = albedo_tex;
        m.normal_tex_id = normal_tex;
        m.orm_tex_id = orm_tex;
        m.cast_shadow = cast_shadow;
        ctx->emit_mesh_3d_pbr(ctx->render_user, &m);
    }
}

static void emit_skinned(GeaiHostContext* ctx,
                         uint32_t skinned_id,
                         const float model[16],
                         const float* bones,
                         uint32_t bone_count,
                         float roughness, float metallic, float emissive) {
    if (!ctx || skinned_id == 0u || !bones || bone_count == 0u) return;
    if (ctx->emit_mesh_3d_skinned_pbr_v2) {
        GeaiSkinnedMesh3DPbrV2Instance s{};
        s.skinned_mesh_id = skinned_id;
        std::memcpy(s.model_mat4, model, sizeof(s.model_mat4));
        s.bone_matrices_16 = bones;
        s.bone_count = bone_count;
        s.roughness = roughness;
        s.metallic = metallic;
        s.emissive = emissive;
        s.normal_scale = 1.0f;
        s.albedo_tex_id = 0u;
        s.normal_tex_id = 0u;
        s.orm_tex_id = 0u;
        s.emissive_tex_id = 0u;
        s.alpha_mode = 0u;
        s.alpha_cutoff = 0.5f;
        s.double_sided = 0u;
        ctx->emit_mesh_3d_skinned_pbr_v2(ctx->render_user, &s);
    } else if (ctx->emit_mesh_3d_skinned) {
        GeaiSkinnedMesh3DInstance s{};
        s.skinned_mesh_id = skinned_id;
        std::memcpy(s.model_mat4, model, sizeof(s.model_mat4));
        s.bone_matrices_16 = bones;
        s.bone_count = bone_count;
        s.roughness = roughness;
        s.metallic = metallic;
        s.emissive = emissive;
        s.normal_scale = 1.0f;
        s.albedo_tex_id = 0u;
        s.normal_tex_id = 0u;
        s.orm_tex_id = 0u;
        ctx->emit_mesh_3d_skinned(ctx->render_user, &s);
    }
}

// Compute a rotated bone offset about a pivot point (row-vector TRS)
static void bone_pivot_rx(float out[16], float py, float rx, float tx = 0.0f, float ty = 0.0f, float tz = 0.0f) {
    float t_neg[16], rot[16], t_pos[16], tmp[16];
    mat4_translate(t_neg, 0.0f, -py, 0.0f);
    mat4_trs(rot, 0.0f, 0.0f, 0.0f, rx, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    mat4_translate(t_pos, tx, py + ty, tz);
    mat4_mul(tmp, t_neg, rot);
    mat4_mul(out, tmp, t_pos);
}

static void bone_pivot_rxyz(float out[16], float px, float py, float pz,
                            float rx, float ry, float rz,
                            float tx = 0.0f, float ty = 0.0f, float tz = 0.0f) {
    float t_neg[16], rot[16], t_pos[16], tmp[16];
    mat4_translate(t_neg, -px, -py, -pz);
    mat4_trs(rot, 0.0f, 0.0f, 0.0f, rx, ry, rz, 1.0f, 1.0f, 1.0f);
    mat4_translate(t_pos, px + tx, py + ty, pz + tz);
    mat4_mul(tmp, t_neg, rot);
    mat4_mul(out, tmp, t_pos);
}

static void build_hero_bones(float bones[10 * 16], const SolarisState* st) {
    const float speed = std::sqrt(st->hvx * st->hvx + st->hvz * st->hvz);
    const float move_w = clampf(speed / 6.5f, 0.0f, 1.0f);
    const float t = st->world_time;
    const float phase = st->anim_phase;

    const float breath = std::sin(t * 2.8f) * 0.032f;
    const float bob    = std::fabs(std::sin(phase)) * 0.075f * move_w + breath * 0.45f;
    const float stride = std::sin(phase) * 0.56f * move_w;
    const float attack = (st->attack_timer > 0.0f) ? clampf(st->attack_timer / 0.28f, 0.0f, 1.0f) : 0.0f;
    const float slash  = std::sin(attack * kPi);

    // 0: pelvis
    mat4_translate(&bones[0 * 16], 0.0f, bob, 0.0f);
    // 1: spine / torso
    bone_pivot_rxyz(&bones[1 * 16], 0.0f, 0.90f, 0.0f,
                    0.06f * move_w + slash * 0.14f, slash * -0.26f, 0.0f,
                    0.0f, bob, 0.0f);
    // 2: head
    bone_pivot_rxyz(&bones[2 * 16], 0.0f, 1.56f, 0.0f,
                    breath * 0.9f, slash * 0.18f, 0.0f,
                    0.0f, bob, 0.0f);
    // 3: left arm
    bone_pivot_rx(&bones[3 * 16], 1.42f, -stride * 0.85f + 0.08f, 0.0f, bob, 0.0f);
    // 4: right arm (slashes forward when casting/attacking)
    bone_pivot_rxyz(&bones[4 * 16], 0.34f, 1.42f, 0.0f,
                    stride * 0.85f - slash * 1.45f, slash * 0.32f, 0.0f,
                    0.0f, bob, 0.0f);
    // 5: left leg
    bone_pivot_rx(&bones[5 * 16], 0.82f, stride, 0.0f, bob * 0.4f, 0.0f);
    // 6: right leg
    bone_pivot_rx(&bones[6 * 16], 0.82f, -stride, 0.0f, bob * 0.4f, 0.0f);
    // 7: cape upper
    const float cape_sway = 0.14f + move_w * 0.42f + std::sin(t * 4.2f) * 0.07f;
    bone_pivot_rx(&bones[7 * 16], 1.42f, -cape_sway, 0.0f, bob, 0.0f);
    // 8: cape lower
    bone_pivot_rx(&bones[8 * 16], 1.00f, -cape_sway * 1.35f + std::sin(t * 5.6f + 0.8f) * 0.09f, 0.0f, bob, 0.0f);
    // 9: weapon / solar blade hand
    bone_pivot_rxyz(&bones[9 * 16], 0.36f, 1.32f, 0.0f,
                    stride * 0.72f - slash * 1.75f, slash * 0.38f, slash * 0.25f,
                    0.0f, bob, 0.0f);
}

static void build_golem_bones(float bones[8 * 16], const EnemyEntity& e, float world_time) {
    const float spd = std::sqrt(e.vx * e.vx + e.vz * e.vz);
    const float move_w = clampf(spd / 3.2f, 0.0f, 1.0f);
    const float phase = e.anim_phase;
    const float stomp = std::fabs(std::sin(phase)) * 0.10f * move_w;
    const float stride = std::sin(phase) * 0.42f * move_w;
    const float sway = std::sin(world_time * 1.9f + static_cast<float>(e.id)) * 0.06f;

    // 0: root/pelvis
    mat4_translate(&bones[0 * 16], 0.0f, stomp, 0.0f);
    // 1: heavy torso
    bone_pivot_rxyz(&bones[1 * 16], 0.0f, 1.15f, 0.0f,
                    0.10f * move_w, std::sin(phase) * 0.10f * move_w, sway,
                    0.0f, stomp, 0.0f);
    // 2: head/core
    bone_pivot_rx(&bones[2 * 16], 2.05f, std::sin(phase * 2.0f) * 0.04f, 0.0f, stomp, 0.0f);
    // 3: left shoulder/arm
    bone_pivot_rxyz(&bones[3 * 16], -0.78f, 1.88f, 0.0f,
                    -stride * 0.95f - 0.12f, 0.0f, -0.08f - sway * 0.6f,
                    0.0f, stomp, 0.0f);
    // 4: right shoulder/arm
    bone_pivot_rxyz(&bones[4 * 16], 0.78f, 1.88f, 0.0f,
                    stride * 0.95f - 0.12f, 0.0f, 0.08f + sway * 0.6f,
                    0.0f, stomp, 0.0f);
    // 5: left leg
    bone_pivot_rx(&bones[5 * 16], 1.05f, stride * 0.85f, 0.0f, stomp * 0.4f, 0.0f);
    // 6: right leg
    bone_pivot_rx(&bones[6 * 16], 1.05f, -stride * 0.85f, 0.0f, stomp * 0.4f, 0.0f);
    // 7: floating rune backplate
    mat4_translate(&bones[7 * 16], 0.0f, stomp + std::sin(world_time * 3.2f + static_cast<float>(e.id)) * 0.09f, 0.0f);
}

static void emit_balustrade_row(GeaiHostContext* ctx, const SolarisState* st,
                                float x0, float z0, float x1, float z1,
                                float y, int segments) {
    if (segments <= 0 || !st->assets.mesh_balustrade) return;
    const float dx = x1 - x0;
    const float dz = z1 - z0;
    const float len = std::sqrt(dx * dx + dz * dz);
    const float seg_len = len / static_cast<float>(segments);
    const float yaw = std::atan2(dx, dz) + kPi * 0.5f;
    float m[16];
    for (int i = 0; i < segments; ++i) {
        const float f = (static_cast<float>(i) + 0.5f) / static_cast<float>(segments);
        const float px = lerpf(x0, x1, f);
        const float pz = lerpf(z0, z1, f);
        mat4_trs(m, px, y, pz, 0.0f, yaw, 0.0f, seg_len * 0.5f, 1.0f, 1.0f);
        emit_mesh_v3(ctx, st, st->assets.mesh_balustrade, m,
                     0.96f, 0.94f, 0.90f, 1.0f,
                     0.56f, 0.0f, 0.0f, 0.6f,
                     0u, 0u, 0u, 1u);
    }
}

} // namespace

int solaris_tick_world_render(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 1;

    if (!st->assets.assets_ready) {
        solaris_init_assets(ctx, st);
    }

    const MeshHandles& A = st->assets;
    const float t = st->world_time;
    const SkyKey sky = sample_atmosphere(st->time_of_day);

    // 1. Camera with subtle deterministic screen shake
    if (ctx->set_camera_3d) {
        float shake_x = 0.0f;
        float shake_y = 0.0f;
        if (st->shake_timer > 0.0f && st->shake_amp > 0.0f) {
            const float decay = clampf(st->shake_timer * 4.0f, 0.0f, 1.0f);
            shake_x = std::sin(t * 53.0f) * st->shake_amp * decay;
            shake_y = std::cos(t * 47.0f) * st->shake_amp * 0.7f * decay;
        }
        GeaiCamera3D cam{};
        cam.px = st->cam_px + shake_x;
        cam.py = st->cam_py + shake_y;
        cam.pz = st->cam_pz;
        cam.tx = st->cam_tx + shake_x * 0.45f;
        cam.ty = st->cam_ty + shake_y * 0.45f;
        cam.tz = st->cam_tz;
        cam.ux = 0.0f;
        cam.uy = 1.0f;
        cam.uz = 0.0f;
        cam.fov_deg = st->cam_fov;
        cam.near_z = 0.15f;
        cam.far_z = 320.0f;
        ctx->set_camera_3d(ctx->render_user, &cam);
    }

    // 2. Dynamic Time-of-Day Atmosphere (Skybox, Standalone Sun, Fog, Shadows, Post-Process v2)
    if (ctx->set_skybox_3d) {
        GeaiSkybox3D sb{};
        sb.enabled = 1u;
        sb.zenith_r  = sky.zenith[0];  sb.zenith_g  = sky.zenith[1];  sb.zenith_b  = sky.zenith[2];
        sb.horizon_r = sky.horizon[0]; sb.horizon_g = sky.horizon[1]; sb.horizon_b = sky.horizon[2];
        sb.ground_r  = sky.ground[0];  sb.ground_g  = sky.ground[1];  sb.ground_b  = sky.ground[2];
        sb.sun_dir_x = sky.sun_dir[0]; sb.sun_dir_y = sky.sun_dir[1]; sb.sun_dir_z = sky.sun_dir[2];
        sb.sun_r = sky.sun_col[0]; sb.sun_g = sky.sun_col[1]; sb.sun_b = sky.sun_col[2];
        sb.sun_intensity = sky.sun_int;
        ctx->set_skybox_3d(ctx->render_user, &sb);
    }

    if (GEAI_HOST_HAS(ctx, set_directional_light_3d) && ctx->set_directional_light_3d) {
        GeaiDirectionalLight3D dl{};
        dl.dir_x = sky.sun_dir[0];
        dl.dir_y = sky.sun_dir[1];
        dl.dir_z = sky.sun_dir[2];
        dl.r = sky.sun_col[0];
        dl.g = sky.sun_col[1];
        dl.b = sky.sun_col[2];
        dl.intensity = sky.sun_int;
        dl.ambient = sky.ambient;
        ctx->set_directional_light_3d(ctx->render_user, &dl);
    }

    if (ctx->set_fog_3d) {
        GeaiFog3D fg{};
        fg.enabled = 1u;
        fg.start = sky.fog_start;
        fg.end = sky.fog_end;
        fg.r = sky.fog_col[0];
        fg.g = sky.fog_col[1];
        fg.b = sky.fog_col[2];
        ctx->set_fog_3d(ctx->render_user, &fg);
    }

    if (ctx->set_shadow_config_3d) {
        GeaiShadowConfig3D sc{};
        sc.enabled = 1u;
        sc.ortho_half_size = 38.0f;
        sc.near_z = 2.0f;
        sc.far_z = 115.0f;
        sc.bias = 0.0035f;
        sc.strength = 0.84f;
        ctx->set_shadow_config_3d(ctx->render_user, &sc);
    }

    if (ctx->set_post_process_v2) {
        GeaiPostProcessV2 pp{};
        pp.enable_bloom = 1u;
        pp.bloom_threshold = 1.85f;
        pp.bloom_intensity = sky.bloom;
        pp.exposure = clampf(sky.exposure, 0.72f, 1.05f);
        pp.vignette = sky.vignette;
        pp.ssao_strength = 0.62f;
        pp.saturation = sky.saturation;
        pp.contrast = sky.contrast;
        pp.temperature = sky.temperature;
        pp.chromatic_aberration = 0.0f;
        pp.film_grain = 0.0f;
        ctx->set_post_process_v2(ctx->render_user, &pp);
    }

    // 3. Animated Gerstner Water (vast turquoise Mediterranean sky-sea below viaduct arches)
    if (ctx->emit_water_3d) {
        GeaiWaterPlane3D w{};
        w.cx = 0.0f;
        w.cy = kWaterLevel;
        w.cz = 4.0f;
        w.width = 240.0f;
        w.depth = 240.0f;
        w.wave_amp = 0.24f;
        w.wave_freq = 0.38f;
        w.shallow_r = 0.045f; w.shallow_g = 0.22f; w.shallow_b = 0.34f;
        w.deep_r    = 0.012f; w.deep_g    = 0.065f; w.deep_b   = 0.15f;
        w.alpha = 0.95f;
        ctx->emit_water_3d(ctx->render_user, &w);
    }

    float m[16];

    // 4. Sculpted World Architecture
    // South Viaduct slab (9 x 1.0 x 14, sandstone texture & UV tiling; mesh top is at local y=0)
    mat4_trs(m, 0.0f, 0.0f, -21.0f, 0.0f, 0.0f, 0.0f, 9.0f, 1.0f, 14.0f);
    emit_mesh_v3(ctx, st, A.mesh_courtyard_slab, m,
                 0.88f, 0.86f, 0.83f, 1.0f,
                 0.74f, 0.0f, 0.0f, 1.0f,
                 A.tex_sandstone_albedo, A.tex_sandstone_normal, 0u, 0u,
                 2.2f, 3.4f);

    // 3 Viaduct arch spans underneath the south bridge
    for (int i = 0; i < 3; ++i) {
        const float az = -25.8f + static_cast<float>(i) * 4.8f;
        mat4_trs(m, 0.0f, -2.5f, az, 0.0f, 0.0f, 0.0f, 4.5f, 1.0f, 2.2f);
        emit_mesh_v3(ctx, st, A.mesh_viaduct_arch, m,
                     0.94f, 0.88f, 0.78f, 1.0f,
                     0.78f, 0.0f, 0.0f, 0.9f,
                     0u, 0u, 0u, 1u);
    }

    // Main Courtyard Plaza slab (32 x 1.2 x 28, marble albedo/normal/ORM + UV tiling; top at y=0)
    mat4_trs(m, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 32.0f, 1.2f, 28.0f);
    emit_mesh_v3(ctx, st, A.mesh_courtyard_slab, m,
                 0.84f, 0.81f, 0.76f, 1.0f,
                 0.50f, 0.04f, 0.0f, 1.0f,
                 A.tex_marble_albedo, A.tex_marble_normal, A.tex_marble_orm, 0u,
                 8.0f, 7.0f);

    // East & West Flank Terraces (6 x 1.0 x 14; top at y=0)
    for (int side = -1; side <= 1; side += 2) {
        mat4_trs(m, static_cast<float>(side) * 19.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 6.0f, 1.0f, 14.0f);
        emit_mesh_v3(ctx, st, A.mesh_courtyard_slab, m,
                     0.84f, 0.81f, 0.76f, 1.0f,
                     0.56f, 0.03f, 0.0f, 0.9f,
                     A.tex_marble_albedo, A.tex_marble_normal, A.tex_marble_orm, 0u,
                     2.0f, 4.0f);
    }

    // Central Grand Stairs (0, 0, 16)
    mat4_trs(m, 0.0f, 0.0f, 16.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    emit_mesh_v3(ctx, st, A.mesh_stairs, m,
                 0.88f, 0.85f, 0.79f, 1.0f,
                 0.52f, 0.02f, 0.0f, 0.9f,
                 0u, 0u, 0u, 1u);

    // Upper Temple Sanctuary slab (24 x 3.2 x 12; mesh top is at local y=0 so place at kUpperY=2.0)
    mat4_trs(m, 0.0f, kUpperY, 24.0f, 0.0f, 0.0f, 0.0f, 24.0f, 3.2f, 12.0f);
    emit_mesh_v3(ctx, st, A.mesh_courtyard_slab, m,
                 0.84f, 0.81f, 0.76f, 1.0f,
                 0.48f, 0.04f, 0.0f, 1.0f,
                 A.tex_marble_albedo, A.tex_marble_normal, A.tex_marble_orm, 0u,
                 6.0f, 3.5f);

    // Carved marble balustrades framing edges (leaving south center open for unobstructed camera!)
    emit_balustrade_row(ctx, st, -4.4f, -27.6f, -4.4f, -14.4f, 0.0f, 4);
    emit_balustrade_row(ctx, st,  4.4f, -27.6f,  4.4f, -14.4f, 0.0f, 4);
    emit_balustrade_row(ctx, st, -15.6f, -13.7f, -4.8f, -13.7f, 0.0f, 4);
    emit_balustrade_row(ctx, st,   4.8f, -13.7f, 15.6f, -13.7f, 0.0f, 4);
    emit_balustrade_row(ctx, st, -15.6f, -13.6f, -15.6f, -6.2f, 0.0f, 3);
    emit_balustrade_row(ctx, st,  15.6f, -13.6f,  15.6f, -6.2f, 0.0f, 3);
    emit_balustrade_row(ctx, st, -15.6f,   8.2f, -15.6f, 13.7f, 0.0f, 2);
    emit_balustrade_row(ctx, st,  15.6f,   8.2f,  15.6f, 13.7f, 0.0f, 2);
    emit_balustrade_row(ctx, st, -15.6f,  13.7f,  -5.4f, 13.7f, 0.0f, 4);
    emit_balustrade_row(ctx, st,   5.4f,  13.7f,  15.6f, 13.7f, 0.0f, 4);
    emit_balustrade_row(ctx, st, -11.6f,  18.3f,  -5.4f, 18.3f, kUpperY, 2);
    emit_balustrade_row(ctx, st,   5.4f,  18.3f,  11.6f, 18.3f, kUpperY, 2);
    emit_balustrade_row(ctx, st, -11.7f,  18.4f, -11.7f, 29.6f, kUpperY, 4);
    emit_balustrade_row(ctx, st,  11.7f,  18.4f,  11.7f, 29.6f, kUpperY, 4);

    // Grand Temple Pavilion: 8 fluted Corinthian columns supporting the pediment roof
    const float col_x[8] = { -9.0f, -5.0f, 5.0f, 9.0f, -9.0f, -5.0f, 5.0f, 9.0f };
    const float col_z[8] = { 19.6f, 19.6f, 19.6f, 19.6f, 28.2f, 28.2f, 28.2f, 28.2f };
    for (int i = 0; i < 8; ++i) {
        mat4_trs(m, col_x[i], kUpperY, col_z[i], 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
        emit_mesh_v3(ctx, st, A.mesh_column, m,
                     0.98f, 0.96f, 0.91f, 1.0f,
                     0.44f, 0.02f, 0.0f, 0.8f,
                     0u, 0u, 0u, 1u);
    }

    // Ornate Temple Pediment & Terracotta Roof
    mat4_trs(m, 0.0f, kUpperY + 7.2f, 23.9f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    emit_mesh_v3(ctx, st, A.mesh_temple_roof, m,
                 0.96f, 0.92f, 0.86f, 1.0f,
                 0.62f, 0.05f, 0.0f, 0.8f,
                 0u, 0u, 0u, 1u);

    // Sun Obelisk & counter-rotating bronze Astrolabe rings (natural bronze gleam, zero neon)
    mat4_trs(m, kObeliskX, kObeliskY, kObeliskZ, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    emit_mesh_v3(ctx, st, A.mesh_obelisk, m,
                 0.92f, 0.86f, 0.74f, 1.0f,
                 0.32f, 0.38f, 0.03f, 0.8f,
                 0u, 0u, 0u, 1u);

    mat4_trs(m, kObeliskX, 9.2f, kObeliskZ, 0.42f, st->astrolabe_angle, 0.18f, 1.05f, 1.05f, 1.05f);
    emit_mesh_v3(ctx, st, A.mesh_astrolabe_ring, m,
                 0.88f, 0.68f, 0.30f, 1.0f,
                 0.26f, 0.88f, 0.05f, 0.8f,
                 0u, 0u, 0u, 1u);

    mat4_trs(m, kObeliskX, 9.2f, kObeliskZ, -0.58f, -st->astrolabe_angle * 1.35f, 0.52f, 0.74f, 0.74f, 0.74f);
    emit_mesh_v3(ctx, st, A.mesh_astrolabe_ring, m,
                 0.94f, 0.76f, 0.38f, 1.0f,
                 0.26f, 0.88f, 0.05f, 0.8f,
                 0u, 0u, 0u, 1u);

    // 6 glowing Braziers
    for (uint32_t i = 0u; i < kMaxBraziers; ++i) {
        const Brazier& br = st->braziers[i];
        mat4_trs(m, br.x, br.y, br.z, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
        emit_mesh_v3(ctx, st, A.mesh_brazier, m,
                     0.82f, 0.62f, 0.38f, 1.0f,
                     0.40f, 0.68f, 0.08f, 0.8f,
                     0u, 0u, 0u, 1u);
    }

    // 4 Relic Chests (grounded bronze/wood, subtle glint only)
    for (uint32_t i = 0u; i < kMaxChests; ++i) {
        const RelicChest& ch = st->chests[i];
        const float em = ch.opened ? 0.0f : 0.04f;
        const float pulse_rgb = ch.opened ? 1.0f : (0.94f + 0.08f * std::sin(t * 2.4f + ch.glow_phase));
        mat4_trs(m, ch.x, ch.y, ch.z, 0.0f, ch.yaw, 0.0f, 1.0f, 1.0f, 1.0f);
        emit_mesh_v3(ctx, st, A.mesh_chest_base, m,
                     ch.opened ? 0.56f : (0.92f * pulse_rgb),
                     ch.opened ? 0.52f : (0.80f * pulse_rgb),
                     ch.opened ? 0.46f : (0.48f * pulse_rgb), 1.0f,
                     0.44f, 0.52f, em, 0.8f,
                     0u, 0u, 0u, 1u);
    }

    // 2 Jump Pads (carved travertine & bronze wind-altars, zero cyan neon)
    for (uint32_t i = 0u; i < 2u; ++i) {
        mat4_trs(m, kJumpPadX[i], 0.0f, kJumpPadZ[i], 0.0f, t * 0.45f, 0.0f, 1.0f, 1.0f, 1.0f);
        emit_mesh_v3(ctx, st, A.mesh_jump_pad, m,
                     (i == 0u) ? 0.86f : 0.90f,
                     (i == 0u) ? 0.76f : 0.72f,
                     (i == 0u) ? 0.58f : 0.42f, 1.0f,
                     0.36f, 0.58f, 0.06f, 0.7f,
                     0u, 0u, 0u, 0u);
    }

    // 5. Lush Mediterranean Foliage (10 Cypress + 6 Olive trees framing outer corners)
    const float cyp[10][4] = {
        { -14.2f, 0.0f, -11.5f, 1.08f }, { 14.2f, 0.0f, -11.5f, 1.02f },
        { -20.5f, 0.0f,  -4.2f, 1.18f }, { 20.5f, 0.0f,  -4.2f, 1.12f },
        { -20.5f, 0.0f,   5.8f, 1.05f }, { 20.5f, 0.0f,   5.8f, 1.15f },
        { -13.8f, 0.0f,  12.2f, 1.06f }, { 13.8f, 0.0f,  12.2f, 1.10f },
        { -10.4f, kUpperY, 27.6f, 1.16f }, { 10.4f, kUpperY, 27.6f, 1.14f }
    };
    for (int i = 0; i < 10; ++i) {
        const float sc = cyp[i][3];
        mat4_trs(m, cyp[i][0], cyp[i][1], cyp[i][2], 0.0f, static_cast<float>(i) * 1.1f, 0.0f, sc, sc, sc);
        emit_mesh_v3(ctx, st, A.mesh_cypress, m,
                     0.68f, 0.74f, 0.62f, 1.0f,
                     0.82f, 0.0f, 0.0f, 0.6f,
                     0u, 0u, 0u, 1u);
    }

    const float oli[6][4] = {
        { -18.2f, 0.0f,  1.2f, 1.05f }, { 18.2f, 0.0f,  1.2f, 1.08f },
        { -14.0f, 0.0f,  4.2f, 0.92f }, { 14.0f, 0.0f,  4.2f, 0.96f },
        {  -6.8f, kUpperY, 28.4f, 0.94f }, {  6.8f, kUpperY, 28.4f, 0.98f }
    };
    for (int i = 0; i < 6; ++i) {
        const float sc = oli[i][3];
        mat4_trs(m, oli[i][0], oli[i][1], oli[i][2], 0.0f, static_cast<float>(i) * 1.7f, 0.0f, sc, sc, sc);
        emit_mesh_v3(ctx, st, A.mesh_olive, m,
                     0.66f, 0.72f, 0.60f, 1.0f,
                     0.84f, 0.0f, 0.0f, 0.6f,
                     0u, 0u, 0u, 1u);
    }

    // 6. Alpine Horizon Ring (14 distant mountain peaks ringing the sea)
    // Note: build_mountain() already creates peaks ~18m radius x ~28m tall, so keep scale ~0.9..1.5!
    for (int i = 0; i < 14; ++i) {
        const float ang = (static_cast<float>(i) / 14.0f) * kTwoPi + 0.14f;
        const float rad = 76.0f + std::sin(static_cast<float>(i) * 2.3f) * 10.0f + static_cast<float>(i % 3) * 6.0f;
        const float mx = std::cos(ang) * rad;
        const float mz = std::sin(ang) * rad + 6.0f;
        const float sx = 0.95f + static_cast<float>(i % 4) * 0.22f;
        const float sy = 0.85f + static_cast<float>((i * 3) % 5) * 0.24f;
        const float sz = 0.90f + static_cast<float>((i + 2) % 4) * 0.20f;
        mat4_trs(m, mx, kWaterLevel - 1.5f, mz, 0.0f, ang + 0.6f, 0.0f, sx, sy, sz);
        emit_mesh_v3(ctx, st, A.mesh_mountain, m,
                     0.54f, 0.60f, 0.68f, 1.0f,
                     0.90f, 0.0f, 0.0f, 0.5f,
                     0u, 0u, 0u, 0u);
    }

    // 8 drifting sculpted clouds overhead (high enough to clear --multi-cam overhead view)
    for (int i = 0; i < 8; ++i) {
        const float drift = std::fmod(t * (0.45f + static_cast<float>(i % 3) * 0.18f) + static_cast<float>(i) * 22.0f, 180.0f) - 90.0f;
        const float cz = -35.0f + static_cast<float>(i % 4) * 26.0f;
        const float cy = 34.0f + static_cast<float>(i % 3) * 4.6f;
        const float sc = 1.6f + static_cast<float>(i % 3) * 0.55f;
        mat4_trs(m, drift, cy, cz, 0.0f, static_cast<float>(i) * 0.8f, 0.0f, sc * 1.6f, sc * 0.72f, sc);
        emit_mesh_v3(ctx, st, A.mesh_cloud, m,
                     1.0f, 0.99f, 0.96f, 0.92f,
                     0.95f, 0.0f, 0.08f, 0.0f,
                     0u, 0u, 0u, 0u);
    }

    // 7. GPU-Skinned Hero (hidden only in First Person)
    if (st->cam_mode != kCamFirstPerson && A.skinned_hero != 0u) {
        float hero_bones[10 * 16];
        build_hero_bones(hero_bones, st);
        mat4_trs(m, st->hx, st->hy, st->hz, 0.0f, st->hyaw, 0.0f, 1.0f, 1.0f, 1.0f);
        const float em = (st->invuln_timer > 0.0f) ? 0.55f : 0.08f;
        emit_skinned(ctx, A.skinned_hero, m, hero_bones, 10u, 0.42f, 0.25f, em);
    }

    // 8. Enemies: Obsidian Golems (GPU-skinned) & Bronze Sky-Drakes (animated bank/bob)
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        const EnemyEntity& e = st->enemies[i];
        if (!e.alive) continue;
        if (e.kind == kEnemyObsidianGolem && A.skinned_golem != 0u) {
            float g_bones[8 * 16];
            build_golem_bones(g_bones, e, t);
            mat4_trs(m, e.x, e.y, e.z, 0.0f, e.yaw, 0.0f, 1.0f, 1.0f, 1.0f);
            const float em = (e.hit_flash > 0.0f) ? (0.85f * clampf(e.hit_flash * 4.0f, 0.0f, 1.0f)) : 0.14f;
            emit_skinned(ctx, A.skinned_golem, m, g_bones, 8u, 0.52f, 0.35f, em);
        } else if (e.kind == kEnemySkyDrake && A.mesh_drake != 0u) {
            const float bob  = std::sin(t * 3.8f + static_cast<float>(e.id)) * 0.34f;
            const float bank = std::sin(t * 2.1f + static_cast<float>(e.id) * 1.4f) * 0.22f;
            const float pitch= std::cos(t * 2.8f + static_cast<float>(e.id)) * 0.10f;
            mat4_trs(m, e.x, e.y + bob, e.z, pitch, e.yaw, bank, 1.1f, 1.1f, 1.1f);
            const float em = (e.hit_flash > 0.0f) ? 1.1f : 0.20f;
            emit_mesh_v3(ctx, st, A.mesh_drake, m,
                         (e.hit_flash > 0.0f) ? 1.0f : 0.96f,
                         (e.hit_flash > 0.0f) ? 0.52f : 0.78f,
                         (e.hit_flash > 0.0f) ? 0.30f : 0.42f, 1.0f,
                         0.32f, 0.78f, em, 0.7f,
                         0u, 0u, 0u, 1u);
        }
    }

    // 9. Dynamic Physics Props (with real quaternion rotation from Physics3D)
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        const DynProp& dp = st->props[i];
        if (!dp.alive || dp.exploded) continue;
        uint32_t mid = A.mesh_crate;
        float r = 0.90f, g = 0.80f, b = 0.64f;
        float rough = 0.72f, metal = 0.06f, em = 0.0f;
        if (dp.kind == kPropMarbleBlock) {
            mid = A.mesh_marble_block;
            r = 0.86f; g = 0.83f; b = 0.78f;
            rough = 0.50f; metal = 0.04f;
        } else if (dp.kind == kPropBronzeUrn) {
            mid = A.mesh_urn;
            r = 0.86f; g = 0.64f; b = 0.34f;
            rough = 0.32f; metal = 0.82f;
        } else if (dp.kind == kPropSolarBarrel) {
            mid = A.mesh_barrel;
            r = 0.86f; g = 0.34f; b = 0.18f;
            rough = 0.58f; metal = 0.28f;
            em = 0.04f;
        }
        mat4_from_quat_pos_scale(m, dp.qx, dp.qy, dp.qz, dp.qw,
                                 dp.x, dp.y, dp.z,
                                 1.0f, 1.0f, 1.0f);
        emit_mesh_v3(ctx, st, mid, m, r, g, b, 1.0f, rough, metal, em, 0.8f, 0u, 0u, 0u, 1u);
    }

    // 10. Spinning Solar Projectiles
    for (uint32_t i = 0u; i < kMaxProjs; ++i) {
        const Projectile& pr = st->projs[i];
        if (!pr.alive) continue;
        const float sc = (pr.kind == kProjMeteorOrb) ? 1.85f : 1.0f;
        mat4_trs(m, pr.x, pr.y, pr.z, t * 7.5f, t * 9.2f, t * 5.4f, sc, sc, sc);
        emit_mesh_v3(ctx, st, A.mesh_solar_orb, m,
                     1.0f,
                     (pr.kind == kProjMeteorOrb) ? 0.52f : 0.90f,
                     (pr.kind == kProjMeteorOrb) ? 0.14f : 0.34f,
                     1.0f,
                     0.18f, 0.25f, 2.6f, 0.0f,
                     0u, 0u, 0u, 0u);
    }

    // 11. Decals (persistent obelisk & jump-pad runes + dynamic scorch/rune decals)
    if (ctx->emit_decal_3d) {
        // Obelisk golden bronze stone inlay
        {
            GeaiDecal3D d{};
            d.x = kObeliskX; d.y = kObeliskY + 0.045f; d.z = kObeliskZ;
            d.width = 6.8f; d.depth = 6.8f;
            d.rotation_y = t * 0.14f;
            d.r = 0.78f; d.g = 0.62f; d.b = 0.32f; d.a = 0.42f;
            d.texture_id = A.tex_rune;
            ctx->emit_decal_3d(ctx->render_user, &d);
        }
        // Jump-pad carved stone inlays (zero cyan neon)
        for (uint32_t i = 0u; i < 2u; ++i) {
            GeaiDecal3D d{};
            d.x = kJumpPadX[i]; d.y = 0.045f; d.z = kJumpPadZ[i];
            d.width = 3.6f; d.depth = 3.6f;
            d.rotation_y = -t * 0.45f * ((i == 0u) ? 1.0f : -1.0f);
            d.r = 0.78f;
            d.g = 0.62f;
            d.b = 0.32f;
            d.a = 0.42f;
            d.texture_id = A.tex_rune;
            ctx->emit_decal_3d(ctx->render_user, &d);
        }
        // Dynamic scorch / arcane decals
        for (uint32_t i = 0u; i < kMaxDecals; ++i) {
            const Decal& src = st->decals[i];
            if (!src.alive) continue;
            const float fade = clampf(src.life * 0.25f, 0.0f, 1.0f);
            GeaiDecal3D d{};
            d.x = src.x; d.y = src.y; d.z = src.z;
            d.width = src.width; d.depth = src.depth;
            d.rotation_y = src.rot_y;
            d.r = src.r; d.g = src.g; d.b = src.b; d.a = src.a * fade;
            d.texture_id = (src.kind == 1u) ? A.tex_rune : A.tex_scorch;
            ctx->emit_decal_3d(ctx->render_user, &d);
        }
    }

    // 12. Spinning Glowing Billboard Particles (ABI v5.1 emit_billboard_3d_ex)
    if (GEAI_HOST_HAS(ctx, emit_billboard_3d_ex) && ctx->emit_billboard_3d_ex) {
        for (uint32_t i = 0u; i < kMaxParticles; ++i) {
            const Particle& p = st->particles[i];
            if (!p.alive) continue;
            const float norm_life = clampf(p.life / p.max_life, 0.0f, 1.0f);
            const float alpha = p.a * (1.0f - norm_life * norm_life);
            if (alpha <= 0.01f) continue;
            GeaiBillboard3DEx bb{};
            bb.x = p.x; bb.y = p.y; bb.z = p.z;
            bb.size = p.size * (1.0f + norm_life * ((p.blend_mode == 0u) ? 0.65f : 0.15f));
            bb.r = p.r; bb.g = p.g; bb.b = p.b; bb.a = alpha;
            bb.emissive = p.emissive;
            bb.texture_id = A.tex_glow;
            bb.blend_mode = p.blend_mode;
            bb.rotation = p.rot;
            bb.u0 = 0.0f; bb.v0 = 0.0f; bb.u1 = 1.0f; bb.v1 = 1.0f;
            ctx->emit_billboard_3d_ex(ctx->render_user, &bb);
        }
    } else if (ctx->emit_billboard_3d) {
        for (uint32_t i = 0u; i < kMaxParticles; ++i) {
            const Particle& p = st->particles[i];
            if (!p.alive) continue;
            const float norm_life = clampf(p.life / p.max_life, 0.0f, 1.0f);
            const float alpha = p.a * (1.0f - norm_life * norm_life);
            if (alpha <= 0.01f) continue;
            GeaiBillboard3D bb{};
            bb.x = p.x; bb.y = p.y; bb.z = p.z;
            bb.size = p.size;
            bb.r = p.r; bb.g = p.g; bb.b = p.b; bb.a = alpha;
            bb.emissive = p.emissive;
            bb.texture_id = A.tex_glow;
            bb.blend_mode = p.blend_mode;
            ctx->emit_billboard_3d(ctx->render_user, &bb);
        }
    }

    // 13. Debug Gizmos (toggleable via st->show_debug_gizmos)
    if (st->show_debug_gizmos != 0u) {
        if (ctx->emit_line_3d) {
            const float ox = st->hx;
            const float oy = st->hy + 1.45f;
            const float oz = st->hz;
            const float ex = st->aim_has_hit ? st->aim_hit_x : (ox + st->aim_dir_x * 24.0f);
            const float ey = st->aim_has_hit ? st->aim_hit_y : (oy + st->aim_dir_y * 24.0f);
            const float ez = st->aim_has_hit ? st->aim_hit_z : (oz + st->aim_dir_z * 24.0f);
            ctx->emit_line_3d(ctx->render_user, ox, oy, oz, ex, ey, ez, 1.0f, 0.88f, 0.25f);
        }
        if (ctx->emit_sphere_wire_3d) {
            for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
                const EnemyEntity& e = st->enemies[i];
                if (!e.alive) continue;
                const float r = (e.kind == kEnemySkyDrake) ? 1.15f : 1.35f;
                ctx->emit_sphere_wire_3d(ctx->render_user, e.x, e.y + 1.1f, e.z, r, 1.0f, 0.36f, 0.24f);
            }
            for (uint32_t i = 0u; i < 2u; ++i) {
                ctx->emit_sphere_wire_3d(ctx->render_user, kJumpPadX[i], 0.35f, kJumpPadZ[i], 1.5f, 0.28f, 0.92f, 1.0f);
            }
        }
        if (ctx->emit_debug_box_3d) {
            ctx->emit_debug_box_3d(ctx->render_user,
                                   kObeliskX - 1.6f, kObeliskY, kObeliskZ - 1.6f,
                                   kObeliskX + 1.6f, kObeliskY + 7.2f, kObeliskZ + 1.6f,
                                   1.0f, 0.84f, 0.32f);
        }
    }

    return 0;
}

} // namespace solaris
