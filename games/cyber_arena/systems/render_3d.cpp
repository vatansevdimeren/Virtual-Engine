// ============================================================================
// Cyber Arena 3D — System: render_3d (Phase: render)
// ============================================================================
// Owns: games/cyber_arena/systems/render_3d.cpp
// Reads: transform, velocity, health, ai, particles, light, camera, ui
// Writes: camera, light, ui
// After: player_3d, enemies_3d
// ============================================================================

#include "../cyber_arena_state.hpp"

#include <cstdio>

namespace cyber_arena {

namespace {

void emit_hud_text(const GeaiHostContext* ctx,
                   float x,
                   float y,
                   float scale,
                   float r,
                   float g,
                   float b,
                   float a,
                   const char* text) noexcept {
    if (!ctx || !ctx->emit_text || !text) return;
    GeaiDrawText t{};
    t.x = x;
    t.y = y;
    t.scale = scale;
    t.r = r;
    t.g = g;
    t.b = b;
    t.a = a;
    t.text = text;
    ctx->emit_text(ctx->render_user, &t);
}

void emit_spot_light(const GeaiHostContext* ctx,
                     float x, float y, float z,
                     float dx, float dy, float dz,
                     float range,
                     float inner_cos, float outer_cos,
                     float r, float g, float b,
                     float intensity) noexcept {
    if (!ctx || !ctx->emit_spot_light_3d) return;
    const float len_sq = dx * dx + dy * dy + dz * dz;
    if (len_sq < 1e-6f) return;
    const float inv_len = 1.0f / std::sqrt(len_sq);
    GeaiSpotLight3D spot{};
    spot.x = x;
    spot.y = y;
    spot.z = z;
    spot.dir_x = dx * inv_len;
    spot.dir_y = dy * inv_len;
    spot.dir_z = dz * inv_len;
    spot.range = range;
    spot.inner_cos = inner_cos;
    spot.outer_cos = outer_cos;
    spot.r = r;
    spot.g = g;
    spot.b = b;
    spot.intensity = intensity;
    ctx->emit_spot_light_3d(ctx->render_user, &spot);
}

// ----------------------------------------------------------------------------
// Procedural 6-Bone Articulated Cyber-Mech Skinned Mesh Builder
// ----------------------------------------------------------------------------
// Bones:
//   0 = Pelvis / Torso
//   1 = Head / Visor
//   2 = Left Arm
//   3 = Right Arm / Cannon
//   4 = Left Leg
//   5 = Right Leg
// ----------------------------------------------------------------------------

constexpr uint32_t kMechBoneCount = 6u;
constexpr uint32_t kMechMaxVerts  = 240u; // 9 boxes * 24 verts = 216
constexpr uint32_t kMechMaxIdxs   = 360u; // 9 boxes * 36 indices = 324

struct MechMeshBuilder {
    float pos[kMechMaxVerts * 3u];
    float norm[kMechMaxVerts * 3u];
    float uv[kMechMaxVerts * 2u];
    float col[kMechMaxVerts * 4u];
    uint32_t bidx[kMechMaxVerts * 4u];
    float bwt[kMechMaxVerts * 4u];
    uint32_t indices[kMechMaxIdxs];
    uint32_t vert_count;
    uint32_t idx_count;
};

void append_mech_box(MechMeshBuilder& mb,
                     float cx, float cy, float cz,
                     float sx, float sy, float sz,
                     float r, float g, float b,
                     uint32_t bone_id) noexcept {
    if (mb.vert_count + 24u > kMechMaxVerts || mb.idx_count + 36u > kMechMaxIdxs) {
        return;
    }
    const float hx = sx * 0.5f;
    const float hy = sy * 0.5f;
    const float hz = sz * 0.5f;

    struct FaceSpec {
        float nx, ny, nz;
        float corners[4][3];
    };
    const FaceSpec faces[6] = {
        // +Z (front)
        {  0.0f,  0.0f,  1.0f, { { cx - hx, cy - hy, cz + hz }, { cx - hx, cy + hy, cz + hz },
                                 { cx + hx, cy + hy, cz + hz }, { cx + hx, cy - hy, cz + hz } } },
        // -Z (back)
        {  0.0f,  0.0f, -1.0f, { { cx + hx, cy - hy, cz - hz }, { cx + hx, cy + hy, cz - hz },
                                 { cx - hx, cy + hy, cz - hz }, { cx - hx, cy - hy, cz - hz } } },
        // +X (right)
        {  1.0f,  0.0f,  0.0f, { { cx + hx, cy - hy, cz + hz }, { cx + hx, cy + hy, cz + hz },
                                 { cx + hx, cy + hy, cz - hz }, { cx + hx, cy - hy, cz - hz } } },
        // -X (left)
        { -1.0f,  0.0f,  0.0f, { { cx - hx, cy - hy, cz - hz }, { cx - hx, cy + hy, cz - hz },
                                 { cx - hx, cy + hy, cz + hz }, { cx - hx, cy - hy, cz + hz } } },
        // +Y (top)
        {  0.0f,  1.0f,  0.0f, { { cx - hx, cy + hy, cz + hz }, { cx - hx, cy + hy, cz - hz },
                                 { cx + hx, cy + hy, cz - hz }, { cx + hx, cy + hy, cz + hz } } },
        // -Y (bottom)
        {  0.0f, -1.0f,  0.0f, { { cx - hx, cy - hy, cz - hz }, { cx - hx, cy - hy, cz + hz },
                                 { cx + hx, cy - hy, cz + hz }, { cx + hx, cy - hy, cz - hz } } }
    };
    const float face_uv[4][2] = { { 0.0f, 1.0f }, { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f } };

    for (uint32_t f = 0u; f < 6u; ++f) {
        const uint32_t base_v = mb.vert_count;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t vi = base_v + c;
            mb.pos[vi * 3u + 0u] = faces[f].corners[c][0];
            mb.pos[vi * 3u + 1u] = faces[f].corners[c][1];
            mb.pos[vi * 3u + 2u] = faces[f].corners[c][2];

            mb.norm[vi * 3u + 0u] = faces[f].nx;
            mb.norm[vi * 3u + 1u] = faces[f].ny;
            mb.norm[vi * 3u + 2u] = faces[f].nz;

            mb.uv[vi * 2u + 0u] = face_uv[c][0];
            mb.uv[vi * 2u + 1u] = face_uv[c][1];

            mb.col[vi * 4u + 0u] = r;
            mb.col[vi * 4u + 1u] = g;
            mb.col[vi * 4u + 2u] = b;
            mb.col[vi * 4u + 3u] = 1.0f;

            mb.bidx[vi * 4u + 0u] = bone_id;
            mb.bidx[vi * 4u + 1u] = 0u;
            mb.bidx[vi * 4u + 2u] = 0u;
            mb.bidx[vi * 4u + 3u] = 0u;

            mb.bwt[vi * 4u + 0u] = 1.0f;
            mb.bwt[vi * 4u + 1u] = 0.0f;
            mb.bwt[vi * 4u + 2u] = 0.0f;
            mb.bwt[vi * 4u + 3u] = 0.0f;
        }
        mb.vert_count += 4u;

        // Clockwise front-face indices in left-handed coordinates
        mb.indices[mb.idx_count + 0u] = base_v + 0u;
        mb.indices[mb.idx_count + 1u] = base_v + 1u;
        mb.indices[mb.idx_count + 2u] = base_v + 2u;
        mb.indices[mb.idx_count + 3u] = base_v + 0u;
        mb.indices[mb.idx_count + 4u] = base_v + 2u;
        mb.indices[mb.idx_count + 5u] = base_v + 3u;
        mb.idx_count += 6u;
    }
}

uint32_t build_cyber_mech_skinned_mesh(const GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->create_skinned_mesh_3d) return 0u;

    MechMeshBuilder mb{};
    // Bone 0: Pelvis & Armored Torso
    append_mech_box(mb,  0.00f, 0.68f, 0.00f, 0.62f, 0.24f, 0.42f, 0.18f, 0.26f, 0.38f, 0u);
    append_mech_box(mb,  0.00f, 1.12f, 0.00f, 0.88f, 0.68f, 0.54f, 0.12f, 0.80f, 0.94f, 0u);
    // Bone 1: Head & Glowing Visor
    append_mech_box(mb,  0.00f, 1.66f, 0.02f, 0.48f, 0.36f, 0.44f, 0.16f, 0.54f, 0.72f, 1u);
    append_mech_box(mb,  0.00f, 1.68f, 0.26f, 0.40f, 0.11f, 0.08f, 0.35f, 1.00f, 1.00f, 1u);
    // Bone 2: Left Arm
    append_mech_box(mb, -0.62f, 1.04f, 0.02f, 0.28f, 0.68f, 0.30f, 0.22f, 0.62f, 0.80f, 2u);
    // Bone 3: Right Arm & Plasma Cannon
    append_mech_box(mb,  0.62f, 1.12f, 0.02f, 0.30f, 0.46f, 0.32f, 0.26f, 0.74f, 0.92f, 3u);
    append_mech_box(mb,  0.62f, 1.08f, 0.44f, 0.18f, 0.18f, 0.64f, 0.32f, 0.98f, 1.00f, 3u);
    // Bone 4: Left Leg
    append_mech_box(mb, -0.24f, 0.34f, 0.00f, 0.28f, 0.68f, 0.34f, 0.16f, 0.32f, 0.46f, 4u);
    // Bone 5: Right Leg
    append_mech_box(mb,  0.24f, 0.34f, 0.00f, 0.28f, 0.68f, 0.34f, 0.16f, 0.32f, 0.46f, 5u);

    return ctx->create_skinned_mesh_3d(
        ctx->render_user,
        mb.pos,
        mb.norm,
        mb.uv,
        mb.col,
        mb.bidx,
        mb.bwt,
        mb.vert_count,
        mb.indices,
        mb.idx_count);
}

Mat4 make_bone_pivot_matrix(float px, float py, float pz,
                            float rx, float ry, float rz,
                            float tx, float ty, float tz) noexcept {
    Mat4 m = mat4_translation(-px, -py, -pz);
    if (rx != 0.0f) m = mat4_mul(m, mat4_rotation_x(rx));
    if (ry != 0.0f) m = mat4_mul(m, mat4_rotation_y(ry));
    if (rz != 0.0f) m = mat4_mul(m, mat4_rotation_z(rz));
    m = mat4_mul(m, mat4_translation(px + tx, py + ty, pz + tz));
    return m;
}

} // namespace

int ca_tick_render_3d(GeaiHostContext* ctx) {
    CyberArenaState* s = ensure_state(ctx);
    if (!s) return -1;

    const float t = s->elapsed_sec;

    // ------------------------------------------------------------------------
    // 1. Configure 3D Perspective Camera
    // ------------------------------------------------------------------------
    if (ctx->set_camera_3d) {
        const float shake_amp = s->camera_shake * 0.42f;
        const float shake_x = shake_amp * std::sin(t * 53.0f);
        const float shake_y = shake_amp * std::cos(t * 47.0f);

        GeaiCamera3D cam{};
        cam.px = s->player_x * 0.30f + shake_x;
        cam.py = 14.0f + shake_y;
        cam.pz = s->player_z * 0.22f - 18.0f;
        cam.tx = s->player_x * 0.22f;
        cam.ty = 0.85f;
        cam.tz = s->player_z * 0.18f;
        cam.ux = 0.0f;
        cam.uy = 1.0f;
        cam.uz = 0.0f;
        cam.fov_deg = 52.0f;
        cam.near_z = 0.2f;
        cam.far_z = 120.0f;
        ctx->set_camera_3d(ctx->render_user, &cam);
    }

    // ------------------------------------------------------------------------
    // 2. Dynamic Colored 3D Point Lights (6 Active Lights)
    // ------------------------------------------------------------------------
    const float dash_boost = (s->player_dash_timer > 0.0f) ? 1.4f : 0.0f;
    emit_light_3d(ctx,
                  s->player_x, s->player_y + 1.3f, s->player_z,
                  12.5f,
                  0.10f, 0.92f, 1.0f,
                  2.3f + dash_boost);

    // Lead / Boss Drone magenta glow
    bool boss_light_emitted = false;
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        if (s->drones[i].active) {
            const Drone3D& d = s->drones[i];
            emit_light_3d(ctx,
                          d.x, d.y + 0.9f, d.z,
                          d.is_boss ? 14.0f : 10.5f,
                          1.0f, 0.14f, 0.62f,
                          d.is_boss ? 2.6f : 1.9f);
            boss_light_emitted = true;
            break;
        }
    }
    if (!boss_light_emitted) {
        emit_light_3d(ctx, 0.0f, 2.5f, 4.0f, 11.0f, 1.0f, 0.18f, 0.68f, 1.4f);
    }

    // Central energy obelisk pulsing violet light
    const float obelisk_pulse = 1.85f + 0.45f * std::sin(t * 3.8f);
    emit_light_3d(ctx, 0.0f, 3.6f, 0.0f, 15.0f, 0.55f, 0.28f, 1.0f, obelisk_pulse);

    // Warm amber corner beacons (far corners)
    emit_light_3d(ctx, -kPillarOffset, 5.6f,  kPillarOffset, 13.0f, 1.0f, 0.62f, 0.14f, 1.85f);
    emit_light_3d(ctx,  kPillarOffset, 5.6f,  kPillarOffset, 13.0f, 1.0f, 0.62f, 0.14f, 1.85f);

    // Dynamic combat flash OR foreground amber-teal fill light
    if (s->flash_intensity > 0.08f) {
        emit_light_3d(ctx,
                      s->flash_x, s->flash_y + 0.8f, s->flash_z,
                      11.0f,
                      s->flash_r, s->flash_g, s->flash_b,
                      s->flash_intensity);
    } else {
        emit_light_3d(ctx, 0.0f, 4.8f, -kPillarOffset, 14.0f, 0.18f, 0.72f, 0.95f, 1.35f);
    }

    // ------------------------------------------------------------------------
    // 2b. Dramatic 3D Spot Lights (ABI v4.11)
    // ------------------------------------------------------------------------
    const float hero_feet_y = s->player_y - kPlayerCapsuleFeetOffset;
    const float aim_dx = std::sin(s->player_yaw);
    const float aim_dz = std::cos(s->player_yaw);
    // Player directional headlamp cone
    emit_spot_light(ctx,
                    s->player_x + aim_dx * 0.45f,
                    hero_feet_y + 1.55f,
                    s->player_z + aim_dz * 0.45f,
                    aim_dx * 0.94f, -0.34f, aim_dz * 0.94f,
                    19.0f,
                    0.88f, 0.72f,
                    0.50f, 0.96f, 1.00f,
                    3.6f);

    // Overhead sweeping magenta arena spotlight
    emit_spot_light(ctx,
                    -5.5f, 11.5f, -3.5f,
                    0.35f + 0.42f * std::sin(t * 0.75f), -0.88f, 0.25f + 0.35f * std::cos(t * 0.65f),
                    28.0f,
                    0.84f, 0.65f,
                    1.00f, 0.22f, 0.68f,
                    3.2f);

    // Overhead warm amber pillar beacon spotlight
    emit_spot_light(ctx,
                    6.5f, 11.5f, 5.5f,
                    -0.38f + 0.28f * std::cos(t * 0.55f), -0.86f, -0.32f + 0.28f * std::sin(t * 0.62f),
                    28.0f,
                    0.84f, 0.65f,
                    1.00f, 0.66f, 0.20f,
                    2.8f);

    // ------------------------------------------------------------------------
    // 3. 3D Neon Arena Floor, Perimeter Rails & 4 Corner Cyber-Pillars
    // ------------------------------------------------------------------------
    emit_mesh(ctx, GEAI_MESH_PLANE,
              mat4_srt(26.0f, 1.0f, 26.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f),
              0.08f, 0.11f, 0.20f);

    // Subtle glowing arena boundary rails
    emit_mesh(ctx, GEAI_MESH_CUBE,
              mat4_srt(25.4f, 0.28f, 0.35f, 0.0f, 0.0f, 0.0f, 0.0f, 0.14f,  kArenaHalfSize),
              0.12f, 0.75f, 0.98f);
    emit_mesh(ctx, GEAI_MESH_CUBE,
              mat4_srt(25.4f, 0.28f, 0.35f, 0.0f, 0.0f, 0.0f, 0.0f, 0.14f, -kArenaHalfSize),
              0.12f, 0.75f, 0.98f);
    emit_mesh(ctx, GEAI_MESH_CUBE,
              mat4_srt(0.35f, 0.28f, 25.4f, 0.0f, 0.0f, 0.0f, -kArenaHalfSize, 0.14f, 0.0f),
              0.42f, 0.30f, 0.96f);
    emit_mesh(ctx, GEAI_MESH_CUBE,
              mat4_srt(0.35f, 0.28f, 25.4f, 0.0f, 0.0f, 0.0f,  kArenaHalfSize, 0.14f, 0.0f),
              0.42f, 0.30f, 0.96f);

    // 4 Corner cyber-pillars (cylinder body + glowing amber beacon cap)
    for (uint32_t i = 0u; i < kPillarCount; ++i) {
        const float px = kPillarPositions[i].x;
        const float pz = kPillarPositions[i].y;
        emit_mesh(ctx, GEAI_MESH_CYLINDER,
                  mat4_srt(1.25f, 4.8f, 1.25f, 0.0f, 0.0f, 0.0f, px, 2.4f, pz),
                  0.16f, 0.22f, 0.36f);
        const float cap_rot = t * 1.4f + static_cast<float>(i) * 0.8f;
        emit_mesh(ctx, GEAI_MESH_CUBE,
                  mat4_srt(1.10f, 0.65f, 1.10f, 0.0f, cap_rot, 0.0f, px, 5.15f, pz),
                  1.0f, 0.68f, 0.16f);
    }

    // ------------------------------------------------------------------------
    // 4. Central Energy Obelisk (Pedestal + Rotating Floating Core)
    // ------------------------------------------------------------------------
    emit_mesh(ctx, GEAI_MESH_CUBE,
              mat4_srt(3.0f, 0.85f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.425f, 0.0f),
              0.14f, 0.18f, 0.32f);

    const float ob_bob = 2.85f + 0.30f * std::sin(t * 2.4f);
    emit_mesh(ctx, GEAI_MESH_CUBE,
              mat4_srt(1.45f, 2.75f, 1.45f, 0.18f, t * 0.95f, 0.18f, 0.0f, ob_bob, 0.0f),
              0.52f, 0.28f, 1.0f);

    // Orbiting cyan energy ring cube around obelisk
    emit_mesh(ctx, GEAI_MESH_CUBE,
              mat4_srt(2.35f, 0.24f, 2.35f, 0.0f, -t * 1.6f, 0.0f, 0.0f, 1.45f, 0.0f),
              0.15f, 0.90f, 1.0f);

    // ------------------------------------------------------------------------
    // 5. Player Articulated 6-Bone GPU-Skinned 3D Cyber-Mech (ABI v4.8 / v4.11)
    // ------------------------------------------------------------------------
    if (s->hero_skinned_mesh_id == 0u && ctx->create_skinned_mesh_3d) {
        s->hero_skinned_mesh_id = build_cyber_mech_skinned_mesh(ctx);
    }

    const float flash = s->player_hurt_flash;
    if (s->hero_skinned_mesh_id != 0u && (ctx->emit_mesh_3d_skinned_pbr_v2 || ctx->emit_mesh_3d_skinned)) {
        const float hspeed = std::sqrt(s->player_vx * s->player_vx + s->player_vz * s->player_vz);
        const float stride_amp = (s->player_grounded != 0u) ? clampf(hspeed / kPlayerSpeed, 0.0f, 1.0f) : 0.25f;
        const float stride = std::sin(s->walk_phase) * stride_amp;
        const float bob = 0.045f * std::fabs(std::sin(s->walk_phase)) * stride_amp;
        const float lean_x = (s->player_dash_timer > 0.0f) ? 0.22f : (0.06f * stride_amp);
        const float recoil = clampf(s->player_fire_cd / kPlayerFireCD, 0.0f, 1.0f);

        Mat4 bone_mats[kMechBoneCount];
        bone_mats[0] = make_bone_pivot_matrix( 0.00f, 0.90f, 0.00f, lean_x, 0.0f, 0.0f, 0.0f, bob, 0.0f);
        bone_mats[1] = make_bone_pivot_matrix( 0.00f, 1.48f, 0.00f, 0.0f, 0.18f * std::sin(t * 1.35f), 0.0f, 0.0f, bob, 0.0f);
        bone_mats[2] = make_bone_pivot_matrix(-0.62f, 1.32f, 0.00f, -stride * 0.55f, 0.0f, 0.0f, 0.0f, bob, 0.0f);
        bone_mats[3] = make_bone_pivot_matrix( 0.62f, 1.32f, 0.00f, -0.08f + stride * 0.15f + recoil * 0.16f, 0.0f, 0.0f, 0.0f, bob, -recoil * 0.16f);
        bone_mats[4] = make_bone_pivot_matrix(-0.24f, 0.68f, 0.00f,  stride * 0.62f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        bone_mats[5] = make_bone_pivot_matrix( 0.24f, 0.68f, 0.00f, -stride * 0.62f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);

        float bone_floats[kMechBoneCount * 16u];
        for (uint32_t bi = 0u; bi < kMechBoneCount; ++bi) {
            std::memcpy(&bone_floats[bi * 16u], bone_mats[bi].m, sizeof(float) * 16u);
        }

        const Mat4 hero_model = mat4_srt(1.0f, 1.0f, 1.0f,
                                         0.0f, s->player_yaw, 0.0f,
                                         s->player_x, hero_feet_y, s->player_z);

        const float emissive_boost = (s->player_dash_timer > 0.0f) ? 0.85f : (0.28f + 0.55f * flash);
        if (ctx->emit_mesh_3d_skinned_pbr_v2) {
            GeaiSkinnedMesh3DPbrV2Instance sk{};
            sk.skinned_mesh_id = s->hero_skinned_mesh_id;
            std::memcpy(sk.model_mat4, hero_model.m, sizeof(sk.model_mat4));
            sk.bone_matrices_16 = bone_floats;
            sk.bone_count = kMechBoneCount;
            sk.roughness = 0.32f;
            sk.metallic = 0.72f;
            sk.emissive = emissive_boost;
            sk.normal_scale = 1.0f;
            sk.albedo_tex_id = 0u;
            sk.normal_tex_id = 0u;
            sk.orm_tex_id = 0u;
            sk.emissive_tex_id = 0u;
            sk.alpha_mode = 0u;
            sk.alpha_cutoff = 0.5f;
            sk.double_sided = 1u;
            ctx->emit_mesh_3d_skinned_pbr_v2(ctx->render_user, &sk);
        } else {
            GeaiSkinnedMesh3DInstance sk{};
            sk.skinned_mesh_id = s->hero_skinned_mesh_id;
            std::memcpy(sk.model_mat4, hero_model.m, sizeof(sk.model_mat4));
            sk.bone_matrices_16 = bone_floats;
            sk.bone_count = kMechBoneCount;
            sk.roughness = 0.32f;
            sk.metallic = 0.72f;
            sk.emissive = emissive_boost;
            sk.normal_scale = 1.0f;
            sk.albedo_tex_id = 0u;
            sk.normal_tex_id = 0u;
            sk.orm_tex_id = 0u;
            ctx->emit_mesh_3d_skinned(ctx->render_user, &sk);
        }
    } else {
        // Fallback primitive hover-craft when GPU skinning callback is unavailable
        const float hull_r = 0.12f + 0.88f * flash;
        const float hull_g = 0.92f - 0.55f * flash;
        const float hull_b = 1.00f - 0.70f * flash;

        emit_mesh(ctx, GEAI_MESH_CUBE,
                  mat4_srt(1.25f, 0.40f, 1.75f, 0.0f, s->player_yaw, 0.0f,
                           s->player_x, s->player_y, s->player_z),
                  hull_r, hull_g, hull_b);
        emit_mesh(ctx, GEAI_MESH_SPHERE,
                  mat4_srt(0.65f, 0.42f, 0.72f, 0.0f, s->player_yaw, 0.0f,
                           s->player_x, s->player_y + 0.28f, s->player_z),
                  0.82f, 0.98f, 1.0f);

        const float cos_y = std::cos(s->player_yaw);
        const float sin_y = std::sin(s->player_yaw);
        const float pod_off = 0.78f;
        const float thr_r = (s->player_dash_timer > 0.0f) ? 1.0f : 0.10f;
        const float thr_g = (s->player_dash_timer > 0.0f) ? 0.85f : 0.78f;
        const float thr_b = (s->player_dash_timer > 0.0f) ? 0.25f : 0.98f;
        emit_mesh(ctx, GEAI_MESH_CYLINDER,
                  mat4_srt(0.32f, 1.10f, 0.32f, kPi * 0.5f, s->player_yaw, 0.0f,
                           s->player_x + cos_y * pod_off, s->player_y - 0.04f, s->player_z - sin_y * pod_off),
                  thr_r, thr_g, thr_b);
        emit_mesh(ctx, GEAI_MESH_CYLINDER,
                  mat4_srt(0.32f, 1.10f, 0.32f, kPi * 0.5f, s->player_yaw, 0.0f,
                           s->player_x - cos_y * pod_off, s->player_y - 0.04f, s->player_z + sin_y * pod_off),
                  thr_r, thr_g, thr_b);
    }

    // ------------------------------------------------------------------------
    // 6. Floating Orbiting Enemy Drones (Crimson / Magenta Spheres + Rings)
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        const Drone3D& d = s->drones[i];
        if (!d.active) continue;

        const float hf = d.hurt_flash;
        const float core_scale = d.is_boss ? 1.85f : 1.15f;
        const float cr = 1.0f;
        const float cg = (d.is_boss ? 0.12f : 0.20f) + 0.80f * hf;
        const float cb = (d.is_boss ? 0.62f : 0.36f) + 0.55f * hf;

        emit_mesh(ctx, GEAI_MESH_SPHERE,
                  mat4_srt(core_scale, core_scale, core_scale, 0.0f, t * 1.5f, 0.0f,
                           d.x, d.y, d.z),
                  cr, cg, cb);

        // Spinning equatorial armor fin
        const float ring_w = d.is_boss ? 2.55f : 1.65f;
        const float ring_spin = t * (d.is_boss ? 2.6f : 3.4f) + static_cast<float>(i);
        emit_mesh(ctx, GEAI_MESH_CUBE,
                  mat4_srt(ring_w, 0.22f, 0.42f, 0.0f, ring_spin, 0.0f,
                           d.x, d.y, d.z),
                  0.95f, 0.25f + 0.65f * hf, 0.85f);
    }

    // ------------------------------------------------------------------------
    // 7. Player Cyan Plasma Bolts & Enemy Crimson Orbs
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        const Bolt3D& b = s->player_bolts[i];
        if (!b.active) continue;
        emit_mesh(ctx, GEAI_MESH_SPHERE,
                  mat4_srt(0.46f, 0.46f, 0.46f, 0.0f, 0.0f, 0.0f, b.x, b.y, b.z),
                  0.22f, 0.98f, 1.0f);
    }

    for (uint32_t i = 0u; i < kMaxEnemyOrbs; ++i) {
        const Bolt3D& o = s->enemy_orbs[i];
        if (!o.active) continue;
        emit_mesh(ctx, GEAI_MESH_SPHERE,
                  mat4_srt(0.52f, 0.52f, 0.52f, 0.0f, 0.0f, 0.0f, o.x, o.y, o.z),
                  1.0f, 0.34f, 0.16f);
    }

    // ------------------------------------------------------------------------
    // 8. 3D Spark Particles
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kMaxSparks; ++i) {
        const Spark3D& p = s->sparks[i];
        if (!p.active) continue;
        const float life_ratio = clampf(p.life / (p.max_life > 1e-4f ? p.max_life : 1.0f), 0.15f, 1.0f);
        const float sz = p.size * life_ratio;
        const float spin = t * 9.0f + static_cast<float>(i);
        emit_mesh(ctx, GEAI_MESH_CUBE,
                  mat4_srt(sz, sz, sz, spin, spin * 0.7f, 0.0f, p.x, p.y, p.z),
                  p.r, p.g, p.b);
    }

    // ------------------------------------------------------------------------
    // 9. Crisp GPU Screen-Space HUD Text
    // ------------------------------------------------------------------------
    emit_hud_text(ctx, 14.0f, 12.0f, 2.0f, 0.18f, 0.95f, 1.0f, 1.0f, "CYBER ARENA 3D");

    char stats_buf[128];
    const unsigned int hp_u = static_cast<unsigned int>(s->player_hp + 0.5f);
    const unsigned int drones_u = static_cast<unsigned int>(count_active_drones(*s));
    std::snprintf(stats_buf, sizeof(stats_buf),
                  "HP:%u  DRONES:%u  SCORE:%u  WAVE:%u",
                  hp_u,
                  drones_u,
                  static_cast<unsigned int>(s->score),
                  static_cast<unsigned int>(s->wave));

    const float hp_r = (s->player_hp > 40.0f) ? 0.88f : 1.0f;
    const float hp_g = (s->player_hp > 40.0f) ? 0.96f : 0.35f;
    const float hp_b = (s->player_hp > 40.0f) ? 1.00f : 0.30f;
    emit_hud_text(ctx, 14.0f, 36.0f, 1.5f, hp_r, hp_g, hp_b, 1.0f, stats_buf);

    if (s->game_over != 0u) {
        emit_hud_text(ctx, 210.0f, 165.0f, 2.4f, 1.0f, 0.25f, 0.35f, 1.0f, "HULL BREACHED");
    } else if (s->autopilot_active != 0u) {
        emit_hud_text(ctx, 14.0f, 340.0f, 1.2f, 0.55f, 0.82f, 0.95f, 0.9f, "AUTOPILOT  WASD/SPACE/SHIFT TO PLAY");
    } else {
        emit_hud_text(ctx, 14.0f, 340.0f, 1.2f, 0.55f, 0.95f, 0.78f, 0.9f, "WASD MOVE  SPACE FIRE  SHIFT DASH");
    }

    return 0;
}

} // namespace cyber_arena
