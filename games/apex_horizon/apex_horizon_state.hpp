#pragma once
// ============================================================================
// Apex Horizon 3D — Shared POD Persistent State & Terrain/Math Helpers
// ============================================================================
// ABI v4.2 Showcase: 3D procedural terrain, 4-wheel off-road rover, directional
// shadows, procedural golden-hour skybox, PBR materials, GPU-instanced props,
// 3D billboard particles, and HD HUD.
//
// Rules:
// - Pure C++20, zero heap allocations in tick, zero mutable global state.
// - Entire POD state lives inside ctx->persistent_state and survives hot-reload.
// - Deterministic fixed-step simulation with FNV-1a 64-bit state_hash.
// - Zero warnings under MSVC /W4 /WX /permissive- /fp:precise.
// ============================================================================

#include "geai/module_api.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace apex_horizon {

// ----------------------------------------------------------------------------
// Constants & World Layout
// ----------------------------------------------------------------------------

constexpr uint32_t kStateMagic   = 0x41505833u; // 'APX3'
constexpr uint32_t kStateVersion = 1u;

constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

constexpr float    kTerrainHalfExtent = 40.0f;
constexpr uint32_t kTerrainGrid       = 33u;
constexpr uint32_t kTerrainVertCount  = kTerrainGrid * kTerrainGrid;
constexpr uint32_t kTerrainIndexCount = (kTerrainGrid - 1u) * (kTerrainGrid - 1u) * 6u;

constexpr float kWorldPlayLimit = 32.0f;

constexpr uint32_t kBeaconCount  = 12u;
constexpr uint32_t kBoulderCount = 32u;
constexpr uint32_t kSpireCount   = 24u;
constexpr uint32_t kMaxParticles = 32u;

constexpr float kRoverMaxSpeed    = 18.0f;
constexpr float kRoverBoostSpeed  = 29.0f;
constexpr float kRoverAccel       = 22.0f;
constexpr float kRoverDrag        = 2.6f;
constexpr float kRoverTurnRate    = 2.15f;
constexpr float kRoverRadius      = 1.15f;
constexpr float kRoverWheelRadius = 0.42f;
constexpr float kBeaconPickupDist = 2.4f;

// ----------------------------------------------------------------------------
// Math Helpers (Row-Vector, Row-Major DirectX Convention)
// ----------------------------------------------------------------------------

inline float clampf(float v, float lo, float hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float lerpf(float a, float b, float t) noexcept {
    return a + (b - a) * t;
}

inline float wrap_angle(float rad) noexcept {
    while (rad > kPi) rad -= kTwoPi;
    while (rad < -kPi) rad += kTwoPi;
    return rad;
}

struct Mat4 {
    float m[16];
};

inline Mat4 mat4_identity() noexcept {
    Mat4 out{};
    out.m[0]  = 1.0f;
    out.m[5]  = 1.0f;
    out.m[10] = 1.0f;
    out.m[15] = 1.0f;
    return out;
}

inline Mat4 mat4_translation(float tx, float ty, float tz) noexcept {
    Mat4 out = mat4_identity();
    out.m[12] = tx;
    out.m[13] = ty;
    out.m[14] = tz;
    return out;
}

inline Mat4 mat4_scale(float sx, float sy, float sz) noexcept {
    Mat4 out{};
    out.m[0]  = sx;
    out.m[5]  = sy;
    out.m[10] = sz;
    out.m[15] = 1.0f;
    return out;
}

inline Mat4 mat4_rotation_x(float rad) noexcept {
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    Mat4 out = mat4_identity();
    out.m[5]  =  c;
    out.m[6]  =  s;
    out.m[9]  = -s;
    out.m[10] =  c;
    return out;
}

inline Mat4 mat4_rotation_y(float rad) noexcept {
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    Mat4 out = mat4_identity();
    out.m[0]  =  c;
    out.m[2]  = -s;
    out.m[8]  =  s;
    out.m[10] =  c;
    return out;
}

inline Mat4 mat4_rotation_z(float rad) noexcept {
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    Mat4 out = mat4_identity();
    out.m[0] =  c;
    out.m[1] =  s;
    out.m[4] = -s;
    out.m[5] =  c;
    return out;
}

inline Mat4 mat4_mul(const Mat4& a, const Mat4& b) noexcept {
    Mat4 out{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            float sum = 0.0f;
            for (uint32_t k = 0u; k < 4u; ++k) {
                sum += a.m[r * 4u + k] * b.m[k * 4u + c];
            }
            out.m[r * 4u + c] = sum;
        }
    }
    return out;
}

inline Mat4 mat4_srt(float sx, float sy, float sz,
                     float rx, float ry, float rz,
                     float tx, float ty, float tz) noexcept {
    Mat4 m = mat4_scale(sx, sy, sz);
    if (rx != 0.0f) m = mat4_mul(m, mat4_rotation_x(rx));
    if (ry != 0.0f) m = mat4_mul(m, mat4_rotation_y(ry));
    if (rz != 0.0f) m = mat4_mul(m, mat4_rotation_z(rz));
    m = mat4_mul(m, mat4_translation(tx, ty, tz));
    return m;
}

// ----------------------------------------------------------------------------
// Procedural Rolling Canyon Terrain
// ----------------------------------------------------------------------------

inline float terrain_height(float x, float z) noexcept {
    // Gentle winding canyon road corridor near X = 4.5 * sin(z * 0.09)
    const float road_center_x = 4.5f * std::sin(z * 0.09f);
    const float dist_from_road = std::fabs(x - road_center_x);
    const float road_mask = clampf((dist_from_road - 4.0f) / 14.0f, 0.0f, 1.0f);
    const float smooth_mask = road_mask * road_mask * (3.0f - 2.0f * road_mask);

    // Multi-frequency rolling hills
    const float hill_a = std::sin(x * 0.085f + 0.4f) * std::cos(z * 0.075f - 0.2f) * 3.4f;
    const float hill_b = std::sin(x * 0.16f - z * 0.11f) * 1.15f;
    const float hill_c = std::cos(x * 0.27f + z * 0.21f) * 0.35f;
    const float valley_undulation = std::sin(z * 0.08f) * 0.55f + std::cos(x * 0.06f) * 0.35f;

    // Canyon walls rising smoothly near world edges
    const float edge_dist = std::sqrt(x * x + z * z) / kTerrainHalfExtent;
    const float rim = clampf((edge_dist - 0.62f) / 0.38f, 0.0f, 1.0f);
    const float rim_lift = rim * rim * 6.5f;

    return valley_undulation + (hill_a + hill_b + hill_c) * smooth_mask + rim_lift;
}

inline void terrain_normal(float x, float z, float& nx, float& ny, float& nz) noexcept {
    const float eps = 0.6f;
    const float h_l = terrain_height(x - eps, z);
    const float h_r = terrain_height(x + eps, z);
    const float h_d = terrain_height(x, z - eps);
    const float h_u = terrain_height(x, z + eps);

    nx = h_l - h_r;
    ny = 2.0f * eps;
    nz = h_d - h_u;

    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-6f) {
        const float inv = 1.0f / len;
        nx *= inv;
        ny *= inv;
        nz *= inv;
    } else {
        nx = 0.0f;
        ny = 1.0f;
        nz = 0.0f;
    }
}

// ----------------------------------------------------------------------------
// POD Entities & Persistent State
// ----------------------------------------------------------------------------

struct Beacon3D {
    float x;
    float y;
    float z;
    float phase;
    uint32_t collected;
};

struct Prop3D {
    float x;
    float y;
    float z;
    float sx;
    float sy;
    float sz;
    float rot_y;
    float radius;
};

struct Particle3D {
    float x;
    float y;
    float z;
    float vx;
    float vy;
    float vz;
    float r;
    float g;
    float b;
    float size;
    float life;
    float max_life;
    uint32_t additive;
    uint32_t active;
};

struct ApexHorizonState {
    uint32_t magic;
    uint32_t version;
    uint32_t rng_state;
    uint32_t reload_count;
    uint32_t tick_count;
    float    elapsed_sec;

    // Uploaded procedural terrain mesh handle (0 = needs creation)
    uint32_t terrain_mesh_id;

    // Rover kinematics
    float rover_x;
    float rover_y;
    float rover_z;
    float rover_vx;
    float rover_vz;
    float rover_speed;
    float rover_yaw;
    float rover_pitch;
    float rover_roll;
    float steer_angle;
    float wheel_spin;
    float nitro;
    float nitro_active;
    float dust_timer;
    float beacon_flash;

    // Camera state
    float cam_x;
    float cam_y;
    float cam_z;
    float cam_tx;
    float cam_ty;
    float cam_tz;

    // Progression & telemetry
    uint32_t beacons_collected;
    uint32_t total_score;
    uint32_t lap_count;
    uint32_t manual_override;
    uint32_t target_beacon_idx;

    // World props & entities (fixed-size POD arrays)
    Beacon3D   beacons[kBeaconCount];
    Prop3D     boulders[kBoulderCount];
    Prop3D     spires[kSpireCount];
    Particle3D particles[kMaxParticles];
};

static_assert(std::is_trivially_copyable_v<ApexHorizonState>,
              "ApexHorizonState must remain trivially copyable for snapshot/hot-reload.");

// ----------------------------------------------------------------------------
// Deterministic PRNG (xorshift32)
// ----------------------------------------------------------------------------

inline uint32_t next_u32(ApexHorizonState& s) noexcept {
    uint32_t x = s.rng_state;
    if (x == 0u) x = 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s.rng_state = x;
    return x;
}

inline float rand_range(ApexHorizonState& s, float lo, float hi) noexcept {
    const float t = static_cast<float>(next_u32(s) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    return lo + (hi - lo) * t;
}

// ----------------------------------------------------------------------------
// State Access & Initialization
// ----------------------------------------------------------------------------

inline ApexHorizonState* get_state(GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(ApexHorizonState)) {
        return nullptr;
    }
    return static_cast<ApexHorizonState*>(ctx->persistent_state);
}

inline const ApexHorizonState* get_const_state(const GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(ApexHorizonState)) {
        return nullptr;
    }
    return static_cast<const ApexHorizonState*>(ctx->persistent_state);
}

inline void populate_beacons(ApexHorizonState* s) noexcept {
    for (uint32_t i = 0u; i < kBeaconCount; ++i) {
        const float angle = (static_cast<float>(i) / static_cast<float>(kBeaconCount)) * kTwoPi;
        const float radius = 14.5f + 3.8f * std::sin(angle * 2.0f);
        const float bx = std::sin(angle) * radius;
        const float bz = std::cos(angle) * radius;
        s->beacons[i].x = bx;
        s->beacons[i].z = bz;
        s->beacons[i].y = terrain_height(bx, bz) + 1.35f;
        s->beacons[i].phase = static_cast<float>(i) * 0.55f;
        s->beacons[i].collected = 0u;
    }
    s->beacons_collected = 0u;
    s->target_beacon_idx = 0u;
}

inline void init_fresh_state(ApexHorizonState* s) noexcept {
    std::memset(s, 0, sizeof(ApexHorizonState));
    s->magic     = kStateMagic;
    s->version   = kStateVersion;
    s->rng_state = 0x2026A7E5u;

    // Spawn rover on the scenic valley loop facing forward
    s->rover_x   = 0.0f;
    s->rover_z   = -14.0f;
    s->rover_y   = terrain_height(s->rover_x, s->rover_z);
    s->rover_yaw = 1.05f;
    s->rover_speed = 9.0f;
    s->nitro     = 1.0f;
    s->lap_count = 1u;

    s->cam_x  = s->rover_x - std::sin(s->rover_yaw) * 8.5f;
    s->cam_y  = s->rover_y + 4.4f;
    s->cam_z  = s->rover_z - std::cos(s->rover_yaw) * 8.5f;
    s->cam_tx = s->rover_x;
    s->cam_ty = s->rover_y + 1.1f;
    s->cam_tz = s->rover_z;

    populate_beacons(s);

    // 32 canyon boulders/pillars scattered around slopes & outer ring
    for (uint32_t i = 0u; i < kBoulderCount; ++i) {
        const float ring = (i < 18u) ? rand_range(*s, 21.0f, 34.0f) : rand_range(*s, 5.5f, 11.0f);
        const float angle = (static_cast<float>(i) / static_cast<float>(kBoulderCount)) * kTwoPi +
                            rand_range(*s, -0.18f, 0.18f);
        const float bx = std::sin(angle) * ring;
        const float bz = std::cos(angle) * ring;
        const float by = terrain_height(bx, bz);
        const float sx = rand_range(*s, 1.1f, 2.7f);
        const float sy = rand_range(*s, 0.9f, 3.1f);
        const float sz = rand_range(*s, 1.1f, 2.5f);
        s->boulders[i].x = bx;
        s->boulders[i].y = by + sy * 0.36f;
        s->boulders[i].z = bz;
        s->boulders[i].sx = sx;
        s->boulders[i].sy = sy;
        s->boulders[i].sz = sz;
        s->boulders[i].rot_y = rand_range(*s, 0.0f, kTwoPi);
        s->boulders[i].radius = (sx > sz ? sx : sz) * 0.48f;
    }

    // 24 pine/crystal spires on mid-high ridges
    for (uint32_t i = 0u; i < kSpireCount; ++i) {
        const float ring = rand_range(*s, 23.0f, 36.5f);
        const float angle = (static_cast<float>(i) / static_cast<float>(kSpireCount)) * kTwoPi +
                            rand_range(*s, -0.14f, 0.14f);
        const float sx = rand_range(*s, 0.48f, 0.92f);
        const float sy = rand_range(*s, 2.8f, 6.2f);
        const float tx = std::sin(angle) * ring;
        const float tz = std::cos(angle) * ring;
        const float ty = terrain_height(tx, tz);
        s->spires[i].x = tx;
        s->spires[i].y = ty + sy * 0.46f;
        s->spires[i].z = tz;
        s->spires[i].sx = sx;
        s->spires[i].sy = sy;
        s->spires[i].sz = sx;
        s->spires[i].rot_y = rand_range(*s, 0.0f, kTwoPi);
        s->spires[i].radius = sx * 0.45f;
    }
}

inline ApexHorizonState* ensure_state(GeaiHostContext* ctx) noexcept {
    ApexHorizonState* s = get_state(ctx);
    if (!s) return nullptr;
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
    }
    return s;
}

// ----------------------------------------------------------------------------
// Null-Safe Host Callback Wrappers
// ----------------------------------------------------------------------------

inline void log_line(const GeaiHostContext* ctx, const char* msg) noexcept {
    if (ctx && ctx->log_msg && msg) {
        ctx->log_msg(ctx->render_user, msg);
    }
}

inline void play_sfx_3d(const GeaiHostContext* ctx,
                        GeaiSfxId sfx,
                        float world_x,
                        float world_z,
                        float volume,
                        float pitch) noexcept {
    if (!ctx || sfx == GEAI_SFX_NONE) return;
    if (ctx->emit_sfx_spatial) {
        ctx->emit_sfx_spatial(ctx->render_user, sfx, world_x, world_z, volume, pitch);
    } else if (ctx->emit_sfx) {
        ctx->emit_sfx(ctx->render_user, sfx, volume, pitch);
    }
}

inline void emit_pbr(const GeaiHostContext* ctx,
                     uint32_t mesh_id,
                     const Mat4& model,
                     float r,
                     float g,
                     float b,
                     float roughness,
                     float metallic,
                     float emissive,
                     uint32_t cast_shadow) noexcept {
    if (!ctx) return;
    if (ctx->emit_mesh_3d_pbr) {
        GeaiMesh3DPbrInstance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model.m, sizeof(inst.model_mat4));
        inst.r = r;
        inst.g = g;
        inst.b = b;
        inst.a = 1.0f;
        inst.roughness = roughness;
        inst.metallic = metallic;
        inst.emissive = emissive;
        inst.normal_scale = 1.0f;
        inst.albedo_tex_id = 0u;
        inst.normal_tex_id = 0u;
        inst.orm_tex_id = 0u;
        inst.cast_shadow = cast_shadow;
        ctx->emit_mesh_3d_pbr(ctx->render_user, &inst);
    } else if (ctx->emit_mesh_3d) {
        GeaiMesh3DInstance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model.m, sizeof(inst.model_mat4));
        inst.r = r;
        inst.g = g;
        inst.b = b;
        inst.a = 1.0f;
        inst.texture_id = 0u;
        ctx->emit_mesh_3d(ctx->render_user, &inst);
    }
}

inline void emit_light_3d(const GeaiHostContext* ctx,
                          float x,
                          float y,
                          float z,
                          float radius,
                          float r,
                          float g,
                          float b,
                          float intensity) noexcept {
    if (!ctx || !ctx->emit_light_3d) return;
    GeaiPointLight3D l{};
    l.x = x;
    l.y = y;
    l.z = z;
    l.radius = radius;
    l.r = r;
    l.g = g;
    l.b = b;
    l.intensity = intensity;
    ctx->emit_light_3d(ctx->render_user, &l);
}

inline void emit_billboard(const GeaiHostContext* ctx,
                           float x,
                           float y,
                           float z,
                           float size,
                           float r,
                           float g,
                           float b,
                           float a,
                           float emissive,
                           uint32_t additive) noexcept {
    if (!ctx || !ctx->emit_billboard_3d) return;
    GeaiBillboard3D bb{};
    bb.x = x;
    bb.y = y;
    bb.z = z;
    bb.size = size;
    bb.r = r;
    bb.g = g;
    bb.b = b;
    bb.a = a;
    bb.emissive = emissive;
    bb.texture_id = 0u;
    bb.blend_mode = additive ? static_cast<uint32_t>(GEAI_BLEND_ADDITIVE)
                             : static_cast<uint32_t>(GEAI_BLEND_ALPHA);
    ctx->emit_billboard_3d(ctx->render_user, &bb);
}

inline void emit_hud_rect(const GeaiHostContext* ctx,
                          float x,
                          float y,
                          float w,
                          float h,
                          float r,
                          float g,
                          float b,
                          float a) noexcept {
    if (!ctx || !ctx->emit_ui_rect) return;
    ctx->emit_ui_rect(ctx->render_user, x, y, w, h, r, g, b, a);
}

inline void emit_hud_text(const GeaiHostContext* ctx,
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

inline void spawn_particle(ApexHorizonState& s,
                           float x,
                           float y,
                           float z,
                           float vx,
                           float vy,
                           float vz,
                           float r,
                           float g,
                           float b,
                           float size,
                           float max_life,
                           uint32_t additive) noexcept {
    uint32_t slot = 0u;
    float best_life = 1e9f;
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        if (!s.particles[i].active) {
            slot = i;
            break;
        }
        if (s.particles[i].life < best_life) {
            best_life = s.particles[i].life;
            slot = i;
        }
    }
    Particle3D& p = s.particles[slot];
    p.x = x;
    p.y = y;
    p.z = z;
    p.vx = vx;
    p.vy = vy;
    p.vz = vz;
    p.r = r;
    p.g = g;
    p.b = b;
    p.size = size;
    p.life = max_life;
    p.max_life = max_life;
    p.additive = additive;
    p.active = 1u;
}

// ----------------------------------------------------------------------------
// System Entry Points
// ----------------------------------------------------------------------------

int ah_tick_vehicle_sim(GeaiHostContext* ctx);
int ah_tick_world_render(GeaiHostContext* ctx);

} // namespace apex_horizon
