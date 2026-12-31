#pragma once
// ============================================================================
// Cyber Arena 3D — Shared POD Persistent State & Math Helpers (Module ABI v5.6)
// ============================================================================
// Pure C++20, zero heap allocations, zero mutable globals, zero dependencies.
// Entire state lives inside ctx->persistent_state and survives hot-reloads.
// ============================================================================

#include "geai/module_api.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace cyber_arena {

// ----------------------------------------------------------------------------
// Constants & 3D Arena Layout
// ----------------------------------------------------------------------------

constexpr uint32_t kStateMagic   = 0x43415233u; // 'CAR3'
constexpr uint32_t kStateVersion = 1u;

constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

constexpr float kArenaHalfSize     = 12.5f;
constexpr float kArenaPlayLimit    = 10.6f;
constexpr float kObeliskRadius     = 1.95f;
constexpr float kPillarOffset      = 10.5f;
constexpr float kPillarRadius      = 0.85f;

constexpr uint32_t kMaxDrones      = 8u;
constexpr uint32_t kMaxPlayerBolts = 32u;
constexpr uint32_t kMaxEnemyOrbs   = 32u;
constexpr uint32_t kMaxSparks      = 64u;
constexpr uint32_t kPillarCount    = 4u;

constexpr float kPlayerMaxHp       = 100.0f;
constexpr float kPlayerSpeed       = 10.5f;
constexpr float kPlayerDashSpeed   = 26.0f;
constexpr float kPlayerDashTime    = 0.16f;
constexpr float kPlayerDashCD      = 1.10f;
constexpr float kPlayerFireCD      = 0.17f;
constexpr float kPlayerRadius      = 0.72f;
constexpr float kPlayerHoverY      = 0.75f;
constexpr float kPlayerCapsuleRadius     = 0.50f;
constexpr float kPlayerCapsuleHalfHeight = 0.55f;
constexpr float kPlayerCapsuleFeetOffset = kPlayerCapsuleRadius + kPlayerCapsuleHalfHeight; // 1.05f
constexpr float kPlayerGravity           = -22.0f;
constexpr float kPlayerJumpSpeed         = 9.2f;
constexpr float kPlayerStepHeight        = 0.35f;

constexpr float kBoltSpeed         = 26.0f;
constexpr float kBoltRadius        = 0.30f;
constexpr float kBoltLife          = 1.35f;

constexpr float kOrbSpeed          = 11.5f;
constexpr float kOrbRadius         = 0.34f;
constexpr float kOrbLife           = 2.60f;

constexpr uint32_t kRestartDelayTicks = 90u;

struct Vec2 {
    float x;
    float y;
};

constexpr Vec2 kPillarPositions[kPillarCount] = {
    { -kPillarOffset,  kPillarOffset },
    {  kPillarOffset,  kPillarOffset },
    { -kPillarOffset, -kPillarOffset },
    {  kPillarOffset, -kPillarOffset }
};

// ----------------------------------------------------------------------------
// POD Entities (Fixed-Size Arrays Inside CyberArenaState)
// ----------------------------------------------------------------------------

struct Drone3D {
    float x;
    float y;
    float z;
    float vx;
    float vz;
    float hp;
    float max_hp;
    float radius;
    float orbit_angle;
    float orbit_radius;
    float orbit_speed;
    float bob_phase;
    float fire_cd;
    float hurt_flash;
    uint32_t is_boss;
    uint32_t active;
};

struct Bolt3D {
    float x;
    float y;
    float z;
    float vx;
    float vz;
    float life;
    uint32_t active;
};

struct Spark3D {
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
    uint32_t active;
};

struct CyberArenaState {
    uint32_t magic;
    uint32_t version;
    uint32_t reload_count;
    uint32_t rng_state;

    uint64_t sim_tick;
    float elapsed_sec;

    // Player 3D cyber-mech state (XZ plane + capsule center Y)
    float player_x;
    float player_y;
    float player_z;
    float player_vx;
    float player_vy;
    float player_vz;
    float player_yaw;
    float player_hp;
    float player_max_hp;
    float player_fire_cd;
    float player_dash_timer;
    float player_dash_cd;
    float player_invuln;
    float player_hurt_flash;
    float dash_dir_x;
    float dash_dir_z;
    float autopilot_angle;
    float walk_phase;
    uint32_t player_grounded;
    uint32_t hero_skinned_mesh_id;
    uint32_t physics_initialized;
    uint32_t autopilot_active;
    uint32_t manual_cooldown_ticks;

    // Arena progression & feedback
    uint32_t wave;
    uint32_t score;
    uint32_t drones_destroyed;
    uint32_t game_over;
    uint32_t restart_timer;
    float camera_shake;
    float flash_x;
    float flash_y;
    float flash_z;
    float flash_intensity;
    float flash_r;
    float flash_g;
    float flash_b;

    // Fixed-capacity entity pools
    Drone3D drones[kMaxDrones];
    Bolt3D player_bolts[kMaxPlayerBolts];
    Bolt3D enemy_orbs[kMaxEnemyOrbs];
    Spark3D sparks[kMaxSparks];
};

static_assert(std::is_trivially_copyable_v<CyberArenaState>,
              "CyberArenaState must be trivially copyable POD for hot-reload persistence");

// ----------------------------------------------------------------------------
// Deterministic PRNG & Scalar Helpers
// ----------------------------------------------------------------------------

inline uint32_t next_rng(CyberArenaState& s) noexcept {
    uint32_t x = s.rng_state;
    if (x == 0u) {
        x = 0x9E3779B9u;
    }
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    s.rng_state = x;
    return x;
}

inline float rand_unit(CyberArenaState& s) noexcept {
    return static_cast<float>(next_rng(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline float rand_range(CyberArenaState& s, float lo, float hi) noexcept {
    return lo + (hi - lo) * rand_unit(s);
}

inline float clampf(float v, float lo, float hi) noexcept {
    if (!std::isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float safe_dt(const GeaiHostContext* ctx) noexcept {
    if (!ctx || !std::isfinite(ctx->dt) || ctx->dt <= 0.0f) {
        return 1.0f / 60.0f;
    }
    return clampf(ctx->dt, 1.0f / 240.0f, 1.0f / 20.0f);
}

// ----------------------------------------------------------------------------
// Row-Major 4x4 Matrix Helpers (Matches Dx11Renderer kMesh3DVS: mul(v, model))
// ----------------------------------------------------------------------------
// Layout: m[row * 4 + col], translation in m[12..14], composition S * R * T.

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

inline Mat4 mat4_translation(float x, float y, float z) noexcept {
    Mat4 out = mat4_identity();
    out.m[12] = x;
    out.m[13] = y;
    out.m[14] = z;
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
// Host Callback Wrappers (Null-Safe)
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

inline void emit_mesh(const GeaiHostContext* ctx,
                      uint32_t mesh_id,
                      const Mat4& model,
                      float r,
                      float g,
                      float b,
                      float a = 1.0f,
                      uint32_t texture_id = 0u) noexcept {
    if (!ctx || !ctx->emit_mesh_3d) return;
    GeaiMesh3DInstance inst{};
    inst.mesh_id = mesh_id;
    std::memcpy(inst.model_mat4, model.m, sizeof(inst.model_mat4));
    inst.r = r;
    inst.g = g;
    inst.b = b;
    inst.a = a;
    inst.texture_id = texture_id;
    ctx->emit_mesh_3d(ctx->render_user, &inst);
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

// ----------------------------------------------------------------------------
// Shared Entity Helpers
// ----------------------------------------------------------------------------

inline void spawn_spark_burst(CyberArenaState& s,
                              float x,
                              float y,
                              float z,
                              float r,
                              float g,
                              float b,
                              uint32_t count,
                              float speed_scale) noexcept {
    uint32_t spawned = 0u;
    for (uint32_t i = 0u; i < kMaxSparks && spawned < count; ++i) {
        if (s.sparks[i].active) continue;
        const float angle = rand_range(s, 0.0f, kTwoPi);
        const float spd = rand_range(s, 2.5f, 8.5f) * speed_scale;
        s.sparks[i].x = x;
        s.sparks[i].y = y;
        s.sparks[i].z = z;
        s.sparks[i].vx = std::cos(angle) * spd;
        s.sparks[i].vy = rand_range(s, 2.0f, 6.5f) * speed_scale;
        s.sparks[i].vz = std::sin(angle) * spd;
        s.sparks[i].r = r;
        s.sparks[i].g = g;
        s.sparks[i].b = b;
        s.sparks[i].size = rand_range(s, 0.14f, 0.30f);
        s.sparks[i].max_life = rand_range(s, 0.25f, 0.65f);
        s.sparks[i].life = s.sparks[i].max_life;
        s.sparks[i].active = 1u;
        ++spawned;
    }
}

inline void resolve_arena_obstacles(float& x, float& z, float radius) noexcept {
    // Clamp inside neon arena perimeter
    const float limit = kArenaPlayLimit - radius;
    x = clampf(x, -limit, limit);
    z = clampf(z, -limit, limit);

    // Push out of central energy obelisk
    const float min_obelisk = kObeliskRadius + radius;
    const float dist_sq = x * x + z * z;
    if (dist_sq < min_obelisk * min_obelisk) {
        if (dist_sq > 1e-6f) {
            const float inv = min_obelisk / std::sqrt(dist_sq);
            x *= inv;
            z *= inv;
        } else {
            x = min_obelisk;
            z = 0.0f;
        }
    }

    // Push out of 4 corner cyber-pillars
    const float min_pillar = kPillarRadius + radius;
    const float min_pillar_sq = min_pillar * min_pillar;
    for (uint32_t i = 0u; i < kPillarCount; ++i) {
        const float dx = x - kPillarPositions[i].x;
        const float dz = z - kPillarPositions[i].y;
        const float d2 = dx * dx + dz * dz;
        if (d2 < min_pillar_sq && d2 > 1e-6f) {
            const float inv = min_pillar / std::sqrt(d2);
            x = kPillarPositions[i].x + dx * inv;
            z = kPillarPositions[i].y + dz * inv;
        }
    }
}

inline void spawn_wave(CyberArenaState& s, uint32_t wave_num) noexcept {
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        s.drones[i] = Drone3D{};
    }

    const uint32_t safe_wave = (wave_num < 1u) ? 1u : (wave_num > 1000u ? 1000u : wave_num);
    const uint32_t count = (safe_wave <= 1u) ? 5u : ((4u + safe_wave) < kMaxDrones ? (4u + safe_wave) : kMaxDrones);
    for (uint32_t i = 0u; i < count; ++i) {
        Drone3D& d = s.drones[i];
        const bool boss = (i == 0u);
        const float base_angle = (kTwoPi * static_cast<float>(i)) / static_cast<float>(count) + 0.4f;
        d.orbit_angle = base_angle;
        d.orbit_radius = boss ? 5.2f : (6.6f + 1.4f * static_cast<float>(i % 2u));
        d.orbit_speed = boss ? 0.58f : (0.72f + 0.14f * static_cast<float>(i % 3u));
        if ((i & 1u) != 0u) {
            d.orbit_speed = -d.orbit_speed;
        }
        d.x = std::cos(base_angle) * d.orbit_radius;
        d.z = std::sin(base_angle) * d.orbit_radius;
        d.y = boss ? 2.2f : 1.45f;
        d.vx = 0.0f;
        d.vz = 0.0f;
        d.max_hp = boss ? (110.0f + 25.0f * static_cast<float>(safe_wave - 1u))
                        : (38.0f + 10.0f * static_cast<float>(safe_wave - 1u));
        d.hp = d.max_hp;
        d.radius = boss ? 1.15f : 0.72f;
        d.bob_phase = static_cast<float>(i) * 1.3f;
        d.fire_cd = 0.55f + 0.25f * static_cast<float>(i);
        d.hurt_flash = 0.0f;
        d.is_boss = boss ? 1u : 0u;
        d.active = 1u;
    }
}

inline uint32_t count_active_drones(const CyberArenaState& s) noexcept {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        if (s.drones[i].active) ++n;
    }
    return n;
}

inline void init_fresh_state(CyberArenaState* s) noexcept {
    std::memset(s, 0, sizeof(CyberArenaState));
    s->magic = kStateMagic;
    s->version = kStateVersion;
    s->reload_count = 0u;
    s->rng_state = 0x51A7BEEFu;

    s->sim_tick = 0u;
    s->elapsed_sec = 0.0f;

    s->player_x = 0.0f;
    s->player_y = kPlayerCapsuleFeetOffset;
    s->player_z = -7.6f;
    s->player_vx = 0.0f;
    s->player_vy = 0.0f;
    s->player_vz = 0.0f;
    s->player_yaw = 0.0f;
    s->player_hp = kPlayerMaxHp;
    s->player_max_hp = kPlayerMaxHp;
    s->player_fire_cd = 0.12f;
    s->player_dash_timer = 0.0f;
    s->player_dash_cd = 0.0f;
    s->player_invuln = 0.0f;
    s->player_hurt_flash = 0.0f;
    s->dash_dir_x = 0.0f;
    s->dash_dir_z = 1.0f;
    s->autopilot_angle = -kPi * 0.5f;
    s->walk_phase = 0.0f;
    s->player_grounded = 1u;
    s->hero_skinned_mesh_id = 0u;
    s->physics_initialized = 0u;
    s->autopilot_active = 1u;
    s->manual_cooldown_ticks = 0u;

    s->wave = 1u;
    s->score = 0u;
    s->drones_destroyed = 0u;
    s->game_over = 0u;
    s->restart_timer = 0u;
    s->camera_shake = 0.0f;

    spawn_wave(*s, 1u);
}

inline CyberArenaState* get_state(GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(CyberArenaState)) {
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(ctx->persistent_state) % alignof(CyberArenaState)) != 0u) {
        return nullptr;
    }
    return static_cast<CyberArenaState*>(ctx->persistent_state);
}

inline const CyberArenaState* get_const_state(const GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(CyberArenaState)) {
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(ctx->persistent_state) % alignof(CyberArenaState)) != 0u) {
        return nullptr;
    }
    return static_cast<const CyberArenaState*>(ctx->persistent_state);
}

inline CyberArenaState* ensure_state(GeaiHostContext* ctx) noexcept {
    CyberArenaState* s = get_state(ctx);
    if (!s) return nullptr;
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
    }
    return s;
}

// ----------------------------------------------------------------------------
// Per-System Tick Entry Points (Implemented in games/cyber_arena/systems/*.cpp)
// ----------------------------------------------------------------------------

int ca_tick_player_3d(GeaiHostContext* ctx);
int ca_tick_enemies_3d(GeaiHostContext* ctx);
int ca_tick_render_3d(GeaiHostContext* ctx);

} // namespace cyber_arena
