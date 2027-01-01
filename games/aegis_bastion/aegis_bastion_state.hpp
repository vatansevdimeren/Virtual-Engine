#pragma once

#include "geai/module_api.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace aegis_bastion {

// ============================================================================
// Aegis Bastion 3D — Shared POD Persistent State & Math Helpers (ABI v5.0)
// ============================================================================
// Comprehensive showcase exercising:
//  - PBR v2 meshes (metallic/roughness/emissive) + directional PCF shadows
//  - Skybox3D + Fog3D + HDR Bloom + SSAO + CAS + animated Gerstner water
//  - 3D Spot Lights + 3D Point Lights + Decals + Billboards + Debug lines
//  - 3D Physics (static boxes, dynamic crates/grenades, raycast, capsule ctrl)
//  - Live 3D NavMesh pathfinding (multi-archetype AI enemies)
//  - 3D Audio listener/reverb/spatial SFX + Event Bus + Entity Meta (SoM)
//  - Tactical 2D HUD + Radar minimap + Custom HLSL shader
// ============================================================================

constexpr uint32_t kMaxEnemies = 10u;
constexpr uint32_t kMaxProps = 10u;
constexpr uint32_t kMaxGrenades = 4u;
constexpr uint32_t kMaxParticles = 48u;
constexpr uint32_t kMaxDecals = 24u;
constexpr uint32_t kMaxTracers = 16u;
constexpr uint32_t kMaxPathPts = 12u;
constexpr uint32_t kArenaPillars = 8u;

constexpr float kArenaHalf = 22.0f;
constexpr float kWaterLevel = -1.6f;
constexpr float kPi = 3.14159265359f;

// Collision layers
constexpr uint32_t kLayerWorld  = 1u << 0;
constexpr uint32_t kLayerProp   = 1u << 1;
constexpr uint32_t kLayerEnemy  = 1u << 2;
constexpr uint32_t kLayerGrenade = 1u << 3;
constexpr uint32_t kInvalidBodyId = 0xFFFFFFFFu;

// Deterministic Inter-Module Event IDs
enum EventType : uint32_t {
    kEvtShotFired    = 1001u,
    kEvtEnemyHit     = 1002u,
    kEvtEnemyKilled  = 1003u,
    kEvtExplosion    = 1004u,
    kEvtPlayerDamage = 1005u,
    kEvtWaveStarted  = 1006u,
};

enum EnemyArchetype : uint8_t {
    kArchetypeScout   = 0u, // Fast hovering cyan/amber drone
    kArchetypeTrooper = 1u, // NavMesh flanking unit
    kArchetypeHeavy   = 2u, // Armored crimson bastion mech
};

struct Vec3 {
    float x, y, z;
};

struct Enemy {
    uint8_t active;
    uint8_t archetype;
    uint8_t path_len;
    uint8_t path_idx;
    float x, y, z;
    float vx, vy, vz;
    float yaw;
    float hp;
    float max_hp;
    float radius;
    float fire_cd;
    float hit_flash;
    float path_timer;
    uint32_t phys_body_id;
    Vec3 path[kMaxPathPts];
};

struct DynamicProp {
    uint8_t active;
    uint8_t kind; // 0 = supply crate, 1 = volatile fuel barrel
    uint8_t pad[2];
    uint32_t phys_body_id;
    float x, y, z;
    float half_ext;
    float hp;
    float flash;
};

struct Grenade {
    uint8_t active;
    uint8_t pad[3];
    uint32_t phys_body_id;
    float x, y, z;
    float fuse;
};

struct Particle3D {
    uint8_t active;
    uint8_t additive;
    uint8_t pad[2];
    float x, y, z;
    float vx, vy, vz;
    float size;
    float r, g, b;
    float life;
    float max_life;
};

struct DecalMark {
    uint8_t active;
    uint8_t kind; // 0 = scorch, 1 = plasma ring
    uint8_t pad[2];
    float x, y, z;
    float size;
    float rot_y;
    float alpha;
};

struct TracerBeam {
    uint8_t active;
    uint8_t is_enemy;
    uint8_t pad[2];
    float ax, ay, az;
    float bx, by, bz;
    float life;
    float max_life;
};

struct PillarDef {
    float x, z;
    float half_w;
    float height;
};

struct AegisState {
    uint32_t initialized;
    uint32_t rng_state;
    uint32_t tick_count;
    float time_sec;

    // World bootstrap flags
    uint32_t world_built;
    uint32_t wave_initialized;
    uint32_t wave;
    uint32_t score;
    uint32_t kills;
    uint32_t combo;
    float combo_timer;

    // Player capsule state
    float px, py, pz;
    float pvx, pvy, pvz;
    float pyaw, ppitch;
    float player_hp, player_max_hp;
    float player_shield, player_max_shield;
    float shield_regen_delay;
    uint32_t grounded;
    float fire_cd;
    float weapon_heat;
    uint32_t overheated;
    float dash_cd;
    float grenade_cd;
    float damage_flash;
    float camera_shake;
    uint32_t third_person;
    uint32_t manual_control;

    // Camera computed each frame
    float cam_x, cam_y, cam_z;
    float cam_tx, cam_ty, cam_tz;

    // Turret spot light sweep
    float turret_angle;

    // Counters
    uint32_t events_published_total;
    uint32_t events_consumed_total;
    float last_hit_dist;
    uint32_t active_enemies;

    // Fixed-size simulation pools
    Enemy enemies[kMaxEnemies];
    DynamicProp props[kMaxProps];
    Grenade grenades[kMaxGrenades];
    Particle3D particles[kMaxParticles];
    DecalMark decals[kMaxDecals];
    TracerBeam tracers[kMaxTracers];
};

static_assert(std::is_trivially_copyable_v<AegisState>,
              "AegisState must remain trivially copyable for hot-reload snapshots");
static_assert(sizeof(AegisState) < (64u * 1024u),
              "AegisState must fit comfortably inside kModulePersistentBytes");

// ----------------------------------------------------------------------------
// Static Arena Layout (shared between physics, navmesh & renderer)
// ----------------------------------------------------------------------------
inline constexpr PillarDef kPillars[kArenaPillars] = {
    {-10.5f, -10.5f, 1.3f, 6.2f},
    { 10.5f, -10.5f, 1.3f, 6.2f},
    {-10.5f,  10.5f, 1.3f, 6.2f},
    { 10.5f,  10.5f, 1.3f, 6.2f},
    {  0.0f, -13.0f, 1.6f, 4.5f},
    {  0.0f,  13.0f, 1.6f, 4.5f},
    {-13.0f,   0.0f, 1.6f, 4.5f},
    { 13.0f,   0.0f, 1.6f, 4.5f},
};

// ----------------------------------------------------------------------------
// Deterministic Helpers
// ----------------------------------------------------------------------------

inline uint32_t xorshift32(uint32_t& s) noexcept {
    if (s == 0u) s = 0xA3C59AC3u;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float rand01(uint32_t& s) noexcept {
    return static_cast<float>(xorshift32(s) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float rand_range(uint32_t& s, float lo, float hi) noexcept {
    return lo + (hi - lo) * rand01(s);
}

inline float clampf(float v, float lo, float hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float wrap_angle(float a) noexcept {
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

// Row-major 4x4 TRS matrix matching GeaiMesh3DPbrV2Instance::model_mat4
inline void make_trs(float out[16],
                     float tx, float ty, float tz,
                     float yaw, float sx, float sy, float sz) noexcept {
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    out[0]  = c * sx;   out[1]  = 0.0f; out[2]  = -s * sx; out[3]  = 0.0f;
    out[4]  = 0.0f;     out[5]  = sy;   out[6]  = 0.0f;    out[7]  = 0.0f;
    out[8]  = s * sz;   out[9]  = 0.0f; out[10] = c * sz;  out[11] = 0.0f;
    out[12] = tx;       out[13] = ty;   out[14] = tz;      out[15] = 1.0f;
}

inline void make_trs_rot(float out[16],
                         float tx, float ty, float tz,
                         float pitch, float yaw,
                         float sx, float sy, float sz) noexcept {
    const float cy = std::cos(yaw);
    const float syaw = std::sin(yaw);
    const float cp = std::cos(pitch);
    const float sp = std::sin(pitch);
    out[0]  = cy * sx;          out[1]  = 0.0f;     out[2]  = -syaw * sx;        out[3]  = 0.0f;
    out[4]  = syaw * sp * sy;   out[5]  = cp * sy;  out[6]  = cy * sp * sy;      out[7]  = 0.0f;
    out[8]  = syaw * cp * sz;   out[9]  = -sp * sz; out[10] = cy * cp * sz;      out[11] = 0.0f;
    out[12] = tx;               out[13] = ty;       out[14] = tz;                out[15] = 1.0f;
}

inline void spawn_particle(AegisState& st,
                           float x, float y, float z,
                           float vx, float vy, float vz,
                           float size,
                           float r, float g, float b,
                           float life,
                           uint8_t additive = 1u) noexcept {
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        if (!st.particles[i].active) {
            Particle3D& p = st.particles[i];
            p.active = 1u;
            p.additive = additive;
            p.x = x; p.y = y; p.z = z;
            p.vx = vx; p.vy = vy; p.vz = vz;
            p.size = size;
            p.r = r; p.g = g; p.b = b;
            p.life = life;
            p.max_life = (life > 0.01f) ? life : 0.01f;
            return;
        }
    }
}

inline void spawn_decal(AegisState& st,
                        float x, float y, float z,
                        float size,
                        uint8_t kind) noexcept {
    uint32_t slot = st.tick_count % kMaxDecals;
    for (uint32_t i = 0u; i < kMaxDecals; ++i) {
        if (!st.decals[i].active) {
            slot = i;
            break;
        }
    }
    DecalMark& d = st.decals[slot];
    d.active = 1u;
    d.kind = kind;
    d.x = x; d.y = y; d.z = z;
    d.size = size;
    d.rot_y = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
    d.alpha = 0.85f;
}

inline void spawn_tracer(AegisState& st,
                         float ax, float ay, float az,
                         float bx, float by, float bz,
                         uint8_t is_enemy) noexcept {
    uint32_t slot = st.tick_count % kMaxTracers;
    for (uint32_t i = 0u; i < kMaxTracers; ++i) {
        if (!st.tracers[i].active) {
            slot = i;
            break;
        }
    }
    TracerBeam& tr = st.tracers[slot];
    tr.active = 1u;
    tr.is_enemy = is_enemy;
    tr.ax = ax; tr.ay = ay; tr.az = az;
    tr.bx = bx; tr.by = by; tr.bz = bz;
    tr.life = 0.14f;
    tr.max_life = 0.14f;
}

inline void fnv1a_bytes(uint64_t& h, const void* data, size_t n) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < n; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
}

inline uint64_t compute_state_hash(const AegisState& st) noexcept {
    uint64_t h = 14695981039346656037ULL;
    fnv1a_bytes(h, &st.rng_state, sizeof(st.rng_state));
    fnv1a_bytes(h, &st.tick_count, sizeof(st.tick_count));
    fnv1a_bytes(h, &st.wave, sizeof(st.wave));
    fnv1a_bytes(h, &st.score, sizeof(st.score));
    fnv1a_bytes(h, &st.kills, sizeof(st.kills));
    fnv1a_bytes(h, &st.px, sizeof(st.px));
    fnv1a_bytes(h, &st.py, sizeof(st.py));
    fnv1a_bytes(h, &st.pz, sizeof(st.pz));
    fnv1a_bytes(h, &st.player_hp, sizeof(st.player_hp));
    fnv1a_bytes(h, &st.player_shield, sizeof(st.player_shield));
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        const Enemy& e = st.enemies[i];
        fnv1a_bytes(h, &e.active, sizeof(e.active));
        fnv1a_bytes(h, &e.x, sizeof(e.x));
        fnv1a_bytes(h, &e.y, sizeof(e.y));
        fnv1a_bytes(h, &e.z, sizeof(e.z));
        fnv1a_bytes(h, &e.hp, sizeof(e.hp));
    }
    return h;
}

inline AegisState* get_state(GeaiHostContext* ctx) noexcept {
    if (ctx == nullptr || ctx->persistent_state == nullptr ||
        ctx->persistent_capacity < sizeof(AegisState)) {
        return nullptr;
    }
    return static_cast<AegisState*>(ctx->persistent_state);
}

inline void emit_pbr(GeaiHostContext* ctx,
                     uint32_t mesh_id,
                     const float model[16],
                     float r, float g, float b, float a,
                     float roughness, float metallic, float emissive,
                     uint32_t cast_shadow = 1u) noexcept {
    if (ctx->emit_mesh_3d_pbr_v2 != nullptr) {
        GeaiMesh3DPbrV2Instance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model, sizeof(inst.model_mat4));
        inst.r = r; inst.g = g; inst.b = b; inst.a = a;
        inst.roughness = roughness;
        inst.metallic = metallic;
        inst.emissive = emissive;
        inst.normal_scale = 1.0f;
        inst.cast_shadow = cast_shadow;
        inst.alpha_mode = (a < 0.99f) ? 2u : 0u;
        inst.alpha_cutoff = 0.5f;
        inst.double_sided = 0u;
        ctx->emit_mesh_3d_pbr_v2(ctx->render_user, &inst);
    } else if (ctx->emit_mesh_3d != nullptr) {
        GeaiMesh3DInstance inst{};
        inst.mesh_id = mesh_id;
        std::memcpy(inst.model_mat4, model, sizeof(inst.model_mat4));
        inst.r = r; inst.g = g; inst.b = b; inst.a = a;
        ctx->emit_mesh_3d(ctx->render_user, &inst);
    }
}

// Forward declarations for the 6 conflict-free system ticks
int ab_tick_world_sim(GeaiHostContext* ctx);
int ab_tick_enemy_ai(GeaiHostContext* ctx);
int ab_tick_player_ctrl(GeaiHostContext* ctx);
int ab_tick_fx_lighting(GeaiHostContext* ctx);
int ab_tick_world_render(GeaiHostContext* ctx);
int ab_tick_tactical_hud(GeaiHostContext* ctx);

} // namespace aegis_bastion
