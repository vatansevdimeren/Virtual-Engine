#pragma once

#include "geai/module_api.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace solaris {

/* ============================================================================
 * Constants & World Layout (Left-handed, Y-up, +Z North toward Temple)
 * ============================================================================ */

constexpr uint32_t kMaxEnemies   = 24u;
constexpr uint32_t kMaxProps     = 40u;
constexpr uint32_t kMaxProjs     = 24u;
constexpr uint32_t kMaxChests    = 4u;
constexpr uint32_t kMaxBraziers  = 6u;
constexpr uint32_t kMaxParticles = 192u;
constexpr uint32_t kMaxDecals    = 32u;
constexpr uint32_t kMaxPopups    = 24u;
constexpr uint32_t kMaxNavPts    = 12u;
constexpr uint32_t kMaxWaves     = 5u;

constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kWaterLevel = -2.2f;

// World geometry bounds (shared by colliders, NavMesh, renderer & minimap)
constexpr float kViaductHalfW = 4.5f;
constexpr float kViaductZMin  = -28.0f;
constexpr float kViaductZMax  = -14.0f;

constexpr float kPlazaHalfW = 16.0f;
constexpr float kPlazaZMin  = -14.0f;
constexpr float kPlazaZMax  = 14.0f;

constexpr float kStairHalfW = 5.0f;
constexpr float kStairZMin  = 14.0f;
constexpr float kStairZMax  = 18.0f;
constexpr float kUpperY     = 2.0f;

constexpr float kUpperHalfW = 12.0f;
constexpr float kUpperZMin  = 18.0f;
constexpr float kUpperZMax  = 30.0f;

constexpr float kFlankInnerX = 16.0f;
constexpr float kFlankOuterX = 22.0f;
constexpr float kFlankZMin   = -6.0f;
constexpr float kFlankZMax   = 8.0f;

constexpr float kObeliskX = 0.0f;
constexpr float kObeliskY = kUpperY;
constexpr float kObeliskZ = 23.0f;

constexpr float kJumpPadX[2] = { -11.5f, 11.5f };
constexpr float kJumpPadZ[2] = { 10.5f, 10.5f };
constexpr uint32_t kInvalidBodyId = 0xFFFFFFFFu;

constexpr uint32_t kLayerStatic = 1u << 0;
constexpr uint32_t kLayerProp   = 1u << 1;
constexpr uint32_t kLayerProj   = 1u << 2;
constexpr uint32_t kLayerAll    = 0xFFFFFFFFu;

/* ============================================================================
 * Enums
 * ============================================================================ */

enum CameraMode : uint32_t {
    kCamOrbit3P     = 0u,
    kCamShoulderAim = 1u,
    kCamFirstPerson = 2u,
    kCamFreeFly     = 3u,
    kCamModeCount   = 4u
};

enum EnemyKind : uint32_t {
    kEnemyObsidianGolem = 0u,
    kEnemySkyDrake      = 1u
};

enum PropKind : uint32_t {
    kPropCrate       = 0u,
    kPropMarbleBlock = 1u,
    kPropBronzeUrn   = 2u,
    kPropSolarBarrel = 3u
};

enum ProjKind : uint32_t {
    kProjSolarBolt = 0u,
    kProjMeteorOrb = 1u
};

enum AbilityId : uint32_t {
    kAbilitySolarBolt = 0u,
    kAbilityForcePush = 1u,
    kAbilityMeteorOrb = 2u
};

inline constexpr float kAbilityCooldown[3] = { 0.26f, 1.15f, 2.0f };

enum EventType : uint32_t {
    EV_ABILITY_CAST  = 1u,
    EV_INTERACT      = 2u,
    EV_IMPACT_FX     = 3u,
    EV_EXPLOSION_FX  = 4u,
    EV_FLOATING_TEXT = 5u,
    EV_WAVE_STARTED  = 6u,
    EV_MODE_CHANGED  = 7u
};

/* ============================================================================
 * POD Entities & Asset Handles
 * ============================================================================ */

struct EnemyEntity {
    uint32_t id;
    uint32_t kind;
    uint32_t alive;
    uint32_t nav_count;
    uint32_t nav_idx;
    float x, y, z;
    float vx, vy, vz;
    float yaw;
    float hp, max_hp;
    float anim_phase;
    float attack_cd;
    float repath_timer;
    float hit_flash;
    float nav_path[kMaxNavPts][3];
};

struct DynProp {
    uint32_t body_id;
    uint32_t kind;
    uint32_t alive;
    uint32_t exploded;
    float x, y, z;
    float qx, qy, qz, qw;
    float vx, vy, vz;
    float wx, wy, wz;
    uint32_t sleeping;
    float hx, hy, hz;
    float hp;
};

struct Projectile {
    uint32_t body_id;
    uint32_t kind;
    uint32_t alive;
    float x, y, z;
    float vx, vy, vz;
    float radius;
    float life;
};

struct RelicChest {
    float x, y, z;
    float yaw;
    float glow_phase;
    uint32_t opened;
};

struct Brazier {
    float x, y, z;
};

struct Particle {
    float x, y, z;
    float vx, vy, vz;
    float size;
    float rot, vrot;
    float r, g, b, a;
    float emissive;
    float life, max_life;
    uint32_t blend_mode; // 0=alpha, 1=additive
    uint32_t alive;
};

struct Decal {
    float x, y, z;
    float width, depth;
    float rot_y;
    float r, g, b, a;
    float life;
    uint32_t kind; // 0=scorch, 1=rune
    uint32_t alive;
};

struct FloatText {
    float x, y, z;
    float vy;
    float r, g, b;
    float life, max_life;
    char text[24];
    uint32_t alive;
};

struct MeshHandles {
    uint32_t assets_ready;
    uint32_t audio_ready;

    // Skinned meshes (create_skinned_mesh_3d)
    uint32_t skinned_hero;
    uint32_t skinned_golem;

    // Static sculpted meshes (create_mesh_3d)
    uint32_t mesh_drake;
    uint32_t mesh_obelisk;
    uint32_t mesh_astrolabe_ring;
    uint32_t mesh_column;
    uint32_t mesh_temple_roof;
    uint32_t mesh_viaduct_arch;
    uint32_t mesh_balustrade;
    uint32_t mesh_courtyard_slab;
    uint32_t mesh_stairs;
    uint32_t mesh_cypress;
    uint32_t mesh_olive;
    uint32_t mesh_mountain;
    uint32_t mesh_cloud;
    uint32_t mesh_crate;
    uint32_t mesh_marble_block;
    uint32_t mesh_urn;
    uint32_t mesh_barrel;
    uint32_t mesh_chest_base;
    uint32_t mesh_brazier;
    uint32_t mesh_solar_orb;
    uint32_t mesh_jump_pad;

    // Procedural RGBA8 textures (create_texture_rgba8)
    uint32_t tex_marble_albedo;
    uint32_t tex_marble_normal;
    uint32_t tex_marble_orm;
    uint32_t tex_sandstone_albedo;
    uint32_t tex_sandstone_normal;
    uint32_t tex_terracotta;
    uint32_t tex_bronze;
    uint32_t tex_scorch;
    uint32_t tex_rune;
    uint32_t tex_glow;
    uint32_t tex_icon_hero;
    uint32_t tex_icon_bolt;
    uint32_t tex_icon_push;
    uint32_t tex_icon_meteor;

    // Procedural WAV clips (load_wav_clip)
    uint32_t wav_bolt;
    uint32_t wav_push;
    uint32_t wav_boom;
    uint32_t wav_hit;
    uint32_t wav_pickup;
};

struct SolarisState {
    uint32_t initialized;
    uint32_t phys_ready;
    uint32_t nav_ready;
    uint32_t save_loaded;
    uint64_t last_phys_tick;
    uint32_t rng_state;

    // Camera state
    uint32_t cam_mode;
    uint32_t cursor_locked;
    float cam_yaw;
    float cam_pitch;
    float cam_dist;
    float cam_fov;
    float cam_px, cam_py, cam_pz;
    float cam_tx, cam_ty, cam_tz;
    float free_px, free_py, free_pz;
    float shake_timer;
    float shake_amp;

    // World / Showcase controls
    float time_of_day;       // [0..24], default 10.5 bright golden morning
    uint32_t shading_mode;   // 0=PBR, 1=TOON
    uint32_t show_studio_panel;
    uint32_t show_debug_gizmos;
    uint32_t spawn_tower_req;
    uint32_t cursor_toggle_req;
    uint32_t restart_req;
    uint32_t hero_phys_body_id; // unused placeholder for telemetry if needed

    // Determinism-safe input/cursor tracking (snapshotted inside SolarisState)
    uint32_t auto_lock_init;
    uint32_t user_unlocked;
    uint32_t prev_host_locked;
    uint32_t prev_studio;
    uint32_t prev_ended;
    uint32_t prev_lmb;

    // Hero state
    float hx, hy, hz;
    float hvx, hvy, hvz;
    float hyaw;
    float hp, max_hp;
    float energy, max_energy;
    uint32_t grounded;
    float anim_phase;
    float attack_timer;
    float dash_timer;
    float invuln_timer;
    uint32_t selected_ability;
    float cooldown[3];

    // Objective & Wave/Score state
    float obelisk_hp, obelisk_max_hp;
    float astrolabe_angle;
    float world_time;
    uint32_t wave;
    uint32_t wave_enemies_remaining;
    uint32_t score;
    uint32_t high_score;
    uint32_t best_wave;
    uint32_t kills;
    uint32_t gold;
    float wave_timer;
    uint32_t game_over;
    uint32_t victory;

    // Aim ray target (computed by input/physics for HUD crosshair & firing)
    float aim_dir_x, aim_dir_y, aim_dir_z;
    float aim_hit_x, aim_hit_y, aim_hit_z;
    uint32_t aim_has_hit;

    // Pooled entities
    EnemyEntity enemies[kMaxEnemies];
    DynProp props[kMaxProps];
    Projectile projs[kMaxProjs];
    RelicChest chests[kMaxChests];
    Brazier braziers[kMaxBraziers];
    Particle particles[kMaxParticles];
    Decal decals[kMaxDecals];
    FloatText popups[kMaxPopups];

    // Asset handles
    MeshHandles assets;
};

/* ============================================================================
 * Deterministic Math & RNG Helpers
 * ============================================================================ */

static inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

static inline float wrap_angle(float a) {
    while (a > kPi)  a -= kTwoPi;
    while (a < -kPi) a += kTwoPi;
    return a;
}

static inline float lerp_angle(float a, float b, float t) {
    const float d = wrap_angle(b - a);
    return wrap_angle(a + d * clampf(t, 0.0f, 1.0f));
}

static inline uint32_t rng_next_u32(SolarisState* st) {
    uint32_t x = st->rng_state;
    if (x == 0u) x = 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    st->rng_state = x;
    return x;
}

static inline float rng_next_f32(SolarisState* st) {
    return static_cast<float>(rng_next_u32(st) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

static inline float rng_range(SolarisState* st, float lo, float hi) {
    return lerpf(lo, hi, rng_next_f32(st));
}

static inline void mat4_identity(float out[16]) {
    std::memset(out, 0, sizeof(float) * 16u);
    out[0] = 1.0f;
    out[5] = 1.0f;
    out[10] = 1.0f;
    out[15] = 1.0f;
}

static inline void mat4_mul(float out[16], const float a[16], const float b[16]) {
    float r[16];
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            r[row * 4 + col] =
                a[row * 4 + 0] * b[0 * 4 + col] +
                a[row * 4 + 1] * b[1 * 4 + col] +
                a[row * 4 + 2] * b[2 * 4 + col] +
                a[row * 4 + 3] * b[3 * 4 + col];
        }
    }
    std::memcpy(out, r, sizeof(r));
}

// Row-vector TRS matrix (Virtual Engine convention: translation at out[12..14])
static inline void mat4_trs(float out[16],
                            float tx, float ty, float tz,
                            float rx, float ry, float rz,
                            float sx, float sy, float sz) {
    if (rx == 0.0f && ry == 0.0f && rz == 0.0f) {
        out[0] = sx;   out[1] = 0.0f; out[2]  = 0.0f; out[3]  = 0.0f;
        out[4] = 0.0f; out[5] = sy;   out[6]  = 0.0f; out[7]  = 0.0f;
        out[8] = 0.0f; out[9] = 0.0f; out[10] = sz;   out[11] = 0.0f;
        out[12] = tx;  out[13] = ty;  out[14] = tz;   out[15] = 1.0f;
        return;
    }
    if (rx == 0.0f && rz == 0.0f) {
        const float cy = std::cos(ry), syr = std::sin(ry);
        out[0] = cy * sx;   out[1] = 0.0f; out[2]  = -syr * sx; out[3]  = 0.0f;
        out[4] = 0.0f;      out[5] = sy;   out[6]  = 0.0f;      out[7]  = 0.0f;
        out[8] = syr * sz;  out[9] = 0.0f; out[10] = cy * sz;   out[11] = 0.0f;
        out[12] = tx;       out[13] = ty;  out[14] = tz;        out[15] = 1.0f;
        return;
    }

    const float cx = std::cos(rx), sxr = std::sin(rx);
    const float cy = std::cos(ry), syr = std::sin(ry);
    const float cz = std::cos(rz), szr = std::sin(rz);

    // R = Rz * Rx * Ry for row-vector transforms
    const float r00 = cy * cz + syr * sxr * szr;
    const float r01 = cx * szr;
    const float r02 = -syr * cz + cy * sxr * szr;
    const float r10 = -cy * szr + syr * sxr * cz;
    const float r11 = cx * cz;
    const float r12 = syr * szr + cy * sxr * cz;
    const float r20 = syr * cx;
    const float r21 = -sxr;
    const float r22 = cy * cx;

    out[0] = r00 * sx; out[1] = r01 * sx; out[2]  = r02 * sx; out[3]  = 0.0f;
    out[4] = r10 * sy; out[5] = r11 * sy; out[6]  = r12 * sy; out[7]  = 0.0f;
    out[8] = r20 * sz; out[9] = r21 * sz; out[10] = r22 * sz; out[11] = 0.0f;
    out[12] = tx;      out[13] = ty;      out[14] = tz;       out[15] = 1.0f;
}

static inline void mat4_translate(float out[16], float tx, float ty, float tz) {
    mat4_identity(out);
    out[12] = tx;
    out[13] = ty;
    out[14] = tz;
}

static inline void mat4_from_quat_pos_scale(float out[16],
                                            float qx, float qy, float qz, float qw,
                                            float tx, float ty, float tz,
                                            float sx, float sy, float sz) {
    const float n2 = qx * qx + qy * qy + qz * qz + qw * qw;
    if (n2 < 1e-8f) {
        qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
    } else {
        const float inv = 1.0f / std::sqrt(n2);
        qx *= inv; qy *= inv; qz *= inv; qw *= inv;
    }
    const float xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const float xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const float wx = qw * qx, wy = qw * qy, wz = qw * qz;

    out[0]  = (1.0f - 2.0f * (yy + zz)) * sx;
    out[1]  = (2.0f * (xy + wz)) * sx;
    out[2]  = (2.0f * (xz - wy)) * sx;
    out[3]  = 0.0f;

    out[4]  = (2.0f * (xy - wz)) * sy;
    out[5]  = (1.0f - 2.0f * (xx + zz)) * sy;
    out[6]  = (2.0f * (yz + wx)) * sy;
    out[7]  = 0.0f;

    out[8]  = (2.0f * (xz + wy)) * sz;
    out[9]  = (2.0f * (yz - wx)) * sz;
    out[10] = (1.0f - 2.0f * (xx + yy)) * sz;
    out[11] = 0.0f;

    out[12] = tx;
    out[13] = ty;
    out[14] = tz;
    out[15] = 1.0f;
}

static inline void reset_solaris_state(SolarisState* st) {
    const uint32_t saved_hs = st->high_score;
    const uint32_t saved_bw = st->best_wave;
    const uint32_t saved_sl = st->save_loaded;
    const MeshHandles saved_assets = st->assets;

    std::memset(st, 0, sizeof(SolarisState));
    st->initialized = 1u;
    st->rng_state   = 0x501A215u;
    st->high_score  = saved_hs;
    st->best_wave   = saved_bw;
    st->save_loaded = saved_sl;
    st->assets      = saved_assets;

    // Camera defaults: clean 3/4 view behind hero facing north toward temple pavilion
    st->cam_mode  = kCamOrbit3P;
    st->cam_yaw   = 0.24f;
    st->cam_pitch = 0.27f;
    st->cam_dist  = 11.2f;
    st->cam_fov   = 62.0f;
    st->free_px   = 12.0f;
    st->free_py   = 9.0f;
    st->free_pz   = -12.0f;

    // Bright sunlit morning Mediterranean atmosphere
    st->time_of_day  = 10.5f;
    st->shading_mode = GEAI_SHADING_PBR;

    // Hero spawn facing +Z
    st->hx = 0.0f;
    st->hy = 0.0f;
    st->hz = -6.0f;
    st->hyaw = 0.0f;
    st->hp = 100.0f;
    st->max_hp = 100.0f;
    st->energy = 100.0f;
    st->max_energy = 100.0f;
    st->grounded = 1u;

    // Obelisk
    st->obelisk_hp = 200.0f;
    st->obelisk_max_hp = 200.0f;
    st->wave = 1u;

    // Braziers
    const float bx[kMaxBraziers] = { -4.5f, 4.5f, -6.5f, 6.5f, -5.2f, 5.2f };
    const float by[kMaxBraziers] = {  0.0f, 0.0f,  0.0f, 0.0f,  kUpperY, kUpperY };
    const float bz[kMaxBraziers] = { -13.0f, -13.0f, 12.5f, 12.5f, 19.5f, 19.5f };
    for (uint32_t i = 0u; i < kMaxBraziers; ++i) {
        st->braziers[i].x = bx[i];
        st->braziers[i].y = by[i];
        st->braziers[i].z = bz[i];
    }

    // Relic chests
    const float cx[kMaxChests] = { -12.8f, 12.8f, -9.2f, 9.2f };
    const float cy[kMaxChests] = {   0.0f,  0.0f, kUpperY, kUpperY };
    const float cz[kMaxChests] = {  -8.8f, -8.8f, 26.2f, 26.2f };
    const float cyaw[kMaxChests] = { 0.8f, -0.8f, 2.3f, -2.3f };
    for (uint32_t i = 0u; i < kMaxChests; ++i) {
        st->chests[i].x = cx[i];
        st->chests[i].y = cy[i];
        st->chests[i].z = cz[i];
        st->chests[i].yaw = cyaw[i];
        st->chests[i].glow_phase = static_cast<float>(i) * 1.4f;
    }

    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        st->props[i].body_id = kInvalidBodyId;
    }

    st->aim_dir_z = 1.0f;
}

static inline void push_popup(SolarisState* st, float x, float y, float z,
                              const char* msg, float r, float g, float b) {
    if (!st || !msg) return;
    for (uint32_t i = 0u; i < kMaxPopups; ++i) {
        if (!st->popups[i].alive) {
            FloatText& p = st->popups[i];
            p.x = x; p.y = y; p.z = z;
            p.vy = 1.35f;
            p.r = r; p.g = g; p.b = b;
            p.life = 0.0f;
            p.max_life = 1.15f;
            p.alive = 1u;
            std::strncpy(p.text, msg, sizeof(p.text) - 1u);
            p.text[sizeof(p.text) - 1u] = '\0';
            return;
        }
    }
}

static inline void emit_event_safe(GeaiHostContext* ctx, uint32_t type_id,
                                   uint32_t sender_id, float a, float b, float c, float d,
                                   uint64_t payload = 0ull) {
    if (ctx && ctx->publish_event) {
        GeaiEvent ev{};
        ev.type_id = type_id;
        ev.sender_id = sender_id;
        ev.a = a; ev.b = b; ev.c = c; ev.d = d;
        ev.payload = payload;
        ctx->publish_event(ctx->event_user, &ev);
    }
}

static inline SolarisState* get_solaris_state(GeaiHostContext* ctx) {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(SolarisState)) {
        return nullptr;
    }
    return reinterpret_cast<SolarisState*>(ctx->persistent_state);
}

static inline const SolarisState* get_solaris_state_const(const GeaiHostContext* ctx) {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(SolarisState)) {
        return nullptr;
    }
    return reinterpret_cast<const SolarisState*>(ctx->persistent_state);
}

static inline float terrain_height_at(float x, float z) {
    if (z >= kUpperZMin && z <= kUpperZMax && std::fabs(x) <= kUpperHalfW) {
        return kUpperY;
    }
    if (z >= kStairZMin && z <= kStairZMax && std::fabs(x) <= kStairHalfW) {
        const float t = clampf((z - kStairZMin) / (kStairZMax - kStairZMin), 0.0f, 1.0f);
        return t * kUpperY;
    }
    return 0.0f;
}

/* ============================================================================
 * System Tick Entry Points (Implemented in separate systems/*.cpp TUs)
 * ============================================================================ */

void solaris_reset_host_tick_tracker();

int solaris_tick_input(GeaiHostContext* ctx);
int solaris_tick_ai(GeaiHostContext* ctx);
int solaris_tick_physics(GeaiHostContext* ctx);
int solaris_tick_vfx_lights(GeaiHostContext* ctx);
int solaris_tick_world_render(GeaiHostContext* ctx);
int solaris_tick_hud(GeaiHostContext* ctx);

} // namespace solaris
