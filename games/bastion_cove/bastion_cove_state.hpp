#pragma once

#include "geai/module_api.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace bastion_cove {

// ============================================================================
// Bastion Cove 3D (Island Fortress Siege) — Shared POD Contract (ABI v5.1)
// ============================================================================

constexpr float kPi = 3.14159265359f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kFixedDt = 1.0f / 60.0f;
constexpr float kGravity = -24.0f;
constexpr uint32_t kInvalidBodyId = 0xFFFFFFFFu;

// World geometry coordinates (consistent across NavMesh, Physics3D & Renderer)
// Water surface sits at y = -0.55f
// Beach plateau: X in [-16, 16], Z in [-18, 0], top Y = 0.0f
// Ramp up to fortress courtyard: X in [-4, 4], Z in [0, 5.5], Y slopes 0.0 -> 1.8f
// Fortress stone courtyard: X in [-11, 11], Z in [5.5, 16.5], top Y = 1.8f
// Lighthouse Keep stands at (0.0f, 1.8f, 13.8f)
// Watchtowers stand at (-9.0f, 1.8f, 13.2f) and (+9.0f, 1.8f, 13.2f)
// Wooden Pier juts out from (0.0f, 0.15f, -13.5f) to (0.0f, 0.15f, -24.0f)
// Pirate Galleon Ship anchored at (-12.5f, -0.4f, -24.0f)
constexpr float kWaterY = -0.55f;
constexpr float kBeachY = 0.0f;
constexpr float kCourtyardY = 1.8f;
constexpr float kRampStartZ = 0.0f;
constexpr float kRampEndZ = 5.5f;
constexpr float kRampHalfW = 4.0f;

constexpr float kLighthouseX = 0.0f;
constexpr float kLighthouseY = 1.8f;
constexpr float kLighthouseZ = 13.8f;

constexpr float kHeroRadius = 0.42f;
constexpr float kHeroHalfHeight = 0.65f;
constexpr float kHeroSpeed = 9.0f;
constexpr float kCannonCooldown = 0.28f;
constexpr float kMortarCooldown = 1.20f;
constexpr float kHeroDashSpeed = 19.5f;

// Pool capacities (keep CoveState comfortably < 128 KB)
constexpr uint32_t kMaxRaiders = 16u;
constexpr uint32_t kMaxProjectiles = 24u;
constexpr uint32_t kMaxProps = 32u;
constexpr uint32_t kMaxDecals = 24u;
constexpr uint32_t kMaxParticles = 192u;
constexpr uint32_t kMaxPopups = 20u;
constexpr uint32_t kMaxWaypoints = 6u;
constexpr uint32_t kMaxWaves = 5u;

// Raider types
enum RaiderKind : uint8_t {
    kRaiderDeckhand = 0u,
    kRaiderBrute    = 1u,
    kRaiderSapper   = 2u,
};

// Destructible fortress/dock prop kinds
enum PropKind : uint8_t {
    kPropCrate     = 0u,
    kPropPowderKeg = 1u,
    kPropMerlon    = 2u,
    kPropChest     = 3u,
};

// Particle kinds
enum ParticleKind : uint8_t {
    kPartSmoke  = 0u,
    kPartFire   = 1u,
    kPartSpark  = 2u,
    kPartWood   = 3u,
    kPartStone  = 4u,
    kPartSplash = 5u,
    kPartGold   = 6u,
    kPartBone   = 7u,
};

// Camera presets
enum CameraMode : uint8_t {
    kCamAction3P = 0u, // Dramatic 3/4 third-person siege view looking across cove toward ship
    kCamTactical = 1u, // Elevated fortress view showing full island, pier & galleon
    kCamBayVista = 2u, // Sweeping hero vista framing ocean, galleon, pier & lighthouse
};

// Lighting presets (cycled with 'L')
enum TimeOfDay : uint8_t {
    kTodNoon     = 0u,
    kTodSunset   = 1u,
    kTodTwilight = 2u,
};

// Popup types
enum PopupKind : uint8_t {
    kPopDamage = 0u,
    kPopScore  = 1u,
    kPopGold   = 2u,
    kPopBoom   = 3u,
};

// Deterministic Inter-Module Event IDs
enum EventType : uint32_t {
    kEvtCannonFire   = 4001u,
    kEvtKegExplode   = 4002u,
    kEvtPropBreak    = 4003u,
    kEvtRaiderHit    = 4004u,
    kEvtRaiderDefeat = 4005u,
    kEvtBeaconHit    = 4006u,
    kEvtWaveClear    = 4007u,
    kEvtHeroDash     = 4008u,
};

struct Raider3D {
    uint8_t active;
    uint8_t kind;
    uint8_t wp_count;
    uint8_t wp_idx;
    float x, y, z;
    float vx, vy, vz;
    float yaw;
    float hp;
    float max_hp;
    float anim_phase;
    float attack_cd;
    float hit_flash;
    float repath_timer;
    float wp_x[kMaxWaypoints];
    float wp_z[kMaxWaypoints];
};

struct Projectile3D {
    uint8_t active;
    uint8_t is_mortar;
    uint8_t pad[2];
    uint32_t body_id;
    float x, y, z;
    float vx, vy, vz;
    float life;
};

struct DestructProp3D {
    uint8_t active;
    uint8_t kind;
    uint8_t sleeping;
    uint8_t pad;
    uint32_t body_id;
    float x, y, z;
    float vx, vy, vz;
    float qx, qy, qz, qw;
    float hx, hy, hz;
    float hp;
    float max_hp;
    float mass;
    float hit_flash;
    float rest_timer;
};

struct ScorchDecal3D {
    uint8_t active;
    uint8_t pad[3];
    float x, y, z;
    float size;
    float rot_y;
    float alpha;
};

struct Particle3D {
    uint8_t active;
    uint8_t kind;
    uint8_t pad[2];
    float x, y, z;
    float vx, vy, vz;
    float r, g, b;
    float size;
    float rot;
    float ang_vel;
    float life;
    float max_life;
};

struct FloatPopup {
    uint8_t active;
    uint8_t kind;
    uint8_t pad[2];
    float x, y, z;
    float vy;
    float life;
    float max_life;
    uint32_t value;
    float r, g, b;
};

struct CoveState {
    uint32_t initialized;
    uint32_t rng_state;
    float time_sec;

    // Hero (Corsair Captain)
    float hx, hy, hz;
    float hvx, hvy, hvz;
    float hyaw;
    float hp, max_hp;
    uint8_t grounded;
    uint8_t has_aim_hit;
    uint8_t pad_h[2];
    float run_phase;
    float fire_cd;
    float mortar_cd;
    float recoil_timer;
    float dash_timer;
    float aim_tx, aim_ty, aim_tz;

    // Input requests produced by hero_input
    float move_x, move_z;
    uint8_t req_jump;
    uint8_t req_fire;
    uint8_t req_mortar;
    uint8_t req_dash;
    uint8_t req_restart;
    uint8_t req_cam_cycle;
    uint8_t req_tod_cycle;
    uint8_t pad_i;

    // World entities
    Raider3D raiders[kMaxRaiders];
    Projectile3D projectiles[kMaxProjectiles];
    DestructProp3D props[kMaxProps];
    ScorchDecal3D decals[kMaxDecals];
    uint32_t decal_cursor;
    Particle3D particles[kMaxParticles];
    uint32_t particle_cursor;
    FloatPopup popups[kMaxPopups];
    uint32_t popup_cursor;

    // Wave progression & fortress state
    uint32_t wave;
    uint32_t wave_spawns_left;
    float spawn_timer;
    uint32_t score;
    uint32_t highscore;
    uint32_t gold;
    float lighthouse_hp;
    float lighthouse_max_hp;
    float beacon_angle;

    // Transient explosion flash & screen shake
    float blast_x, blast_y, blast_z;
    float blast_intensity;
    float camera_shake;
    float hit_vignette;

    // Game flow & view modes
    uint8_t game_over;
    uint8_t victory;
    uint8_t camera_mode;
    uint8_t time_of_day;
    float cam_x, cam_y, cam_z;
    float cam_tx, cam_ty, cam_tz;
    uint8_t cam_init;
    uint8_t pad_c[3];

    // Physics3D, NavMesh & Save synchronization
    uint8_t phys_dirty;
    uint8_t nav_dirty;
    uint8_t save_loaded;
    uint8_t pad_s;
    uint64_t last_phys_tick;
    uint32_t ground_body_id;

    // GPU Mesh & Texture Handles (reset on hot-reload)
    uint32_t assets_built;
    uint32_t mesh_hero_skinned;
    uint32_t mesh_raider_skinned;
    uint32_t mesh_island_terrain;
    uint32_t mesh_fortress_courtyard;
    uint32_t mesh_lighthouse;
    uint32_t mesh_lighthouse_lantern;
    uint32_t mesh_watchtower;
    uint32_t mesh_wooden_pier;
    uint32_t mesh_galleon_ship;
    uint32_t mesh_brass_cannon;
    uint32_t mesh_palm_tree;
    uint32_t mesh_crate;
    uint32_t mesh_powder_keg;
    uint32_t mesh_stone_merlon;
    uint32_t mesh_treasure_chest;
    uint32_t mesh_cannonball;
    uint32_t mesh_brazier;
    uint32_t mesh_cloud;
    uint32_t mesh_rock_cluster;

    uint32_t tex_sand;
    uint32_t tex_cobble;
    uint32_t tex_wood_plank;
    uint32_t tex_stone_wall;
    uint32_t tex_keg_wood;
    uint32_t tex_scorch_decal;
    uint32_t tex_particle_smoke;
    uint32_t tex_particle_spark;
    uint32_t tex_ui_heart;
    uint32_t tex_ui_cannon;
    uint32_t tex_ui_doubloon;
    uint32_t tex_ui_skull;
    uint32_t tex_ui_lighthouse;
    uint32_t tex_ui_parchment;
};

static_assert(std::is_trivially_copyable_v<CoveState>,
              "CoveState must remain trivially copyable for snapshot memcpy");
static_assert(sizeof(CoveState) <= 131072u,
              "CoveState must fit comfortably inside the 1 MiB module arena");

// ============================================================================
// Math & Utility Helpers
// ============================================================================

inline float clampf(float v, float lo, float hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float lerpf(float a, float b, float t) noexcept {
    return a + (b - a) * t;
}

inline float rand01(uint32_t& state) noexcept {
    uint32_t x = (state == 0u) ? 0xC07EB457u : state;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    state = x;
    return static_cast<float>(x & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float rand_range(uint32_t& state, float lo, float hi) noexcept {
    return lo + (hi - lo) * rand01(state);
}

inline CoveState* get_state(GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(CoveState)) {
        return nullptr;
    }
    return static_cast<CoveState*>(ctx->persistent_state);
}

inline const CoveState* get_const_state(const GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(CoveState)) {
        return nullptr;
    }
    return static_cast<const CoveState*>(ctx->persistent_state);
}

inline float island_ground_height(float x, float z) noexcept {
    if (z >= kRampEndZ) return kCourtyardY;
    if (z > kRampStartZ && std::fabs(x) <= kRampHalfW + 0.35f) {
        const float t = clampf((z - kRampStartZ) / (kRampEndZ - kRampStartZ), 0.0f, 1.0f);
        return lerpf(kBeachY, kCourtyardY, t);
    }
    if (z < -13.0f && std::fabs(x) <= 2.4f) return 0.15f;
    return kBeachY;
}

inline void mat4_identity(float out[16]) noexcept {
    std::memset(out, 0, 16u * sizeof(float));
    out[0] = 1.0f; out[5] = 1.0f; out[10] = 1.0f; out[15] = 1.0f;
}

inline void mat4_mul(float out[16], const float a[16], const float b[16]) noexcept {
    float r[16]{};
    for (uint32_t row = 0u; row < 4u; ++row) {
        for (uint32_t col = 0u; col < 4u; ++col) {
            r[row * 4u + col] =
                a[row * 4u + 0u] * b[0u * 4u + col] +
                a[row * 4u + 1u] * b[1u * 4u + col] +
                a[row * 4u + 2u] * b[2u * 4u + col] +
                a[row * 4u + 3u] * b[3u * 4u + col];
        }
    }
    std::memcpy(out, r, sizeof(r));
}

inline void make_trs(float out[16],
                     float tx, float ty, float tz,
                     float rx, float ry, float rz,
                     float sx, float sy, float sz) noexcept {
    const float cx = std::cos(rx), sxr = std::sin(rx);
    const float cy = std::cos(ry), syr = std::sin(ry);
    const float cz = std::cos(rz), szr = std::sin(rz);

    const float r00 = cz * cy + szr * sxr * syr;
    const float r01 = szr * cx;
    const float r02 = -cz * syr + szr * sxr * cy;
    const float r10 = -szr * cy + cz * sxr * syr;
    const float r11 = cz * cx;
    const float r12 = szr * syr + cz * sxr * cy;
    const float r20 = cx * syr;
    const float r21 = -sxr;
    const float r22 = cx * cy;

    out[0]  = r00 * sx; out[1]  = r01 * sx; out[2]  = r02 * sx; out[3]  = 0.0f;
    out[4]  = r10 * sy; out[5]  = r11 * sy; out[6]  = r12 * sy; out[7]  = 0.0f;
    out[8]  = r20 * sz; out[9]  = r21 * sz; out[10] = r22 * sz; out[11] = 0.0f;
    out[12] = tx;       out[13] = ty;       out[14] = tz;       out[15] = 1.0f;
}

inline void make_trs_yaw(float out[16],
                         float tx, float ty, float tz,
                         float yaw, float sx, float sy, float sz) noexcept {
    make_trs(out, tx, ty, tz, 0.0f, yaw, 0.0f, sx, sy, sz);
}

inline void make_trs_quat(float out[16],
                          float tx, float ty, float tz,
                          float qx, float qy, float qz, float qw,
                          float sx, float sy, float sz) noexcept {
    const float n2 = qx * qx + qy * qy + qz * qz + qw * qw;
    if (n2 < 1e-8f) {
        make_trs(out, tx, ty, tz, 0.0f, 0.0f, 0.0f, sx, sy, sz);
        return;
    }
    const float inv_n = 1.0f / std::sqrt(n2);
    const float x = qx * inv_n, y = qy * inv_n, z = qz * inv_n, w = qw * inv_n;
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;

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
    out[12] = tx; out[13] = ty; out[14] = tz; out[15] = 1.0f;
}

inline void make_bone_pivot(float out[16],
                            float px, float py, float pz,
                            float rx, float ry, float rz,
                            float tx, float ty, float tz) noexcept {
    float t0[16]{}, rot[16]{}, t1[16]{}, tmp[16]{};
    mat4_identity(t0);
    t0[12] = -px; t0[13] = -py; t0[14] = -pz;
    make_trs(rot, 0.0f, 0.0f, 0.0f, rx, ry, rz, 1.0f, 1.0f, 1.0f);
    mat4_identity(t1);
    t1[12] = px + tx; t1[13] = py + ty; t1[14] = pz + tz;
    mat4_mul(tmp, t0, rot);
    mat4_mul(out, tmp, t1);
}

inline void reset_gpu_handles(CoveState& st) noexcept {
    st.assets_built = 0u;
    st.mesh_hero_skinned = 0u;
    st.mesh_raider_skinned = 0u;
    st.mesh_island_terrain = 0u;
    st.mesh_fortress_courtyard = 0u;
    st.mesh_lighthouse = 0u;
    st.mesh_lighthouse_lantern = 0u;
    st.mesh_watchtower = 0u;
    st.mesh_wooden_pier = 0u;
    st.mesh_galleon_ship = 0u;
    st.mesh_brass_cannon = 0u;
    st.mesh_palm_tree = 0u;
    st.mesh_crate = 0u;
    st.mesh_powder_keg = 0u;
    st.mesh_stone_merlon = 0u;
    st.mesh_treasure_chest = 0u;
    st.mesh_cannonball = 0u;
    st.mesh_brazier = 0u;
    st.mesh_cloud = 0u;
    st.mesh_rock_cluster = 0u;
    st.tex_sand = 0u;
    st.tex_cobble = 0u;
    st.tex_wood_plank = 0u;
    st.tex_stone_wall = 0u;
    st.tex_keg_wood = 0u;
    st.tex_scorch_decal = 0u;
    st.tex_particle_smoke = 0u;
    st.tex_particle_spark = 0u;
    st.tex_ui_heart = 0u;
    st.tex_ui_cannon = 0u;
    st.tex_ui_doubloon = 0u;
    st.tex_ui_skull = 0u;
    st.tex_ui_lighthouse = 0u;
    st.tex_ui_parchment = 0u;
}

inline void add_prop(CoveState& st, uint8_t kind, float x, float base_y, float z) noexcept {
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        DestructProp3D& p = st.props[i];
        if (p.active) continue;
        p.active = 1u;
        p.kind = kind;
        p.sleeping = 1u;
        p.pad = 0u;
        p.body_id = kInvalidBodyId;
        switch (kind) {
        case kPropPowderKeg:
            p.hx = 0.45f; p.hy = 0.56f; p.hz = 0.45f;
            p.max_hp = 22.0f; p.mass = 4.5f;
            break;
        case kPropMerlon:
            p.hx = 0.65f; p.hy = 0.55f; p.hz = 0.48f;
            p.max_hp = 95.0f; p.mass = 14.0f;
            break;
        case kPropChest:
            p.hx = 0.58f; p.hy = 0.42f; p.hz = 0.40f;
            p.max_hp = 35.0f; p.mass = 5.5f;
            break;
        default: // Crate
            p.hx = 0.55f; p.hy = 0.55f; p.hz = 0.55f;
            p.max_hp = 48.0f; p.mass = 6.0f;
            break;
        }
        p.hp = p.max_hp;
        p.x = x; p.y = base_y + p.hy; p.z = z;
        p.vx = p.vy = p.vz = 0.0f;
        p.qx = p.qy = p.qz = 0.0f; p.qw = 1.0f;
        p.hit_flash = 0.0f;
        p.rest_timer = 0.0f;
        return;
    }
}

inline void spawn_wave_props(CoveState& st) noexcept {
    std::memset(st.props, 0, sizeof(st.props));
    // Beach barricade with explosive powder kegs!
    add_prop(st, kPropCrate,     -6.2f, kBeachY, -4.5f);
    add_prop(st, kPropCrate,     -5.0f, kBeachY, -4.5f);
    add_prop(st, kPropPowderKeg, -5.6f, kBeachY, -5.7f);
    add_prop(st, kPropCrate,      5.0f, kBeachY, -4.5f);
    add_prop(st, kPropCrate,      6.2f, kBeachY, -4.5f);
    add_prop(st, kPropPowderKeg,  5.6f, kBeachY, -5.7f);
    add_prop(st, kPropPowderKeg,  0.0f, kBeachY, -7.2f);
    add_prop(st, kPropCrate,     -1.2f, kBeachY, -7.2f);
    add_prop(st, kPropCrate,      1.2f, kBeachY, -7.2f);
    // Pier supply crates & chest
    add_prop(st, kPropCrate,     -1.4f, 0.15f, -15.5f);
    add_prop(st, kPropPowderKeg,  1.4f, 0.15f, -16.8f);
    add_prop(st, kPropChest,      0.0f, 0.15f, -19.8f);
    // Fortress courtyard merlons & chests
    add_prop(st, kPropMerlon,    -7.4f, kCourtyardY,  6.2f);
    add_prop(st, kPropMerlon,    -5.4f, kCourtyardY,  6.2f);
    add_prop(st, kPropMerlon,     5.4f, kCourtyardY,  6.2f);
    add_prop(st, kPropMerlon,     7.4f, kCourtyardY,  6.2f);
    add_prop(st, kPropPowderKeg, -4.2f, kCourtyardY,  8.5f);
    add_prop(st, kPropPowderKeg,  4.2f, kCourtyardY,  8.5f);
    add_prop(st, kPropChest,     -7.2f, kCourtyardY, 10.6f);
    add_prop(st, kPropChest,      7.2f, kCourtyardY, 10.6f);
    // Stacked beach watch crates
    add_prop(st, kPropCrate,     -9.8f, kBeachY, -8.5f);
    add_prop(st, kPropCrate,     -9.8f, kBeachY + 1.1f, -8.5f);
    add_prop(st, kPropCrate,      9.8f, kBeachY, -8.5f);
    add_prop(st, kPropPowderKeg,  8.5f, kBeachY, -8.5f);
}

inline void init_fresh_state(CoveState& st) noexcept {
    const uint32_t saved_hs = st.highscore;
    const uint8_t saved_loaded = st.save_loaded;
    std::memset(&st, 0, sizeof(CoveState));
    st.initialized = 1u;
    st.rng_state = 0xB45710C0u;
    st.highscore = saved_hs;
    st.save_loaded = saved_loaded;

    // Corsair Captain starts commanding the top of the fortress ramp facing the bay!
    st.hx = 0.0f;
    st.hy = kCourtyardY + kHeroHalfHeight + 0.42f;
    st.hz = 6.8f;
    st.hyaw = kPi; // Facing -Z toward beach, pier & pirate galleon
    st.hp = 100.0f;
    st.max_hp = 100.0f;
    st.grounded = 1u;
    st.aim_tx = 0.0f;
    st.aim_ty = 0.5f;
    st.aim_tz = -7.0f;

    st.wave = 1u;
    st.wave_spawns_left = 4u;
    st.spawn_timer = 0.25f;
    st.gold = 50u;
    st.lighthouse_hp = 200.0f;
    st.lighthouse_max_hp = 200.0f;
    st.camera_mode = kCamAction3P;
    st.time_of_day = kTodNoon;
    st.phys_dirty = 1u;
    st.nav_dirty = 1u;
    st.ground_body_id = kInvalidBodyId;

    spawn_wave_props(st);
}

inline void hash_bytes(uint64_t& h, const void* ptr, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0u; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
}

inline uint64_t compute_state_hash(const CoveState& st) noexcept {
    uint64_t h = 14695981039346656037ULL;
    hash_bytes(h, &st.hx, sizeof(float) * 3u);
    hash_bytes(h, &st.hp, sizeof(float));
    hash_bytes(h, &st.hyaw, sizeof(float));
    hash_bytes(h, &st.score, sizeof(uint32_t));
    hash_bytes(h, &st.gold, sizeof(uint32_t));
    hash_bytes(h, &st.wave, sizeof(uint32_t));
    hash_bytes(h, &st.lighthouse_hp, sizeof(float));
    hash_bytes(h, &st.rng_state, sizeof(uint32_t));
    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        hash_bytes(h, &st.raiders[i].active, 2u);
        hash_bytes(h, &st.raiders[i].x, sizeof(float) * 3u);
        hash_bytes(h, &st.raiders[i].hp, sizeof(float));
    }
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        hash_bytes(h, &st.props[i].active, 3u);
        hash_bytes(h, &st.props[i].x, sizeof(float) * 3u);
        hash_bytes(h, &st.props[i].hp, sizeof(float));
    }
    for (uint32_t i = 0u; i < kMaxProjectiles; ++i) {
        hash_bytes(h, &st.projectiles[i].active, 2u);
        hash_bytes(h, &st.projectiles[i].x, sizeof(float) * 3u);
    }
    return h;
}

// Per-system tick entry points (compiled as separate translation units)
void bc_reset_host_tick_tracker() noexcept;
int bc_tick_hero_input(GeaiHostContext* ctx);
int bc_tick_raider_nav_ai(GeaiHostContext* ctx);
int bc_tick_combat_physics(GeaiHostContext* ctx);
int bc_tick_fx_lighting(GeaiHostContext* ctx);
int bc_tick_world_render(GeaiHostContext* ctx);
int bc_tick_cove_hud(GeaiHostContext* ctx);

} // namespace bastion_cove
