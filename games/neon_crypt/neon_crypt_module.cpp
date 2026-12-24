// ============================================================================
// Neon Crypt — Showcase Action-Roguelike Hot-Reloadable C++20 Module (v2)
// ============================================================================
// Rules:
// - Pure C++20, zero third-party dependencies, zero mutable global state.
// - Zero heap allocations during on_tick; entire state lives in
//   ctx->persistent_state and survives on_hot_reload.
// - Deterministic fixed-step simulation with FNV-1a 64-bit state_hash.
// - Zero warnings under MSVC /W4 /WX /permissive- /fp:precise.
// ============================================================================

#include "geai/module_api.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace neon_crypt {

// ----------------------------------------------------------------------------
// Constants & World Layout ([-16..16] x [-9..9])
// ----------------------------------------------------------------------------

constexpr uint32_t kStateMagic   = 0x4E435259u; // 'NCRY'
constexpr uint32_t kStateVersion = 1u;

constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

constexpr float kWorldHalfW = 16.0f;
constexpr float kWorldHalfH = 9.0f;

constexpr float kArenaMinX = -14.8f;
constexpr float kArenaMaxX =  14.8f;
constexpr float kArenaMinY =  -7.8f;
constexpr float kArenaMaxY =   6.8f;

constexpr uint32_t kMaxPlayerBolts = 32u;
constexpr uint32_t kMaxBossOrbs    = 48u;
constexpr uint32_t kMaxMinions     = 6u;
constexpr uint32_t kMaxRelics      = 16u;
constexpr uint32_t kMaxParticles   = 128u;
constexpr uint32_t kBrazierCount   = 4u;

constexpr float kPlayerSpeed     = 9.2f;
constexpr float kPlayerDashSpeed = 24.0f;
constexpr float kPlayerDashTime  = 0.16f;
constexpr float kPlayerDashCD    = 1.25f;
constexpr float kPlayerFireCD    = 0.18f;
constexpr float kPlayerRadius    = 0.55f;
constexpr float kBoltSpeed       = 19.5f;
constexpr float kBoltRadius      = 0.24f;
constexpr float kBossRadius      = 1.05f;
constexpr float kOrbRadius       = 0.28f;
constexpr float kMinionRadius    = 0.48f;
constexpr float kRelicRadius     = 0.36f;

struct Vec2 {
    float x;
    float y;
};

constexpr Vec2 kBrazierPositions[kBrazierCount] = {
    { -13.6f,  5.6f },
    {  13.6f,  5.6f },
    { -13.6f, -6.6f },
    {  13.6f, -6.6f }
};

// ----------------------------------------------------------------------------
// Conflict-Free System Manifests (matches games/neon_crypt/manifests/*.json)
// ----------------------------------------------------------------------------

constexpr uint32_t kSystemCount = 7u;

static const GeaiSystemManifest kSystemManifests[kSystemCount] = {
    {
        "ai_boss",
        "agent-ai-boss",
        GEAI_PHASE_AI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_TAG | GEAI_COMP_AI,
        GEAI_COMP_AI | GEAI_COMP_VELOCITY,
        nullptr,
        "games/neon_crypt/systems/ai_boss.cpp"
    },
    {
        "movement",
        "agent-movement",
        GEAI_PHASE_SIMULATION,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_COLLIDER | GEAI_COMP_TAG,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY,
        "ai_boss",
        "games/neon_crypt/systems/movement.cpp"
    },
    {
        "combat",
        "agent-combat",
        GEAI_PHASE_POST_PHYSICS,
        GEAI_COMP_TRANSFORM | GEAI_COMP_COLLIDER | GEAI_COMP_TAG | GEAI_COMP_HEALTH | GEAI_COMP_AI,
        GEAI_COMP_HEALTH | GEAI_COMP_AUDIO,
        "movement,ai_boss",
        "games/neon_crypt/systems/combat.cpp"
    },
    {
        "inventory",
        "agent-inventory",
        GEAI_PHASE_POST_PHYSICS,
        GEAI_COMP_TRANSFORM | GEAI_COMP_COLLIDER | GEAI_COMP_TAG | GEAI_COMP_INVENTORY,
        GEAI_COMP_INVENTORY,
        "movement,combat",
        "games/neon_crypt/systems/inventory.cpp"
    },
    {
        "particles",
        "agent-particles",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_HEALTH | GEAI_COMP_PARTICLES,
        GEAI_COMP_PARTICLES,
        "movement,combat",
        "games/neon_crypt/systems/particles.cpp"
    },
    {
        "lighting",
        "agent-lighting",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_LIGHT | GEAI_COMP_PARTICLES | GEAI_COMP_CAMERA,
        GEAI_COMP_LIGHT,
        "movement,particles",
        "games/neon_crypt/systems/lighting.cpp,games/neon_crypt/shaders/neon_crypt.hlsl"
    },
    {
        "hud",
        "agent-hud",
        GEAI_PHASE_UI,
        GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY | GEAI_COMP_AI | GEAI_COMP_UI | GEAI_COMP_CAMERA,
        GEAI_COMP_UI,
        "combat,inventory,ai_boss",
        "games/neon_crypt/systems/hud.cpp"
    }
};

// ----------------------------------------------------------------------------
// POD Persistent State (stored entirely inside ctx->persistent_state)
// ----------------------------------------------------------------------------

struct PlayerBolt {
    float x;
    float y;
    float vx;
    float vy;
    float life;
    uint32_t active;
};

struct BossOrb {
    float x;
    float y;
    float vx;
    float vy;
    float life;
    uint32_t active;
};

struct Minion {
    float x;
    float y;
    float vx;
    float vy;
    float hp;
    float max_hp;
    float bob_phase;
    float hurt_flash;
    uint32_t active;
};

struct Relic {
    float x;
    float y;
    float bob_phase;
    float life;
    uint32_t kind;   // 0 = gold, 1 = emerald
    uint32_t active;
};

struct Particle {
    float x;
    float y;
    float vx;
    float vy;
    float life;
    float max_life;
    float size;
    float r;
    float g;
    float b;
    uint32_t active;
};

struct NeonCryptState {
    uint32_t magic;
    uint32_t version;
    uint32_t rng_state;
    uint32_t reload_count;
    uint64_t sim_tick;
    float elapsed;

    // Player (Cyan Hero)
    float player_x;
    float player_y;
    float player_vx;
    float player_vy;
    float player_hp;
    float player_max_hp;
    float player_aim_x;
    float player_aim_y;
    float fire_cooldown;
    float dash_cooldown;
    float dash_timer;
    float dash_dir_x;
    float dash_dir_y;
    float player_hurt_flash;
    uint32_t gold;
    uint32_t score;
    uint32_t hits_landed;
    uint32_t kills;

    // Boss (Magenta/Crimson Necromancer)
    float boss_x;
    float boss_y;
    float boss_vx;
    float boss_vy;
    float boss_hp;
    float boss_max_hp;
    float boss_phase_angle;
    float boss_orb_timer;
    float boss_minion_timer;
    float boss_hurt_flash;
    uint32_t boss_wave;
    uint32_t boss_defeats;

    // Dynamic pools
    PlayerBolt bolts[kMaxPlayerBolts];
    BossOrb    orbs[kMaxBossOrbs];
    Minion     minions[kMaxMinions];
    Relic      relics[kMaxRelics];
    Particle   particles[kMaxParticles];
    uint32_t   particle_cursor;
};

// ----------------------------------------------------------------------------
// Deterministic Math & RNG Helpers
// ----------------------------------------------------------------------------

inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline uint32_t next_rng(NeonCryptState* s) {
    uint32_t x = s->rng_state;
    if (x == 0u) x = 0x6D2B79F5u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s->rng_state = x;
    return x;
}

inline float rng_unit(NeonCryptState* s) {
    return static_cast<float>(next_rng(s) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float rng_range(NeonCryptState* s, float lo, float hi) {
    return lo + (hi - lo) * rng_unit(s);
}

inline float vec_len(float x, float y) {
    return std::sqrt(x * x + y * y);
}

inline bool circles_overlap(float ax, float ay, float ar, float bx, float by, float br) {
    const float dx = ax - bx;
    const float dy = ay - by;
    const float rr = ar + br;
    return (dx * dx + dy * dy) <= (rr * rr);
}

inline void emit_quad(const GeaiHostContext* ctx,
                      float x, float y, float w, float h, float rot,
                      float r, float g, float b, float a, float emissive) {
    if (!ctx || !ctx->emit_quad) return;
    GeaiDrawQuad q;
    q.x = x;
    q.y = y;
    q.w = w;
    q.h = h;
    q.rot = rot;
    q.r = r;
    q.g = g;
    q.b = b;
    q.a = a;
    q.emissive = emissive;
    ctx->emit_quad(ctx->render_user, &q);
}

inline void emit_light(const GeaiHostContext* ctx,
                       float x, float y, float radius, float intensity,
                       float r, float g, float b) {
    if (!ctx || !ctx->emit_light) return;
    GeaiPointLight l;
    l.x = x;
    l.y = y;
    l.radius = radius;
    l.intensity = intensity;
    l.r = r;
    l.g = g;
    l.b = b;
    ctx->emit_light(ctx->render_user, &l);
}

inline void emit_debug_box(const GeaiHostContext* ctx,
                           float cx, float cy, float half_w, float half_h,
                           float r, float g, float b) {
    if (!ctx || !ctx->emit_debug_box) return;
    GeaiDebugBox box;
    box.min_x = cx - half_w;
    box.min_y = cy - half_h;
    box.max_x = cx + half_w;
    box.max_y = cy + half_h;
    box.r = r;
    box.g = g;
    box.b = b;
    ctx->emit_debug_box(ctx->render_user, &box);
}

inline void log_line(const GeaiHostContext* ctx, const char* msg) {
    if (ctx && ctx->log_msg && msg) {
        ctx->log_msg(ctx->render_user, msg);
    }
}

// ----------------------------------------------------------------------------
// Spawners (zero heap allocations, fixed ring/slot pools)
// ----------------------------------------------------------------------------

void spawn_particle_burst(NeonCryptState* s,
                          float x, float y,
                          uint32_t count,
                          float speed_min, float speed_max,
                          float size,
                          float r, float g, float b,
                          float life_min, float life_max) {
    for (uint32_t i = 0u; i < count; ++i) {
        Particle& p = s->particles[s->particle_cursor];
        s->particle_cursor = (s->particle_cursor + 1u) % kMaxParticles;
        const float angle = rng_range(s, 0.0f, kTwoPi);
        const float speed = rng_range(s, speed_min, speed_max);
        const float life  = rng_range(s, life_min, life_max);
        p.x = x;
        p.y = y;
        p.vx = std::cos(angle) * speed;
        p.vy = std::sin(angle) * speed;
        p.life = life;
        p.max_life = life;
        p.size = size * rng_range(s, 0.65f, 1.35f);
        p.r = r;
        p.g = g;
        p.b = b;
        p.active = 1u;
    }
}

void spawn_player_bolt(NeonCryptState* s, float x, float y, float dir_x, float dir_y) {
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        PlayerBolt& b = s->bolts[i];
        if (!b.active) {
            const float len = vec_len(dir_x, dir_y);
            const float nx = (len > 0.001f) ? (dir_x / len) : 1.0f;
            const float ny = (len > 0.001f) ? (dir_y / len) : 0.0f;
            b.x = x + nx * 0.7f;
            b.y = y + ny * 0.7f;
            b.vx = nx * kBoltSpeed;
            b.vy = ny * kBoltSpeed;
            b.life = 2.0f;
            b.active = 1u;
            return;
        }
    }
}

void spawn_boss_orb(NeonCryptState* s, float x, float y, float dir_x, float dir_y, float speed) {
    for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
        BossOrb& o = s->orbs[i];
        if (!o.active) {
            const float len = vec_len(dir_x, dir_y);
            const float nx = (len > 0.001f) ? (dir_x / len) : -1.0f;
            const float ny = (len > 0.001f) ? (dir_y / len) : 0.0f;
            o.x = x + nx * 0.9f;
            o.y = y + ny * 0.9f;
            o.vx = nx * speed;
            o.vy = ny * speed;
            o.life = 4.2f;
            o.active = 1u;
            return;
        }
    }
}

void spawn_minion(NeonCryptState* s, float x, float y) {
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        Minion& m = s->minions[i];
        if (!m.active) {
            m.x = clampf(x, kArenaMinX + 1.0f, kArenaMaxX - 1.0f);
            m.y = clampf(y, kArenaMinY + 1.0f, kArenaMaxY - 1.0f);
            m.vx = 0.0f;
            m.vy = 0.0f;
            m.max_hp = 35.0f;
            m.hp = m.max_hp;
            m.bob_phase = rng_range(s, 0.0f, kTwoPi);
            m.hurt_flash = 0.0f;
            m.active = 1u;
            spawn_particle_burst(s, m.x, m.y, 10u, 1.5f, 5.0f, 0.16f, 0.95f, 0.2f, 0.9f, 0.2f, 0.45f);
            return;
        }
    }
}

void spawn_relic(NeonCryptState* s, float x, float y, uint32_t kind) {
    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        Relic& r = s->relics[i];
        if (!r.active) {
            r.x = clampf(x, kArenaMinX + 0.8f, kArenaMaxX - 0.8f);
            r.y = clampf(y, kArenaMinY + 0.8f, kArenaMaxY - 0.8f);
            r.bob_phase = rng_range(s, 0.0f, kTwoPi);
            r.life = 14.0f;
            r.kind = kind;
            r.active = 1u;
            return;
        }
    }
}

// ----------------------------------------------------------------------------
// State Validation & Initialization
// ----------------------------------------------------------------------------

NeonCryptState* get_state(GeaiHostContext* ctx) {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(NeonCryptState)) {
        return nullptr;
    }
    return static_cast<NeonCryptState*>(ctx->persistent_state);
}

const NeonCryptState* get_const_state(const GeaiHostContext* ctx) {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(NeonCryptState)) {
        return nullptr;
    }
    return static_cast<const NeonCryptState*>(ctx->persistent_state);
}

void init_fresh_state(NeonCryptState* s) {
    std::memset(s, 0, sizeof(NeonCryptState));
    s->magic = kStateMagic;
    s->version = kStateVersion;
    s->rng_state = 0xC0FFEE42u;
    s->reload_count = 0u;
    s->sim_tick = 0u;
    s->elapsed = 0.0f;

    s->player_x = -8.2f;
    s->player_y = -0.6f;
    s->player_max_hp = 100.0f;
    s->player_hp = s->player_max_hp;
    s->player_aim_x = 1.0f;
    s->player_aim_y = 0.0f;
    s->fire_cooldown = 0.05f;

    s->boss_x = 7.6f;
    s->boss_y = 0.4f;
    s->boss_max_hp = 360.0f;
    s->boss_hp = s->boss_max_hp;
    s->boss_orb_timer = 0.25f;
    s->boss_minion_timer = 2.8f;

    // Seed initial arena life so frame 1 is immediately dynamic & readable
    spawn_minion(s, 2.2f,  3.2f);
    spawn_minion(s, 3.0f, -3.5f);
    spawn_minion(s, 5.2f,  0.1f);

    spawn_relic(s, -3.2f,  2.8f, 0u);
    spawn_relic(s, -1.8f, -3.2f, 1u);
    spawn_relic(s,  0.6f,  1.2f, 0u);

    spawn_particle_burst(s, s->boss_x, s->boss_y, 16u, 1.2f, 4.5f, 0.18f, 0.92f, 0.18f, 0.95f, 0.35f, 0.7f);
}

// ----------------------------------------------------------------------------
// Simulation Phases (mirrors the 7 manifests)
// ----------------------------------------------------------------------------

void phase_ai_boss(NeonCryptState* s, float dt) {
    s->boss_phase_angle += dt * 0.95f;
    const float target_x = 7.8f + std::cos(s->boss_phase_angle * 0.7f) * 2.4f;
    const float target_y = 0.2f + std::sin(s->boss_phase_angle * 1.35f) * 3.8f;

    s->boss_vx = (target_x - s->boss_x) * 2.6f;
    s->boss_vy = (target_y - s->boss_y) * 2.6f;

    s->boss_orb_timer -= dt;
    if (s->boss_orb_timer <= 0.0f) {
        const float to_px = s->player_x - s->boss_x;
        const float to_py = s->player_y - s->boss_y;
        const float base_angle = std::atan2(to_py, to_px);

        if ((s->boss_wave % 2u) == 0u) {
            // Aimed 5-orb crimson spread
            for (int i = -2; i <= 2; ++i) {
                const float a = base_angle + static_cast<float>(i) * 0.22f;
                spawn_boss_orb(s, s->boss_x, s->boss_y, std::cos(a), std::sin(a), 7.8f);
            }
        } else {
            // Radial 8-orb arcane ring
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float a = s->boss_phase_angle + static_cast<float>(i) * (kTwoPi / 8.0f);
                spawn_boss_orb(s, s->boss_x, s->boss_y, std::cos(a), std::sin(a), 6.2f);
            }
        }
        ++s->boss_wave;
        s->boss_orb_timer = 0.92f;
        spawn_particle_burst(s, s->boss_x, s->boss_y, 8u, 1.5f, 4.0f, 0.14f, 1.0f, 0.16f, 0.55f, 0.2f, 0.4f);
    }

    s->boss_minion_timer -= dt;
    if (s->boss_minion_timer <= 0.0f) {
        uint32_t active_count = 0u;
        for (uint32_t i = 0u; i < kMaxMinions; ++i) {
            if (s->minions[i].active) ++active_count;
        }
        if (active_count < 4u) {
            const float spawn_a = rng_range(s, 0.0f, kTwoPi);
            spawn_minion(s, s->boss_x + std::cos(spawn_a) * 2.8f, s->boss_y + std::sin(spawn_a) * 2.8f);
        }
        s->boss_minion_timer = 3.2f;
    }

    // Minion skull drift AI toward player
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        Minion& m = s->minions[i];
        if (!m.active) continue;
        m.bob_phase += dt * 4.2f;
        const float dx = s->player_x - m.x;
        const float dy = s->player_y - m.y;
        const float dist = vec_len(dx, dy);
        if (dist > 0.001f) {
            const float speed = 2.9f;
            m.vx = (dx / dist) * speed + std::cos(m.bob_phase) * 0.85f;
            m.vy = (dy / dist) * speed + std::sin(m.bob_phase * 1.3f) * 1.05f;
        }
    }
}

void compute_player_intent(NeonCryptState* s, uint32_t buttons,
                           float* out_mx, float* out_my,
                           bool* out_fire, bool* out_dash) {
    if (buttons != 0u) {
        float mx = 0.0f;
        float my = 0.0f;
        if (buttons & GEAI_BTN_LEFT)  mx -= 1.0f;
        if (buttons & GEAI_BTN_RIGHT) mx += 1.0f;
        if (buttons & GEAI_BTN_UP)    my += 1.0f;
        if (buttons & GEAI_BTN_DOWN)  my -= 1.0f;
        const float len = vec_len(mx, my);
        if (len > 0.001f) {
            mx /= len;
            my /= len;
            s->player_aim_x = mx;
            s->player_aim_y = my;
        } else {
            const float dx = s->boss_x - s->player_x;
            const float dy = s->boss_y - s->player_y;
            const float blen = vec_len(dx, dy);
            if (blen > 0.001f) {
                s->player_aim_x = dx / blen;
                s->player_aim_y = dy / blen;
            }
        }
        *out_mx = mx;
        *out_my = my;
        *out_fire = (buttons & GEAI_BTN_ACTION) != 0u;
        *out_dash = (buttons & GEAI_BTN_DASH) != 0u;
        return;
    }

    // Deterministic showcase autopilot when buttons == 0
    const float orbit_a = s->elapsed * 1.15f + 2.2f;
    float desired_x = -2.5f + std::cos(orbit_a) * 6.8f;
    float desired_y = std::sin(orbit_a * 1.45f) * 4.8f;

    // Pull toward nearest relic if close
    float best_relic_d = 6.2f;
    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        const Relic& r = s->relics[i];
        if (!r.active) continue;
        const float d = vec_len(r.x - s->player_x, r.y - s->player_y);
        if (d < best_relic_d) {
            best_relic_d = d;
            desired_x = r.x;
            desired_y = r.y;
        }
    }

    float mx = desired_x - s->player_x;
    float my = desired_y - s->player_y;

    // Dodge nearby crimson boss orbs
    bool threat_close = false;
    for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
        const BossOrb& o = s->orbs[i];
        if (!o.active) continue;
        const float dx = s->player_x - o.x;
        const float dy = s->player_y - o.y;
        const float d = vec_len(dx, dy);
        if (d > 0.01f && d < 3.4f) {
            const float weight = (3.4f - d) * 3.8f;
            mx += (dx / d) * weight;
            my += (dy / d) * weight;
            if (d < 1.9f) threat_close = true;
        }
    }

    // Keep slight distance from boss body
    const float bdx = s->player_x - s->boss_x;
    const float bdy = s->player_y - s->boss_y;
    const float bd = vec_len(bdx, bdy);
    if (bd > 0.01f && bd < 6.0f) {
        mx += (bdx / bd) * (6.0f - bd) * 1.8f;
        my += (bdy / bd) * (6.0f - bd) * 1.8f;
    }

    const float mlen = vec_len(mx, my);
    if (mlen > 0.001f) {
        mx /= mlen;
        my /= mlen;
    }

    // Aim at nearest active minion if close, otherwise at boss
    float aim_tx = s->boss_x;
    float aim_ty = s->boss_y;
    float nearest_minion_d = 9.0f;
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        const Minion& m = s->minions[i];
        if (!m.active) continue;
        const float d = vec_len(m.x - s->player_x, m.y - s->player_y);
        if (d < nearest_minion_d) {
            nearest_minion_d = d;
            aim_tx = m.x;
            aim_ty = m.y;
        }
    }
    const float adx = aim_tx - s->player_x;
    const float ady = aim_ty - s->player_y;
    const float alen = vec_len(adx, ady);
    if (alen > 0.001f) {
        s->player_aim_x = adx / alen;
        s->player_aim_y = ady / alen;
    }

    *out_mx = mx;
    *out_my = my;
    *out_fire = true;
    *out_dash = threat_close && (s->dash_cooldown <= 0.0f);
}

void phase_movement(NeonCryptState* s, uint32_t buttons, float dt) {
    float mx = 0.0f;
    float my = 0.0f;
    bool want_fire = false;
    bool want_dash = false;
    compute_player_intent(s, buttons, &mx, &my, &want_fire, &want_dash);

    if (s->fire_cooldown > 0.0f) s->fire_cooldown -= dt;
    if (s->dash_cooldown > 0.0f) s->dash_cooldown -= dt;
    if (s->dash_timer > 0.0f)    s->dash_timer -= dt;
    if (s->player_hurt_flash > 0.0f) s->player_hurt_flash -= dt;
    if (s->boss_hurt_flash > 0.0f)   s->boss_hurt_flash -= dt;

    if (want_dash && s->dash_cooldown <= 0.0f) {
        s->dash_timer = kPlayerDashTime;
        s->dash_cooldown = kPlayerDashCD;
        if (vec_len(mx, my) > 0.01f) {
            s->dash_dir_x = mx;
            s->dash_dir_y = my;
        } else {
            s->dash_dir_x = s->player_aim_x;
            s->dash_dir_y = s->player_aim_y;
        }
        spawn_particle_burst(s, s->player_x, s->player_y, 14u, 2.0f, 6.5f, 0.16f, 0.2f, 0.95f, 1.0f, 0.18f, 0.42f);
    }

    if (s->dash_timer > 0.0f) {
        s->player_vx = s->dash_dir_x * kPlayerDashSpeed;
        s->player_vy = s->dash_dir_y * kPlayerDashSpeed;
        if ((s->sim_tick % 2u) == 0u) {
            spawn_particle_burst(s, s->player_x, s->player_y, 2u, 0.4f, 1.6f, 0.14f, 0.25f, 0.92f, 1.0f, 0.12f, 0.25f);
        }
    } else {
        s->player_vx = mx * kPlayerSpeed;
        s->player_vy = my * kPlayerSpeed;
    }

    s->player_x = clampf(s->player_x + s->player_vx * dt, kArenaMinX + kPlayerRadius, kArenaMaxX - kPlayerRadius);
    s->player_y = clampf(s->player_y + s->player_vy * dt, kArenaMinY + kPlayerRadius, kArenaMaxY - kPlayerRadius);

    if (want_fire && s->fire_cooldown <= 0.0f) {
        spawn_player_bolt(s, s->player_x, s->player_y, s->player_aim_x, s->player_aim_y);
        s->fire_cooldown = kPlayerFireCD;
    }

    // Move boss
    s->boss_x = clampf(s->boss_x + s->boss_vx * dt, kArenaMinX + kBossRadius, kArenaMaxX - kBossRadius);
    s->boss_y = clampf(s->boss_y + s->boss_vy * dt, kArenaMinY + kBossRadius, kArenaMaxY - kBossRadius);

    // Move minions
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        Minion& m = s->minions[i];
        if (!m.active) continue;
        if (m.hurt_flash > 0.0f) m.hurt_flash -= dt;
        m.x = clampf(m.x + m.vx * dt, kArenaMinX + kMinionRadius, kArenaMaxX - kMinionRadius);
        m.y = clampf(m.y + m.vy * dt, kArenaMinY + kMinionRadius, kArenaMaxY - kMinionRadius);
    }

    // Move player plasma bolts
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.life -= dt;
        if (b.life <= 0.0f || b.x < kArenaMinX || b.x > kArenaMaxX || b.y < kArenaMinY || b.y > kArenaMaxY) {
            b.active = 0u;
            spawn_particle_burst(s, clampf(b.x, kArenaMinX, kArenaMaxX), clampf(b.y, kArenaMinY, kArenaMaxY),
                                 4u, 1.0f, 3.2f, 0.11f, 0.25f, 0.95f, 1.0f, 0.12f, 0.24f);
        }
    }

    // Move boss crimson orbs
    for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
        BossOrb& o = s->orbs[i];
        if (!o.active) continue;
        o.x += o.vx * dt;
        o.y += o.vy * dt;
        o.life -= dt;
        if (o.life <= 0.0f || o.x < kArenaMinX || o.x > kArenaMaxX || o.y < kArenaMinY || o.y > kArenaMaxY) {
            o.active = 0u;
        }
    }
}

void phase_combat(NeonCryptState* s) {
    // Player bolts vs Boss & Minions
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;

        if (circles_overlap(b.x, b.y, kBoltRadius, s->boss_x, s->boss_y, kBossRadius)) {
            b.active = 0u;
            s->boss_hp -= 16.0f;
            s->boss_hurt_flash = 0.12f;
            ++s->hits_landed;
            s->score += 25u;
            spawn_particle_burst(s, b.x, b.y, 10u, 1.8f, 6.2f, 0.15f, 0.95f, 0.28f, 0.98f, 0.18f, 0.42f);
            if ((s->hits_landed % 3u) == 0u) {
                spawn_relic(s,
                            s->boss_x + rng_range(s, -3.0f, 1.5f),
                            s->boss_y + rng_range(s, -2.5f, 2.5f),
                            (s->hits_landed % 2u) == 0u ? 1u : 0u);
            }
            if (s->boss_hp <= 0.0f) {
                ++s->boss_defeats;
                s->score += 500u;
                s->boss_hp = s->boss_max_hp;
                spawn_particle_burst(s, s->boss_x, s->boss_y, 28u, 2.0f, 9.0f, 0.24f, 1.0f, 0.35f, 0.95f, 0.35f, 0.8f);
                spawn_relic(s, s->boss_x - 1.2f, s->boss_y + 0.8f, 1u);
                spawn_relic(s, s->boss_x + 1.0f, s->boss_y - 0.9f, 0u);
            }
            continue;
        }

        for (uint32_t m_idx = 0u; m_idx < kMaxMinions; ++m_idx) {
            Minion& m = s->minions[m_idx];
            if (!m.active) continue;
            if (circles_overlap(b.x, b.y, kBoltRadius, m.x, m.y, kMinionRadius)) {
                b.active = 0u;
                m.hp -= 18.0f;
                m.hurt_flash = 0.12f;
                ++s->hits_landed;
                s->score += 15u;
                spawn_particle_burst(s, m.x, m.y, 8u, 1.5f, 5.2f, 0.14f, 0.35f, 0.98f, 0.65f, 0.15f, 0.36f);
                if (m.hp <= 0.0f) {
                    m.active = 0u;
                    ++s->kills;
                    s->score += 120u;
                    spawn_relic(s, m.x, m.y, (s->kills % 2u) == 0u ? 1u : 0u);
                    spawn_particle_burst(s, m.x, m.y, 16u, 2.0f, 7.0f, 0.18f, 1.0f, 0.82f, 0.25f, 0.25f, 0.55f);
                }
                break;
            }
        }
    }

    // Boss orbs vs Player (dash grants brief i-frames)
    if (s->dash_timer <= 0.0f) {
        for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
            BossOrb& o = s->orbs[i];
            if (!o.active) continue;
            if (circles_overlap(o.x, o.y, kOrbRadius, s->player_x, s->player_y, kPlayerRadius)) {
                o.active = 0u;
                s->player_hp -= 10.0f;
                s->player_hurt_flash = 0.18f;
                spawn_particle_burst(s, s->player_x, s->player_y, 10u, 1.8f, 5.6f, 0.15f, 1.0f, 0.22f, 0.32f, 0.18f, 0.42f);
                if (s->player_hp <= 0.0f) {
                    // Respawn cleanly for continuous play
                    s->player_hp = s->player_max_hp;
                    s->player_x = -8.2f;
                    s->player_y = 0.0f;
                    spawn_particle_burst(s, s->player_x, s->player_y, 20u, 2.0f, 6.5f, 0.2f, 0.25f, 0.95f, 1.0f, 0.3f, 0.6f);
                }
            }
        }
    }
}

void phase_inventory(NeonCryptState* s, float dt) {
    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        Relic& r = s->relics[i];
        if (!r.active) continue;
        r.bob_phase += dt * 3.8f;
        r.life -= dt;
        if (r.life <= 0.0f) {
            r.active = 0u;
            continue;
        }
        if (circles_overlap(s->player_x, s->player_y, kPlayerRadius + 0.35f, r.x, r.y, kRelicRadius)) {
            r.active = 0u;
            if (r.kind == 0u) {
                s->gold += 10u;
                s->score += 75u;
                spawn_particle_burst(s, r.x, r.y, 10u, 1.4f, 4.5f, 0.13f, 1.0f, 0.85f, 0.22f, 0.18f, 0.38f);
            } else {
                s->gold += 25u;
                s->score += 150u;
                s->player_hp = clampf(s->player_hp + 12.0f, 0.0f, s->player_max_hp);
                spawn_particle_burst(s, r.x, r.y, 12u, 1.4f, 4.8f, 0.14f, 0.22f, 1.0f, 0.58f, 0.2f, 0.42f);
            }
        }
    }
}

void phase_update_particles(NeonCryptState* s, float dt) {
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        Particle& p = s->particles[i];
        if (!p.active) continue;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vx *= 0.94f;
        p.vy *= 0.94f;
        p.life -= dt;
        if (p.life <= 0.0f) {
            p.active = 0u;
        }
    }
}

// ----------------------------------------------------------------------------
// Rendering Phases (World [-16..16] x [-9..9])
// ----------------------------------------------------------------------------

void render_arena_and_entities(const NeonCryptState* s, const GeaiHostContext* ctx) {
    // 1. Dark crypt floor backdrop & checkerboard stone tiles
    emit_quad(ctx, 0.0f, 0.0f, kWorldHalfW * 2.0f, kWorldHalfH * 2.0f, 0.0f,
              0.055f, 0.06f, 0.085f, 1.0f, 0.0f);

    constexpr int kTilesX = 16;
    constexpr int kTilesY = 8;
    const float tile_w = (kArenaMaxX - kArenaMinX) / static_cast<float>(kTilesX);
    const float tile_h = (kArenaMaxY - kArenaMinY) / static_cast<float>(kTilesY);

    for (int ty = 0; ty < kTilesY; ++ty) {
        for (int tx = 0; tx < kTilesX; ++tx) {
            const float cx = kArenaMinX + (static_cast<float>(tx) + 0.5f) * tile_w;
            const float cy = kArenaMinY + (static_cast<float>(ty) + 0.5f) * tile_h;
            const bool alt = ((tx + ty) & 1) != 0;
            const float shade = alt ? 0.095f : 0.075f;
            emit_quad(ctx, cx, cy, tile_w - 0.07f, tile_h - 0.07f, 0.0f,
                      shade, shade * 1.05f, shade * 1.38f, 1.0f, 0.0f);
        }
    }

    // Center arcane floor rune ring
    const float rune_pulse = 0.35f + 0.15f * std::sin(s->elapsed * 2.4f);
    emit_quad(ctx, 0.0f, -0.5f, 4.4f, 4.4f, s->elapsed * 0.18f,
              0.16f, 0.28f, 0.42f, 0.25f, rune_pulse);
    emit_quad(ctx, 0.0f, -0.5f, 3.1f, 3.1f, -s->elapsed * 0.25f,
              0.24f, 0.12f, 0.38f, 0.28f, rune_pulse);

    // 2. Brick perimeter walls
    constexpr float kWallThick = 0.9f;
    // Top / Bottom walls
    emit_quad(ctx, 0.0f, kArenaMaxY + kWallThick * 0.5f, 31.4f, kWallThick, 0.0f,
              0.14f, 0.14f, 0.19f, 1.0f, 0.0f);
    emit_quad(ctx, 0.0f, kArenaMinY - kWallThick * 0.5f, 31.4f, kWallThick, 0.0f,
              0.12f, 0.12f, 0.17f, 1.0f, 0.0f);
    // Left / Right walls
    emit_quad(ctx, kArenaMinX - kWallThick * 0.5f, -0.5f, kWallThick, 15.8f, 0.0f,
              0.13f, 0.13f, 0.18f, 1.0f, 0.0f);
    emit_quad(ctx, kArenaMaxX + kWallThick * 0.5f, -0.5f, kWallThick, 15.8f, 0.0f,
              0.13f, 0.13f, 0.18f, 1.0f, 0.0f);

    // Brick accent segments on top & bottom walls
    for (int i = -7; i <= 7; ++i) {
        const float bx = static_cast<float>(i) * 2.0f;
        emit_quad(ctx, bx, kArenaMaxY + kWallThick * 0.5f, 1.82f, 0.62f, 0.0f,
                  0.21f, 0.20f, 0.26f, 1.0f, 0.0f);
        emit_quad(ctx, bx + 0.5f, kArenaMinY - kWallThick * 0.5f, 1.82f, 0.62f, 0.0f,
                  0.18f, 0.17f, 0.23f, 1.0f, 0.0f);
    }

    // 3. Corner fire braziers
    for (uint32_t i = 0u; i < kBrazierCount; ++i) {
        const Vec2& bp = kBrazierPositions[i];
        const float flicker = 0.85f + 0.15f * std::sin(s->elapsed * 11.0f + static_cast<float>(i) * 1.9f);
        // Stone bowl
        emit_quad(ctx, bp.x, bp.y, 0.95f, 0.95f, 0.0f, 0.22f, 0.20f, 0.24f, 1.0f, 0.0f);
        // Outer orange flame
        emit_quad(ctx, bp.x, bp.y + 0.06f, 0.62f * flicker, 0.72f * flicker,
                  std::sin(s->elapsed * 7.0f + static_cast<float>(i)) * 0.16f,
                  1.0f, 0.42f, 0.08f, 0.95f, 1.35f);
        // Hot yellow core
        emit_quad(ctx, bp.x, bp.y + 0.10f, 0.34f * flicker, 0.40f * flicker,
                  0.0f, 1.0f, 0.88f, 0.35f, 1.0f, 1.85f);
    }

    // 4. Relics (glowing gold & emerald)
    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        const Relic& r = s->relics[i];
        if (!r.active) continue;
        const float by = r.y + std::sin(r.bob_phase) * 0.12f;
        if (r.kind == 0u) {
            emit_quad(ctx, r.x, by, 0.46f, 0.46f, r.bob_phase * 0.6f,
                      1.0f, 0.82f, 0.18f, 1.0f, 1.4f);
            emit_quad(ctx, r.x, by, 0.24f, 0.24f, 0.785f,
                      1.0f, 0.96f, 0.65f, 1.0f, 1.8f);
        } else {
            emit_quad(ctx, r.x, by, 0.48f, 0.56f, 0.785f,
                      0.15f, 0.98f, 0.55f, 1.0f, 1.5f);
            emit_quad(ctx, r.x, by, 0.22f, 0.22f, 0.0f,
                      0.78f, 1.0f, 0.88f, 1.0f, 1.9f);
        }
        emit_debug_box(ctx, r.x, by, kRelicRadius, kRelicRadius, 1.0f, 0.88f, 0.25f);
    }

    // 5. Minion skulls
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        const Minion& m = s->minions[i];
        if (!m.active) continue;
        const bool hit = (m.hurt_flash > 0.0f);
        const float bob = std::sin(m.bob_phase) * 0.1f;
        emit_quad(ctx, m.x, m.y + bob, 0.84f, 0.84f, std::sin(m.bob_phase * 0.7f) * 0.12f,
                  hit ? 1.0f : 0.82f, hit ? 1.0f : 0.78f, hit ? 1.0f : 0.88f, 1.0f, hit ? 1.6f : 0.3f);
        // Glowing eyes
        emit_quad(ctx, m.x - 0.16f, m.y + bob + 0.08f, 0.16f, 0.16f, 0.0f,
                  1.0f, 0.18f, 0.45f, 1.0f, 1.8f);
        emit_quad(ctx, m.x + 0.16f, m.y + bob + 0.08f, 0.16f, 0.16f, 0.0f,
                  1.0f, 0.18f, 0.45f, 1.0f, 1.8f);
        emit_debug_box(ctx, m.x, m.y, kMinionRadius, kMinionRadius, 0.95f, 0.45f, 0.95f);
    }

    // 6. Necromancer Boss (magenta/crimson) + orbiting arcane shield crystals + world HP bar
    {
        const bool hit = (s->boss_hurt_flash > 0.0f);
        const float pulse = 1.0f + 0.08f * std::sin(s->elapsed * 5.0f);
        // Outer aura ring
        emit_quad(ctx, s->boss_x, s->boss_y, 2.5f * pulse, 2.5f * pulse, -s->elapsed * 0.9f,
                  0.88f, 0.12f, 0.78f, 0.25f, 1.2f);
        // Robe & core
        emit_quad(ctx, s->boss_x, s->boss_y - 0.1f, 1.65f, 2.05f, 0.0f,
                  hit ? 1.0f : 0.56f, hit ? 0.95f : 0.08f, hit ? 1.0f : 0.42f, 1.0f, hit ? 2.0f : 0.65f);
        emit_quad(ctx, s->boss_x, s->boss_y + 0.28f, 0.95f, 0.95f, 0.785f,
                  1.0f, 0.25f, 0.85f, 1.0f, 1.4f);
        // Glowing crimson visor eyes
        emit_quad(ctx, s->boss_x - 0.24f, s->boss_y + 0.34f, 0.22f, 0.14f, 0.0f,
                  1.0f, 0.92f, 0.35f, 1.0f, 2.0f);
        emit_quad(ctx, s->boss_x + 0.24f, s->boss_y + 0.34f, 0.22f, 0.14f, 0.0f,
                  1.0f, 0.92f, 0.35f, 1.0f, 2.0f);

        // 4 Orbiting arcane shield crystals
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float ca = s->elapsed * 2.2f + static_cast<float>(c) * (kTwoPi * 0.25f);
            const float cx = s->boss_x + std::cos(ca) * 1.9f;
            const float cy = s->boss_y + std::sin(ca) * 1.55f;
            emit_quad(ctx, cx, cy, 0.42f, 0.62f, ca + 0.785f,
                      1.0f, 0.18f, 0.92f, 1.0f, 1.65f);
        }

        // Boss overhead HP bar
        const float hp_frac = clampf(s->boss_hp / s->boss_max_hp, 0.0f, 1.0f);
        emit_quad(ctx, s->boss_x, s->boss_y + 1.55f, 2.4f, 0.24f, 0.0f,
                  0.12f, 0.06f, 0.14f, 0.95f, 0.0f);
        emit_quad(ctx, s->boss_x - 1.16f * (1.0f - hp_frac), s->boss_y + 1.55f,
                  2.32f * hp_frac, 0.16f, 0.0f,
                  1.0f, 0.18f, 0.52f, 1.0f, 1.3f);

        emit_debug_box(ctx, s->boss_x, s->boss_y, kBossRadius, kBossRadius, 1.0f, 0.2f, 0.85f);
    }

    // 7. Player (Cyan Hero)
    {
        const bool hit = (s->player_hurt_flash > 0.0f);
        const bool dashing = (s->dash_timer > 0.0f);
        const float glow = dashing ? 2.1f : 1.35f;
        // Cloak/body
        emit_quad(ctx, s->player_x, s->player_y, 0.95f, 1.12f, 0.0f,
                  hit ? 1.0f : 0.08f, hit ? 0.35f : 0.85f, hit ? 0.35f : 1.0f, 1.0f, glow * 0.75f);
        // Core visor / torch crystal
        emit_quad(ctx, s->player_x + s->player_aim_x * 0.32f, s->player_y + s->player_aim_y * 0.32f,
                  0.42f, 0.42f, 0.785f, 0.82f, 1.0f, 1.0f, 1.0f, glow);
        emit_debug_box(ctx, s->player_x, s->player_y, kPlayerRadius, kPlayerRadius, 0.15f, 1.0f, 1.0f);
    }

    // 8. Projectiles
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        const PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;
        const float rot = std::atan2(b.vy, b.vx);
        emit_quad(ctx, b.x, b.y, 0.68f, 0.26f, rot, 0.18f, 0.96f, 1.0f, 1.0f, 2.0f);
        emit_quad(ctx, b.x, b.y, 0.34f, 0.14f, rot, 0.90f, 1.0f, 1.0f, 1.0f, 2.2f);
        emit_debug_box(ctx, b.x, b.y, kBoltRadius, kBoltRadius, 0.25f, 1.0f, 1.0f);
    }

    for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
        const BossOrb& o = s->orbs[i];
        if (!o.active) continue;
        emit_quad(ctx, o.x, o.y, 0.56f, 0.56f, s->elapsed * 6.0f, 1.0f, 0.14f, 0.36f, 1.0f, 1.85f);
        emit_quad(ctx, o.x, o.y, 0.28f, 0.28f, 0.0f, 1.0f, 0.80f, 0.86f, 1.0f, 2.1f);
        emit_debug_box(ctx, o.x, o.y, kOrbRadius, kOrbRadius, 1.0f, 0.2f, 0.25f);
    }

    // 9. Particles (emissive sparks)
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        const Particle& p = s->particles[i];
        if (!p.active) continue;
        const float alpha = (p.max_life > 0.001f) ? clampf(p.life / p.max_life, 0.0f, 1.0f) : 0.0f;
        const float sz = p.size * (0.4f + 0.6f * alpha);
        emit_quad(ctx, p.x, p.y, sz, sz, s->elapsed * 8.0f + static_cast<float>(i),
                  p.r, p.g, p.b, alpha, 1.6f * alpha);
    }
}

void render_lighting(const NeonCryptState* s, const GeaiHostContext* ctx) {
    // 4 Corner warm-orange fire braziers
    for (uint32_t i = 0u; i < kBrazierCount; ++i) {
        const Vec2& bp = kBrazierPositions[i];
        const float flicker = 0.86f + 0.14f * std::sin(s->elapsed * 12.3f + static_cast<float>(i) * 2.1f);
        emit_light(ctx, bp.x, bp.y, 8.8f * flicker, 1.55f * flicker, 1.0f, 0.52f, 0.14f);
    }

    // Player cyan/white torch light
    emit_light(ctx, s->player_x, s->player_y, 7.6f, 1.85f, 0.25f, 0.92f, 1.0f);

    // Necromancer Boss pulsing magenta aura light
    const float boss_pulse = 0.9f + 0.15f * std::sin(s->elapsed * 4.5f);
    emit_light(ctx, s->boss_x, s->boss_y, 9.2f * boss_pulse, 1.9f * boss_pulse, 0.96f, 0.16f, 0.82f);

    // Each active cyan plasma bolt carries its own dynamic point light
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        const PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;
        emit_light(ctx, b.x, b.y, 3.2f, 1.05f, 0.2f, 0.95f, 1.0f);
    }

    // Boss crimson orb lights (capped gently so scene stays balanced)
    uint32_t orb_lights = 0u;
    for (uint32_t i = 0u; i < kMaxBossOrbs && orb_lights < 12u; ++i) {
        const BossOrb& o = s->orbs[i];
        if (!o.active) continue;
        emit_light(ctx, o.x, o.y, 2.6f, 0.8f, 1.0f, 0.18f, 0.38f);
        ++orb_lights;
    }

    // Subtle relic sparkle lights
    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        const Relic& r = s->relics[i];
        if (!r.active) continue;
        if (r.kind == 0u) {
            emit_light(ctx, r.x, r.y, 2.8f, 0.75f, 1.0f, 0.82f, 0.2f);
        } else {
            emit_light(ctx, r.x, r.y, 3.0f, 0.85f, 0.18f, 1.0f, 0.55f);
        }
    }
}

void render_hud(const NeonCryptState* s, const GeaiHostContext* ctx) {
    constexpr float kHudY = 8.15f;

    // Dark top HUD backdrop bar
    emit_quad(ctx, 0.0f, kHudY, 31.2f, 1.15f, 0.0f, 0.04f, 0.045f, 0.07f, 0.92f, 0.0f);

    // Player HP bar (left side)
    const float p_frac = clampf(s->player_hp / s->player_max_hp, 0.0f, 1.0f);
    constexpr float kBarW = 8.4f;
    constexpr float kPLeft = -14.6f;
    emit_quad(ctx, kPLeft + kBarW * 0.5f, kHudY, kBarW, 0.44f, 0.0f, 0.12f, 0.14f, 0.18f, 1.0f, 0.0f);
    emit_quad(ctx, kPLeft + (kBarW - 0.14f) * p_frac * 0.5f + 0.07f, kHudY,
              (kBarW - 0.14f) * p_frac, 0.30f, 0.0f,
              0.12f, 0.95f, 0.98f, 1.0f, 1.25f);

    // Boss HP bar (right side)
    const float b_frac = clampf(s->boss_hp / s->boss_max_hp, 0.0f, 1.0f);
    constexpr float kBRight = 14.6f;
    emit_quad(ctx, kBRight - kBarW * 0.5f, kHudY, kBarW, 0.44f, 0.0f, 0.16f, 0.08f, 0.14f, 1.0f, 0.0f);
    emit_quad(ctx, kBRight - (kBarW - 0.14f) * b_frac * 0.5f - 0.07f, kHudY,
              (kBarW - 0.14f) * b_frac, 0.30f, 0.0f,
              0.98f, 0.16f, 0.58f, 1.0f, 1.35f);

    // Center Gold/Score pips (up to 10 emissive gold/emerald pips)
    const uint32_t pips = (s->gold / 10u) + (s->score / 150u);
    const uint32_t shown = (pips > 10u) ? 10u : pips;
    for (uint32_t i = 0u; i < 10u; ++i) {
        const float px = -2.25f + static_cast<float>(i) * 0.5f;
        const bool lit = (i < shown);
        if (lit) {
            emit_quad(ctx, px, kHudY, 0.34f, 0.34f, 0.785f,
                      1.0f, 0.85f, 0.18f, 1.0f, 1.5f);
        } else {
            emit_quad(ctx, px, kHudY, 0.28f, 0.28f, 0.785f,
                      0.18f, 0.18f, 0.24f, 0.85f, 0.0f);
        }
    }
}

// ----------------------------------------------------------------------------
// FNV-1a 64-bit State Hash
// ----------------------------------------------------------------------------

uint64_t fnv1a_64(const void* data, size_t size) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0u; i < size; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

// ----------------------------------------------------------------------------
// Exported Module Callbacks
// ----------------------------------------------------------------------------

const GeaiSystemManifest* mod_get_manifest(uint32_t index) {
    if (index >= kSystemCount) return nullptr;
    return &kSystemManifests[index];
}

int mod_on_init(GeaiHostContext* ctx) {
    NeonCryptState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "neon_crypt: persistent_state buffer too small in on_init");
        return -1;
    }
    init_fresh_state(s);
    log_line(ctx, "neon_crypt: initialized showcase state");
    return 0;
}

int mod_on_hot_reload(GeaiHostContext* ctx) {
    NeonCryptState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "neon_crypt: persistent_state buffer too small in on_hot_reload");
        return -1;
    }
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
        log_line(ctx, "neon_crypt: cold-initialized state during hot reload");
        return 0;
    }
    ++s->reload_count;
    log_line(ctx, "neon_crypt: hot reload preserved persistent state");
    return 0;
}

int mod_on_tick(GeaiHostContext* ctx) {
    NeonCryptState* s = get_state(ctx);
    if (!s) return -1;
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
    }

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.25f) ? ctx->dt : (1.0f / 60.0f);
    s->elapsed += dt;
    ++s->sim_tick;

    // Ordered execution matching manifest DAG:
    // ai_boss -> movement -> combat -> inventory -> particles -> lighting -> hud
    phase_ai_boss(s, dt);
    phase_movement(s, ctx->buttons, dt);
    phase_combat(s);
    phase_inventory(s, dt);
    phase_update_particles(s, dt);

    render_arena_and_entities(s, ctx);
    render_lighting(s, ctx);
    render_hud(s, ctx);

    return 0;
}

void mod_on_shutdown(GeaiHostContext* ctx) {
    log_line(ctx, "neon_crypt: shutdown");
}

uint64_t mod_state_hash(const GeaiHostContext* ctx) {
    const NeonCryptState* s = get_const_state(ctx);
    if (!s) return 0ULL;
    return fnv1a_64(s, sizeof(NeonCryptState));
}

static const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "neon_crypt",
    kSystemCount,
    &mod_get_manifest,
    &mod_on_init,
    &mod_on_tick,
    &mod_on_hot_reload,
    &mod_on_shutdown,
    &mod_state_hash
};

} // namespace neon_crypt

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &neon_crypt::kExports;
}
