#pragma once
// ============================================================================
// Neon Crypt — Shared POD Persistent State & Helpers (Module ABI v5.6)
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

namespace neon_crypt {

// ----------------------------------------------------------------------------
// Constants & World Layout ([-16..16] x [-9..9])
// ----------------------------------------------------------------------------

constexpr uint32_t kStateMagic   = 0x4E435259u; // 'NCRY'
constexpr uint32_t kStateVersion = 3u;

constexpr uint32_t kEventBossHit = 1u;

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
constexpr uint32_t kPillarCount    = 4u;
constexpr uint32_t kMaxGpuLights   = 64u;

constexpr float kPillarHalfW     = 0.95f;
constexpr float kPillarHalfH     = 0.95f;

constexpr float kPlayerSpeed     = 9.4f;
constexpr float kPlayerDashSpeed = 24.5f;
constexpr float kPlayerDashTime  = 0.16f;
constexpr float kPlayerDashCD    = 1.15f;
constexpr float kPlayerFireCD    = 0.19f;
constexpr float kPlayerRadius    = 0.55f;
constexpr float kBoltSpeed       = 20.0f;
constexpr float kBoltRadius      = 0.24f;
constexpr float kBossRadius      = 1.05f;
constexpr float kOrbRadius       = 0.28f;
constexpr float kMinionRadius    = 0.48f;
constexpr float kRelicRadius     = 0.36f;

constexpr uint32_t kGoldPerUpgrade      = 5u;
constexpr uint32_t kAutoRestartDelay    = 90u;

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

constexpr Vec2 kPillarPositions[kPillarCount] = {
    { -6.0f, -3.5f },
    { -6.0f,  3.5f },
    {  6.0f, -3.5f },
    {  6.0f,  3.5f }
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
    uint32_t kind; // 0 = gold (+1), 1 = emerald (+2 gold, +15 HP)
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

    // Camera & game feel
    float cam_x;
    float cam_y;
    float cam_shake;
    float boss_banner_timer;
    float levelup_banner_timer;

    // Progression & game over state
    uint32_t wave;
    uint32_t upgrade_level;
    uint32_t game_over;
    uint32_t game_over_ticks;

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
    float boss_spiral_angle;
    float boss_orb_timer;
    float boss_minion_timer;
    float boss_hurt_flash;
    uint32_t boss_pattern;
    uint32_t boss_defeats;
    uint32_t boss_phase;          // 1 = normal, 2 = <70% HP, 3 = enraged (<40% HP or wave >= 2)
    float boss_teleport_timer;
    float boss_beam_telegraph;
    float boss_beam_active;
    float boss_beam_angle;
    float boss_beam_hit_cd;

    // Dynamic fixed pools
    PlayerBolt bolts[kMaxPlayerBolts];
    BossOrb    orbs[kMaxBossOrbs];
    Minion     minions[kMaxMinions];
    Relic      relics[kMaxRelics];
    Particle   particles[kMaxParticles];
    uint32_t   particle_cursor;
};

static_assert(std::is_trivially_copyable_v<NeonCryptState>,
              "NeonCryptState must be trivially copyable POD for hot-reload persistence");

// ----------------------------------------------------------------------------
// Deterministic Math, RNG & String Formatting Helpers
// ----------------------------------------------------------------------------

inline float clampf(float v, float lo, float hi) {
    if (!std::isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float nc_dt(const GeaiHostContext* ctx) {
    return (ctx && ctx->dt > 0.0f && ctx->dt < 0.25f) ? ctx->dt : (1.0f / 60.0f);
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

inline float dist_sq(float ax, float ay, float bx, float by) {
    const float dx = ax - bx;
    const float dy = ay - by;
    return dx * dx + dy * dy;
}

inline bool circles_overlap(float ax, float ay, float ar, float bx, float by, float br) {
    const float rr = ar + br;
    return dist_sq(ax, ay, bx, by) <= (rr * rr);
}

inline void resolve_circle_pillar(float* cx, float* cy, float radius,
                                  float px, float py, float half_w, float half_h) {
    const float closest_x = clampf(*cx, px - half_w, px + half_w);
    const float closest_y = clampf(*cy, py - half_h, py + half_h);
    const float dx = *cx - closest_x;
    const float dy = *cy - closest_y;
    const float d2 = dx * dx + dy * dy;
    if (d2 >= radius * radius) return;
    if (d2 > 1e-6f) {
        const float d = std::sqrt(d2);
        const float push = radius - d;
        *cx += (dx / d) * push;
        *cy += (dy / d) * push;
    } else {
        const float pen_x = (half_w + radius) - std::fabs(*cx - px);
        const float pen_y = (half_h + radius) - std::fabs(*cy - py);
        if (pen_x < pen_y) {
            *cx += (*cx >= px) ? pen_x : -pen_x;
        } else {
            *cy += (*cy >= py) ? pen_y : -pen_y;
        }
    }
}

inline void resolve_all_pillars(float* cx, float* cy, float radius) {
    for (uint32_t i = 0u; i < kPillarCount; ++i) {
        resolve_circle_pillar(cx, cy, radius,
                              kPillarPositions[i].x, kPillarPositions[i].y,
                              kPillarHalfW, kPillarHalfH);
    }
}

inline bool circle_hits_any_pillar(float cx, float cy, float radius) {
    for (uint32_t i = 0u; i < kPillarCount; ++i) {
        const float px = kPillarPositions[i].x;
        const float py = kPillarPositions[i].y;
        const float closest_x = clampf(cx, px - kPillarHalfW, px + kPillarHalfW);
        const float closest_y = clampf(cy, py - kPillarHalfH, py + kPillarHalfH);
        const float dx = cx - closest_x;
        const float dy = cy - closest_y;
        if (dx * dx + dy * dy <= radius * radius) {
            return true;
        }
    }
    return false;
}

inline float compute_beam_length(float ox, float oy, float dir_x, float dir_y, float max_len) {
    float best_t = max_len;
    for (uint32_t i = 0u; i < kPillarCount; ++i) {
        const float min_x = kPillarPositions[i].x - kPillarHalfW;
        const float max_x = kPillarPositions[i].x + kPillarHalfW;
        const float min_y = kPillarPositions[i].y - kPillarHalfH;
        const float max_y = kPillarPositions[i].y + kPillarHalfH;

        float tmin = 0.0f;
        float tmax = best_t;

        if (std::fabs(dir_x) > 1e-6f) {
            float t1 = (min_x - ox) / dir_x;
            float t2 = (max_x - ox) / dir_x;
            if (t1 > t2) { const float tmp = t1; t1 = t2; t2 = tmp; }
            if (t1 > tmin) tmin = t1;
            if (t2 < tmax) tmax = t2;
        } else if (ox < min_x || ox > max_x) {
            continue;
        }

        if (std::fabs(dir_y) > 1e-6f) {
            float t1 = (min_y - oy) / dir_y;
            float t2 = (max_y - oy) / dir_y;
            if (t1 > t2) { const float tmp = t1; t1 = t2; t2 = tmp; }
            if (t1 > tmin) tmin = t1;
            if (t2 < tmax) tmax = t2;
        } else if (oy < min_y || oy > max_y) {
            continue;
        }

        if (tmax >= tmin && tmin >= 0.0f && tmin < best_t) {
            best_t = tmin;
        }
    }
    return best_t;
}

inline void add_screen_shake(NeonCryptState* s, float amount) {
    s->cam_shake = clampf(s->cam_shake + amount, 0.0f, 1.2f);
}

inline void fmt_append_str(char* buf, size_t cap, size_t* pos, const char* str) {
    if (!buf || !pos || !str || cap == 0u || *pos >= cap) return;
    while (*str != '\0' && (*pos + 1u) < cap) {
        buf[*pos] = *str;
        ++(*pos);
        ++str;
    }
    if (*pos < cap) {
        buf[*pos] = '\0';
    }
}

inline void fmt_append_u32(char* buf, size_t cap, size_t* pos, uint32_t value) {
    if (!buf || !pos || cap == 0u || *pos >= cap) return;
    char tmp[16];
    size_t len = 0u;
    if (value == 0u) {
        tmp[len++] = '0';
    } else {
        while (value > 0u && len < sizeof(tmp)) {
            tmp[len++] = static_cast<char>('0' + (value % 10u));
            value /= 10u;
        }
    }
    while (len > 0u && (*pos + 1u) < cap) {
        buf[*pos] = tmp[--len];
        ++(*pos);
    }
    if (*pos < cap) {
        buf[*pos] = '\0';
    }
}

// ----------------------------------------------------------------------------
// Host Callback Wrappers (all null-safe)
// ----------------------------------------------------------------------------

inline void set_camera_2d(const GeaiHostContext* ctx,
                          float center_x, float center_y,
                          float view_w, float view_h, float ambient) {
    if (!ctx || !ctx->set_camera_2d) return;
    ctx->set_camera_2d(ctx->render_user, center_x, center_y, view_w, view_h, ambient);
}

inline void emit_quad(const GeaiHostContext* ctx,
                      float x, float y, float w, float h, float rot,
                      float r, float g, float b, float a, float emissive,
                      uint32_t blend_mode = GEAI_BLEND_ALPHA) {
    if (!ctx || !ctx->emit_quad) return;
    GeaiDrawQuad q{};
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
    q.texture_id = 0u;
    q.u0 = 0.0f;
    q.v0 = 0.0f;
    q.u1 = 1.0f;
    q.v1 = 1.0f;
    q.blend_mode = blend_mode;
    ctx->emit_quad(ctx->render_user, &q);
}

inline void emit_light(const GeaiHostContext* ctx,
                       float x, float y, float radius, float intensity,
                       float r, float g, float b) {
    if (!ctx || !ctx->emit_light) return;
    GeaiPointLight l{};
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
    GeaiDebugBox box{};
    box.min_x = cx - half_w;
    box.min_y = cy - half_h;
    box.max_x = cx + half_w;
    box.max_y = cy + half_h;
    box.r = r;
    box.g = g;
    box.b = b;
    ctx->emit_debug_box(ctx->render_user, &box);
}

inline void emit_text(const GeaiHostContext* ctx,
                      float x, float y, float scale,
                      float r, float g, float b, float a,
                      const char* text) {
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

inline void emit_sfx(const GeaiHostContext* ctx, GeaiSfxId sfx, float volume, float pitch) {
    if (!ctx || !ctx->emit_sfx) return;
    ctx->emit_sfx(ctx->render_user, sfx, volume, pitch);
}

inline void emit_sfx_spatial(const GeaiHostContext* ctx,
                             GeaiSfxId sfx, float wx, float wy,
                             float volume, float pitch) {
    if (!ctx) return;
    if (ctx->emit_sfx_spatial) {
        ctx->emit_sfx_spatial(ctx->render_user, sfx, wx, wy, volume, pitch);
    } else if (ctx->emit_sfx) {
        ctx->emit_sfx(ctx->render_user, sfx, volume, pitch);
    }
}

inline void set_music_state(const GeaiHostContext* ctx, uint32_t track_id, float intensity) {
    if (!ctx || !ctx->set_music_state) return;
    ctx->set_music_state(ctx->render_user, track_id, clampf(intensity, 0.0f, 1.0f));
}

inline void publish_event(const GeaiHostContext* ctx,
                          uint32_t type_id, uint32_t sender_id,
                          float a, float b, float c, float d,
                          uint64_t payload = 0ULL) {
    if (!ctx || !ctx->publish_event) return;
    GeaiEvent ev{};
    ev.type_id = type_id;
    ev.sender_id = sender_id;
    ev.a = a;
    ev.b = b;
    ev.c = c;
    ev.d = d;
    ev.payload = payload;
    ctx->publish_event(ctx->event_user, &ev);
}

inline void log_line(const GeaiHostContext* ctx, const char* msg) {
    if (ctx && ctx->log_msg && msg) {
        ctx->log_msg(ctx->render_user, msg);
    }
}

// ----------------------------------------------------------------------------
// Zero-Heap Fixed Pool Spawners
// ----------------------------------------------------------------------------

inline void spawn_particle_burst(NeonCryptState* s,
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

inline void spawn_particle_ring(NeonCryptState* s,
                                float x, float y,
                                uint32_t count,
                                float speed,
                                float size,
                                float r, float g, float b,
                                float life) {
    if (count == 0u) return;
    for (uint32_t i = 0u; i < count; ++i) {
        Particle& p = s->particles[s->particle_cursor];
        s->particle_cursor = (s->particle_cursor + 1u) % kMaxParticles;
        const float angle = static_cast<float>(i) * (kTwoPi / static_cast<float>(count));
        p.x = x + std::cos(angle) * 0.45f;
        p.y = y + std::sin(angle) * 0.45f;
        p.vx = std::cos(angle) * speed;
        p.vy = std::sin(angle) * speed;
        p.life = life;
        p.max_life = life;
        p.size = size;
        p.r = r;
        p.g = g;
        p.b = b;
        p.active = 1u;
    }
}

inline void spawn_player_bolt(NeonCryptState* s, float x, float y, float dir_x, float dir_y) {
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

inline void spawn_boss_orb(NeonCryptState* s, float x, float y, float dir_x, float dir_y, float speed) {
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
            o.life = 4.4f;
            o.active = 1u;
            return;
        }
    }
}

inline void spawn_minion(NeonCryptState* s, float x, float y) {
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        Minion& m = s->minions[i];
        if (!m.active) {
            m.x = clampf(x, kArenaMinX + 1.0f, kArenaMaxX - 1.0f);
            m.y = clampf(y, kArenaMinY + 1.0f, kArenaMaxY - 1.0f);
            resolve_all_pillars(&m.x, &m.y, kMinionRadius + 0.1f);
            m.vx = 0.0f;
            m.vy = 0.0f;
            m.max_hp = 32.0f + static_cast<float>((s->wave > 0u ? s->wave - 1u : 0u) * 8u);
            m.hp = m.max_hp;
            m.bob_phase = rng_range(s, 0.0f, kTwoPi);
            m.hurt_flash = 0.0f;
            m.active = 1u;
            spawn_particle_burst(s, m.x, m.y, 10u, 1.5f, 5.0f, 0.16f, 0.95f, 0.2f, 0.9f, 0.2f, 0.45f);
            return;
        }
    }
}

inline void spawn_relic(NeonCryptState* s, float x, float y, uint32_t kind) {
    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        Relic& r = s->relics[i];
        if (!r.active) {
            r.x = clampf(x, kArenaMinX + 0.8f, kArenaMaxX - 0.8f);
            r.y = clampf(y, kArenaMinY + 0.8f, kArenaMaxY - 0.8f);
            resolve_all_pillars(&r.x, &r.y, kRelicRadius + 0.1f);
            r.bob_phase = rng_range(s, 0.0f, kTwoPi);
            r.life = 15.0f;
            r.kind = kind;
            r.active = 1u;
            return;
        }
    }
}

// ----------------------------------------------------------------------------
// State Validation & Initialization
// ----------------------------------------------------------------------------

inline NeonCryptState* get_state(GeaiHostContext* ctx) {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(NeonCryptState)) {
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(ctx->persistent_state) % alignof(NeonCryptState)) != 0u) {
        return nullptr;
    }
    return static_cast<NeonCryptState*>(ctx->persistent_state);
}

inline const NeonCryptState* get_const_state(const GeaiHostContext* ctx) {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(NeonCryptState)) {
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(ctx->persistent_state) % alignof(NeonCryptState)) != 0u) {
        return nullptr;
    }
    return static_cast<const NeonCryptState*>(ctx->persistent_state);
}

inline NeonCryptState* ensure_state(GeaiHostContext* ctx);

inline void init_fresh_state(NeonCryptState* s) {
    const uint32_t prev_reloads = (s->magic == kStateMagic) ? s->reload_count : 0u;
    std::memset(s, 0, sizeof(NeonCryptState));
    s->magic = kStateMagic;
    s->version = kStateVersion;
    s->rng_state = 0xC0FFEE42u;
    s->reload_count = prev_reloads;
    s->sim_tick = 0u;
    s->elapsed = 0.0f;

    s->wave = 1u;
    s->upgrade_level = 1u;
    s->game_over = 0u;
    s->game_over_ticks = 0u;
    s->boss_banner_timer = 1.8f;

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
    s->boss_phase = 1u;
    s->boss_teleport_timer = 2.8f;
    s->boss_beam_telegraph = 0.0f;
    s->boss_beam_active = 0.0f;
    s->boss_beam_angle = kPi;
    s->boss_beam_hit_cd = 0.0f;

    // Seed initial arena life so frame 1 is immediately dynamic & readable
    spawn_minion(s, 2.2f,  3.2f);
    spawn_minion(s, 3.0f, -3.5f);
    spawn_minion(s, 5.2f,  0.1f);

    spawn_relic(s, -3.2f,  2.8f, 0u);
    spawn_relic(s, -1.8f, -3.2f, 1u);
    spawn_relic(s,  0.6f,  1.2f, 0u);

    spawn_particle_burst(s, s->boss_x, s->boss_y, 16u, 1.2f, 4.5f, 0.18f, 0.92f, 0.18f, 0.95f, 0.35f, 0.7f);
}

inline NeonCryptState* ensure_state(GeaiHostContext* ctx) {
    NeonCryptState* s = get_state(ctx);
    if (!s) return nullptr;
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
    }
    return s;
}

// ----------------------------------------------------------------------------
// Per-System Tick Entry Points (1:1 with manifests/*.manifest.json)
// ----------------------------------------------------------------------------

int nc_tick_ai_boss(GeaiHostContext* ctx);
int nc_tick_movement(GeaiHostContext* ctx);
int nc_tick_combat(GeaiHostContext* ctx);
int nc_tick_inventory(GeaiHostContext* ctx);
int nc_tick_particles(GeaiHostContext* ctx);
int nc_tick_lighting(GeaiHostContext* ctx);
int nc_tick_hud(GeaiHostContext* ctx);

} // namespace neon_crypt
