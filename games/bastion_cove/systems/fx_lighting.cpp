// ============================================================================
// Bastion Cove 3D — Lighting, Event-Driven VFX & Particle Simulation
// ============================================================================

#include "../bastion_cove_state.hpp"

#include <cmath>

namespace bastion_cove {

namespace {

inline void spawn_particle(CoveState& st,
                           uint8_t kind,
                           float x, float y, float z,
                           float vx, float vy, float vz,
                           float r, float g, float b,
                           float size,
                           float ang_vel,
                           float max_life) noexcept {
    Particle3D& p = st.particles[st.particle_cursor % kMaxParticles];
    st.particle_cursor = (st.particle_cursor + 1u) % kMaxParticles;
    p.active = 1u;
    p.kind = kind;
    p.pad[0] = 0u;
    p.pad[1] = 0u;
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
    p.rot = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
    p.ang_vel = ang_vel;
    p.life = max_life;
    p.max_life = (max_life > 0.01f) ? max_life : 0.01f;
}

inline void emit_cannon_fire_vfx(CoveState& st, float x, float y, float z, float yaw) noexcept {
    const float fx = std::sin(yaw);
    const float fz = std::cos(yaw);
    // Muzzle flash puffs
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float spd = rand_range(st.rng_state, 2.2f, 5.2f);
        spawn_particle(st, kPartFire,
                       x + fx * 0.25f, y, z + fz * 0.25f,
                       fx * spd + rand_range(st.rng_state, -0.9f, 0.9f),
                       rand_range(st.rng_state, 0.2f, 1.4f),
                       fz * spd + rand_range(st.rng_state, -0.9f, 0.9f),
                       1.0f, rand_range(st.rng_state, 0.55f, 0.85f), 0.16f,
                       rand_range(st.rng_state, 0.42f, 0.72f),
                       rand_range(st.rng_state, -4.0f, 4.0f),
                       rand_range(st.rng_state, 0.16f, 0.28f));
    }
    // Billowing black-powder smoke cloud
    for (uint32_t i = 0u; i < 9u; ++i) {
        const float spd = rand_range(st.rng_state, 1.2f, 4.8f);
        const float tone = rand_range(st.rng_state, 0.68f, 0.90f);
        spawn_particle(st, kPartSmoke,
                       x + rand_range(st.rng_state, -0.18f, 0.18f),
                       y + rand_range(st.rng_state, -0.10f, 0.18f),
                       z + rand_range(st.rng_state, -0.18f, 0.18f),
                       fx * spd + rand_range(st.rng_state, -1.6f, 1.6f),
                       rand_range(st.rng_state, 0.8f, 2.8f),
                       fz * spd + rand_range(st.rng_state, -1.6f, 1.6f),
                       tone, tone * 0.98f, tone * 0.94f,
                       rand_range(st.rng_state, 0.55f, 1.05f),
                       rand_range(st.rng_state, -2.2f, 2.2f),
                       rand_range(st.rng_state, 0.65f, 1.25f));
    }
    // Bright orange sparks
    for (uint32_t i = 0u; i < 12u; ++i) {
        const float spd = rand_range(st.rng_state, 4.5f, 10.5f);
        spawn_particle(st, kPartSpark,
                       x, y, z,
                       fx * spd + rand_range(st.rng_state, -3.2f, 3.2f),
                       rand_range(st.rng_state, 1.2f, 5.2f),
                       fz * spd + rand_range(st.rng_state, -3.2f, 3.2f),
                       1.0f, rand_range(st.rng_state, 0.48f, 0.86f), 0.12f,
                       rand_range(st.rng_state, 0.16f, 0.30f),
                       rand_range(st.rng_state, -8.0f, 8.0f),
                       rand_range(st.rng_state, 0.25f, 0.55f));
    }
}

inline void emit_keg_explode_vfx(CoveState& st, float x, float y, float z, float scale) noexcept {
    const float sc = clampf(scale, 0.65f, 2.0f);
    // Fiery blast core
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float spd = rand_range(st.rng_state, 1.5f, 6.2f) * sc;
        spawn_particle(st, kPartFire,
                       x + std::cos(ang) * 0.25f,
                       y + rand_range(st.rng_state, 0.0f, 0.6f),
                       z + std::sin(ang) * 0.25f,
                       std::cos(ang) * spd,
                       rand_range(st.rng_state, 2.0f, 6.8f) * sc,
                       std::sin(ang) * spd,
                       1.0f, rand_range(st.rng_state, 0.32f, 0.78f), 0.08f,
                       rand_range(st.rng_state, 0.85f, 1.55f) * sc,
                       rand_range(st.rng_state, -4.5f, 4.5f),
                       rand_range(st.rng_state, 0.32f, 0.68f));
    }
    // Billowing dark smoke column
    for (uint32_t i = 0u; i < 18u; ++i) {
        const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float rad = rand_range(st.rng_state, 0.2f, 1.1f) * sc;
        const float shade = rand_range(st.rng_state, 0.16f, 0.36f);
        spawn_particle(st, kPartSmoke,
                       x + std::cos(ang) * rad,
                       y + rand_range(st.rng_state, 0.2f, 1.1f),
                       z + std::sin(ang) * rad,
                       std::cos(ang) * rand_range(st.rng_state, 0.6f, 3.0f),
                       rand_range(st.rng_state, 2.4f, 6.2f) * sc,
                       std::sin(ang) * rand_range(st.rng_state, 0.6f, 3.0f),
                       shade + 0.06f, shade + 0.02f, shade,
                       rand_range(st.rng_state, 0.95f, 1.85f) * sc,
                       rand_range(st.rng_state, -2.0f, 2.0f),
                       rand_range(st.rng_state, 0.95f, 1.85f));
    }
    // Flying wood splinters
    for (uint32_t i = 0u; i < 14u; ++i) {
        const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float spd = rand_range(st.rng_state, 3.5f, 10.5f) * sc;
        spawn_particle(st, kPartWood,
                       x, y + 0.3f, z,
                       std::cos(ang) * spd,
                       rand_range(st.rng_state, 4.5f, 11.0f),
                       std::sin(ang) * spd,
                       rand_range(st.rng_state, 0.42f, 0.62f),
                       rand_range(st.rng_state, 0.25f, 0.38f),
                       rand_range(st.rng_state, 0.10f, 0.18f),
                       rand_range(st.rng_state, 0.28f, 0.48f),
                       rand_range(st.rng_state, -10.0f, 10.0f),
                       rand_range(st.rng_state, 0.75f, 1.45f));
    }
    // High-energy sparks
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float spd = rand_range(st.rng_state, 5.5f, 14.0f) * sc;
        spawn_particle(st, kPartSpark,
                       x, y + 0.35f, z,
                       std::cos(ang) * spd,
                       rand_range(st.rng_state, 3.5f, 9.8f),
                       std::sin(ang) * spd,
                       1.0f, rand_range(st.rng_state, 0.58f, 0.94f), 0.18f,
                       rand_range(st.rng_state, 0.20f, 0.36f),
                       rand_range(st.rng_state, -12.0f, 12.0f),
                       rand_range(st.rng_state, 0.35f, 0.78f));
    }
}

inline void emit_prop_break_vfx(CoveState& st, float x, float y, float z, uint8_t prop_kind) noexcept {
    if (prop_kind == kPropMerlon) {
        for (uint32_t i = 0u; i < 12u; ++i) {
            const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
            const float spd = rand_range(st.rng_state, 2.2f, 6.8f);
            const float g = rand_range(st.rng_state, 0.46f, 0.70f);
            spawn_particle(st, kPartStone, x, y + 0.35f, z,
                           std::cos(ang) * spd, rand_range(st.rng_state, 3.2f, 7.6f), std::sin(ang) * spd,
                           g, g * 0.96f, g * 0.88f,
                           rand_range(st.rng_state, 0.26f, 0.46f),
                           rand_range(st.rng_state, -9.0f, 9.0f),
                           rand_range(st.rng_state, 0.60f, 1.15f));
        }
        for (uint32_t i = 0u; i < 6u; ++i) {
            spawn_particle(st, kPartSmoke, x, y + 0.35f, z,
                           rand_range(st.rng_state, -1.5f, 1.5f),
                           rand_range(st.rng_state, 0.8f, 2.2f),
                           rand_range(st.rng_state, -1.5f, 1.5f),
                           0.76f, 0.72f, 0.64f,
                           rand_range(st.rng_state, 0.55f, 0.95f),
                           rand_range(st.rng_state, -2.5f, 2.5f),
                           rand_range(st.rng_state, 0.55f, 0.95f));
        }
    } else if (prop_kind == kPropChest) {
        // Shower of glittering gold doubloons + wood splinters
        for (uint32_t i = 0u; i < 12u; ++i) {
            const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
            const float spd = rand_range(st.rng_state, 1.8f, 5.2f);
            spawn_particle(st, kPartGold, x, y + 0.4f, z,
                           std::cos(ang) * spd, rand_range(st.rng_state, 4.2f, 8.8f), std::sin(ang) * spd,
                           1.0f, rand_range(st.rng_state, 0.76f, 0.92f), 0.14f,
                           rand_range(st.rng_state, 0.24f, 0.38f),
                           rand_range(st.rng_state, -11.0f, 11.0f),
                           rand_range(st.rng_state, 0.65f, 1.25f));
        }
        for (uint32_t i = 0u; i < 6u; ++i) {
            const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
            const float spd = rand_range(st.rng_state, 2.0f, 5.6f);
            spawn_particle(st, kPartWood, x, y + 0.3f, z,
                           std::cos(ang) * spd, rand_range(st.rng_state, 3.0f, 6.5f), std::sin(ang) * spd,
                           0.52f, 0.30f, 0.12f,
                           rand_range(st.rng_state, 0.26f, 0.42f),
                           rand_range(st.rng_state, -8.5f, 8.5f),
                           rand_range(st.rng_state, 0.55f, 0.95f));
        }
    } else {
        // Crate / Powder keg wood splinters + dust puff
        for (uint32_t i = 0u; i < 10u; ++i) {
            const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
            const float spd = rand_range(st.rng_state, 2.4f, 7.2f);
            spawn_particle(st, kPartWood, x, y + 0.35f, z,
                           std::cos(ang) * spd, rand_range(st.rng_state, 3.4f, 7.8f), std::sin(ang) * spd,
                           rand_range(st.rng_state, 0.48f, 0.68f),
                           rand_range(st.rng_state, 0.28f, 0.42f),
                           rand_range(st.rng_state, 0.11f, 0.20f),
                           rand_range(st.rng_state, 0.26f, 0.44f),
                           rand_range(st.rng_state, -10.0f, 10.0f),
                           rand_range(st.rng_state, 0.55f, 1.10f));
        }
        for (uint32_t i = 0u; i < 5u; ++i) {
            spawn_particle(st, kPartSmoke, x, y + 0.35f, z,
                           rand_range(st.rng_state, -1.6f, 1.6f),
                           rand_range(st.rng_state, 0.8f, 2.4f),
                           rand_range(st.rng_state, -1.6f, 1.6f),
                           0.80f, 0.72f, 0.56f,
                           rand_range(st.rng_state, 0.48f, 0.82f),
                           rand_range(st.rng_state, -2.8f, 2.8f),
                           rand_range(st.rng_state, 0.50f, 0.90f));
        }
    }
}

inline void emit_raider_vfx(CoveState& st, float x, float y, float z, bool defeated) noexcept {
    const uint32_t bone_n = defeated ? 12u : 5u;
    const uint32_t spark_n = defeated ? 10u : 5u;
    for (uint32_t i = 0u; i < bone_n; ++i) {
        const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float spd = rand_range(st.rng_state, 1.8f, defeated ? 7.2f : 4.2f);
        const float v = rand_range(st.rng_state, 0.78f, 0.94f);
        spawn_particle(st, kPartBone, x, y + 0.75f, z,
                       std::cos(ang) * spd,
                       rand_range(st.rng_state, 2.2f, defeated ? 7.4f : 4.6f),
                       std::sin(ang) * spd,
                       v, v * 0.94f, v * 0.76f,
                       rand_range(st.rng_state, 0.22f, defeated ? 0.42f : 0.30f),
                       rand_range(st.rng_state, -11.0f, 11.0f),
                       rand_range(st.rng_state, 0.42f, defeated ? 0.95f : 0.62f));
    }
    for (uint32_t i = 0u; i < spark_n; ++i) {
        const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float spd = rand_range(st.rng_state, 2.5f, 6.8f);
        spawn_particle(st, kPartSpark, x, y + 0.85f, z,
                       std::cos(ang) * spd, rand_range(st.rng_state, 1.8f, 5.2f), std::sin(ang) * spd,
                       1.0f, defeated ? 0.78f : 0.56f, 0.16f,
                       rand_range(st.rng_state, 0.16f, 0.28f),
                       rand_range(st.rng_state, -8.0f, 8.0f),
                       rand_range(st.rng_state, 0.22f, 0.48f));
    }
    if (defeated) {
        for (uint32_t i = 0u; i < 6u; ++i) {
            spawn_particle(st, kPartSmoke, x, y + 0.6f, z,
                           rand_range(st.rng_state, -1.6f, 1.6f),
                           rand_range(st.rng_state, 1.0f, 2.8f),
                           rand_range(st.rng_state, -1.6f, 1.6f),
                           0.72f, 0.68f, 0.58f,
                           rand_range(st.rng_state, 0.58f, 1.02f),
                           rand_range(st.rng_state, -2.5f, 2.5f),
                           rand_range(st.rng_state, 0.55f, 1.05f));
        }
    }
}

inline void emit_beacon_hit_vfx(CoveState& st, float x, float y, float z) noexcept {
    for (uint32_t i = 0u; i < 10u; ++i) {
        const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float spd = rand_range(st.rng_state, 2.0f, 6.2f);
        spawn_particle(st, kPartFire, x, y, z,
                       std::cos(ang) * spd, rand_range(st.rng_state, 1.8f, 5.2f), std::sin(ang) * spd,
                       1.0f, rand_range(st.rng_state, 0.68f, 0.90f), 0.24f,
                       rand_range(st.rng_state, 0.42f, 0.78f),
                       rand_range(st.rng_state, -5.0f, 5.0f),
                       rand_range(st.rng_state, 0.28f, 0.55f));
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float ang = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float spd = rand_range(st.rng_state, 3.0f, 8.2f);
        spawn_particle(st, kPartSpark, x, y, z,
                       std::cos(ang) * spd, rand_range(st.rng_state, 2.4f, 6.8f), std::sin(ang) * spd,
                       1.0f, 0.88f, 0.42f,
                       rand_range(st.rng_state, 0.20f, 0.34f),
                       rand_range(st.rng_state, -9.0f, 9.0f),
                       rand_range(st.rng_state, 0.30f, 0.62f));
    }
}

inline void emit_hero_dash_vfx(CoveState& st, float x, float y, float z, float yaw) noexcept {
    const float bx = -std::sin(yaw);
    const float bz = -std::cos(yaw);
    for (uint32_t i = 0u; i < 7u; ++i) {
        spawn_particle(st, kPartSmoke,
                       x + bx * rand_range(st.rng_state, 0.1f, 0.7f) + rand_range(st.rng_state, -0.35f, 0.35f),
                       y + rand_range(st.rng_state, 0.05f, 0.32f),
                       z + bz * rand_range(st.rng_state, 0.1f, 0.7f) + rand_range(st.rng_state, -0.35f, 0.35f),
                       bx * rand_range(st.rng_state, 1.0f, 3.0f) + rand_range(st.rng_state, -0.9f, 0.9f),
                       rand_range(st.rng_state, 0.6f, 1.8f),
                       bz * rand_range(st.rng_state, 1.0f, 3.0f) + rand_range(st.rng_state, -0.9f, 0.9f),
                       0.90f, 0.80f, 0.58f,
                       rand_range(st.rng_state, 0.40f, 0.76f),
                       rand_range(st.rng_state, -3.0f, 3.0f),
                       rand_range(st.rng_state, 0.35f, 0.65f));
    }
}

} // namespace

int bc_tick_fx_lighting(GeaiHostContext* ctx) {
    CoveState* st = get_state(ctx);
    if (st == nullptr) return -1;

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.1f) ? ctx->dt : kFixedDt;

    bool has_event_blast = false;
    float ev_blast_x = 0.0f;
    float ev_blast_y = 0.0f;
    float ev_blast_z = 0.0f;

    // 1. Poll deterministic gameplay events and trigger sculpted VFX bursts
    if (ctx->poll_events != nullptr) {
        const GeaiEvent* events = nullptr;
        const uint32_t count = ctx->poll_events(ctx->event_user, &events);
        if (events != nullptr) {
            for (uint32_t i = 0u; i < count; ++i) {
                const GeaiEvent& ev = events[i];
                switch (ev.type_id) {
                case kEvtCannonFire: {
                    const bool has_pos = (std::fabs(ev.a) + std::fabs(ev.b) + std::fabs(ev.c)) > 0.001f;
                    const float x = has_pos ? ev.a : (st->hx + std::sin(st->hyaw) * 0.85f);
                    const float y = has_pos ? ev.b : (st->hy + 0.35f);
                    const float z = has_pos ? ev.c : (st->hz + std::cos(st->hyaw) * 0.85f);
                    const float yaw = has_pos ? ev.d : st->hyaw;
                    emit_cannon_fire_vfx(*st, x, y, z, yaw);
                    break;
                }
                case kEvtKegExplode: {
                    const float scale = (ev.d > 0.1f) ? clampf(ev.d * 0.25f, 0.8f, 1.8f) : 1.2f;
                    emit_keg_explode_vfx(*st, ev.a, ev.b, ev.c, scale);
                    has_event_blast = true;
                    ev_blast_x = ev.a;
                    ev_blast_y = ev.b + 1.1f;
                    ev_blast_z = ev.c;
                    break;
                }
                case kEvtPropBreak: {
                    const uint8_t pk = static_cast<uint8_t>(ev.payload & 0x03u);
                    emit_prop_break_vfx(*st, ev.a, ev.b, ev.c, pk);
                    break;
                }
                case kEvtRaiderHit:
                    emit_raider_vfx(*st, ev.a, ev.b, ev.c, false);
                    break;
                case kEvtRaiderDefeat:
                    emit_raider_vfx(*st, ev.a, ev.b, ev.c, true);
                    break;
                case kEvtBeaconHit: {
                    const bool has_pos = (std::fabs(ev.a) + std::fabs(ev.b) + std::fabs(ev.c)) > 0.001f;
                    const float bx = has_pos ? ev.a : kLighthouseX;
                    const float by = has_pos ? ev.b : (kLighthouseY + 2.2f);
                    const float bz = has_pos ? ev.c : kLighthouseZ;
                    emit_beacon_hit_vfx(*st, bx, by, bz);
                    break;
                }
                case kEvtHeroDash: {
                    const bool has_pos = (std::fabs(ev.a) + std::fabs(ev.b) + std::fabs(ev.c)) > 0.001f;
                    const float dx = has_pos ? ev.a : st->hx;
                    const float dy = has_pos ? ev.b : (st->hy - kHeroHalfHeight);
                    const float dz = has_pos ? ev.c : st->hz;
                    emit_hero_dash_vfx(*st, dx, dy, dz, st->hyaw);
                    break;
                }
                default:
                    break;
                }
            }
        }
    }

    // 2. Ambient brazier flames & sea spray wisps so the cove feels alive from tick 0
    if ((ctx->tick % 5u) == 0u) {
        for (uint32_t side = 0u; side < 2u; ++side) {
            const float bx = (side == 0u) ? -4.6f : 4.6f;
            const float bz = 5.8f;
            spawn_particle(*st, kPartFire,
                           bx + rand_range(st->rng_state, -0.18f, 0.18f),
                           3.05f,
                           bz + rand_range(st->rng_state, -0.18f, 0.18f),
                           rand_range(st->rng_state, -0.35f, 0.35f),
                           rand_range(st->rng_state, 1.3f, 2.4f),
                           rand_range(st->rng_state, -0.35f, 0.35f),
                           1.0f, rand_range(st->rng_state, 0.48f, 0.80f), 0.12f,
                           rand_range(st->rng_state, 0.32f, 0.56f),
                           rand_range(st->rng_state, -3.5f, 3.5f),
                           rand_range(st->rng_state, 0.38f, 0.62f));
        }
    }
    if ((ctx->tick % 12u) == 0u) {
        const float bx = ((ctx->tick / 12u) & 1u) == 0u ? -4.6f : 4.6f;
        spawn_particle(*st, kPartSmoke,
                       bx + rand_range(st->rng_state, -0.15f, 0.15f),
                       3.35f,
                       5.8f + rand_range(st->rng_state, -0.15f, 0.15f),
                       rand_range(st->rng_state, -0.45f, 0.25f),
                       rand_range(st->rng_state, 0.9f, 1.7f),
                       rand_range(st->rng_state, -0.35f, 0.35f),
                       0.68f, 0.66f, 0.62f,
                       rand_range(st->rng_state, 0.42f, 0.68f),
                       rand_range(st->rng_state, -1.5f, 1.5f),
                       rand_range(st->rng_state, 1.1f, 1.8f));
    }

    // 3. Step particle pool (gravity, drag, spin, water splash clamp at y = kWaterY)
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        Particle3D& p = st->particles[i];
        if (!p.active) continue;
        p.life -= dt;
        if (p.life <= 0.0f) {
            p.active = 0u;
            continue;
        }

        float grav_scale = 0.72f;
        float drag = 0.8f;
        switch (p.kind) {
        case kPartSmoke:
            grav_scale = -0.07f; // gentle buoyant rise
            drag = 1.65f;
            p.size += dt * 0.48f;
            break;
        case kPartFire:
            grav_scale = -0.14f;
            drag = 2.15f;
            p.size = (p.size > 0.12f) ? (p.size - dt * 0.22f) : 0.12f;
            break;
        case kPartSpark:
            grav_scale = 0.48f;
            drag = 1.25f;
            break;
        case kPartSplash:
            grav_scale = 0.55f;
            drag = 1.40f;
            break;
        case kPartWood:
        case kPartStone:
        case kPartBone:
        case kPartGold:
        default:
            grav_scale = 0.85f;
            drag = 0.55f;
            break;
        }

        p.vy += kGravity * grav_scale * dt;
        const float damp = clampf(1.0f - drag * dt, 0.0f, 1.0f);
        p.vx *= damp;
        p.vz *= damp;

        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        p.rot += p.ang_vel * dt;

        // Water splash clamp at y = kWaterY
        if (p.y < kWaterY) {
            p.y = kWaterY;
            if (p.vy < -1.5f && p.kind != kPartSmoke && p.kind != kPartSplash) {
                p.kind = kPartSplash;
                p.r = 0.78f;
                p.g = 0.94f;
                p.b = 0.98f;
                p.size = 0.34f;
                p.vy = -p.vy * 0.28f;
                p.vx *= 0.45f;
                p.vz *= 0.45f;
            } else {
                p.vy = 0.0f;
                p.vx *= 0.5f;
                p.vz *= 0.5f;
            }
        }
    }

    // 4. Emit dynamic 3D Point Lights (braziers + transient explosion flash)
    if (ctx->emit_light_3d != nullptr) {
        const float t = st->time_sec;
        // Two warm flickering fortress brazier point lights flanking the ramp top
        for (uint32_t side = 0u; side < 2u; ++side) {
            const float bx = (side == 0u) ? -4.6f : 4.6f;
            const float flicker = std::sin(t * 9.3f + static_cast<float>(side) * 2.1f) * 0.35f +
                                  std::sin(t * 17.7f + static_cast<float>(side) * 1.3f) * 0.18f;
            GeaiPointLight3D bl{};
            bl.x = bx;
            bl.y = 3.1f;
            bl.z = 5.8f;
            bl.radius = 12.5f;
            bl.r = 1.0f;
            bl.g = 0.58f;
            bl.b = 0.18f;
            bl.intensity = 2.85f + flicker;
            ctx->emit_light_3d(ctx->render_user, &bl);
        }

        // Transient explosion blast point light when blast_intensity > 0.05f
        if (st->blast_intensity > 0.05f) {
            GeaiPointLight3D blast{};
            blast.x = st->blast_x;
            blast.y = st->blast_y + 1.1f;
            blast.z = st->blast_z;
            blast.radius = 18.0f + st->blast_intensity * 8.0f;
            blast.r = 1.0f;
            blast.g = 0.56f;
            blast.b = 0.16f;
            blast.intensity = st->blast_intensity * 6.5f;
            ctx->emit_light_3d(ctx->render_user, &blast);
        } else if (has_event_blast) {
            GeaiPointLight3D blast{};
            blast.x = ev_blast_x;
            blast.y = ev_blast_y;
            blast.z = ev_blast_z;
            blast.radius = 22.0f;
            blast.r = 1.0f;
            blast.g = 0.58f;
            blast.b = 0.18f;
            blast.intensity = 6.0f;
            ctx->emit_light_3d(ctx->render_user, &blast);
        }

        // Subtle warm beacon lantern glow at top of the lighthouse tower
        GeaiPointLight3D lh_glow{};
        lh_glow.x = kLighthouseX;
        lh_glow.y = kLighthouseY + 8.6f;
        lh_glow.z = kLighthouseZ;
        lh_glow.radius = 14.0f;
        lh_glow.r = 1.0f;
        lh_glow.g = 0.86f;
        lh_glow.b = 0.48f;
        lh_glow.intensity = (st->time_of_day == kTodTwilight) ? 4.4f : 2.1f;
        ctx->emit_light_3d(ctx->render_user, &lh_glow);
    }

    // 5. Rotating Lighthouse Spot Light sweeping smoothly across cove waters & pirate galleon
    if (GEAI_HOST_HAS(ctx, emit_spot_light_3d) && ctx->emit_spot_light_3d != nullptr) {
        const float sweep_yaw = st->beacon_angle - 0.42f;
        const float dir_h = 0.945f;
        GeaiSpotLight3D spot{};
        spot.x = kLighthouseX;
        spot.y = kLighthouseY + 8.6f;
        spot.z = kLighthouseZ;
        spot.dir_x = std::sin(sweep_yaw) * dir_h;
        spot.dir_y = -0.325f;
        spot.dir_z = -std::cos(sweep_yaw) * dir_h;
        spot.range = 62.0f;
        spot.inner_cos = 0.93f;
        spot.outer_cos = 0.80f;
        spot.r = 1.0f;
        spot.g = 0.88f;
        spot.b = 0.56f;
        spot.intensity = (st->time_of_day == kTodTwilight) ? 9.5f : ((st->time_of_day == kTodSunset) ? 6.5f : 3.8f);
        ctx->emit_spot_light_3d(ctx->render_user, &spot);
    }

    return 0;
}

} // namespace bastion_cove
