#include "solaris_citadel_state.hpp"

namespace solaris {

namespace {

static void spawn_particle(SolarisState* st,
                           float x, float y, float z,
                           float vx, float vy, float vz,
                           float size, float rot, float vrot,
                           float r, float g, float b, float a,
                           float emissive, float max_life,
                           uint32_t blend_mode) {
    if (!st) return;
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        Particle& p = st->particles[i];
        if (!p.alive) {
            p.x = x; p.y = y; p.z = z;
            p.vx = vx; p.vy = vy; p.vz = vz;
            p.size = size;
            p.rot = rot; p.vrot = vrot;
            p.r = r; p.g = g; p.b = b; p.a = a;
            p.emissive = emissive;
            p.life = 0.0f;
            p.max_life = (max_life > 0.05f) ? max_life : 0.05f;
            p.blend_mode = blend_mode;
            p.alive = 1u;
            return;
        }
    }
}

static void spawn_decal(SolarisState* st,
                        float x, float y, float z,
                        float width, float depth, float rot_y,
                        float r, float g, float b, float a,
                        float life, uint32_t kind) {
    if (!st) return;
    uint32_t slot = 0u;
    float lowest_life = 1e9f;
    for (uint32_t i = 0u; i < kMaxDecals; ++i) {
        if (!st->decals[i].alive) {
            slot = i;
            lowest_life = -1.0f;
            break;
        }
        if (st->decals[i].life < lowest_life) {
            lowest_life = st->decals[i].life;
            slot = i;
        }
    }
    (void)lowest_life;
    Decal& d = st->decals[slot];
    d.x = x; d.y = y; d.z = z;
    d.width = width; d.depth = depth;
    d.rot_y = rot_y;
    d.r = r; d.g = g; d.b = b; d.a = a;
    d.life = life;
    d.kind = kind;
    d.alive = 1u;
}

static void spawn_impact_burst(SolarisState* st, float x, float y, float z, float power) {
    const float scale = clampf(power, 0.5f, 2.5f);
    const uint32_t spark_count = static_cast<uint32_t>(7.0f + scale * 4.0f);
    for (uint32_t i = 0u; i < spark_count; ++i) {
        const float ang = rng_range(st, 0.0f, kTwoPi);
        const float spd = rng_range(st, 1.8f, 5.2f) * scale;
        const float vy  = rng_range(st, 1.4f, 4.6f) * scale;
        spawn_particle(st,
                       x + std::cos(ang) * 0.14f,
                       y + rng_range(st, -0.1f, 0.18f),
                       z + std::sin(ang) * 0.14f,
                       std::cos(ang) * spd, vy, std::sin(ang) * spd,
                       rng_range(st, 0.18f, 0.34f) * scale,
                       rng_range(st, 0.0f, kTwoPi),
                       rng_range(st, -7.5f, 7.5f),
                       1.0f, rng_range(st, 0.62f, 0.88f), rng_range(st, 0.18f, 0.42f), 0.95f,
                       2.2f,
                       rng_range(st, 0.30f, 0.58f),
                       1u);
    }
    for (uint32_t i = 0u; i < 3u; ++i) {
        const float ang = rng_range(st, 0.0f, kTwoPi);
        spawn_particle(st,
                       x + std::cos(ang) * 0.18f,
                       y + 0.08f,
                       z + std::sin(ang) * 0.18f,
                       std::cos(ang) * rng_range(st, 0.4f, 1.2f),
                       rng_range(st, 0.7f, 1.5f),
                       std::sin(ang) * rng_range(st, 0.4f, 1.2f),
                       rng_range(st, 0.48f, 0.78f) * scale,
                       rng_range(st, 0.0f, kTwoPi),
                       rng_range(st, -1.8f, 1.8f),
                       0.82f, 0.76f, 0.68f, 0.48f,
                       0.05f,
                       rng_range(st, 0.45f, 0.80f),
                       0u);
    }
    const float ground_y = terrain_height_at(x, z);
    if (std::fabs(y - ground_y) < 1.8f) {
        spawn_decal(st, x, ground_y + 0.025f, z,
                    1.15f * scale, 1.15f * scale, rng_range(st, 0.0f, kTwoPi),
                    0.18f, 0.14f, 0.11f, 0.62f,
                    14.0f, 0u);
    }
}

static void spawn_explosion_burst(SolarisState* st, float x, float y, float z, float radius) {
    const float scale = clampf(radius * 0.42f, 0.8f, 2.8f);
    // Fiery inner shockwave rings / embers
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float ang = (static_cast<float>(i) / 16.0f) * kTwoPi + rng_range(st, -0.14f, 0.14f);
        const float spd = rng_range(st, 3.2f, 7.2f) * scale;
        const float vy  = rng_range(st, 0.5f, 3.4f) * scale;
        spawn_particle(st,
                       x + std::cos(ang) * 0.25f,
                       y + 0.18f,
                       z + std::sin(ang) * 0.25f,
                       std::cos(ang) * spd, vy, std::sin(ang) * spd,
                       rng_range(st, 0.42f, 0.72f) * scale,
                       rng_range(st, 0.0f, kTwoPi),
                       rng_range(st, -6.0f, 6.0f),
                       1.0f, rng_range(st, 0.42f, 0.82f), rng_range(st, 0.08f, 0.28f), 1.0f,
                       2.8f,
                       rng_range(st, 0.40f, 0.82f),
                       1u);
    }
    // Bright shockwave halo ring near ground
    for (uint32_t i = 0u; i < 10u; ++i) {
        const float ang = (static_cast<float>(i) / 10.0f) * kTwoPi;
        const float spd = 4.6f * scale;
        spawn_particle(st,
                       x + std::cos(ang) * 0.45f,
                       y + 0.12f,
                       z + std::sin(ang) * 0.45f,
                       std::cos(ang) * spd, 0.35f, std::sin(ang) * spd,
                       0.68f * scale,
                       ang, 2.4f,
                       1.0f, 0.88f, 0.42f, 0.88f,
                       2.5f,
                       0.45f,
                       1u);
    }
    // Billowing warm smoke column
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float ang = rng_range(st, 0.0f, kTwoPi);
        const float spd = rng_range(st, 0.6f, 2.2f) * scale;
        spawn_particle(st,
                       x + std::cos(ang) * 0.45f,
                       y + rng_range(st, 0.2f, 0.8f),
                       z + std::sin(ang) * 0.45f,
                       std::cos(ang) * spd, rng_range(st, 1.4f, 3.0f), std::sin(ang) * spd,
                       rng_range(st, 0.95f, 1.65f) * scale,
                       rng_range(st, 0.0f, kTwoPi),
                       rng_range(st, -1.6f, 1.6f),
                       0.32f, 0.28f, 0.26f, 0.65f,
                       0.08f,
                       rng_range(st, 0.85f, 1.45f),
                       0u);
    }
    const float ground_y = terrain_height_at(x, z);
    spawn_decal(st, x, ground_y + 0.03f, z,
                2.8f * scale, 2.8f * scale, rng_range(st, 0.0f, kTwoPi),
                0.12f, 0.09f, 0.08f, 0.78f,
                26.0f, 0u);
}

static void spawn_wave_burst(SolarisState* st) {
    for (uint32_t i = 0u; i < 18u; ++i) {
        const float ang = (static_cast<float>(i) / 18.0f) * kTwoPi;
        const float r = 2.1f;
        spawn_particle(st,
                       kObeliskX + std::cos(ang) * r,
                       kObeliskY + 1.2f,
                       kObeliskZ + std::sin(ang) * r,
                       std::cos(ang) * 2.4f, rng_range(st, 1.8f, 3.8f), std::sin(ang) * 2.4f,
                       rng_range(st, 0.36f, 0.58f),
                       ang, rng_range(st, -4.5f, 4.5f),
                       1.0f, 0.86f, 0.38f, 0.95f,
                       2.6f,
                       rng_range(st, 0.85f, 1.35f),
                       1u);
    }
    spawn_decal(st, kObeliskX, kObeliskY + 0.035f, kObeliskZ,
                6.2f, 6.2f, st->astrolabe_angle,
                1.0f, 0.84f, 0.32f, 0.82f,
                18.0f, 1u);
}

static bool is_light_near_camera(const SolarisState* st, float x, float y, float z, float range) {
    const float dx = x - st->cam_px;
    const float dy = y - st->cam_py;
    const float dz = z - st->cam_pz;
    const float max_d = range + 36.0f;
    return (dx * dx + dy * dy + dz * dz) <= (max_d * max_d);
}

} // namespace

int solaris_tick_vfx_lights(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 1;

    const float dt = clampf(ctx->dt, 0.001f, 0.05f);
    const float t  = st->world_time;

    // 1. Consume gameplay FX events
    if (ctx->poll_events) {
        const GeaiEvent* events = nullptr;
        const uint32_t count = ctx->poll_events(ctx->event_user, &events);
        if (events) {
            for (uint32_t i = 0u; i < count; ++i) {
                const GeaiEvent& ev = events[i];
                if (ev.type_id == EV_IMPACT_FX) {
                    spawn_impact_burst(st, ev.a, ev.b, ev.c, (ev.d > 0.1f) ? ev.d : 1.0f);
                } else if (ev.type_id == EV_EXPLOSION_FX) {
                    spawn_explosion_burst(st, ev.a, ev.b, ev.c, (ev.d > 0.5f) ? ev.d : 3.5f);
                } else if (ev.type_id == EV_WAVE_STARTED) {
                    spawn_wave_burst(st);
                }
            }
        }
    }

    // 2. Continuous ambient flame/ember particles above all 6 braziers
    if ((ctx->tick % 4ull) == 0ull) {
        const uint32_t b_idx = static_cast<uint32_t>((ctx->tick / 4ull) % static_cast<uint64_t>(kMaxBraziers));
        const Brazier& br = st->braziers[b_idx];
        // Soft flame core
        spawn_particle(st,
                       br.x + rng_range(st, -0.14f, 0.14f),
                       br.y + 1.48f,
                       br.z + rng_range(st, -0.14f, 0.14f),
                       rng_range(st, -0.22f, 0.22f),
                       rng_range(st, 0.85f, 1.55f),
                       rng_range(st, -0.22f, 0.22f),
                       rng_range(st, 0.34f, 0.52f),
                       rng_range(st, 0.0f, kTwoPi),
                       rng_range(st, -2.8f, 2.8f),
                       1.0f, rng_range(st, 0.52f, 0.78f), 0.16f, 0.82f,
                       1.25f,
                       rng_range(st, 0.42f, 0.72f),
                       1u);
        // Rising spark ember
        spawn_particle(st,
                       br.x + rng_range(st, -0.20f, 0.20f),
                       br.y + 1.62f,
                       br.z + rng_range(st, -0.20f, 0.20f),
                       rng_range(st, -0.45f, 0.45f),
                       rng_range(st, 1.6f, 2.6f),
                       rng_range(st, -0.45f, 0.45f),
                       rng_range(st, 0.10f, 0.18f),
                       rng_range(st, 0.0f, kTwoPi),
                       rng_range(st, -5.0f, 5.0f),
                       1.0f, 0.76f, 0.28f, 0.86f,
                       1.35f,
                       rng_range(st, 0.75f, 1.25f),
                       1u);
    }

    // 3. Subtle golden dust motes orbiting the Sun Obelisk
    if ((ctx->tick % 6ull) == 0ull) {
        const float ang = rng_range(st, 0.0f, kTwoPi);
        const float rad = rng_range(st, 1.15f, 2.65f);
        spawn_particle(st,
                       kObeliskX + std::cos(ang) * rad,
                       7.8f + rng_range(st, -1.6f, 1.4f),
                       kObeliskZ + std::sin(ang) * rad,
                       -std::sin(ang) * 0.65f,
                       rng_range(st, 0.38f, 0.95f),
                       std::cos(ang) * 0.65f,
                       rng_range(st, 0.12f, 0.22f),
                       rng_range(st, 0.0f, kTwoPi),
                       rng_range(st, -3.5f, 3.5f),
                       0.94f, 0.82f, 0.52f, 0.60f,
                       0.85f,
                       rng_range(st, 1.2f, 2.0f),
                       1u);
    }

    // 4. Subtle warm gold/ivory wind-dust motes on the 2 Jump Pads (zero cyan neon)
    if ((ctx->tick % 5ull) == 0ull) {
        const uint32_t pad = static_cast<uint32_t>((ctx->tick / 5ull) & 1ull);
        const float ang = rng_range(st, 0.0f, kTwoPi);
        const float rad = rng_range(st, 0.35f, 1.15f);
        spawn_particle(st,
                       kJumpPadX[pad] + std::cos(ang) * rad,
                       0.18f,
                       kJumpPadZ[pad] + std::sin(ang) * rad,
                       rng_range(st, -0.15f, 0.15f),
                       rng_range(st, 1.4f, 2.4f),
                       rng_range(st, -0.15f, 0.15f),
                       rng_range(st, 0.12f, 0.20f),
                       rng_range(st, 0.0f, kTwoPi),
                       rng_range(st, -3.0f, 3.0f),
                       0.92f,
                       0.82f,
                       0.58f,
                       0.55f,
                       0.65f,
                       rng_range(st, 0.65f, 1.15f),
                       1u);
    }

    // 5. Simulate particles
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        Particle& p = st->particles[i];
        if (!p.alive) continue;
        p.life += dt;
        if (p.life >= p.max_life) {
            p.alive = 0u;
            continue;
        }
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        const float drag = (p.blend_mode == 1u) ? 0.96f : 0.94f;
        p.vx *= drag;
        p.vz *= drag;
        if (p.blend_mode == 1u) {
            // Sparks drift down lightly unless they're low-speed embers/flames
            p.vy -= 1.1f * dt;
        } else {
            p.vy += 0.35f * dt;
        }
        p.rot += p.vrot * dt;
    }

    // 6. Simulate decals
    for (uint32_t i = 0u; i < kMaxDecals; ++i) {
        Decal& d = st->decals[i];
        if (!d.alive) continue;
        d.life -= dt;
        if (d.life <= 0.0f) {
            d.alive = 0u;
        }
    }

    // 7. Dynamic Point Lights (braziers, obelisk, projectiles, solar barrels)
    if (ctx->emit_light_3d) {
        for (uint32_t i = 0u; i < kMaxBraziers; ++i) {
            const Brazier& br = st->braziers[i];
            if (!is_light_near_camera(st, br.x, br.y + 1.95f, br.z, 9.5f)) continue;
            const float flick = 0.88f + 0.14f * std::sin(t * 7.8f + static_cast<float>(i) * 2.1f)
                                      + 0.06f * std::sin(t * 16.4f + static_cast<float>(i) * 3.7f);
            GeaiPointLight3D l{};
            l.x = br.x;
            l.y = br.y + 1.95f;
            l.z = br.z;
            l.radius = 9.5f;
            l.r = 1.0f;
            l.g = 0.54f;
            l.b = 0.20f;
            l.intensity = 1.8f * flick;
            ctx->emit_light_3d(ctx->render_user, &l);
        }

        // Warm golden Sun Obelisk accent light (restrained so sunlight dominates)
        {
            const float pulse = 0.92f + 0.10f * std::sin(t * 2.4f);
            GeaiPointLight3D l{};
            l.x = kObeliskX;
            l.y = 7.8f;
            l.z = kObeliskZ;
            l.radius = 18.0f;
            l.r = 1.0f;
            l.g = 0.84f;
            l.b = 0.44f;
            l.intensity = 2.2f * pulse;
            ctx->emit_light_3d(ctx->render_user, &l);
        }

        // Projectiles
        for (uint32_t i = 0u; i < kMaxProjs; ++i) {
            const Projectile& pr = st->projs[i];
            if (!pr.alive) continue;
            const float rad = (pr.kind == kProjMeteorOrb) ? 11.5f : 7.5f;
            if (!is_light_near_camera(st, pr.x, pr.y, pr.z, rad)) continue;
            GeaiPointLight3D l{};
            l.x = pr.x;
            l.y = pr.y;
            l.z = pr.z;
            if (pr.kind == kProjMeteorOrb) {
                l.radius = rad;
                l.r = 1.0f; l.g = 0.45f; l.b = 0.12f;
                l.intensity = 4.6f;
            } else {
                l.radius = rad;
                l.r = 1.0f; l.g = 0.88f; l.b = 0.36f;
                l.intensity = 3.1f;
            }
            ctx->emit_light_3d(ctx->render_user, &l);
        }

        // Explosive solar barrels glow warmly (capped to 2 nearest within 24m)
        int barrel_idx[2] = { -1, -1 };
        float barrel_d2[2] = { 24.0f * 24.0f, 24.0f * 24.0f };
        for (uint32_t i = 0u; i < kMaxProps; ++i) {
            const DynProp& dp = st->props[i];
            if (!dp.alive || dp.kind != kPropSolarBarrel || dp.exploded) continue;
            const float dx = dp.x - st->cam_px;
            const float dy = (dp.y + 0.55f) - st->cam_py;
            const float dz = dp.z - st->cam_pz;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < barrel_d2[0]) {
                barrel_d2[1] = barrel_d2[0];
                barrel_idx[1] = barrel_idx[0];
                barrel_d2[0] = d2;
                barrel_idx[0] = static_cast<int>(i);
            } else if (d2 < barrel_d2[1]) {
                barrel_d2[1] = d2;
                barrel_idx[1] = static_cast<int>(i);
            }
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (barrel_idx[slot] < 0) continue;
            const uint32_t bi = static_cast<uint32_t>(barrel_idx[slot]);
            const DynProp& dp = st->props[bi];
            const float p = 0.82f + 0.22f * std::sin(t * 4.5f + static_cast<float>(bi) * 1.3f);
            GeaiPointLight3D l{};
            l.x = dp.x;
            l.y = dp.y + 0.55f;
            l.z = dp.z;
            l.radius = 5.5f;
            l.r = 1.0f; l.g = 0.48f; l.b = 0.14f;
            l.intensity = 0.75f * p;
            ctx->emit_light_3d(ctx->render_user, &l);
        }
    }

    // 8. Dynamic Spot Lights (ABI v4.11)
    if (ctx->emit_spot_light_3d) {
        // Twin temple sanctuary architectural uplights illuminating Corinthian columns & pediment
        for (int side = -1; side <= 1; side += 2) {
            const float sx = static_cast<float>(side) * 7.8f;
            if (!is_light_near_camera(st, sx, kUpperY + 0.35f, 19.6f, 20.0f)) continue;
            GeaiSpotLight3D sp{};
            sp.x = sx;
            sp.y = kUpperY + 0.35f;
            sp.z = 19.6f;
            const float dx = static_cast<float>(side) * -0.18f;
            const float dy = 0.88f;
            const float dz = 0.44f;
            const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
            sp.dir_x = dx * inv;
            sp.dir_y = dy * inv;
            sp.dir_z = dz * inv;
            sp.range = 20.0f;
            sp.inner_cos = std::cos(0.32f);
            sp.outer_cos = std::cos(0.58f);
            sp.r = 1.0f;
            sp.g = 0.84f;
            sp.b = 0.54f;
            sp.intensity = 4.2f;
            ctx->emit_spot_light_3d(ctx->render_user, &sp);
        }

        // Rotating golden beam sweeping from the Astrolabe
        if (is_light_near_camera(st, kObeliskX, 9.2f, kObeliskZ, 34.0f)) {
            const float sweep = st->astrolabe_angle * 0.9f;
            const float dx = std::sin(sweep) * 0.72f;
            const float dy = -0.62f;
            const float dz = std::cos(sweep) * 0.72f;
            const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
            GeaiSpotLight3D sp{};
            sp.x = kObeliskX;
            sp.y = 9.2f;
            sp.z = kObeliskZ;
            sp.dir_x = dx * inv;
            sp.dir_y = dy * inv;
            sp.dir_z = dz * inv;
            sp.range = 34.0f;
            sp.inner_cos = std::cos(0.18f);
            sp.outer_cos = std::cos(0.36f);
            sp.r = 1.0f;
            sp.g = 0.88f;
            sp.b = 0.42f;
            sp.intensity = 5.4f;
            ctx->emit_spot_light_3d(ctx->render_user, &sp);
        }

        // Subtle warm bronze-amber beacon lights on the 2 Jump Pads (zero cyan neon)
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (!is_light_near_camera(st, kJumpPadX[i], 4.6f, kJumpPadZ[i], 8.5f)) continue;
            GeaiSpotLight3D sp{};
            sp.x = kJumpPadX[i];
            sp.y = 4.6f;
            sp.z = kJumpPadZ[i];
            sp.dir_x = 0.0f;
            sp.dir_y = -1.0f;
            sp.dir_z = 0.0f;
            sp.range = 8.5f;
            sp.inner_cos = std::cos(0.28f);
            sp.outer_cos = std::cos(0.55f);
            sp.r = 0.95f;
            sp.g = 0.74f;
            sp.b = 0.40f;
            sp.intensity = 1.4f + 0.25f * std::sin(t * 3.0f + static_cast<float>(i) * 1.8f);
            ctx->emit_spot_light_3d(ctx->render_user, &sp);
        }

        // Dynamic searchlight cone on living Sky-Drakes
        for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
            const EnemyEntity& e = st->enemies[i];
            if (!e.alive || e.kind != kEnemySkyDrake) continue;
            if (!is_light_near_camera(st, e.x, e.y - 0.25f, e.z, 16.0f)) continue;
            const float dx = std::sin(e.yaw) * 0.45f;
            const float dy = -0.82f;
            const float dz = std::cos(e.yaw) * 0.45f;
            const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
            GeaiSpotLight3D sp{};
            sp.x = e.x;
            sp.y = e.y - 0.25f;
            sp.z = e.z;
            sp.dir_x = dx * inv;
            sp.dir_y = dy * inv;
            sp.dir_z = dz * inv;
            sp.range = 16.0f;
            sp.inner_cos = std::cos(0.24f);
            sp.outer_cos = std::cos(0.46f);
            sp.r = 1.0f;
            sp.g = 0.54f;
            sp.b = 0.20f;
            sp.intensity = 3.8f;
            ctx->emit_spot_light_3d(ctx->render_user, &sp);
        }
    }

    return 0;
}

} // namespace solaris
