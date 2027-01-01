#include "../solaris_citadel_state.hpp"

namespace solaris {

namespace {

void add_quad_poly(GeaiHostContext* ctx,
                   float x0, float y0, float z0,
                   float x1, float y1, float z1,
                   float x2, float y2, float z2,
                   float x3, float y3, float z3) {
    const float verts[12] = {
        x0, y0, z0,
        x1, y1, z1,
        x2, y2, z2,
        x3, y3, z3
    };
    ctx->nav_3d_add_poly(ctx->render_user, verts, 4u);
}

void build_citadel_navmesh(GeaiHostContext* ctx, SolarisState* st) {
    if (!GEAI_HOST_HAS(ctx, nav_3d_clear) || !ctx->nav_3d_clear ||
        !GEAI_HOST_HAS(ctx, nav_3d_add_poly) || !ctx->nav_3d_add_poly) {
        st->nav_ready = 1u;
        return;
    }
    ctx->nav_3d_clear(ctx->render_user);

    // South Viaduct (x in [-4.5, 4.5], z in [-28, -14], y = 0)
    const float vz[3] = { -28.0f, -21.0f, -14.0f };
    for (int iz = 0; iz < 2; ++iz) {
        add_quad_poly(ctx,
                      -kViaductHalfW, 0.0f, vz[iz],
                       kViaductHalfW, 0.0f, vz[iz],
                       kViaductHalfW, 0.0f, vz[iz + 1],
                      -kViaductHalfW, 0.0f, vz[iz + 1]);
    }

    // Courtyard Plaza welded grid (matches viaduct [-4.5,4.5], stairs [-5,5], flanks [-6,8])
    const float px_splits[6] = { -16.0f, -5.0f, -4.5f, 4.5f, 5.0f, 16.0f };
    const float pz_splits[4] = { -14.0f, -6.0f, 8.0f, 14.0f };
    for (int iz = 0; iz < 3; ++iz) {
        for (int ix = 0; ix < 5; ++ix) {
            add_quad_poly(ctx,
                          px_splits[ix],     0.0f, pz_splits[iz],
                          px_splits[ix + 1], 0.0f, pz_splits[iz],
                          px_splits[ix + 1], 0.0f, pz_splits[iz + 1],
                          px_splits[ix],     0.0f, pz_splits[iz + 1]);
        }
    }

    // West & East Flank Terraces (z in [-6, 8], y = 0)
    add_quad_poly(ctx,
                  -kFlankOuterX, 0.0f, kFlankZMin,
                  -kFlankInnerX, 0.0f, kFlankZMin,
                  -kFlankInnerX, 0.0f, kFlankZMax,
                  -kFlankOuterX, 0.0f, kFlankZMax);
    add_quad_poly(ctx,
                   kFlankInnerX, 0.0f, kFlankZMin,
                   kFlankOuterX, 0.0f, kFlankZMin,
                   kFlankOuterX, 0.0f, kFlankZMax,
                   kFlankInnerX, 0.0f, kFlankZMax);

    // Grand Stairs Ramp (x in [-5, 5], z in [14, 18], y = 0 -> kUpperY)
    add_quad_poly(ctx,
                  -kStairHalfW, 0.0f,    kStairZMin,
                   kStairHalfW, 0.0f,    kStairZMin,
                   kStairHalfW, kUpperY, kStairZMax,
                  -kStairHalfW, kUpperY, kStairZMax);

    // Upper Sanctuary (x in [-12, 12], z in [18, 30], y = kUpperY)
    const float ux_splits[4] = { -12.0f, -5.0f, 5.0f, 12.0f };
    const float uz_splits[3] = { 18.0f, 24.0f, 30.0f };
    for (int iz = 0; iz < 2; ++iz) {
        for (int ix = 0; ix < 3; ++ix) {
            add_quad_poly(ctx,
                          ux_splits[ix],     kUpperY, uz_splits[iz],
                          ux_splits[ix + 1], kUpperY, uz_splits[iz],
                          ux_splits[ix + 1], kUpperY, uz_splits[iz + 1],
                          ux_splits[ix],     kUpperY, uz_splits[iz + 1]);
        }
    }

    st->nav_ready = 1u;
}

uint32_t spawn_enemy(SolarisState* st, uint32_t kind, float x, float y, float z, uint32_t wave) {
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        EnemyEntity& e = st->enemies[i];
        if (!e.alive) {
            std::memset(&e, 0, sizeof(e));
            e.id = i + 100u;
            e.kind = kind;
            e.alive = 1u;
            e.x = x;
            e.y = y;
            e.z = z;
            const float hp_scale = 1.0f + 0.18f * static_cast<float>(wave > 1u ? (wave - 1u) : 0u);
            e.max_hp = (kind == kEnemyObsidianGolem) ? (60.0f * hp_scale) : (42.0f * hp_scale);
            e.hp = e.max_hp;
            e.anim_phase = static_cast<float>(i) * 1.13f;
            e.repath_timer = 0.0f;
            e.attack_cd = 0.6f;
            e.yaw = 0.0f;
            return 1u;
        }
    }
    return 0u;
}

void spawn_wave(GeaiHostContext* ctx, SolarisState* st, uint32_t wave) {
    uint32_t spawned = 0u;
    if (wave == 1u) {
        // Wave 1: 3 Obsidian Golems on south viaduct + 1 circling Bronze Sky-Drake
        spawned += spawn_enemy(st, kEnemyObsidianGolem, -2.2f, 0.0f, -15.5f, wave);
        spawned += spawn_enemy(st, kEnemyObsidianGolem,  0.0f, 0.0f, -18.5f, wave);
        spawned += spawn_enemy(st, kEnemyObsidianGolem,  2.2f, 0.0f, -15.5f, wave);
        spawned += spawn_enemy(st, kEnemySkyDrake,      10.0f, 7.2f,   4.0f, wave);
    } else {
        const uint32_t golems = clampf(static_cast<float>(2u + wave), 3.0f, 7.0f) >= 0.0f
                                    ? static_cast<uint32_t>(clampf(static_cast<float>(2u + wave), 3.0f, 7.0f))
                                    : 3u;
        const uint32_t drakes = (wave >= 4u) ? 3u : 2u;
        for (uint32_t i = 0u; i < golems; ++i) {
            if ((i % 3u) == 0u) {
                const float gx = rng_range(st, -3.2f, 3.2f);
                const float gz = rng_range(st, -26.0f, -16.0f);
                spawned += spawn_enemy(st, kEnemyObsidianGolem, gx, 0.0f, gz, wave);
            } else if ((i % 3u) == 1u) {
                const float gx = rng_range(st, -20.5f, -17.0f);
                const float gz = rng_range(st, -4.5f, 6.0f);
                spawned += spawn_enemy(st, kEnemyObsidianGolem, gx, 0.0f, gz, wave);
            } else {
                const float gx = rng_range(st, 17.0f, 20.5f);
                const float gz = rng_range(st, -4.5f, 6.0f);
                spawned += spawn_enemy(st, kEnemyObsidianGolem, gx, 0.0f, gz, wave);
            }
        }
        for (uint32_t i = 0u; i < drakes; ++i) {
            const float ang = static_cast<float>(i) * (kTwoPi / static_cast<float>(drakes));
            const float dx = std::cos(ang) * 14.0f;
            const float dz = 8.0f + std::sin(ang) * 10.0f;
            const float dy = 6.8f + static_cast<float>(i) * 0.7f;
            spawned += spawn_enemy(st, kEnemySkyDrake, dx, dy, dz, wave);
        }
    }
    st->wave_enemies_remaining = spawned;
    if (wave > st->best_wave) {
        st->best_wave = wave;
    }
    emit_event_safe(ctx, EV_WAVE_STARTED, 0u, static_cast<float>(wave),
                    static_cast<float>(spawned), 0.0f, 0.0f);
}

} // namespace

int solaris_tick_ai(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 1;

    const float dt = clampf(ctx->dt > 0.0f ? ctx->dt : (1.0f / 60.0f), 0.001f, 0.05f);

    if (!st->nav_ready || ctx->tick == 0ull) {
        build_citadel_navmesh(ctx, st);
    }

    // Count alive enemies
    uint32_t alive_count = 0u;
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        if (st->enemies[i].alive) {
            ++alive_count;
        }
    }
    st->wave_enemies_remaining = alive_count;

    // Immediate Wave 1 spawn on first tick (visible right away!)
    if (!st->game_over && !st->victory) {
        if (st->wave == 1u && alive_count == 0u && st->kills == 0u && st->wave_timer <= 0.0f) {
            spawn_wave(ctx, st, 1u);
            alive_count = st->wave_enemies_remaining;
        } else if (alive_count == 0u) {
            if (st->wave >= kMaxWaves) {
                st->victory = 1u;
                push_popup(st, st->hx, st->hy + 2.8f, st->hz, "CITADEL SAVED!", 1.0f, 0.88f, 0.35f);
            } else {
                st->wave_timer += dt;
                if (st->wave_timer >= 2.2f) {
                    st->wave_timer = 0.0f;
                    ++st->wave;
                    spawn_wave(ctx, st, st->wave);
                }
            }
        }
    }

    // Steer each active enemy
    const bool has_nav = GEAI_HOST_HAS(ctx, nav_3d_find_path) && ctx->nav_3d_find_path != nullptr;
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        EnemyEntity& e = st->enemies[i];
        if (!e.alive) continue;

        if (e.hit_flash > 0.0f) {
            e.hit_flash = (e.hit_flash > dt) ? (e.hit_flash - dt) : 0.0f;
        }
        if (e.attack_cd > 0.0f) {
            e.attack_cd = (e.attack_cd > dt) ? (e.attack_cd - dt) : 0.0f;
        }

        if (e.kind == kEnemyObsidianGolem) {
            const float dhx = st->hx - e.x;
            const float dhz = st->hz - e.z;
            const float hero_dist_sq = dhx * dhx + dhz * dhz;
            const bool chase_hero = (hero_dist_sq <= 10.0f * 10.0f);
            const float goal_x = chase_hero ? st->hx : kObeliskX;
            const float goal_y = chase_hero ? st->hy : kObeliskY;
            const float goal_z = chase_hero ? st->hz : kObeliskZ;

            e.repath_timer -= dt;
            if (e.repath_timer <= 0.0f) {
                e.repath_timer = 0.55f + 0.05f * static_cast<float>(i % 5u);
                if (has_nav) {
                    float pts[kMaxNavPts * 3];
                    const uint32_t count = ctx->nav_3d_find_path(
                        ctx->render_user,
                        e.x, e.y, e.z,
                        goal_x, goal_y, goal_z,
                        pts, kMaxNavPts);
                    if (count > 0u) {
                        e.nav_count = (count <= kMaxNavPts) ? count : kMaxNavPts;
                        e.nav_idx = (e.nav_count > 1u) ? 1u : 0u;
                        for (uint32_t k = 0u; k < e.nav_count; ++k) {
                            e.nav_path[k][0] = pts[k * 3u + 0u];
                            e.nav_path[k][1] = pts[k * 3u + 1u];
                            e.nav_path[k][2] = pts[k * 3u + 2u];
                        }
                    } else {
                        e.nav_count = 0u;
                        e.nav_idx = 0u;
                    }
                }
            }

            float tx = goal_x;
            float tz = goal_z;
            if (e.nav_count > 0u && e.nav_idx < e.nav_count) {
                tx = e.nav_path[e.nav_idx][0];
                tz = e.nav_path[e.nav_idx][2];
                const float wdx = tx - e.x;
                const float wdz = tz - e.z;
                if (wdx * wdx + wdz * wdz < 1.15f * 1.15f && e.nav_idx + 1u < e.nav_count) {
                    ++e.nav_idx;
                    tx = e.nav_path[e.nav_idx][0];
                    tz = e.nav_path[e.nav_idx][2];
                }
            }

            const float dx = tx - e.x;
            const float dz = tz - e.z;
            const float dist = std::sqrt(dx * dx + dz * dz);
            const float speed = 2.45f + 0.14f * static_cast<float>(st->wave > 1u ? (st->wave - 1u) : 0u);
            if (dist > 0.2f) {
                const float nx = dx / dist;
                const float nz = dz / dist;
                e.vx = nx * speed;
                e.vz = nz * speed;
                e.yaw = lerp_angle(e.yaw, std::atan2(nx, nz), clampf(6.5f * dt, 0.0f, 1.0f));
                e.anim_phase += dt * 4.8f;
            } else {
                e.vx = 0.0f;
                e.vz = 0.0f;
            }
        } else {
            // Flying Bronze Sky-Drake: orbit courtyard/obelisk at y = 6..9m with gentle dives
            const float orbit_speed = 0.58f + 0.08f * static_cast<float>(i % 3u);
            const float phase = st->world_time * orbit_speed + static_cast<float>(i) * 2.1f;
            const float radius = 11.5f + 2.5f * std::sin(st->world_time * 0.45f + static_cast<float>(i));
            const float target_x = std::cos(phase) * radius;
            const float target_z = 8.0f + std::sin(phase) * (radius * 0.85f);
            const float dive = std::sin(st->world_time * 1.15f + static_cast<float>(i) * 1.7f);
            const float target_y = 7.4f + dive * 1.45f;

            const float dx = target_x - e.x;
            const float dy = target_y - e.y;
            const float dz = target_z - e.z;
            e.vx = clampf(dx * 2.2f, -6.5f, 6.5f);
            e.vy = clampf(dy * 2.0f, -3.5f, 3.5f);
            e.vz = clampf(dz * 2.2f, -6.5f, 6.5f);
            if (e.vx * e.vx + e.vz * e.vz > 0.04f) {
                e.yaw = lerp_angle(e.yaw, std::atan2(e.vx, e.vz), clampf(5.5f * dt, 0.0f, 1.0f));
            }
            e.anim_phase += dt * 6.5f;
        }
    }

    return 0;
}

} // namespace solaris
