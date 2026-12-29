// ============================================================================
// Cyber Arena 3D — System: enemies_3d (Phase: post_physics)
// ============================================================================
// Owns: games/cyber_arena/systems/enemies_3d.cpp
// Reads: transform, velocity, collider, health, ai, particles
// Writes: ai, health, particles, audio
// After: player_3d
// ============================================================================

#include "../cyber_arena_state.hpp"

namespace cyber_arena {

namespace {

void spawn_enemy_orb(CyberArenaState& s,
                     float x,
                     float y,
                     float z,
                     float dir_x,
                     float dir_z,
                     float speed_mult) noexcept {
    for (uint32_t i = 0u; i < kMaxEnemyOrbs; ++i) {
        if (s.enemy_orbs[i].active) continue;
        Bolt3D& o = s.enemy_orbs[i];
        o.x = x;
        o.y = y;
        o.z = z;
        o.vx = dir_x * kOrbSpeed * speed_mult;
        o.vz = dir_z * kOrbSpeed * speed_mult;
        o.life = kOrbLife;
        o.active = 1u;
        break;
    }
}

} // namespace

int ca_tick_enemies_3d(GeaiHostContext* ctx) {
    CyberArenaState* s = ensure_state(ctx);
    if (!s) return -1;

    if (s->game_over != 0u) {
        return 0;
    }

    const float dt = safe_dt(ctx);

    // ------------------------------------------------------------------------
    // 1. Update Orbiting Enemy Drones & Weapon Fire
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        Drone3D& d = s->drones[i];
        if (!d.active) continue;

        if (d.hurt_flash > 0.0f) {
            d.hurt_flash = clampf(d.hurt_flash - dt * 6.0f, 0.0f, 1.0f);
        }

        d.orbit_angle += d.orbit_speed * dt;
        d.bob_phase += (d.is_boss ? 2.4f : 3.6f) * dt;

        const float target_x = std::cos(d.orbit_angle) * d.orbit_radius;
        const float target_z = std::sin(d.orbit_angle) * d.orbit_radius;
        const float pull = d.is_boss ? 2.6f : 3.4f;
        d.vx = (target_x - d.x) * pull;
        d.vz = (target_z - d.z) * pull;
        d.x += d.vx * dt;
        d.z += d.vz * dt;
        // Keep enemies cleanly separated from arena walls, central obelisk, and cover pillars
        resolve_arena_obstacles(d.x, d.z, d.radius + 0.15f);

        const float base_y = d.is_boss ? 2.15f : 1.45f;
        d.y = base_y + (d.is_boss ? 0.35f : 0.25f) * std::sin(d.bob_phase);

        if (ctx->report_entity_meta) {
            GeaiEntityMeta meta{};
            meta.entity_id = 100u + i;
            meta.name = d.is_boss ? "boss_drone" : "drone";
            meta.tag = "enemy";
            meta.x = d.x;
            meta.y = d.y;
            meta.z = d.z;
            meta.radius = d.radius;
            meta.health = d.hp;
            meta.flags = d.is_boss ? 1u : 0u;
            ctx->report_entity_meta(ctx->render_user, &meta);
        }

        // Fire plasma orbs toward player
        d.fire_cd -= dt;
        if (d.fire_cd <= 0.0f) {
            const float dx = s->player_x - d.x;
            const float dz = s->player_z - d.z;
            const float d2 = dx * dx + dz * dz;
            if (d2 > 1e-4f) {
                const float inv = 1.0f / std::sqrt(d2);
                const float dir_x = dx * inv;
                const float dir_z = dz * inv;
                if (d.is_boss) {
                    // Boss fires a 3-way crimson plasma fan
                    const float base_a = std::atan2(dir_z, dir_x);
                    for (int k = -1; k <= 1; ++k) {
                        const float a = base_a + static_cast<float>(k) * 0.24f;
                        spawn_enemy_orb(*s, d.x, kPlayerHoverY + 0.15f, d.z,
                                        std::cos(a), std::sin(a), 1.05f);
                    }
                    d.fire_cd = 1.45f;
                } else {
                    spawn_enemy_orb(*s, d.x, kPlayerHoverY + 0.15f, d.z,
                                    dir_x, dir_z, 0.92f);
                    d.fire_cd = 1.65f + rand_range(*s, 0.0f, 0.55f);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Player Plasma Bolts vs Enemy Drones
    // ------------------------------------------------------------------------
    for (uint32_t bi = 0u; bi < kMaxPlayerBolts; ++bi) {
        Bolt3D& b = s->player_bolts[bi];
        if (!b.active) continue;

        for (uint32_t di = 0u; di < kMaxDrones; ++di) {
            Drone3D& d = s->drones[di];
            if (!d.active) continue;

            const float hit_r = d.radius + kBoltRadius;
            const float hit_y = d.radius + kBoltRadius + 0.25f;
            const float dx = b.x - d.x;
            const float dy = b.y - d.y;
            const float dz = b.z - d.z;
            if (dx * dx + dz * dz <= hit_r * hit_r && std::fabs(dy) <= hit_y) {
                b.active = 0u;
                d.hp -= 20.0f;
                d.hurt_flash = 1.0f;

                if (d.hp <= 0.0f) {
                    d.active = 0u;
                    ++s->drones_destroyed;
                    s->score += d.is_boss ? 500u : 150u;
                    s->camera_shake = clampf(s->camera_shake + (d.is_boss ? 0.65f : 0.35f), 0.0f, 1.0f);

                    s->flash_x = d.x;
                    s->flash_y = d.y;
                    s->flash_z = d.z;
                    s->flash_r = 1.0f;
                    s->flash_g = 0.25f;
                    s->flash_b = 0.72f;
                    s->flash_intensity = 2.8f;

                    spawn_spark_burst(*s, d.x, d.y, d.z,
                                      1.0f, 0.25f, 0.70f, d.is_boss ? 22u : 14u, 1.35f);
                    play_sfx_3d(ctx, GEAI_SFX_EXPLOSION, d.x, d.z, 0.85f, d.is_boss ? 0.8f : 1.1f);
                } else {
                    spawn_spark_burst(*s, b.x, d.y, b.z,
                                      0.20f, 0.95f, 1.0f, 6u, 0.85f);
                    play_sfx_3d(ctx, GEAI_SFX_HIT, d.x, d.z, 0.55f, 1.15f);
                }
                break;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. Enemy Plasma Orbs Movement & Player Hit Detection
    // ------------------------------------------------------------------------
    const float player_orb_r = kPlayerRadius + kOrbRadius;
    const float player_orb_r2 = player_orb_r * player_orb_r;

    for (uint32_t oi = 0u; oi < kMaxEnemyOrbs; ++oi) {
        Bolt3D& o = s->enemy_orbs[oi];
        if (!o.active) continue;

        o.x += o.vx * dt;
        o.z += o.vz * dt;
        o.life -= dt;

        const float ob_d2 = o.x * o.x + o.z * o.z;
        if (o.life <= 0.0f ||
            std::fabs(o.x) > kArenaHalfSize ||
            std::fabs(o.z) > kArenaHalfSize ||
            ob_d2 < (kObeliskRadius * kObeliskRadius)) {
            o.active = 0u;
            continue;
        }

        bool hit_pillar = false;
        const float pillar_hit_r = kPillarRadius + kOrbRadius;
        const float pillar_hit_r2 = pillar_hit_r * pillar_hit_r;
        for (uint32_t pi = 0u; pi < kPillarCount; ++pi) {
            const float pdx = o.x - kPillarPositions[pi].x;
            const float pdz = o.z - kPillarPositions[pi].y;
            if (pdx * pdx + pdz * pdz <= pillar_hit_r2) {
                hit_pillar = true;
                break;
            }
        }
        if (hit_pillar) {
            o.active = 0u;
            spawn_spark_burst(*s, o.x, o.y, o.z, 1.0f, 0.30f, 0.45f, 5u, 0.70f);
            continue;
        }

        const float dx = o.x - s->player_x;
        const float dy = o.y - s->player_y;
        const float dz = o.z - s->player_z;
        const float player_orb_y = kPlayerCapsuleFeetOffset + kOrbRadius;
        if (dx * dx + dz * dz <= player_orb_r2 && std::fabs(dy) <= player_orb_y) {
            o.active = 0u;
            if (s->player_invuln <= 0.0f) {
                s->player_hp = clampf(s->player_hp - 12.0f, 0.0f, s->player_max_hp);
                s->player_invuln = 0.45f;
                s->player_hurt_flash = 1.0f;
                s->camera_shake = clampf(s->camera_shake + 0.45f, 0.0f, 1.0f);

                spawn_spark_burst(*s, s->player_x, s->player_y, s->player_z,
                                  1.0f, 0.45f, 0.15f, 10u, 1.0f);
                play_sfx_3d(ctx, GEAI_SFX_HIT, s->player_x, s->player_z, 0.75f, 0.85f);

                if (s->player_hp <= 0.0f) {
                    s->game_over = 1u;
                    s->restart_timer = kRestartDelayTicks;
                    play_sfx_3d(ctx, GEAI_SFX_GAME_OVER, s->player_x, s->player_z, 0.90f, 1.0f);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 4. Wave Progression
    // ------------------------------------------------------------------------
    if (count_active_drones(*s) == 0u) {
        ++s->wave;
        s->player_hp = clampf(s->player_hp + 25.0f, 0.0f, s->player_max_hp);
        spawn_wave(*s, s->wave);
        play_sfx_3d(ctx, GEAI_SFX_LEVEL_UP, 0.0f, 0.0f, 0.85f, 1.0f);
    }

    // ------------------------------------------------------------------------
    // 5. Integrate 3D Spark Particles
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kMaxSparks; ++i) {
        Spark3D& p = s->sparks[i];
        if (!p.active) continue;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        p.vy -= 14.0f * dt;
        if (p.y < 0.08f) {
            p.y = 0.08f;
            p.vy = -p.vy * 0.45f;
        }
        p.life -= dt;
        if (p.life <= 0.0f) {
            p.active = 0u;
        }
    }

    // Report player semantic entity telemetry when supported
    if (ctx->report_entity_meta) {
        GeaiEntityMeta hero_meta{};
        hero_meta.entity_id = 1u;
        hero_meta.name = "cyber_mech";
        hero_meta.tag = "player";
        hero_meta.x = s->player_x;
        hero_meta.y = s->player_y;
        hero_meta.z = s->player_z;
        hero_meta.radius = kPlayerCapsuleRadius;
        hero_meta.health = s->player_hp;
        hero_meta.flags = s->player_grounded;
        ctx->report_entity_meta(ctx->render_user, &hero_meta);
    }

    return 0;
}

} // namespace cyber_arena
