#include "../aegis_bastion_state.hpp"

#include <cmath>

namespace aegis_bastion {

int ab_tick_enemy_ai(GeaiHostContext* ctx) {
    AegisState* st = get_state(ctx);
    if (st == nullptr) return 1;

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.1f) ? ctx->dt : (1.0f / 60.0f);

    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        Enemy& e = st->enemies[i];
        if (!e.active) continue;

        if (e.hit_flash > 0.0f) {
            e.hit_flash = std::max(0.0f, e.hit_flash - dt * 5.0f);
        }

        const float dx_p = st->px - e.x;
        const float dz_p = st->pz - e.z;
        const float dist_p = std::sqrt(dx_p * dx_p + dz_p * dz_p);
        const float desired_yaw = std::atan2(dx_p, dz_p);
        e.yaw = desired_yaw;

        // Periodically refresh 3D NavMesh path for grounded units
        e.path_timer -= dt;
        if (e.archetype != kArchetypeScout && e.path_timer <= 0.0f &&
            GEAI_HOST_HAS(ctx, nav_3d_find_path) && ctx->nav_3d_find_path != nullptr) {
            e.path_timer = 0.65f + static_cast<float>(i % 3u) * 0.15f;
            float out_xyz[kMaxPathPts * 3u]{};
            const uint32_t npts = ctx->nav_3d_find_path(
                ctx->render_user,
                e.x, 0.0f, e.z,
                st->px, 0.0f, st->pz,
                out_xyz, kMaxPathPts);
            if (npts > 0u) {
                e.path_len = static_cast<uint8_t>((npts <= kMaxPathPts) ? npts : kMaxPathPts);
                e.path_idx = (e.path_len > 1u) ? 1u : 0u;
                for (uint32_t k = 0u; k < e.path_len; ++k) {
                    e.path[k] = {out_xyz[k * 3u + 0u], out_xyz[k * 3u + 1u], out_xyz[k * 3u + 2u]};
                }
            }
        }

        // Compute steering goal (NavMesh waypoint or orbit flank)
        float goal_x = st->px;
        float goal_z = st->pz;
        if (e.archetype != kArchetypeScout && e.path_idx < e.path_len) {
            goal_x = e.path[e.path_idx].x;
            goal_z = e.path[e.path_idx].z;
            const float wx = goal_x - e.x;
            const float wz = goal_z - e.z;
            if ((wx * wx + wz * wz) < 2.25f && e.path_idx + 1u < e.path_len) {
                e.path_idx++;
            }
        }

        float dir_x = goal_x - e.x;
        float dir_z = goal_z - e.z;
        const float dlen = std::sqrt(dir_x * dir_x + dir_z * dir_z);
        if (dlen > 0.001f) {
            dir_x /= dlen;
            dir_z /= dlen;
        }

        // Orbit strafing at preferred combat range
        const float pref_dist = (e.archetype == kArchetypeScout) ? 10.5f : ((e.archetype == kArchetypeHeavy) ? 8.0f : 7.5f);
        const float speed = (e.archetype == kArchetypeScout) ? 5.6f : ((e.archetype == kArchetypeHeavy) ? 2.6f : 3.9f);
        const float strafe_sign = (i % 2u == 0u) ? 1.0f : -1.0f;

        float steer_x = -dir_z * strafe_sign * 0.65f;
        float steer_z =  dir_x * strafe_sign * 0.65f;
        if (dist_p > pref_dist + 1.5f) {
            steer_x += dir_x * 0.9f;
            steer_z += dir_z * 0.9f;
        } else if (dist_p < pref_dist - 1.5f) {
            steer_x -= dir_x * 0.7f;
            steer_z -= dir_z * 0.7f;
        }

        // Soft separation from other enemies
        for (uint32_t j = 0u; j < kMaxEnemies; ++j) {
            if (i == j || !st->enemies[j].active) continue;
            const float sx = e.x - st->enemies[j].x;
            const float sz = e.z - st->enemies[j].z;
            const float s2 = sx * sx + sz * sz;
            const float min_sep = e.radius + st->enemies[j].radius + 1.2f;
            if (s2 > 0.0001f && s2 < min_sep * min_sep) {
                const float sd = std::sqrt(s2);
                const float push = (min_sep - sd) / min_sep;
                steer_x += (sx / sd) * push * 1.4f;
                steer_z += (sz / sd) * push * 1.4f;
            }
        }

        e.vx = steer_x * speed;
        e.vz = steer_z * speed;
        e.x = clampf(e.x + e.vx * dt, -(kArenaHalf - 2.0f), kArenaHalf - 2.0f);
        e.z = clampf(e.z + e.vz * dt, -(kArenaHalf - 2.0f), kArenaHalf - 2.0f);

        if (e.archetype == kArchetypeScout) {
            e.y = 2.7f + std::sin(st->time_sec * 3.2f + static_cast<float>(i)) * 0.45f;
        } else if (e.archetype == kArchetypeHeavy) {
            e.y = 1.15f + std::fabs(std::sin(st->time_sec * 3.5f + static_cast<float>(i))) * 0.08f;
        } else {
            e.y = 0.95f + std::fabs(std::sin(st->time_sec * 6.0f + static_cast<float>(i))) * 0.12f;
        }

        // Enemy ranged fire with tracer beam & slight player damage
        e.fire_cd -= dt;
        if (e.fire_cd <= 0.0f && dist_p < 26.0f) {
            e.fire_cd = (e.archetype == kArchetypeHeavy) ? 1.85f : 2.35f;
            spawn_tracer(*st, e.x, e.y + 0.35f, e.z,
                         st->px + rand_range(st->rng_state, -0.9f, 0.9f),
                         st->py + 0.4f,
                         st->pz + rand_range(st->rng_state, -0.9f, 0.9f),
                         1u);
            if (dist_p < 13.0f && rand01(st->rng_state) < 0.25f) {
                const float dmg = (e.archetype == kArchetypeHeavy) ? 7.0f : 3.5f;
                if (st->player_shield > 0.0f) {
                    const float absorbed = std::min(st->player_shield, dmg);
                    st->player_shield -= absorbed;
                    st->player_hp = std::max(0.0f, st->player_hp - (dmg - absorbed));
                } else {
                    st->player_hp = std::max(0.0f, st->player_hp - dmg);
                }
                if (st->player_hp <= 0.0f) {
                    st->player_hp = st->player_max_hp;
                    st->player_shield = st->player_max_shield;
                    st->px = 0.0f;
                    st->py = 1.6f;
                    st->pz = 14.5f;
                    st->pvx = 0.0f;
                    st->pvy = 0.0f;
                    st->pvz = 0.0f;
                    st->score = 0u;
                    st->combo = 0u;
                }
                st->shield_regen_delay = 2.5f;
                st->damage_flash = 0.55f;
                if (GEAI_HOST_HAS(ctx, publish_event) && ctx->publish_event != nullptr) {
                    GeaiEvent ev{};
                    ev.type_id = kEvtPlayerDamage;
                    ev.sender_id = i + 100u;
                    ev.a = dmg;
                    ctx->publish_event(ctx->event_user, &ev);
                    st->events_published_total++;
                }
            }
            if (ctx->emit_sfx_spatial != nullptr) {
                ctx->emit_sfx_spatial(ctx->render_user, GEAI_SFX_SHOOT, e.x * 10.0f, e.z * 10.0f, 0.18f, 0.72f);
            }
        }
    }

    return 0;
}

} // namespace aegis_bastion
