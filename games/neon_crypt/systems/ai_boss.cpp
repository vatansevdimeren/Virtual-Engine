// ============================================================================
// Neon Crypt — System: ai_boss (phase: ai)
// Owned by: agent-ai-boss
// Reads:  transform, health, tag, ai
// Writes: ai, velocity
// ============================================================================

#include "../neon_crypt_state.hpp"

namespace neon_crypt {

int nc_tick_ai_boss(GeaiHostContext* ctx) {
    NeonCryptState* s = ensure_state(ctx);
    if (!s) return -1;

    const float dt = nc_dt(ctx);
    s->elapsed += dt;
    ++s->sim_tick;

    // Decay global UI banners and screen shake once per tick at DAG root
    if (s->boss_banner_timer > 0.0f)    s->boss_banner_timer = clampf(s->boss_banner_timer - dt, 0.0f, 10.0f);
    if (s->levelup_banner_timer > 0.0f) s->levelup_banner_timer = clampf(s->levelup_banner_timer - dt, 0.0f, 10.0f);
    if (s->cam_shake > 0.0f) {
        s->cam_shake = clampf(s->cam_shake - dt * 2.8f, 0.0f, 1.2f);
    }

    if (s->game_over != 0u) {
        s->boss_vx = 0.0f;
        s->boss_vy = 0.0f;
        s->boss_beam_telegraph = 0.0f;
        s->boss_beam_active = 0.0f;
        for (uint32_t i = 0u; i < kMaxMinions; ++i) {
            s->minions[i].vx = 0.0f;
            s->minions[i].vy = 0.0f;
        }
        set_music_state(ctx, 0u, 0.12f);
        return 0;
    }

    if (s->boss_beam_hit_cd > 0.0f) {
        s->boss_beam_hit_cd = clampf(s->boss_beam_hit_cd - dt, 0.0f, 2.0f);
    }

    // Boss Phase progression & dynamic layered music intensity
    const float boss_hp_frac = (s->boss_max_hp > 0.001f) ? clampf(s->boss_hp / s->boss_max_hp, 0.0f, 1.0f) : 0.0f;
    uint32_t desired_phase = 1u;
    if (s->wave >= 2u || boss_hp_frac < 0.40f) {
        desired_phase = 3u;
    } else if (boss_hp_frac < 0.70f) {
        desired_phase = 2u;
    }
    if (desired_phase > s->boss_phase) {
        s->boss_phase = desired_phase;
        if (s->boss_phase == 3u) {
            s->boss_banner_timer = 2.2f;
            s->boss_teleport_timer = 0.35f;
            add_screen_shake(s, 0.55f);
            spawn_particle_ring(s, s->boss_x, s->boss_y, 20u, 7.2f, 0.22f,
                                1.0f, 0.14f, 0.92f, 0.55f);
            emit_sfx_spatial(ctx, GEAI_SFX_BOSS_ROAR, s->boss_x, s->boss_y, 0.85f, 0.92f);
        }
    }

    const float wave_heat = clampf(static_cast<float>(s->wave - 1u) * 0.16f, 0.0f, 0.32f);
    const float anger_heat = (1.0f - boss_hp_frac) * 0.42f + ((s->boss_phase >= 3u) ? 0.22f : 0.0f);
    const float music_intensity = clampf(0.24f + wave_heat + anger_heat, 0.0f, 1.0f);
    set_music_state(ctx, 0u, music_intensity);

    const float wave_speed_scale = 1.0f + static_cast<float>(s->wave - 1u) * 0.14f +
                                   ((s->boss_phase >= 3u) ? 0.18f : 0.0f);
    s->boss_phase_angle += dt * 0.95f * wave_speed_scale;

    const float target_x = 7.4f + std::cos(s->boss_phase_angle * 0.72f) * 2.6f;
    const float target_y = 0.2f + std::sin(s->boss_phase_angle * 1.38f) * 4.0f;

    s->boss_vx = (target_x - s->boss_x) * (2.6f * wave_speed_scale);
    s->boss_vy = (target_y - s->boss_y) * (2.6f * wave_speed_scale);

    // Boss Phase 3: Arcane Teleport & Crimson Laser Telegraph + Burst
    if (s->boss_beam_telegraph > 0.0f) {
        s->boss_vx *= 0.12f;
        s->boss_vy *= 0.12f;
        s->boss_beam_telegraph -= dt;
        if (s->boss_beam_telegraph <= 0.0f) {
            s->boss_beam_telegraph = 0.0f;
            s->boss_beam_active = 0.38f;
            add_screen_shake(s, 0.46f);
            emit_sfx_spatial(ctx, GEAI_SFX_EXPLOSION, s->boss_x, s->boss_y, 0.78f, 1.24f);
            const float bdx = std::cos(s->boss_beam_angle);
            const float bdy = std::sin(s->boss_beam_angle);
            const float beam_len = compute_beam_length(s->boss_x, s->boss_y, bdx, bdy, 32.0f);
            for (uint32_t bi = 1u; bi <= 5u; ++bi) {
                const float dist = beam_len * (static_cast<float>(bi) / 5.0f);
                spawn_particle_burst(s, s->boss_x + bdx * dist, s->boss_y + bdy * dist,
                                     4u, 1.4f, 5.2f, 0.17f, 1.0f, 0.14f, 0.38f, 0.18f, 0.40f);
            }
        }
    } else if (s->boss_beam_active > 0.0f) {
        s->boss_vx = 0.0f;
        s->boss_vy = 0.0f;
        s->boss_beam_active -= dt;
        if (s->boss_beam_active < 0.0f) {
            s->boss_beam_active = 0.0f;
        }
    } else if (s->boss_phase >= 3u) {
        s->boss_teleport_timer -= dt;
        if (s->boss_teleport_timer <= 0.0f) {
            // Departure magenta spark ring
            spawn_particle_ring(s, s->boss_x, s->boss_y, 18u, 6.2f, 0.20f,
                                1.0f, 0.16f, 0.92f, 0.48f);

            // Deterministic safe teleport anchor far from player & clear of stone pillars
            static constexpr Vec2 kTeleportAnchors[4] = {
                {  10.2f,  3.2f },
                {  10.2f, -3.6f },
                {   0.0f,  4.5f },
                {   0.0f, -4.8f }
            };
            uint32_t best_idx = next_rng(s) & 3u;
            float best_d2 = -1.0f;
            for (uint32_t ai = 0u; ai < 4u; ++ai) {
                const uint32_t idx = (best_idx + ai) & 3u;
                const float d2 = dist_sq(kTeleportAnchors[idx].x, kTeleportAnchors[idx].y,
                                         s->player_x, s->player_y);
                if (d2 > best_d2 && dist_sq(kTeleportAnchors[idx].x, kTeleportAnchors[idx].y,
                                            s->boss_x, s->boss_y) > 9.0f) {
                    best_d2 = d2;
                    best_idx = idx;
                }
            }
            s->boss_x = clampf(kTeleportAnchors[best_idx].x, kArenaMinX + kBossRadius, kArenaMaxX - kBossRadius);
            s->boss_y = clampf(kTeleportAnchors[best_idx].y, kArenaMinY + kBossRadius, kArenaMaxY - kBossRadius);
            resolve_all_pillars(&s->boss_x, &s->boss_y, kBossRadius + 0.15f);
            s->boss_vx = 0.0f;
            s->boss_vy = 0.0f;

            // Arrival magenta spark ring + roar + screen shake + lock laser telegraph
            spawn_particle_ring(s, s->boss_x, s->boss_y, 20u, 7.0f, 0.22f,
                                1.0f, 0.22f, 0.96f, 0.52f);
            add_screen_shake(s, 0.38f);
            emit_sfx_spatial(ctx, GEAI_SFX_BOSS_ROAR, s->boss_x, s->boss_y, 0.76f, 1.06f);
            s->boss_beam_angle = std::atan2(s->player_y - s->boss_y, s->player_x - s->boss_x);
            s->boss_beam_telegraph = 0.78f;
            s->boss_teleport_timer = clampf(3.6f - static_cast<float>(s->wave - 1u) * 0.25f, 2.2f, 3.6f);
        }
    }

    s->boss_orb_timer -= dt;
    if (s->boss_orb_timer <= 0.0f) {
        const float to_px = s->player_x - s->boss_x;
        const float to_py = s->player_y - s->boss_y;
        const float base_angle = std::atan2(to_py, to_px);
        const uint32_t pattern_count = (s->wave >= 2u) ? 3u : 2u;
        const uint32_t pat = s->boss_pattern % pattern_count;

        if (pat == 0u) {
            // Aimed crimson spread (wider on higher waves)
            const int half_span = (s->wave >= 3u) ? 3 : 2;
            const float orb_speed = 7.8f + static_cast<float>(s->wave - 1u) * 0.45f;
            for (int i = -half_span; i <= half_span; ++i) {
                const float a = base_angle + static_cast<float>(i) * 0.21f;
                spawn_boss_orb(s, s->boss_x, s->boss_y, std::cos(a), std::sin(a), orb_speed);
            }
            s->boss_orb_timer = clampf(0.92f - static_cast<float>(s->wave - 1u) * 0.06f, 0.48f, 0.92f);
        } else if (pat == 1u) {
            // Radial arcane burst
            const uint32_t count = (s->wave >= 3u) ? 12u : 8u;
            const float orb_speed = 6.3f + static_cast<float>(s->wave - 1u) * 0.35f;
            for (uint32_t i = 0u; i < count; ++i) {
                const float a = s->boss_phase_angle + static_cast<float>(i) * (kTwoPi / static_cast<float>(count));
                spawn_boss_orb(s, s->boss_x, s->boss_y, std::cos(a), std::sin(a), orb_speed);
            }
            s->boss_orb_timer = clampf(0.98f - static_cast<float>(s->wave - 1u) * 0.06f, 0.52f, 0.98f);
        } else {
            // Spiral vortex burst (unlocked wave 2+)
            const float orb_speed = 6.9f + static_cast<float>(s->wave - 1u) * 0.3f;
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float a = s->boss_spiral_angle + static_cast<float>(i) * (kTwoPi * 0.25f);
                spawn_boss_orb(s, s->boss_x, s->boss_y, std::cos(a), std::sin(a), orb_speed);
            }
            s->boss_spiral_angle += 0.38f;
            s->boss_orb_timer = clampf(0.32f - static_cast<float>(s->wave - 1u) * 0.02f, 0.18f, 0.32f);
        }

        if (pat != 2u || (s->sim_tick % 6u) == 0u) {
            ++s->boss_pattern;
        }

        spawn_particle_burst(s, s->boss_x, s->boss_y, 8u, 1.5f, 4.0f, 0.14f,
                             1.0f, 0.16f, 0.55f, 0.2f, 0.4f);

        // Occasional boss roar on heavy pattern shifts
        if ((s->boss_pattern % 6u) == 0u && pat == 1u) {
            add_screen_shake(s, 0.18f);
            emit_sfx_spatial(ctx, GEAI_SFX_BOSS_ROAR, s->boss_x, s->boss_y,
                             0.45f, 0.92f + rng_range(s, -0.05f, 0.08f));
        }
    }

    s->boss_minion_timer -= dt;
    if (s->boss_minion_timer <= 0.0f) {
        uint32_t active_count = 0u;
        for (uint32_t i = 0u; i < kMaxMinions; ++i) {
            if (s->minions[i].active) ++active_count;
        }
        const uint32_t cap = (s->wave + 3u <= kMaxMinions) ? (s->wave + 3u) : kMaxMinions;
        if (active_count < cap) {
            const float spawn_a = rng_range(s, 0.0f, kTwoPi);
            spawn_minion(s, s->boss_x + std::cos(spawn_a) * 2.8f, s->boss_y + std::sin(spawn_a) * 2.8f);
        }
        s->boss_minion_timer = clampf(3.2f - static_cast<float>(s->wave - 1u) * 0.22f, 1.8f, 3.2f);
    }

    // Minion skull drift AI toward player
    const float minion_speed = 2.9f + static_cast<float>(s->wave - 1u) * 0.28f;
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        Minion& m = s->minions[i];
        if (!m.active) continue;
        m.bob_phase += dt * 4.2f;
        const float dx = s->player_x - m.x;
        const float dy = s->player_y - m.y;
        const float dist = vec_len(dx, dy);
        if (dist > 0.001f) {
            m.vx = (dx / dist) * minion_speed + std::cos(m.bob_phase) * 0.85f;
            m.vy = (dy / dist) * minion_speed + std::sin(m.bob_phase * 1.3f) * 1.05f;
        }
    }

    return 0;
}

} // namespace neon_crypt
