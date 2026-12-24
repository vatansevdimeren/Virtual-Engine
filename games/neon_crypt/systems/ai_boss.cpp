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
        for (uint32_t i = 0u; i < kMaxMinions; ++i) {
            s->minions[i].vx = 0.0f;
            s->minions[i].vy = 0.0f;
        }
        return 0;
    }

    const float wave_speed_scale = 1.0f + static_cast<float>(s->wave - 1u) * 0.14f;
    s->boss_phase_angle += dt * 0.95f * wave_speed_scale;

    const float target_x = 7.4f + std::cos(s->boss_phase_angle * 0.72f) * 2.6f;
    const float target_y = 0.2f + std::sin(s->boss_phase_angle * 1.38f) * 4.0f;

    s->boss_vx = (target_x - s->boss_x) * (2.6f * wave_speed_scale);
    s->boss_vy = (target_y - s->boss_y) * (2.6f * wave_speed_scale);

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
            emit_sfx(ctx, GEAI_SFX_BOSS_ROAR, 0.45f, 0.92f + rng_range(s, -0.05f, 0.08f));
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
