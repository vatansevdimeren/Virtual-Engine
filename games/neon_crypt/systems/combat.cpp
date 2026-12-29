// ============================================================================
// Neon Crypt — System: combat (phase: post_physics)
// Owned by: agent-combat
// Reads:  transform, collider, tag, health, ai
// Writes: health, audio
// ============================================================================

#include "../neon_crypt_state.hpp"

namespace neon_crypt {

int nc_tick_combat(GeaiHostContext* ctx) {
    NeonCryptState* s = ensure_state(ctx);
    if (!s || s->game_over != 0u) return s ? 0 : -1;

    const float bolt_damage = 16.0f + static_cast<float>(s->upgrade_level - 1u) * 3.0f;

    // Player bolts vs Boss & Minions
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;

        if (circles_overlap(b.x, b.y, kBoltRadius, s->boss_x, s->boss_y, kBossRadius)) {
            b.active = 0u;
            s->boss_hp -= bolt_damage;
            s->boss_hurt_flash = 0.12f;
            ++s->hits_landed;
            s->score += 25u;
            add_screen_shake(s, 0.08f);
            emit_sfx_spatial(ctx, GEAI_SFX_HIT, b.x, b.y, 0.35f, 1.0f + rng_range(s, -0.06f, 0.10f));
            publish_event(ctx, kEventBossHit, 1u, b.x, b.y, bolt_damage, s->boss_hp);
            spawn_particle_burst(s, b.x, b.y, 10u, 1.8f, 6.2f, 0.15f,
                                 0.95f, 0.28f, 0.98f, 0.18f, 0.42f);

            if ((s->hits_landed % 4u) == 0u) {
                spawn_relic(s,
                            s->boss_x + rng_range(s, -3.0f, 1.5f),
                            s->boss_y + rng_range(s, -2.5f, 2.5f),
                            (s->hits_landed % 8u) == 0u ? 1u : 0u);
            }

            if (s->boss_hp <= 0.0f) {
                ++s->boss_defeats;
                ++s->wave;
                s->score += 500u * s->wave;
                s->boss_max_hp = 360.0f + static_cast<float>(s->wave - 1u) * 140.0f;
                s->boss_hp = s->boss_max_hp;
                s->boss_banner_timer = 2.6f;
                s->boss_pattern = 0u;
                s->boss_orb_timer = 0.65f;
                s->boss_phase = 1u;
                s->boss_beam_telegraph = 0.0f;
                s->boss_beam_active = 0.0f;
                s->boss_teleport_timer = 2.6f;

                add_screen_shake(s, 0.92f);
                emit_sfx_spatial(ctx, GEAI_SFX_EXPLOSION, s->boss_x, s->boss_y, 0.90f, 0.85f);
                emit_sfx_spatial(ctx, GEAI_SFX_BOSS_ROAR, s->boss_x, s->boss_y, 0.85f, 0.95f);

                // Clear active boss orbs for clean wave transition breathing room
                for (uint32_t oi = 0u; oi < kMaxBossOrbs; ++oi) {
                    s->orbs[oi].active = 0u;
                }

                // Explosion + generous relic fountain
                spawn_particle_burst(s, s->boss_x, s->boss_y, 32u, 2.0f, 9.5f, 0.24f,
                                     1.0f, 0.35f, 0.95f, 0.35f, 0.85f);
                for (uint32_t ri = 0u; ri < 5u; ++ri) {
                    const float ra = static_cast<float>(ri) * (kTwoPi / 5.0f);
                    spawn_relic(s,
                                s->boss_x + std::cos(ra) * 1.9f,
                                s->boss_y + std::sin(ra) * 1.9f,
                                (ri % 2u) == 0u ? 0u : 1u);
                }
            }
            continue;
        }

        for (uint32_t m_idx = 0u; m_idx < kMaxMinions; ++m_idx) {
            Minion& m = s->minions[m_idx];
            if (!m.active) continue;
            if (circles_overlap(b.x, b.y, kBoltRadius, m.x, m.y, kMinionRadius)) {
                b.active = 0u;
                m.hp -= (bolt_damage + 2.0f);
                m.hurt_flash = 0.12f;
                ++s->hits_landed;
                s->score += 15u;
                spawn_particle_burst(s, m.x, m.y, 8u, 1.5f, 5.2f, 0.14f,
                                     0.35f, 0.98f, 0.65f, 0.15f, 0.36f);
                if (m.hp <= 0.0f) {
                    m.active = 0u;
                    ++s->kills;
                    s->score += 120u;
                    add_screen_shake(s, 0.16f);
                    emit_sfx_spatial(ctx, GEAI_SFX_EXPLOSION, m.x, m.y,
                                     0.45f, 1.15f + rng_range(s, -0.05f, 0.10f));
                    spawn_relic(s, m.x, m.y, (s->kills % 2u) == 0u ? 1u : 0u);
                    spawn_particle_burst(s, m.x, m.y, 16u, 2.0f, 7.0f, 0.18f,
                                         1.0f, 0.82f, 0.25f, 0.25f, 0.55f);
                } else {
                    emit_sfx_spatial(ctx, GEAI_SFX_HIT, m.x, m.y, 0.28f, 1.18f);
                }
                break;
            }
        }
    }

    // Boss orbs vs Player (dash grants brief i-frames)
    if (s->dash_timer <= 0.0f) {
        // Boss orbs vs Player (post-hit hurt flash grants brief i-frames against stacked burst hits)
        if (s->player_hurt_flash <= 0.0f) {
            for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
                BossOrb& o = s->orbs[i];
                if (!o.active) continue;
                if (circles_overlap(o.x, o.y, kOrbRadius, s->player_x, s->player_y, kPlayerRadius)) {
                    o.active = 0u;
                    s->player_hp -= 10.0f;
                    s->player_hurt_flash = 0.20f;
                    add_screen_shake(s, 0.48f);
                    emit_sfx_spatial(ctx, GEAI_SFX_HIT, s->player_x, s->player_y, 0.72f, 0.72f);
                    spawn_particle_burst(s, s->player_x, s->player_y, 12u, 1.8f, 5.8f, 0.15f,
                                         1.0f, 0.22f, 0.32f, 0.18f, 0.42f);

                    if (s->player_hp <= 0.0f) {
                        s->player_hp = 0.0f;
                        s->game_over = 1u;
                        s->game_over_ticks = 0u;
                        add_screen_shake(s, 1.0f);
                        emit_sfx_spatial(ctx, GEAI_SFX_GAME_OVER, s->player_x, s->player_y, 0.95f, 1.0f);
                        for (uint32_t oi = 0u; oi < kMaxBossOrbs; ++oi) {
                            s->orbs[oi].active = 0u;
                        }
                        spawn_particle_burst(s, s->player_x, s->player_y, 28u, 2.0f, 8.0f, 0.22f,
                                             0.25f, 0.95f, 1.0f, 0.35f, 0.75f);
                    }
                    break;
                }
            }
        }

        // Boss Phase 3 active crimson arcane laser beam vs Player (blocked by stone pillars)
        if (s->game_over == 0u && s->boss_beam_active > 0.0f && s->boss_beam_hit_cd <= 0.0f) {
            const float dx = std::cos(s->boss_beam_angle);
            const float dy = std::sin(s->boss_beam_angle);
            const float beam_len = compute_beam_length(s->boss_x, s->boss_y, dx, dy, 36.0f);
            const float rel_x = s->player_x - s->boss_x;
            const float rel_y = s->player_y - s->boss_y;
            const float proj = clampf(rel_x * dx + rel_y * dy, 0.0f, beam_len);
            const float cx = s->boss_x + dx * proj;
            const float cy = s->boss_y + dy * proj;
            if (circles_overlap(cx, cy, 0.38f, s->player_x, s->player_y, kPlayerRadius)) {
                s->player_hp -= 14.0f;
                s->boss_beam_hit_cd = 0.28f;
                s->player_hurt_flash = 0.22f;
                add_screen_shake(s, 0.54f);
                emit_sfx_spatial(ctx, GEAI_SFX_HIT, s->player_x, s->player_y, 0.78f, 0.65f);
                spawn_particle_burst(s, s->player_x, s->player_y, 16u, 2.0f, 6.4f, 0.17f,
                                     1.0f, 0.16f, 0.42f, 0.20f, 0.45f);
                if (s->player_hp <= 0.0f) {
                    s->player_hp = 0.0f;
                    s->game_over = 1u;
                    s->game_over_ticks = 0u;
                    add_screen_shake(s, 1.0f);
                    emit_sfx_spatial(ctx, GEAI_SFX_GAME_OVER, s->player_x, s->player_y, 0.95f, 1.0f);
                    for (uint32_t oi = 0u; oi < kMaxBossOrbs; ++oi) {
                        s->orbs[oi].active = 0u;
                    }
                    spawn_particle_burst(s, s->player_x, s->player_y, 28u, 2.0f, 8.0f, 0.22f,
                                         0.25f, 0.95f, 1.0f, 0.35f, 0.75f);
                }
            }
        }

        // Minion & Boss melee contact damage vs Player (when not dashing and post-hit invuln expired)
        if (s->game_over == 0u && s->player_hurt_flash <= 0.0f) {
            auto apply_contact_hit = [&](float src_x, float src_y, float dmg, float knockback, float shake, float pitch) {
                s->player_hp -= dmg;
                s->player_hurt_flash = 0.65f;
                const float kdx = s->player_x - src_x;
                const float kdy = s->player_y - src_y;
                const float klen = vec_len(kdx, kdy);
                const float nx = (klen > 0.001f) ? (kdx / klen) : 1.0f;
                const float ny = (klen > 0.001f) ? (kdy / klen) : 0.0f;
                s->player_x = clampf(s->player_x + nx * knockback, kArenaMinX + kPlayerRadius, kArenaMaxX - kPlayerRadius);
                s->player_y = clampf(s->player_y + ny * knockback, kArenaMinY + kPlayerRadius, kArenaMaxY - kPlayerRadius);
                resolve_all_pillars(&s->player_x, &s->player_y, kPlayerRadius);
                s->player_x = clampf(s->player_x, kArenaMinX + kPlayerRadius, kArenaMaxX - kPlayerRadius);
                s->player_y = clampf(s->player_y, kArenaMinY + kPlayerRadius, kArenaMaxY - kPlayerRadius);

                add_screen_shake(s, shake);
                emit_sfx_spatial(ctx, GEAI_SFX_HIT, s->player_x, s->player_y, 0.75f, pitch);
                spawn_particle_burst(s, s->player_x, s->player_y, 12u, 1.8f, 6.0f, 0.16f,
                                     1.0f, 0.25f, 0.35f, 0.18f, 0.42f);

                if (s->player_hp <= 0.0f) {
                    s->player_hp = 0.0f;
                    s->game_over = 1u;
                    s->game_over_ticks = 0u;
                    add_screen_shake(s, 1.0f);
                    emit_sfx_spatial(ctx, GEAI_SFX_GAME_OVER, s->player_x, s->player_y, 0.95f, 1.0f);
                    for (uint32_t oi = 0u; oi < kMaxBossOrbs; ++oi) {
                        s->orbs[oi].active = 0u;
                    }
                    spawn_particle_burst(s, s->player_x, s->player_y, 28u, 2.0f, 8.0f, 0.22f,
                                         0.25f, 0.95f, 1.0f, 0.35f, 0.75f);
                }
            };

            for (uint32_t m_idx = 0u; m_idx < kMaxMinions; ++m_idx) {
                const Minion& m = s->minions[m_idx];
                if (!m.active) continue;
                if (circles_overlap(m.x, m.y, kMinionRadius, s->player_x, s->player_y, kPlayerRadius)) {
                    apply_contact_hit(m.x, m.y, 10.0f, 0.85f, 0.42f, 0.76f);
                    break;
                }
            }

            if (s->game_over == 0u && s->player_hurt_flash <= 0.0f &&
                circles_overlap(s->boss_x, s->boss_y, kBossRadius, s->player_x, s->player_y, kPlayerRadius)) {
                apply_contact_hit(s->boss_x, s->boss_y, 16.0f, 1.35f, 0.56f, 0.64f);
            }
        }
    }

    return 0;
}

} // namespace neon_crypt
