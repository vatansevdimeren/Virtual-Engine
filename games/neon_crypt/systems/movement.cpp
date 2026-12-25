// ============================================================================
// Neon Crypt — System: movement (phase: simulation)
// Owned by: agent-movement
// Reads:  transform, velocity, collider, tag
// Writes: transform, velocity
// ============================================================================

#include "../neon_crypt_state.hpp"

#include <algorithm>

namespace neon_crypt {

static void nc_compute_player_intent(NeonCryptState* s, const GeaiHostContext* ctx,
                                     float* out_mx, float* out_my,
                                     bool* out_fire, bool* out_dash) {
    const uint32_t buttons = ctx->buttons;
    const uint32_t mouse_buttons = ctx->mouse_buttons;
    const bool manual_active = (buttons != 0u) || (mouse_buttons != 0u);

    if (manual_active) {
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
        }

        // Aim toward mouse world position when active, else movement / boss
        const bool mouse_finite = std::isfinite(ctx->mouse_world_x) && std::isfinite(ctx->mouse_world_y);
        const float mdx = mouse_finite ? clampf(ctx->mouse_world_x - s->player_x, -1000.0f, 1000.0f) : 0.0f;
        const float mdy = mouse_finite ? clampf(ctx->mouse_world_y - s->player_y, -1000.0f, 1000.0f) : 0.0f;
        const float mdist = vec_len(mdx, mdy);
        const bool mouse_aim_valid = mouse_finite &&
                                     ((mouse_buttons != 0u) ||
                                      (std::fabs(ctx->mouse_world_x) > 0.001f) ||
                                      (std::fabs(ctx->mouse_world_y) > 0.001f));

        if (mouse_aim_valid && mdist > 0.1f) {
            s->player_aim_x = mdx / mdist;
            s->player_aim_y = mdy / mdist;
        } else if (len > 0.001f) {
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
        *out_fire = ((buttons & GEAI_BTN_ACTION) != 0u) || ((mouse_buttons & GEAI_MOUSE_LMB) != 0u);
        *out_dash = ((buttons & GEAI_BTN_DASH) != 0u) || ((mouse_buttons & GEAI_MOUSE_RMB) != 0u);
        return;
    }

    // Deterministic showcase autopilot when buttons == 0 && mouse_buttons == 0
    const float orbit_a = s->elapsed * 1.15f + 2.2f;
    float desired_x = -2.5f + std::cos(orbit_a) * 6.8f;
    float desired_y = std::sin(orbit_a * 1.45f) * 4.8f;

    // Pull toward nearest relic if close
    float best_relic_d = 6.6f;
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

    // Steer smoothly around the 4 crypt stone pillars
    for (uint32_t i = 0u; i < kPillarCount; ++i) {
        const float pdx = s->player_x - kPillarPositions[i].x;
        const float pdy = s->player_y - kPillarPositions[i].y;
        const float pd = vec_len(pdx, pdy);
        if (pd > 0.01f && pd < 2.5f) {
            const float push = (2.5f - pd) * 2.6f;
            mx += (pdx / pd) * push;
            my += (pdy / pd) * push;
        }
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

static void nc_fire_weapon(NeonCryptState* s, const GeaiHostContext* ctx) {
    const float base_angle = std::atan2(s->player_aim_y, s->player_aim_x);
    if (s->upgrade_level >= 3u) {
        // Triple plasma spread
        for (int i = -1; i <= 1; ++i) {
            const float a = base_angle + static_cast<float>(i) * 0.14f;
            spawn_player_bolt(s, s->player_x, s->player_y, std::cos(a), std::sin(a));
        }
    } else if (s->upgrade_level == 2u) {
        // Double plasma spread
        spawn_player_bolt(s, s->player_x, s->player_y,
                          std::cos(base_angle - 0.09f), std::sin(base_angle - 0.09f));
        spawn_player_bolt(s, s->player_x, s->player_y,
                          std::cos(base_angle + 0.09f), std::sin(base_angle + 0.09f));
    } else {
        // Single focused bolt
        spawn_player_bolt(s, s->player_x, s->player_y, s->player_aim_x, s->player_aim_y);
    }

    const uint32_t extra_levels = std::max(1u, s->upgrade_level) - 1u;
    const float cd_reduction = static_cast<float>(extra_levels) * 0.02f;
    s->fire_cooldown = clampf(kPlayerFireCD - cd_reduction, 0.08f, kPlayerFireCD);
    const float pitch = 0.96f + rng_range(s, -0.06f, 0.10f) +
                        clampf(static_cast<float>(extra_levels) * 0.03f, 0.0f, 0.18f);
    emit_sfx_spatial(ctx, GEAI_SFX_SHOOT, s->player_x, s->player_y, 0.28f, pitch);
}

int nc_tick_movement(GeaiHostContext* ctx) {
    NeonCryptState* s = ensure_state(ctx);
    if (!s) return -1;

    const float dt = nc_dt(ctx);

    if (s->game_over != 0u) {
        ++s->game_over_ticks;
        const bool action_edge = ((ctx->buttons & GEAI_BTN_ACTION) != 0u) &&
                                 ((ctx->prev_buttons & GEAI_BTN_ACTION) == 0u);
        const bool click_restart = (ctx->mouse_buttons & GEAI_MOUSE_LMB) != 0u;
        const bool autopilot = (ctx->buttons == 0u) && (ctx->mouse_buttons == 0u);

        if (autopilot) {
            if (s->game_over_ticks >= kAutoRestartDelay) {
                init_fresh_state(s);
                emit_sfx_spatial(ctx, GEAI_SFX_BOSS_ROAR, s->boss_x, s->boss_y, 0.55f, 1.0f);
            }
        } else if (s->game_over_ticks >= 30u && (action_edge || click_restart)) {
            init_fresh_state(s);
            emit_sfx_spatial(ctx, GEAI_SFX_LEVEL_UP, s->player_x, s->player_y, 0.65f, 1.0f);
        }
        return 0;
    }

    float mx = 0.0f;
    float my = 0.0f;
    bool want_fire = false;
    bool want_dash = false;
    nc_compute_player_intent(s, ctx, &mx, &my, &want_fire, &want_dash);

    if (s->fire_cooldown > 0.0f)     s->fire_cooldown -= dt;
    if (s->dash_cooldown > 0.0f)     s->dash_cooldown -= dt;
    if (s->dash_timer > 0.0f)        s->dash_timer -= dt;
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
        add_screen_shake(s, 0.22f);
        emit_sfx_spatial(ctx, GEAI_SFX_DASH, s->player_x, s->player_y,
                         0.55f, 1.05f + rng_range(s, -0.05f, 0.08f));
        spawn_particle_burst(s, s->player_x, s->player_y, 14u, 2.0f, 6.5f, 0.16f,
                             0.2f, 0.95f, 1.0f, 0.18f, 0.42f);
    }

    if (s->dash_timer > 0.0f) {
        s->player_vx = s->dash_dir_x * kPlayerDashSpeed;
        s->player_vy = s->dash_dir_y * kPlayerDashSpeed;
        if ((s->sim_tick % 2u) == 0u) {
            spawn_particle_burst(s, s->player_x, s->player_y, 2u, 0.4f, 1.6f, 0.14f,
                                 0.25f, 0.92f, 1.0f, 0.12f, 0.25f);
        }
    } else {
        s->player_vx = mx * kPlayerSpeed;
        s->player_vy = my * kPlayerSpeed;
    }

    s->player_x = clampf(s->player_x + s->player_vx * dt, kArenaMinX + kPlayerRadius, kArenaMaxX - kPlayerRadius);
    s->player_y = clampf(s->player_y + s->player_vy * dt, kArenaMinY + kPlayerRadius, kArenaMaxY - kPlayerRadius);
    resolve_all_pillars(&s->player_x, &s->player_y, kPlayerRadius);
    s->player_x = clampf(s->player_x, kArenaMinX + kPlayerRadius, kArenaMaxX - kPlayerRadius);
    s->player_y = clampf(s->player_y, kArenaMinY + kPlayerRadius, kArenaMaxY - kPlayerRadius);

    if (want_fire && s->fire_cooldown <= 0.0f) {
        nc_fire_weapon(s, ctx);
    }

    // Move boss
    s->boss_x = clampf(s->boss_x + s->boss_vx * dt, kArenaMinX + kBossRadius, kArenaMaxX - kBossRadius);
    s->boss_y = clampf(s->boss_y + s->boss_vy * dt, kArenaMinY + kBossRadius, kArenaMaxY - kBossRadius);
    resolve_all_pillars(&s->boss_x, &s->boss_y, kBossRadius);
    s->boss_x = clampf(s->boss_x, kArenaMinX + kBossRadius, kArenaMaxX - kBossRadius);
    s->boss_y = clampf(s->boss_y, kArenaMinY + kBossRadius, kArenaMaxY - kBossRadius);

    // Move minions
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        Minion& m = s->minions[i];
        if (!m.active) continue;
        if (m.hurt_flash > 0.0f) m.hurt_flash -= dt;
        m.x = clampf(m.x + m.vx * dt, kArenaMinX + kMinionRadius, kArenaMaxX - kMinionRadius);
        m.y = clampf(m.y + m.vy * dt, kArenaMinY + kMinionRadius, kArenaMaxY - kMinionRadius);
        resolve_all_pillars(&m.x, &m.y, kMinionRadius);
        m.x = clampf(m.x, kArenaMinX + kMinionRadius, kArenaMaxX - kMinionRadius);
        m.y = clampf(m.y, kArenaMinY + kMinionRadius, kArenaMaxY - kMinionRadius);
    }

    // Move player plasma bolts
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.life -= dt;
        const bool hit_pillar = circle_hits_any_pillar(b.x, b.y, kBoltRadius);
        if (hit_pillar || b.life <= 0.0f || b.x < kArenaMinX || b.x > kArenaMaxX || b.y < kArenaMinY || b.y > kArenaMaxY) {
            b.active = 0u;
            spawn_particle_burst(s, clampf(b.x, kArenaMinX, kArenaMaxX), clampf(b.y, kArenaMinY, kArenaMaxY),
                                 hit_pillar ? 7u : 4u, 1.2f, 4.2f, 0.12f, 0.25f, 0.95f, 1.0f, 0.12f, 0.28f);
            if (hit_pillar) {
                emit_sfx_spatial(ctx, GEAI_SFX_HIT, b.x, b.y, 0.16f, 1.45f);
            }
        }
    }

    // Move boss crimson orbs
    for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
        BossOrb& o = s->orbs[i];
        if (!o.active) continue;
        o.x += o.vx * dt;
        o.y += o.vy * dt;
        o.life -= dt;
        const bool hit_pillar = circle_hits_any_pillar(o.x, o.y, kOrbRadius);
        if (hit_pillar || o.life <= 0.0f || o.x < kArenaMinX || o.x > kArenaMaxX || o.y < kArenaMinY || o.y > kArenaMaxY) {
            o.active = 0u;
            if (hit_pillar) {
                spawn_particle_burst(s, o.x, o.y, 6u, 1.2f, 4.0f, 0.13f,
                                     1.0f, 0.24f, 0.42f, 0.14f, 0.30f);
            }
        }
    }

    return 0;
}

} // namespace neon_crypt
