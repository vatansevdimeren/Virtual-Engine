// ============================================================================
// Neon Crypt — System: particles (phase: render)
// Owned by: agent-particles
// Reads:  transform, velocity, health, particles
// Writes: particles
// ============================================================================

#include "../neon_crypt_state.hpp"

namespace neon_crypt {

static void nc_render_arena_and_entities(const NeonCryptState* s, const GeaiHostContext* ctx) {
    // 1. Dark crypt floor backdrop & checkerboard stone tiles
    emit_quad(ctx, 0.0f, 0.0f, kWorldHalfW * 2.0f + 4.0f, kWorldHalfH * 2.0f + 4.0f, 0.0f,
              0.055f, 0.06f, 0.085f, 1.0f, 0.0f);

    constexpr int kTilesX = 16;
    constexpr int kTilesY = 8;
    const float tile_w = (kArenaMaxX - kArenaMinX) / static_cast<float>(kTilesX);
    const float tile_h = (kArenaMaxY - kArenaMinY) / static_cast<float>(kTilesY);

    for (int ty = 0; ty < kTilesY; ++ty) {
        for (int tx = 0; tx < kTilesX; ++tx) {
            const float cx = kArenaMinX + (static_cast<float>(tx) + 0.5f) * tile_w;
            const float cy = kArenaMinY + (static_cast<float>(ty) + 0.5f) * tile_h;
            const bool alt = ((tx + ty) & 1) != 0;
            const float shade = alt ? 0.095f : 0.075f;
            emit_quad(ctx, cx, cy, tile_w - 0.07f, tile_h - 0.07f, 0.0f,
                      shade, shade * 1.05f, shade * 1.38f, 1.0f, 0.0f);
        }
    }

    // Center arcane floor rune ring (shifts subtly with wave; additive glow)
    const float rune_pulse = 0.35f + 0.15f * std::sin(s->elapsed * 2.4f);
    const float wave_tint = clampf(static_cast<float>(s->wave - 1u) * 0.12f, 0.0f, 0.45f);
    emit_quad(ctx, 0.0f, -0.5f, 4.4f, 4.4f, s->elapsed * 0.18f,
              0.16f + wave_tint, 0.28f - wave_tint * 0.3f, 0.42f, 0.30f, rune_pulse, GEAI_BLEND_ADDITIVE);
    emit_quad(ctx, 0.0f, -0.5f, 3.1f, 3.1f, -s->elapsed * 0.25f,
              0.24f + wave_tint * 0.6f, 0.12f, 0.38f, 0.32f, rune_pulse, GEAI_BLEND_ADDITIVE);

    // 2. Brick perimeter walls
    constexpr float kWallThick = 0.9f;
    emit_quad(ctx, 0.0f, kArenaMaxY + kWallThick * 0.5f, 31.4f, kWallThick, 0.0f,
              0.14f, 0.14f, 0.19f, 1.0f, 0.0f);
    emit_quad(ctx, 0.0f, kArenaMinY - kWallThick * 0.5f, 31.4f, kWallThick, 0.0f,
              0.12f, 0.12f, 0.17f, 1.0f, 0.0f);
    emit_quad(ctx, kArenaMinX - kWallThick * 0.5f, -0.5f, kWallThick, 15.8f, 0.0f,
              0.13f, 0.13f, 0.18f, 1.0f, 0.0f);
    emit_quad(ctx, kArenaMaxX + kWallThick * 0.5f, -0.5f, kWallThick, 15.8f, 0.0f,
              0.13f, 0.13f, 0.18f, 1.0f, 0.0f);

    for (int i = -7; i <= 7; ++i) {
        const float bx = static_cast<float>(i) * 2.0f;
        emit_quad(ctx, bx, kArenaMaxY + kWallThick * 0.5f, 1.82f, 0.62f, 0.0f,
                  0.21f, 0.20f, 0.26f, 1.0f, 0.0f);
        emit_quad(ctx, bx + 0.5f, kArenaMinY - kWallThick * 0.5f, 1.82f, 0.62f, 0.0f,
                  0.18f, 0.17f, 0.23f, 1.0f, 0.0f);
    }

    // 2b. Four Symmetrical Crypt Stone Pillars (solid cover + carved rune capstones)
    for (uint32_t i = 0u; i < kPillarCount; ++i) {
        const float px = kPillarPositions[i].x;
        const float py = kPillarPositions[i].y;
        const float pw = kPillarHalfW * 2.0f;
        const float ph = kPillarHalfH * 2.0f;
        // Ground shadow (alpha)
        emit_quad(ctx, px + 0.14f, py - 0.14f, pw + 0.12f, ph + 0.12f, 0.0f,
                  0.02f, 0.02f, 0.04f, 0.72f, 0.0f, GEAI_BLEND_ALPHA);
        // Outer stone column base (alpha)
        emit_quad(ctx, px, py, pw, ph, 0.0f,
                  0.16f, 0.16f, 0.22f, 1.0f, 0.0f, GEAI_BLEND_ALPHA);
        // Carved inner capstone (alpha)
        emit_quad(ctx, px, py + 0.04f, pw * 0.76f, ph * 0.76f, 0.0f,
                  0.23f, 0.22f, 0.30f, 1.0f, 0.0f, GEAI_BLEND_ALPHA);
        // Subtle glowing arcane seal etched on capstone (additive)
        const float seal_glow = 0.28f + 0.12f * std::sin(s->elapsed * 2.8f + static_cast<float>(i) * 1.4f);
        emit_quad(ctx, px, py + 0.04f, 0.56f, 0.56f, 0.785f,
                  0.22f, 0.65f, 0.95f, 0.35f, seal_glow, GEAI_BLEND_ADDITIVE);
        emit_debug_box(ctx, px, py, kPillarHalfW, kPillarHalfH, 0.55f, 0.68f, 0.92f);
    }

    // 3. Corner fire braziers (solid iron basin + additive flickering flames)
    for (uint32_t i = 0u; i < kBrazierCount; ++i) {
        const Vec2& bp = kBrazierPositions[i];
        const float flicker = 0.85f + 0.15f * std::sin(s->elapsed * 11.0f + static_cast<float>(i) * 1.9f);
        emit_quad(ctx, bp.x, bp.y, 0.95f, 0.95f, 0.0f,
                  0.22f, 0.20f, 0.24f, 1.0f, 0.0f, GEAI_BLEND_ALPHA);
        emit_quad(ctx, bp.x, bp.y + 0.06f, 0.68f * flicker, 0.78f * flicker,
                  std::sin(s->elapsed * 7.0f + static_cast<float>(i)) * 0.16f,
                  1.0f, 0.42f, 0.08f, 0.85f, 1.35f, GEAI_BLEND_ADDITIVE);
        emit_quad(ctx, bp.x, bp.y + 0.10f, 0.36f * flicker, 0.42f * flicker,
                  0.0f, 1.0f, 0.88f, 0.35f, 0.95f, 1.85f, GEAI_BLEND_ADDITIVE);
    }

    // 4. Relics (glowing gold & emerald with additive bloom)
    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        const Relic& r = s->relics[i];
        if (!r.active) continue;
        const float by = r.y + std::sin(r.bob_phase) * 0.12f;
        if (r.kind == 0u) {
            emit_quad(ctx, r.x, by, 0.64f, 0.64f, r.bob_phase * 0.6f,
                      1.0f, 0.78f, 0.15f, 0.45f, 1.2f, GEAI_BLEND_ADDITIVE);
            emit_quad(ctx, r.x, by, 0.42f, 0.42f, r.bob_phase * 0.6f,
                      1.0f, 0.82f, 0.18f, 1.0f, 1.4f, GEAI_BLEND_ALPHA);
            emit_quad(ctx, r.x, by, 0.24f, 0.24f, 0.785f,
                      1.0f, 0.96f, 0.65f, 0.95f, 1.8f, GEAI_BLEND_ADDITIVE);
        } else {
            emit_quad(ctx, r.x, by, 0.68f, 0.74f, 0.785f,
                      0.12f, 0.96f, 0.52f, 0.45f, 1.3f, GEAI_BLEND_ADDITIVE);
            emit_quad(ctx, r.x, by, 0.44f, 0.52f, 0.785f,
                      0.15f, 0.98f, 0.55f, 1.0f, 1.5f, GEAI_BLEND_ALPHA);
            emit_quad(ctx, r.x, by, 0.22f, 0.22f, 0.0f,
                      0.78f, 1.0f, 0.88f, 0.95f, 1.9f, GEAI_BLEND_ADDITIVE);
        }
        emit_debug_box(ctx, r.x, by, kRelicRadius, kRelicRadius, 1.0f, 0.88f, 0.25f);
    }

    // 5. Minion skulls
    for (uint32_t i = 0u; i < kMaxMinions; ++i) {
        const Minion& m = s->minions[i];
        if (!m.active) continue;
        const bool hit = (m.hurt_flash > 0.0f);
        const float bob = std::sin(m.bob_phase) * 0.1f;
        emit_quad(ctx, m.x, m.y + bob, 0.84f, 0.84f, std::sin(m.bob_phase * 0.7f) * 0.12f,
                  hit ? 1.0f : 0.82f, hit ? 1.0f : 0.78f, hit ? 1.0f : 0.88f, 1.0f, hit ? 1.6f : 0.3f);
        emit_quad(ctx, m.x - 0.16f, m.y + bob + 0.08f, 0.16f, 0.16f, 0.0f,
                  1.0f, 0.18f, 0.45f, 1.0f, 1.8f);
        emit_quad(ctx, m.x + 0.16f, m.y + bob + 0.08f, 0.16f, 0.16f, 0.0f,
                  1.0f, 0.18f, 0.45f, 1.0f, 1.8f);
        emit_debug_box(ctx, m.x, m.y, kMinionRadius, kMinionRadius, 0.95f, 0.45f, 0.95f);
    }

    // 6. Necromancer Boss (magenta/crimson) + orbiting arcane crystals + world HP bar
    {
        const bool hit = (s->boss_hurt_flash > 0.0f);
        const bool enraged = (s->boss_phase >= 3u);
        const float pulse = 1.0f + (enraged ? 0.14f : 0.08f) * std::sin(s->elapsed * (enraged ? 9.0f : 5.0f));
        emit_quad(ctx, s->boss_x, s->boss_y, (enraged ? 2.95f : 2.5f) * pulse, (enraged ? 2.95f : 2.5f) * pulse,
                  -s->elapsed * (enraged ? 1.6f : 0.9f),
                  enraged ? 1.0f : 0.88f, 0.12f, enraged ? 0.42f : 0.78f, 0.34f, 1.35f, GEAI_BLEND_ADDITIVE);
        emit_quad(ctx, s->boss_x, s->boss_y - 0.1f, 1.65f, 2.05f, 0.0f,
                  hit ? 1.0f : (enraged ? 0.74f : 0.56f),
                  hit ? 0.95f : 0.08f,
                  hit ? 1.0f : (enraged ? 0.32f : 0.42f),
                  1.0f, hit ? 2.0f : 0.65f, GEAI_BLEND_ALPHA);
        emit_quad(ctx, s->boss_x, s->boss_y + 0.28f, 0.95f, 0.95f, 0.785f,
                  1.0f, 0.25f, enraged ? 0.55f : 0.85f, 1.0f, 1.4f, GEAI_BLEND_ALPHA);
        emit_quad(ctx, s->boss_x - 0.24f, s->boss_y + 0.34f, 0.22f, 0.14f, 0.0f,
                  1.0f, 0.92f, 0.35f, 1.0f, 2.0f, GEAI_BLEND_ADDITIVE);
        emit_quad(ctx, s->boss_x + 0.24f, s->boss_y + 0.34f, 0.22f, 0.14f, 0.0f,
                  1.0f, 0.92f, 0.35f, 1.0f, 2.0f, GEAI_BLEND_ADDITIVE);

        for (uint32_t c = 0u; c < 4u; ++c) {
            const float ca = s->elapsed * (enraged ? 3.6f : 2.2f) + static_cast<float>(c) * (kTwoPi * 0.25f);
            const float cx = s->boss_x + std::cos(ca) * 1.9f;
            const float cy = s->boss_y + std::sin(ca) * 1.55f;
            emit_quad(ctx, cx, cy, 0.46f, 0.66f, ca + 0.785f,
                      1.0f, 0.18f, enraged ? 0.45f : 0.92f, 0.92f, 1.75f, GEAI_BLEND_ADDITIVE);
        }

        // Boss Phase 3 Crimson Arcane Laser Telegraph & Burst (additive glow)
        if (s->boss_beam_telegraph > 0.0f || s->boss_beam_active > 0.0f) {
            const float bdx = std::cos(s->boss_beam_angle);
            const float bdy = std::sin(s->boss_beam_angle);
            const float beam_len = compute_beam_length(s->boss_x, s->boss_y, bdx, bdy, 36.0f);
            const float mid_x = s->boss_x + bdx * (beam_len * 0.5f);
            const float mid_y = s->boss_y + bdy * (beam_len * 0.5f);
            const float end_x = s->boss_x + bdx * beam_len;
            const float end_y = s->boss_y + bdy * beam_len;

            if (s->boss_beam_telegraph > 0.0f) {
                const float blink = 0.55f + 0.45f * std::sin(s->elapsed * 42.0f);
                emit_quad(ctx, mid_x, mid_y, beam_len, 0.14f * (0.7f + 0.4f * blink), s->boss_beam_angle,
                          1.0f, 0.16f, 0.48f, 0.72f * blink, 1.85f, GEAI_BLEND_ADDITIVE);
                emit_quad(ctx, s->boss_x, s->boss_y, 1.25f * blink, 1.25f * blink, s->elapsed * 6.0f,
                          1.0f, 0.18f, 0.62f, 0.75f, 2.0f, GEAI_BLEND_ADDITIVE);
            } else {
                const float beam_a = clampf(s->boss_beam_active / 0.38f, 0.25f, 1.0f);
                emit_quad(ctx, mid_x, mid_y, beam_len, 1.05f * beam_a, s->boss_beam_angle,
                          1.0f, 0.10f, 0.34f, 0.85f * beam_a, 2.2f, GEAI_BLEND_ADDITIVE);
                emit_quad(ctx, mid_x, mid_y, beam_len, 0.38f * beam_a, s->boss_beam_angle,
                          1.0f, 0.86f, 0.92f, 0.95f * beam_a, 2.5f, GEAI_BLEND_ADDITIVE);
                emit_quad(ctx, end_x, end_y, 1.45f * beam_a, 1.45f * beam_a, s->elapsed * 10.0f,
                          1.0f, 0.25f, 0.52f, 0.90f * beam_a, 2.3f, GEAI_BLEND_ADDITIVE);
            }
        }

        const float hp_frac = (s->boss_max_hp > 0.001f) ? clampf(s->boss_hp / s->boss_max_hp, 0.0f, 1.0f) : 0.0f;
        emit_quad(ctx, s->boss_x, s->boss_y + 1.55f, 2.4f, 0.24f, 0.0f,
                  0.12f, 0.06f, 0.14f, 0.95f, 0.0f, GEAI_BLEND_ALPHA);
        emit_quad(ctx, s->boss_x - 1.16f * (1.0f - hp_frac), s->boss_y + 1.55f,
                  2.32f * hp_frac, 0.16f, 0.0f,
                  1.0f, 0.18f, 0.52f, 1.0f, 1.3f, GEAI_BLEND_ALPHA);

        emit_debug_box(ctx, s->boss_x, s->boss_y, kBossRadius, kBossRadius, 1.0f, 0.2f, 0.85f);
    }

    // 7. Player (Cyan Hero, hidden during game over explosion)
    if (s->game_over == 0u) {
        const bool hit = (s->player_hurt_flash > 0.0f);
        const bool dashing = (s->dash_timer > 0.0f);
        const float glow = dashing ? 2.1f : 1.35f;
        emit_quad(ctx, s->player_x, s->player_y, 0.95f, 1.12f, 0.0f,
                  hit ? 1.0f : 0.08f, hit ? 0.35f : 0.85f, hit ? 0.35f : 1.0f, 1.0f, glow * 0.75f);
        emit_quad(ctx, s->player_x + s->player_aim_x * 0.32f, s->player_y + s->player_aim_y * 0.32f,
                  0.42f, 0.42f, 0.785f, 0.82f, 1.0f, 1.0f, 1.0f, glow);
        emit_debug_box(ctx, s->player_x, s->player_y, kPlayerRadius, kPlayerRadius, 0.15f, 1.0f, 1.0f);
    }

    // 8. Projectiles (additive glowing plasma bolts & crimson orbs)
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        const PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;
        const float rot = std::atan2(b.vy, b.vx);
        emit_quad(ctx, b.x, b.y, 0.78f, 0.30f, rot, 0.18f, 0.96f, 1.0f, 0.90f, 2.0f, GEAI_BLEND_ADDITIVE);
        emit_quad(ctx, b.x, b.y, 0.36f, 0.15f, rot, 0.90f, 1.0f, 1.0f, 1.0f, 2.2f, GEAI_BLEND_ADDITIVE);
        emit_debug_box(ctx, b.x, b.y, kBoltRadius, kBoltRadius, 0.25f, 1.0f, 1.0f);
    }

    for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
        const BossOrb& o = s->orbs[i];
        if (!o.active) continue;
        emit_quad(ctx, o.x, o.y, 0.62f, 0.62f, s->elapsed * 6.0f,
                  1.0f, 0.14f, 0.36f, 0.90f, 1.85f, GEAI_BLEND_ADDITIVE);
        emit_quad(ctx, o.x, o.y, 0.28f, 0.28f, 0.0f,
                  1.0f, 0.80f, 0.86f, 1.0f, 2.1f, GEAI_BLEND_ADDITIVE);
        emit_debug_box(ctx, o.x, o.y, kOrbRadius, kOrbRadius, 1.0f, 0.2f, 0.25f);
    }

    // 9. Particles (additive emissive sparks)
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        const Particle& p = s->particles[i];
        if (!p.active) continue;
        const float alpha = (p.max_life > 0.001f) ? clampf(p.life / p.max_life, 0.0f, 1.0f) : 0.0f;
        const float sz = p.size * (0.4f + 0.6f * alpha);
        emit_quad(ctx, p.x, p.y, sz, sz, s->elapsed * 8.0f + static_cast<float>(i),
                  p.r, p.g, p.b, alpha, 1.6f * alpha, GEAI_BLEND_ADDITIVE);
    }
}

int nc_tick_particles(GeaiHostContext* ctx) {
    NeonCryptState* s = ensure_state(ctx);
    if (!s) return -1;

    // Exercise ABI v4 event bus subscription for boss_hit events
    if (ctx->poll_events) {
        const GeaiEvent* events = nullptr;
        const uint32_t event_count = ctx->poll_events(ctx->event_user, &events);
        if (events) {
            for (uint32_t i = 0u; i < event_count; ++i) {
                if (events[i].type_id == kEventBossHit) {
                    const float ex = clampf(events[i].a, kArenaMinX, kArenaMaxX);
                    const float ey = clampf(events[i].b, kArenaMinY, kArenaMaxY);
                    spawn_particle_ring(s, ex, ey, 8u, 5.2f, 0.16f, 1.0f, 0.72f, 0.98f, 0.24f);
                }
            }
        }
    }

    const float dt = nc_dt(ctx);

    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        Particle& p = s->particles[i];
        if (!p.active) continue;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vx *= 0.94f;
        p.vy *= 0.94f;
        p.life -= dt;
        if (p.life <= 0.0f) {
            p.active = 0u;
        }
    }

    // Report semantic entity metadata for SoM overlays, Entity Inspector, and playtest-bot.
    if (ctx->report_entity_meta) {
        if (s->game_over == 0u) {
            GeaiEntityMeta pmeta{};
            pmeta.entity_id = 1u;
            pmeta.name = "player";
            pmeta.tag = "player";
            pmeta.x = s->player_x;
            pmeta.y = s->player_y;
            pmeta.z = 0.0f;
            pmeta.radius = kPlayerRadius;
            pmeta.health = s->player_hp;
            pmeta.flags = (s->dash_timer > 0.0f) ? 1u : 0u;
            ctx->report_entity_meta(ctx->render_user, &pmeta);
        }
        {
            GeaiEntityMeta bmeta{};
            bmeta.entity_id = 2u;
            bmeta.name = "necromancer_boss";
            bmeta.tag = "boss";
            bmeta.x = s->boss_x;
            bmeta.y = s->boss_y;
            bmeta.z = 0.0f;
            bmeta.radius = kBossRadius;
            bmeta.health = s->boss_hp;
            bmeta.flags = s->boss_phase;
            ctx->report_entity_meta(ctx->render_user, &bmeta);
        }
        for (uint32_t i = 0u; i < kMaxMinions; ++i) {
            const Minion& m = s->minions[i];
            if (!m.active) continue;
            GeaiEntityMeta mmeta{};
            mmeta.entity_id = 10u + i;
            mmeta.name = "minion";
            mmeta.tag = "enemy";
            mmeta.x = m.x;
            mmeta.y = m.y;
            mmeta.z = 0.0f;
            mmeta.radius = kMinionRadius;
            mmeta.health = m.hp;
            mmeta.flags = 0u;
            ctx->report_entity_meta(ctx->render_user, &mmeta);
        }
        for (uint32_t i = 0u; i < kMaxRelics; ++i) {
            const Relic& r = s->relics[i];
            if (!r.active) continue;
            GeaiEntityMeta rmeta{};
            rmeta.entity_id = 100u + i;
            rmeta.name = (r.kind == 0u) ? "gold_relic" : "health_relic";
            rmeta.tag = "pickup";
            rmeta.x = r.x;
            rmeta.y = r.y;
            rmeta.z = 0.0f;
            rmeta.radius = kRelicRadius;
            rmeta.health = 1.0f;
            rmeta.flags = r.kind;
            ctx->report_entity_meta(ctx->render_user, &rmeta);
        }
    }

    nc_render_arena_and_entities(s, ctx);
    return 0;
}

} // namespace neon_crypt
