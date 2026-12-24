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

    // Center arcane floor rune ring (shifts subtly with wave)
    const float rune_pulse = 0.35f + 0.15f * std::sin(s->elapsed * 2.4f);
    const float wave_tint = clampf(static_cast<float>(s->wave - 1u) * 0.12f, 0.0f, 0.45f);
    emit_quad(ctx, 0.0f, -0.5f, 4.4f, 4.4f, s->elapsed * 0.18f,
              0.16f + wave_tint, 0.28f - wave_tint * 0.3f, 0.42f, 0.25f, rune_pulse);
    emit_quad(ctx, 0.0f, -0.5f, 3.1f, 3.1f, -s->elapsed * 0.25f,
              0.24f + wave_tint * 0.6f, 0.12f, 0.38f, 0.28f, rune_pulse);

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

    // 3. Corner fire braziers
    for (uint32_t i = 0u; i < kBrazierCount; ++i) {
        const Vec2& bp = kBrazierPositions[i];
        const float flicker = 0.85f + 0.15f * std::sin(s->elapsed * 11.0f + static_cast<float>(i) * 1.9f);
        emit_quad(ctx, bp.x, bp.y, 0.95f, 0.95f, 0.0f, 0.22f, 0.20f, 0.24f, 1.0f, 0.0f);
        emit_quad(ctx, bp.x, bp.y + 0.06f, 0.62f * flicker, 0.72f * flicker,
                  std::sin(s->elapsed * 7.0f + static_cast<float>(i)) * 0.16f,
                  1.0f, 0.42f, 0.08f, 0.95f, 1.35f);
        emit_quad(ctx, bp.x, bp.y + 0.10f, 0.34f * flicker, 0.40f * flicker,
                  0.0f, 1.0f, 0.88f, 0.35f, 1.0f, 1.85f);
    }

    // 4. Relics (glowing gold & emerald)
    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        const Relic& r = s->relics[i];
        if (!r.active) continue;
        const float by = r.y + std::sin(r.bob_phase) * 0.12f;
        if (r.kind == 0u) {
            emit_quad(ctx, r.x, by, 0.46f, 0.46f, r.bob_phase * 0.6f,
                      1.0f, 0.82f, 0.18f, 1.0f, 1.4f);
            emit_quad(ctx, r.x, by, 0.24f, 0.24f, 0.785f,
                      1.0f, 0.96f, 0.65f, 1.0f, 1.8f);
        } else {
            emit_quad(ctx, r.x, by, 0.48f, 0.56f, 0.785f,
                      0.15f, 0.98f, 0.55f, 1.0f, 1.5f);
            emit_quad(ctx, r.x, by, 0.22f, 0.22f, 0.0f,
                      0.78f, 1.0f, 0.88f, 1.0f, 1.9f);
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
        const float pulse = 1.0f + 0.08f * std::sin(s->elapsed * 5.0f);
        emit_quad(ctx, s->boss_x, s->boss_y, 2.5f * pulse, 2.5f * pulse, -s->elapsed * 0.9f,
                  0.88f, 0.12f, 0.78f, 0.25f, 1.2f);
        emit_quad(ctx, s->boss_x, s->boss_y - 0.1f, 1.65f, 2.05f, 0.0f,
                  hit ? 1.0f : 0.56f, hit ? 0.95f : 0.08f, hit ? 1.0f : 0.42f, 1.0f, hit ? 2.0f : 0.65f);
        emit_quad(ctx, s->boss_x, s->boss_y + 0.28f, 0.95f, 0.95f, 0.785f,
                  1.0f, 0.25f, 0.85f, 1.0f, 1.4f);
        emit_quad(ctx, s->boss_x - 0.24f, s->boss_y + 0.34f, 0.22f, 0.14f, 0.0f,
                  1.0f, 0.92f, 0.35f, 1.0f, 2.0f);
        emit_quad(ctx, s->boss_x + 0.24f, s->boss_y + 0.34f, 0.22f, 0.14f, 0.0f,
                  1.0f, 0.92f, 0.35f, 1.0f, 2.0f);

        for (uint32_t c = 0u; c < 4u; ++c) {
            const float ca = s->elapsed * 2.2f + static_cast<float>(c) * (kTwoPi * 0.25f);
            const float cx = s->boss_x + std::cos(ca) * 1.9f;
            const float cy = s->boss_y + std::sin(ca) * 1.55f;
            emit_quad(ctx, cx, cy, 0.42f, 0.62f, ca + 0.785f,
                      1.0f, 0.18f, 0.92f, 1.0f, 1.65f);
        }

        const float hp_frac = (s->boss_max_hp > 0.001f) ? clampf(s->boss_hp / s->boss_max_hp, 0.0f, 1.0f) : 0.0f;
        emit_quad(ctx, s->boss_x, s->boss_y + 1.55f, 2.4f, 0.24f, 0.0f,
                  0.12f, 0.06f, 0.14f, 0.95f, 0.0f);
        emit_quad(ctx, s->boss_x - 1.16f * (1.0f - hp_frac), s->boss_y + 1.55f,
                  2.32f * hp_frac, 0.16f, 0.0f,
                  1.0f, 0.18f, 0.52f, 1.0f, 1.3f);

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

    // 8. Projectiles
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        const PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;
        const float rot = std::atan2(b.vy, b.vx);
        emit_quad(ctx, b.x, b.y, 0.68f, 0.26f, rot, 0.18f, 0.96f, 1.0f, 1.0f, 2.0f);
        emit_quad(ctx, b.x, b.y, 0.34f, 0.14f, rot, 0.90f, 1.0f, 1.0f, 1.0f, 2.2f);
        emit_debug_box(ctx, b.x, b.y, kBoltRadius, kBoltRadius, 0.25f, 1.0f, 1.0f);
    }

    for (uint32_t i = 0u; i < kMaxBossOrbs; ++i) {
        const BossOrb& o = s->orbs[i];
        if (!o.active) continue;
        emit_quad(ctx, o.x, o.y, 0.56f, 0.56f, s->elapsed * 6.0f, 1.0f, 0.14f, 0.36f, 1.0f, 1.85f);
        emit_quad(ctx, o.x, o.y, 0.28f, 0.28f, 0.0f, 1.0f, 0.80f, 0.86f, 1.0f, 2.1f);
        emit_debug_box(ctx, o.x, o.y, kOrbRadius, kOrbRadius, 1.0f, 0.2f, 0.25f);
    }

    // 9. Particles (emissive sparks)
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        const Particle& p = s->particles[i];
        if (!p.active) continue;
        const float alpha = (p.max_life > 0.001f) ? clampf(p.life / p.max_life, 0.0f, 1.0f) : 0.0f;
        const float sz = p.size * (0.4f + 0.6f * alpha);
        emit_quad(ctx, p.x, p.y, sz, sz, s->elapsed * 8.0f + static_cast<float>(i),
                  p.r, p.g, p.b, alpha, 1.6f * alpha);
    }
}

int nc_tick_particles(GeaiHostContext* ctx) {
    NeonCryptState* s = ensure_state(ctx);
    if (!s) return -1;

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

    nc_render_arena_and_entities(s, ctx);
    return 0;
}

} // namespace neon_crypt
