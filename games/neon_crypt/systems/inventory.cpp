// ============================================================================
// Neon Crypt — System: inventory (phase: post_physics)
// Owned by: agent-inventory
// Reads:  transform, collider, tag, inventory
// Writes: inventory
// ============================================================================

#include "../neon_crypt_state.hpp"

namespace neon_crypt {

int nc_tick_inventory(GeaiHostContext* ctx) {
    NeonCryptState* s = ensure_state(ctx);
    if (!s) return -1;

    const float dt = nc_dt(ctx);

    for (uint32_t i = 0u; i < kMaxRelics; ++i) {
        Relic& r = s->relics[i];
        if (!r.active) continue;

        r.bob_phase += dt * 3.8f;
        r.life -= dt;
        if (r.life <= 0.0f) {
            r.active = 0u;
            continue;
        }

        if (s->game_over != 0u) continue;

        // Soft magnetic pull when player approaches
        const float dx = s->player_x - r.x;
        const float dy = s->player_y - r.y;
        const float d = vec_len(dx, dy);
        if (d > 0.01f && d < 2.6f) {
            const float pull = (2.6f - d) * 3.4f * dt;
            r.x += (dx / d) * pull;
            r.y += (dy / d) * pull;
        }

        if (circles_overlap(s->player_x, s->player_y, kPlayerRadius + 0.35f, r.x, r.y, kRelicRadius)) {
            r.active = 0u;
            if (r.kind == 0u) {
                s->gold += 1u;
                s->score += 75u;
                emit_sfx_spatial(ctx, GEAI_SFX_PICKUP, r.x, r.y,
                                 0.55f, 1.05f + rng_range(s, -0.05f, 0.12f));
                spawn_particle_burst(s, r.x, r.y, 10u, 1.4f, 4.5f, 0.13f,
                                     1.0f, 0.85f, 0.22f, 0.18f, 0.38f);
            } else {
                s->gold += 2u;
                s->score += 150u;
                s->player_hp = clampf(s->player_hp + 15.0f, 0.0f, s->player_max_hp);
                emit_sfx_spatial(ctx, GEAI_SFX_PICKUP, r.x, r.y, 0.65f, 1.24f);
                spawn_particle_burst(s, r.x, r.y, 12u, 1.4f, 4.8f, 0.14f,
                                     0.22f, 1.0f, 0.58f, 0.2f, 0.42f);
            }

            // Automatic upgrade every 5 gold
            const uint32_t new_level = 1u + (s->gold / kGoldPerUpgrade);
            if (new_level > s->upgrade_level) {
                s->upgrade_level = new_level;
                s->levelup_banner_timer = 2.2f;
                s->player_hp = clampf(s->player_hp + 20.0f, 0.0f, s->player_max_hp);
                const float pitch = 1.0f + clampf(static_cast<float>(new_level - 1u) * 0.05f, 0.0f, 0.35f);
                emit_sfx_spatial(ctx, GEAI_SFX_LEVEL_UP, s->player_x, s->player_y, 0.90f, pitch);
                spawn_particle_burst(s, s->player_x, s->player_y, 20u, 2.2f, 7.2f, 0.17f,
                                     1.0f, 0.88f, 0.28f, 0.3f, 0.65f);
            }
        }
    }

    return 0;
}

} // namespace neon_crypt
