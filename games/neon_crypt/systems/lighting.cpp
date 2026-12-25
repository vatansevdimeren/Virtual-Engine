// ============================================================================
// Neon Crypt — System: lighting (phase: render)
// Owned by: agent-lighting (also owns games/neon_crypt/shaders/neon_crypt.hlsl)
// Reads:  transform, light, particles, camera
// Writes: light
// ============================================================================

#include "../neon_crypt_state.hpp"

namespace neon_crypt {

int nc_tick_lighting(GeaiHostContext* ctx) {
    NeonCryptState* s = ensure_state(ctx);
    if (!s) return -1;

    // 1. Dynamic Camera (subtle player follow + crisp decaying screen shake)
    const float target_cx = clampf(s->player_x * 0.08f, -1.2f, 1.2f);
    const float target_cy = clampf(s->player_y * 0.06f, -0.7f, 0.7f);
    s->cam_x += (target_cx - s->cam_x) * 0.14f;
    s->cam_y += (target_cy - s->cam_y) * 0.14f;

    const GeaiArtStyle* st = ctx->art_style;
    const float shake_scale = st ? st->screen_shake_scale : 1.0f;
    const float shake_amp = s->cam_shake * s->cam_shake * 0.65f * shake_scale;
    const float shake_x = std::sin(s->elapsed * 67.0f) * shake_amp;
    const float shake_y = std::cos(s->elapsed * 83.0f) * shake_amp;
    const float base_ambient = st ? st->ambient : 0.22f;
    const float ambient = (s->game_over != 0u) ? (base_ambient * 0.55f) : base_ambient;

    set_camera_2d(ctx, s->cam_x + shake_x, s->cam_y + shake_y,
                  kWorldHalfW * 2.0f, kWorldHalfH * 2.0f, ambient);

    // Emit 2D shadow occluders for the 4 crypt pillars (DX11 real-time 2D shadow casting)
    if (ctx->emit_occluder_2d) {
        for (uint32_t i = 0u; i < kPillarCount; ++i) {
            const float px = kPillarPositions[i].x;
            const float py = kPillarPositions[i].y;
            ctx->emit_occluder_2d(ctx->render_user,
                                  px - kPillarHalfW, py - kPillarHalfH,
                                  px + kPillarHalfW, py + kPillarHalfH);
        }
    }

    const float p_r = st ? st->primary_r : 0.25f;
    const float p_g = st ? st->primary_g : 0.92f;
    const float p_b = st ? st->primary_b : 1.00f;
    const float a_r = st ? st->accent_r  : 1.00f;
    const float a_g = st ? st->accent_g  : 0.52f;
    const float a_b = st ? st->accent_b  : 0.14f;
    const float d_r = st ? st->danger_r  : 1.00f;
    const float d_g = st ? st->danger_g  : 0.16f;
    const float d_b = st ? st->danger_b  : 0.62f;

    // 2. Prioritized Point Lights (STRICT cap <= 64)
    uint32_t lights_emitted = 0u;

    // Priority 1: 4 Corner warm-orange fire braziers (always kept)
    for (uint32_t i = 0u; i < kBrazierCount && lights_emitted < kMaxGpuLights; ++i) {
        const Vec2& bp = kBrazierPositions[i];
        const float flicker = 0.86f + 0.14f * std::sin(s->elapsed * 12.3f + static_cast<float>(i) * 2.1f);
        emit_light(ctx, bp.x, bp.y, 8.8f * flicker, 1.55f * flicker, a_r, a_g, a_b);
        ++lights_emitted;
    }

    // Priority 2: Player torch light (tinted by user style primary)
    if (lights_emitted < kMaxGpuLights && s->game_over == 0u) {
        emit_light(ctx, s->player_x, s->player_y, 7.8f, 1.90f, p_r, p_g, p_b);
        ++lights_emitted;
    }

    // Priority 3: Necromancer Boss pulsing aura (tinted by user style danger)
    if (lights_emitted < kMaxGpuLights) {
        const bool enraged = (s->boss_phase >= 3u);
        const float boss_pulse = 0.9f + (enraged ? 0.22f : 0.15f) * std::sin(s->elapsed * (enraged ? 7.5f : 4.5f));
        emit_light(ctx, s->boss_x, s->boss_y,
                   (enraged ? 11.2f : 9.2f) * boss_pulse,
                   (enraged ? 2.35f : 1.95f) * boss_pulse,
                   d_r, enraged ? d_g * 0.75f : d_g, d_b);
        ++lights_emitted;
    }

    // Priority 3b: Boss Phase 3 Crimson Arcane Beam dynamic lights
    if ((s->boss_beam_active > 0.0f || s->boss_beam_telegraph > 0.0f) && lights_emitted < kMaxGpuLights) {
        const float bdx = std::cos(s->boss_beam_angle);
        const float bdy = std::sin(s->boss_beam_angle);
        const float beam_len = compute_beam_length(s->boss_x, s->boss_y, bdx, bdy, 32.0f);
        const bool firing = (s->boss_beam_active > 0.0f);
        const float beam_rad = firing ? 6.8f : 3.6f;
        const float beam_int = firing ? 2.15f : 0.85f;
        for (uint32_t bi = 1u; bi <= 4u && lights_emitted < kMaxGpuLights; ++bi) {
            const float dist = beam_len * (static_cast<float>(bi) / 4.0f);
            emit_light(ctx, s->boss_x + bdx * dist, s->boss_y + bdy * dist,
                       beam_rad, beam_int, 1.0f, 0.14f, 0.36f);
            ++lights_emitted;
        }
    }

    // Priority 4: Active cyan plasma bolts (up to 24 newest/active)
    uint32_t bolt_lights = 0u;
    for (uint32_t i = 0u; i < kMaxPlayerBolts && bolt_lights < 24u && lights_emitted < kMaxGpuLights; ++i) {
        const PlayerBolt& b = s->bolts[i];
        if (!b.active) continue;
        emit_light(ctx, b.x, b.y, 3.2f, 1.05f, 0.2f, 0.95f, 1.0f);
        ++bolt_lights;
        ++lights_emitted;
    }

    // Priority 5: Active relics (up to 16)
    uint32_t relic_lights = 0u;
    for (uint32_t i = 0u; i < kMaxRelics && relic_lights < 16u && lights_emitted < kMaxGpuLights; ++i) {
        const Relic& r = s->relics[i];
        if (!r.active) continue;
        if (r.kind == 0u) {
            emit_light(ctx, r.x, r.y, 2.8f, 0.75f, 1.0f, 0.82f, 0.2f);
        } else {
            emit_light(ctx, r.x, r.y, 3.0f, 0.85f, 0.18f, 1.0f, 0.55f);
        }
        ++relic_lights;
        ++lights_emitted;
    }

    // Priority 6: Closest boss crimson orbs filling remaining budget up to 64
    for (uint32_t i = 0u; i < kMaxBossOrbs && lights_emitted < kMaxGpuLights; ++i) {
        const BossOrb& o = s->orbs[i];
        if (!o.active) continue;
        emit_light(ctx, o.x, o.y, 2.6f, 0.8f, 1.0f, 0.18f, 0.38f);
        ++lights_emitted;
    }

    return 0;
}

} // namespace neon_crypt
