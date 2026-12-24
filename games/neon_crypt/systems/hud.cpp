// ============================================================================
// Neon Crypt — System: hud (phase: ui)
// Owned by: agent-hud
// Reads:  health, inventory, ai, ui, camera
// Writes: ui
// ============================================================================

#include "../neon_crypt_state.hpp"

namespace neon_crypt {

int nc_tick_hud(GeaiHostContext* ctx) {
    NeonCryptState* s = ensure_state(ctx);
    if (!s) return -1;

    // Lock top HUD strip to the camera so bars never drift over screen-space text
    const float hud_cx = s->cam_x;
    const float hud_y  = s->cam_y + 7.65f;
    const float bar_y  = s->cam_y + 7.25f;

    // 1. World-space glowing bars & top HUD backdrop
    emit_quad(ctx, hud_cx, hud_y + 0.35f, 34.0f, 2.25f, 0.0f, 0.03f, 0.035f, 0.06f, 0.94f, 0.0f);

    // Player HP bar (left side)
    const float p_frac = (s->player_max_hp > 0.001f) ? clampf(s->player_hp / s->player_max_hp, 0.0f, 1.0f) : 0.0f;
    constexpr float kBarW = 8.4f;
    const float p_left = hud_cx - 14.6f;
    emit_quad(ctx, p_left + kBarW * 0.5f, bar_y, kBarW, 0.40f, 0.0f, 0.12f, 0.14f, 0.18f, 1.0f, 0.0f);
    if (p_frac > 0.001f) {
        emit_quad(ctx, p_left + (kBarW - 0.14f) * p_frac * 0.5f + 0.07f, bar_y,
                  (kBarW - 0.14f) * p_frac, 0.28f, 0.0f,
                  0.12f, 0.95f, 0.98f, 1.0f, 1.25f);
    }

    // Boss HP bar (right side)
    const float b_frac = (s->boss_max_hp > 0.001f) ? clampf(s->boss_hp / s->boss_max_hp, 0.0f, 1.0f) : 0.0f;
    const float b_right = hud_cx + 14.6f;
    emit_quad(ctx, b_right - kBarW * 0.5f, bar_y, kBarW, 0.40f, 0.0f, 0.16f, 0.08f, 0.14f, 1.0f, 0.0f);
    if (b_frac > 0.001f) {
        emit_quad(ctx, b_right - (kBarW - 0.14f) * b_frac * 0.5f - 0.07f, bar_y,
                  (kBarW - 0.14f) * b_frac, 0.28f, 0.0f,
                  0.98f, 0.16f, 0.58f, 1.0f, 1.35f);
    }

    // Center Upgrade progress pips (gold toward next level)
    const uint32_t pips = s->gold % kGoldPerUpgrade;
    for (uint32_t i = 0u; i < kGoldPerUpgrade; ++i) {
        const float px = hud_cx - 1.0f + static_cast<float>(i) * 0.5f;
        const bool lit = (i < pips);
        if (lit) {
            emit_quad(ctx, px, bar_y, 0.34f, 0.34f, 0.785f,
                      1.0f, 0.85f, 0.18f, 1.0f, 1.5f);
        } else {
            emit_quad(ctx, px, bar_y, 0.28f, 0.28f, 0.785f,
                      0.18f, 0.18f, 0.24f, 0.85f, 0.0f);
        }
    }

    // 2. Crisp GPU Bitmap Text Overlay (virtual pixel space [0..640] x [0..360])
    char buf[96];
    size_t pos = 0u;

    // Top-left: "HP: 100"
    pos = 0u;
    fmt_append_str(buf, sizeof(buf), &pos, "HP: ");
    fmt_append_u32(buf, sizeof(buf), &pos, static_cast<uint32_t>(clampf(s->player_hp, 0.0f, 9999.0f) + 0.5f));
    emit_text(ctx, 18.0f, 10.0f, 1.0f, 0.32f, 0.98f, 1.0f, 1.0f, buf);

    // Top-left-mid: "GOLD: 12  LV: 2"
    pos = 0u;
    fmt_append_str(buf, sizeof(buf), &pos, "GOLD: ");
    fmt_append_u32(buf, sizeof(buf), &pos, s->gold);
    fmt_append_str(buf, sizeof(buf), &pos, "  LV: ");
    fmt_append_u32(buf, sizeof(buf), &pos, s->upgrade_level);
    emit_text(ctx, 118.0f, 10.0f, 1.0f, 1.0f, 0.86f, 0.26f, 1.0f, buf);

    // Top-center: "SCORE: 1450"
    pos = 0u;
    fmt_append_str(buf, sizeof(buf), &pos, "SCORE: ");
    fmt_append_u32(buf, sizeof(buf), &pos, s->score);
    emit_text(ctx, 272.0f, 10.0f, 1.0f, 0.96f, 0.96f, 1.0f, 1.0f, buf);

    // Top-right: "WAVE 1  BOSS: 85%"
    const uint32_t boss_pct = static_cast<uint32_t>(b_frac * 100.0f + 0.5f);
    pos = 0u;
    fmt_append_str(buf, sizeof(buf), &pos, "WAVE ");
    fmt_append_u32(buf, sizeof(buf), &pos, s->wave);
    fmt_append_str(buf, sizeof(buf), &pos, "  BOSS: ");
    fmt_append_u32(buf, sizeof(buf), &pos, boss_pct);
    fmt_append_str(buf, sizeof(buf), &pos, "%");
    emit_text(ctx, 444.0f, 10.0f, 1.0f, 1.0f, 0.34f, 0.72f, 1.0f, buf);

    // Wave / Boss Phase Banner
    if (s->game_over == 0u && s->boss_banner_timer > 0.0f) {
        pos = 0u;
        fmt_append_str(buf, sizeof(buf), &pos, "WAVE ");
        fmt_append_u32(buf, sizeof(buf), &pos, s->wave);
        fmt_append_str(buf, sizeof(buf), &pos, " - NECROMANCER");
        const float alpha = clampf(s->boss_banner_timer, 0.0f, 1.0f);
        emit_text(ctx, 212.0f, 44.0f, 1.5f, 1.0f, 0.28f, 0.78f, alpha, buf);
    }

    // Upgrade Banner
    if (s->game_over == 0u && s->levelup_banner_timer > 0.0f) {
        pos = 0u;
        fmt_append_str(buf, sizeof(buf), &pos, "LEVEL UP! LV ");
        fmt_append_u32(buf, sizeof(buf), &pos, s->upgrade_level);
        const float alpha = clampf(s->levelup_banner_timer, 0.0f, 1.0f);
        emit_text(ctx, 232.0f, 68.0f, 1.25f, 1.0f, 0.88f, 0.24f, alpha, buf);
    }

    // Game Over Overlay
    if (s->game_over != 0u) {
        emit_quad(ctx, 0.0f, 0.0f, 34.0f, 20.0f, 0.0f, 0.04f, 0.01f, 0.02f, 0.52f, 0.0f);
        emit_text(ctx, 184.0f, 150.0f, 2.0f, 1.0f, 0.22f, 0.34f, 1.0f, "GAME OVER");
        emit_text(ctx, 118.0f, 194.0f, 1.0f, 1.0f, 0.90f, 0.42f, 1.0f,
                  "GAME OVER - PRESS ACTION TO RESTART");
    }

    return 0;
}

} // namespace neon_crypt
