#include "../aegis_bastion_state.hpp"

#include <cstdio>

namespace aegis_bastion {

static void draw_rect(GeaiHostContext* ctx, float x, float y, float w, float h,
                      float r, float g, float b, float a) noexcept {
    if (w <= 0.0f || h <= 0.0f) return;
    if (GEAI_HOST_HAS(ctx, emit_ui_rect) && ctx->emit_ui_rect != nullptr) {
        ctx->emit_ui_rect(ctx->render_user, x, y, w, h, r, g, b, a);
    }
}

static void draw_text(GeaiHostContext* ctx, float x, float y, float scale,
                      float r, float g, float b, const char* text) noexcept {
    if (ctx->emit_text != nullptr) {
        GeaiDrawText t{};
        t.x = x; t.y = y; t.scale = scale;
        t.r = r; t.g = g; t.b = b; t.a = 1.0f;
        t.text = text;
        ctx->emit_text(ctx->render_user, &t);
    }
}

int ab_tick_tactical_hud(GeaiHostContext* ctx) {
    AegisState* st = get_state(ctx);
    if (st == nullptr) return 1;

    // 1. Subtle red vignette flash on player damage
    if (st->damage_flash > 0.01f) {
        draw_rect(ctx, 0.0f, 0.0f, 640.0f, 360.0f, 0.95f, 0.12f, 0.12f, st->damage_flash * 0.22f);
    }

    // 2. Top-left Mission / Wave / Score panel
    draw_rect(ctx, 12.0f, 10.0f, 186.0f, 44.0f, 0.05f, 0.08f, 0.12f, 0.72f);
    draw_rect(ctx, 12.0f, 10.0f, 3.0f, 44.0f, 0.20f, 0.88f, 1.0f, 0.95f);

    char buf[96]{};
    std::snprintf(buf, sizeof(buf), "AEGIS BASTION  W%u", st->wave);
    draw_text(ctx, 21.0f, 15.0f, 0.95f, 0.28f, 0.92f, 1.0f, buf);

    std::snprintf(buf, sizeof(buf), "SCORE %u  KILLS %u", st->score, st->kills);
    draw_text(ctx, 21.0f, 33.0f, 0.85f, 0.92f, 0.94f, 0.98f, buf);

    if (st->combo > 1u) {
        std::snprintf(buf, sizeof(buf), "x%u COMBO", st->combo);
        draw_text(ctx, 210.0f, 16.0f, 1.05f, 1.0f, 0.78f, 0.20f, buf);
    }

    // 3. Bottom-left Health, Shield & Weapon Heat bars
    draw_rect(ctx, 12.0f, 304.0f, 178.0f, 44.0f, 0.05f, 0.08f, 0.12f, 0.74f);
    const float hp_pct = clampf(st->player_hp / st->player_max_hp, 0.0f, 1.0f);
    const float sh_pct = clampf(st->player_shield / st->player_max_shield, 0.0f, 1.0f);
    const float heat_pct = clampf(st->weapon_heat, 0.0f, 1.0f);

    draw_rect(ctx, 20.0f, 312.0f, 162.0f, 8.0f, 0.15f, 0.18f, 0.22f, 0.9f);
    draw_rect(ctx, 20.0f, 312.0f, 162.0f * hp_pct, 8.0f, 0.24f, 0.88f, 0.44f, 0.95f);

    draw_rect(ctx, 20.0f, 323.0f, 162.0f, 6.0f, 0.15f, 0.18f, 0.22f, 0.9f);
    draw_rect(ctx, 20.0f, 323.0f, 162.0f * sh_pct, 6.0f, 0.22f, 0.78f, 1.0f, 0.95f);

    draw_rect(ctx, 20.0f, 333.0f, 162.0f, 5.0f, 0.15f, 0.18f, 0.22f, 0.9f);
    draw_rect(ctx, 20.0f, 333.0f, 162.0f * heat_pct, 5.0f,
              st->overheated ? 1.0f : 1.0f,
              st->overheated ? 0.15f : 0.68f,
              0.15f, 0.95f);

    // 4. Center tactical crosshair
    draw_rect(ctx, 313.0f, 179.0f, 5.0f, 2.0f, 0.35f, 0.95f, 1.0f, 0.85f);
    draw_rect(ctx, 322.0f, 179.0f, 5.0f, 2.0f, 0.35f, 0.95f, 1.0f, 0.85f);
    draw_rect(ctx, 319.0f, 173.0f, 2.0f, 5.0f, 0.35f, 0.95f, 1.0f, 0.85f);
    draw_rect(ctx, 319.0f, 182.0f, 2.0f, 5.0f, 0.35f, 0.95f, 1.0f, 0.85f);

    // 5. Top-right live 2D Tactical Radar Minimap
    const float rx = 548.0f;
    const float ry = 10.0f;
    const float rsize = 80.0f;
    const float rcx = rx + rsize * 0.5f;
    const float rcy = ry + rsize * 0.5f;
    const float scale = (rsize * 0.44f) / kArenaHalf;

    draw_rect(ctx, rx, ry, rsize, rsize, 0.04f, 0.08f, 0.12f, 0.78f);
    draw_rect(ctx, rx, ry, rsize, 2.0f, 0.20f, 0.82f, 1.0f, 0.85f);
    draw_rect(ctx, rx, ry + rsize - 2.0f, rsize, 2.0f, 0.20f, 0.82f, 1.0f, 0.85f);

    // Radar cross lines
    if (GEAI_HOST_HAS(ctx, emit_line_2d) && ctx->emit_line_2d != nullptr) {
        ctx->emit_line_2d(ctx->render_user, rx + 4.0f, rcy, rx + rsize - 4.0f, rcy, 0.18f, 0.42f, 0.52f);
        ctx->emit_line_2d(ctx->render_user, rcx, ry + 4.0f, rcx, ry + rsize - 4.0f, 0.18f, 0.42f, 0.52f);
    }

    // Center core dot
    draw_rect(ctx, rcx - 2.0f, rcy - 2.0f, 4.0f, 4.0f, 0.22f, 0.92f, 1.0f, 0.9f);

    // Enemy blips
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        const Enemy& e = st->enemies[i];
        if (!e.active) continue;
        const float bx = rcx + e.x * scale;
        const float by = rcy + e.z * scale;
        if (e.archetype == kArchetypeHeavy) {
            draw_rect(ctx, bx - 2.5f, by - 2.5f, 5.0f, 5.0f, 1.0f, 0.20f, 0.20f, 0.95f);
        } else {
            draw_rect(ctx, bx - 1.8f, by - 1.8f, 3.6f, 3.6f, 1.0f, 0.65f, 0.18f, 0.95f);
        }
    }

    // Player blip
    draw_rect(ctx, rcx + st->px * scale - 2.2f, rcy + st->pz * scale - 2.2f, 4.4f, 4.4f,
              0.25f, 1.0f, 0.50f, 1.0f);

    // 6. Subtle bottom-right controls/telemetry line
    std::snprintf(buf, sizeof(buf), "ENEMIES %u  EV %u", st->active_enemies, st->events_consumed_total);
    draw_text(ctx, 488.0f, 336.0f, 0.78f, 0.76f, 0.86f, 0.94f, buf);

    return 0;
}

} // namespace aegis_bastion
