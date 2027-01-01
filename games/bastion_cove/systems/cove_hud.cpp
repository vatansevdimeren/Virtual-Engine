// ============================================================================
// Bastion Cove 3D — End-User Maritime HUD & UI System (ABI v5.1)
// Virtual coordinates: [0..640] x [0..360]
// ============================================================================

#include "../bastion_cove_state.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace bastion_cove {
namespace {

constexpr uint32_t GEAI_TEXT_EFFECT_NONE = 0u;
constexpr uint32_t GEAI_TEXT_EFFECT_SHADOW = 1u;
constexpr uint32_t GEAI_TEXT_EFFECT_OUTLINE = 2u;

constexpr float kVirtualW = 640.0f;
constexpr float kVirtualH = 360.0f;

// Reference cooldown windows for dock readiness bars (seconds)
constexpr float kCannonCdRef = kCannonCooldown;
constexpr float kMortarCdRef = kMortarCooldown;
constexpr float kDashActiveRef = 0.25f;

// Consistent maritime palette
constexpr float kWoodDarkR = 0.18f, kWoodDarkG = 0.10f, kWoodDarkB = 0.05f;
constexpr float kWoodMidR  = 0.42f, kWoodMidG  = 0.26f, kWoodMidB  = 0.13f;
constexpr float kWoodHiR   = 0.54f, kWoodHiG   = 0.36f, kWoodHiB   = 0.18f;
constexpr float kBrassR    = 0.90f, kBrassG    = 0.72f, kBrassB    = 0.24f;
constexpr float kParchR    = 0.94f, kParchG    = 0.87f, kParchB    = 0.71f;
constexpr float kInkR      = 0.12f, kInkG      = 0.06f, kInkB      = 0.03f;
constexpr float kCreamR    = 1.00f, kCreamG    = 0.95f, kCreamB    = 0.81f;

inline bool finite_f(float v) noexcept {
    return std::isfinite(v) != 0;
}

inline float minf(float a, float b) noexcept {
    return (a < b) ? a : b;
}

inline float maxf(float a, float b) noexcept {
    return (a > b) ? a : b;
}

inline uint32_t max_u32(uint32_t a, uint32_t b) noexcept {
    return (a > b) ? a : b;
}

inline uint32_t clamp_u32(uint32_t v, uint32_t lo, uint32_t hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float safe_ratio(float value, float max_value) noexcept {
    if (!finite_f(value) || !finite_f(max_value) || max_value <= 0.001f) {
        return 0.0f;
    }
    return clampf(value / max_value, 0.0f, 1.0f);
}

inline float center_text_y(float top_y, float box_h, float text_h) noexcept {
    // FontAtlas line height includes ~20% trailing leading below glyphs.
    return top_y + (box_h - text_h * 0.80f) * 0.5f;
}

inline void ui_rect(GeaiHostContext* ctx,
                    float x, float y, float w, float h,
                    float r, float g, float b, float a) noexcept {
    if (!ctx || !ctx->emit_ui_rect) return;
    if (!finite_f(x) || !finite_f(y) || !finite_f(w) || !finite_f(h) ||
        !finite_f(r) || !finite_f(g) || !finite_f(b) || !finite_f(a)) {
        return;
    }
    if (w <= 0.0f || h <= 0.0f || a <= 0.001f) return;
    ctx->emit_ui_rect(ctx->render_user, x, y, w, h,
                      clampf(r, 0.0f, 1.0f), clampf(g, 0.0f, 1.0f),
                      clampf(b, 0.0f, 1.0f), clampf(a, 0.0f, 1.0f));
}

inline void ui_image(GeaiHostContext* ctx,
                     float x, float y, float w, float h,
                     uint32_t tex_id,
                     float u0, float v0, float u1, float v1,
                     float r, float g, float b, float a) noexcept {
    if (!ctx || tex_id == 0u) return;
    if (!GEAI_HOST_HAS(ctx, emit_ui_image) || !ctx->emit_ui_image) return;
    if (!finite_f(x) || !finite_f(y) || !finite_f(w) || !finite_f(h) ||
        !finite_f(u0) || !finite_f(v0) || !finite_f(u1) || !finite_f(v1) ||
        !finite_f(r) || !finite_f(g) || !finite_f(b) || !finite_f(a)) {
        return;
    }
    if (w <= 0.0f || h <= 0.0f || a <= 0.001f) return;
    ctx->emit_ui_image(ctx->render_user, x, y, w, h, tex_id,
                       u0, v0, u1, v1,
                       clampf(r, 0.0f, 1.0f), clampf(g, 0.0f, 1.0f),
                       clampf(b, 0.0f, 1.0f), clampf(a, 0.0f, 1.0f));
}

inline void measure_text_safe(GeaiHostContext* ctx,
                              const char* text,
                              float scale,
                              float& out_w,
                              float& out_h) noexcept {
    out_w = 0.0f;
    out_h = 0.0f;
    if (!text || text[0] == '\0' || !finite_f(scale) || scale <= 0.0f) return;

    if (ctx && GEAI_HOST_HAS(ctx, measure_text) && ctx->measure_text) {
        float w = 0.0f;
        float h = 0.0f;
        ctx->measure_text(ctx->render_user, text, scale, &w, &h);
        if (finite_f(w) && finite_f(h) && w > 0.0f && h > 0.0f) {
            out_w = w;
            out_h = h;
            return;
        }
    }

    // Approximate fallback counting UTF-8 leading bytes (non-continuation).
    uint32_t glyphs = 0u;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(text); *p != 0u; ++p) {
        if ((*p & 0xC0u) != 0x80u) {
            ++glyphs;
        }
    }
    out_w = static_cast<float>(glyphs) * 6.0f * scale;
    out_h = 10.0f * scale;
}

inline void draw_text_ex(GeaiHostContext* ctx,
                         float x, float y, float scale,
                         float r, float g, float b, float a,
                         const char* text,
                         uint32_t align,
                         uint32_t effect,
                         float er, float eg, float eb, float ea,
                         float effect_offset) noexcept {
    if (!ctx || !text || text[0] == '\0') return;
    if (!finite_f(x) || !finite_f(y) || !finite_f(scale) || scale <= 0.0f ||
        !finite_f(r) || !finite_f(g) || !finite_f(b) || !finite_f(a) || a <= 0.001f) {
        return;
    }

    if (GEAI_HOST_HAS(ctx, emit_text_ex) && ctx->emit_text_ex) {
        GeaiTextStyle ts{};
        ts.x = x;
        ts.y = y;
        ts.scale = scale;
        ts.r = clampf(r, 0.0f, 1.0f);
        ts.g = clampf(g, 0.0f, 1.0f);
        ts.b = clampf(b, 0.0f, 1.0f);
        ts.a = clampf(a, 0.0f, 1.0f);
        ts.align = align;
        const float off = maxf(effect_offset, 0.5f);
        if (effect == GEAI_TEXT_EFFECT_OUTLINE) {
            ts.outline_thickness = off;
            ts.outline_r = clampf(er, 0.0f, 1.0f);
            ts.outline_g = clampf(eg, 0.0f, 1.0f);
            ts.outline_b = clampf(eb, 0.0f, 1.0f);
            ts.outline_a = clampf(ea, 0.0f, 1.0f);
        } else if (effect == GEAI_TEXT_EFFECT_SHADOW) {
            ts.shadow_dx = off;
            ts.shadow_dy = off;
            ts.shadow_r = clampf(er, 0.0f, 1.0f);
            ts.shadow_g = clampf(eg, 0.0f, 1.0f);
            ts.shadow_b = clampf(eb, 0.0f, 1.0f);
            ts.shadow_a = clampf(ea, 0.0f, 1.0f);
        }
        ctx->emit_text_ex(ctx->render_user, &ts, text);
        return;
    }

    if (!ctx->emit_text) return;
    float draw_x = x;
    if (align != GEAI_TEXT_ALIGN_LEFT) {
        float tw = 0.0f, th = 0.0f;
        measure_text_safe(ctx, text, scale, tw, th);
        if (align == GEAI_TEXT_ALIGN_CENTER) draw_x -= tw * 0.5f;
        else if (align == GEAI_TEXT_ALIGN_RIGHT) draw_x -= tw;
    }
    const float off = maxf(effect_offset, 0.75f);
    if (effect == GEAI_TEXT_EFFECT_SHADOW) {
        GeaiDrawText sh{draw_x + off, y + off, scale, er, eg, eb, ea, text};
        ctx->emit_text(ctx->render_user, &sh);
    } else if (effect == GEAI_TEXT_EFFECT_OUTLINE) {
        const float dx[4] = {-off, off, 0.0f, 0.0f};
        const float dy[4] = {0.0f, 0.0f, -off, off};
        for (uint32_t i = 0u; i < 4u; ++i) {
            GeaiDrawText ot{draw_x + dx[i], y + dy[i], scale, er, eg, eb, ea, text};
            ctx->emit_text(ctx->render_user, &ot);
        }
    }
    GeaiDrawText td{draw_x, y, scale, r, g, b, a, text};
    ctx->emit_text(ctx->render_user, &td);
}

inline void draw_bevel_frame(GeaiHostContext* ctx,
                             float x, float y, float w, float h,
                             float fill_r, float fill_g, float fill_b, float fill_a,
                             float rim_r, float rim_g, float rim_b, float rim_a) noexcept {
    if (w <= 0.0f || h <= 0.0f) return;
    ui_rect(ctx, x, y, w, h, kWoodDarkR, kWoodDarkG, kWoodDarkB, 0.90f);
    if (w > 2.0f && h > 2.0f) {
        ui_rect(ctx, x + 1.0f, y + 1.0f, w - 2.0f, 1.0f, kWoodHiR, kWoodHiG, kWoodHiB, rim_a);
        ui_rect(ctx, x + 1.0f, y + h - 2.0f, w - 2.0f, 1.0f, 0.10f, 0.05f, 0.02f, 0.92f);
        ui_rect(ctx, x + 1.0f, y + 1.0f, 1.0f, h - 2.0f, rim_r, rim_g, rim_b, rim_a * 0.85f);
        ui_rect(ctx, x + w - 2.0f, y + 1.0f, 1.0f, h - 2.0f, 0.12f, 0.06f, 0.03f, 0.88f);
    }
    if (w > 4.0f && h > 4.0f) {
        ui_rect(ctx, x + 2.0f, y + 2.0f, w - 4.0f, h - 4.0f, fill_r, fill_g, fill_b, fill_a);
    }
}

inline void draw_parchment_plaque(GeaiHostContext* ctx,
                                  uint32_t tex_parchment,
                                  float x, float y, float w, float h,
                                  float alpha) noexcept {
    if (w <= 0.0f || h <= 0.0f) return;
    draw_bevel_frame(ctx, x, y, w, h,
                     kParchR, kParchG, kParchB, alpha * 0.96f,
                     kWoodMidR, kWoodMidG, kWoodMidB, alpha);
    const float iw = w - 4.0f;
    const float ih = h - 4.0f;
    if (iw > 0.0f && ih > 0.0f && tex_parchment != 0u &&
        GEAI_HOST_HAS(ctx, emit_ui_image) && ctx->emit_ui_image) {
        ui_image(ctx, x + 2.0f, y + 2.0f, iw, ih,
                 tex_parchment, 0.0f, 0.0f, 1.0f, 1.0f,
                 1.0f, 0.96f, 0.88f, alpha);
    }
}

inline void draw_icon_fallback(GeaiHostContext* ctx,
                               float x, float y, float s,
                               uint32_t kind) noexcept {
    if (s <= 2.0f) return;
    switch (kind) {
    case 0u: // Heart
        ui_rect(ctx, x + s * 0.12f, y + s * 0.18f, s * 0.34f, s * 0.34f, 0.92f, 0.18f, 0.16f, 0.96f);
        ui_rect(ctx, x + s * 0.54f, y + s * 0.18f, s * 0.34f, s * 0.34f, 0.92f, 0.18f, 0.16f, 0.96f);
        ui_rect(ctx, x + s * 0.18f, y + s * 0.42f, s * 0.64f, s * 0.28f, 0.86f, 0.14f, 0.14f, 0.96f);
        ui_rect(ctx, x + s * 0.34f, y + s * 0.68f, s * 0.32f, s * 0.20f, 0.78f, 0.12f, 0.12f, 0.96f);
        break;
    case 1u: // Lighthouse
        ui_rect(ctx, x + s * 0.28f, y + s * 0.30f, s * 0.44f, s * 0.62f, 0.94f, 0.91f, 0.84f, 0.96f);
        ui_rect(ctx, x + s * 0.30f, y + s * 0.54f, s * 0.40f, s * 0.16f, 0.82f, 0.22f, 0.16f, 0.96f);
        ui_rect(ctx, x + s * 0.26f, y + s * 0.14f, s * 0.48f, s * 0.18f, 0.98f, 0.82f, 0.24f, 0.98f);
        ui_rect(ctx, x + s * 0.20f, y + s * 0.06f, s * 0.60f, s * 0.10f, 0.18f, 0.54f, 0.58f, 0.98f);
        break;
    case 2u: // Skull
        ui_rect(ctx, x + s * 0.18f, y + s * 0.12f, s * 0.64f, s * 0.54f, 0.94f, 0.92f, 0.86f, 0.96f);
        ui_rect(ctx, x + s * 0.28f, y + s * 0.62f, s * 0.44f, s * 0.24f, 0.86f, 0.82f, 0.74f, 0.96f);
        ui_rect(ctx, x + s * 0.28f, y + s * 0.30f, s * 0.16f, s * 0.16f, 0.14f, 0.08f, 0.05f, 0.96f);
        ui_rect(ctx, x + s * 0.56f, y + s * 0.30f, s * 0.16f, s * 0.16f, 0.14f, 0.08f, 0.05f, 0.96f);
        break;
    case 3u: // Doubloon
        ui_rect(ctx, x + s * 0.14f, y + s * 0.14f, s * 0.72f, s * 0.72f, 0.80f, 0.56f, 0.12f, 0.98f);
        ui_rect(ctx, x + s * 0.24f, y + s * 0.24f, s * 0.52f, s * 0.52f, 0.98f, 0.82f, 0.22f, 0.98f);
        ui_rect(ctx, x + s * 0.36f, y + s * 0.36f, s * 0.18f, s * 0.18f, 1.00f, 0.95f, 0.64f, 0.90f);
        break;
    default: // Cannon
        ui_rect(ctx, x + s * 0.14f, y + s * 0.28f, s * 0.72f, s * 0.26f, 0.22f, 0.24f, 0.28f, 0.98f);
        ui_rect(ctx, x + s * 0.68f, y + s * 0.24f, s * 0.18f, s * 0.34f, 0.88f, 0.68f, 0.20f, 0.98f);
        ui_rect(ctx, x + s * 0.24f, y + s * 0.56f, s * 0.32f, s * 0.28f, 0.46f, 0.28f, 0.12f, 0.98f);
        break;
    }
}

inline void draw_hud_icon(GeaiHostContext* ctx,
                          uint32_t tex_id,
                          float x, float y, float size,
                          uint32_t fallback_kind,
                          float a) noexcept {
    if (size <= 0.0f || a <= 0.001f) return;
    if (tex_id != 0u && GEAI_HOST_HAS(ctx, emit_ui_image) && ctx->emit_ui_image) {
        ui_image(ctx, x, y, size, size, tex_id, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, a);
    } else {
        draw_icon_fallback(ctx, x, y, size, fallback_kind);
    }
}

inline void draw_damage_vignette(GeaiHostContext* ctx, float hit_vignette) noexcept {
    if (!finite_f(hit_vignette) || hit_vignette <= 0.02f) return;
    const float v = clampf(hit_vignette, 0.0f, 1.0f);
    // Subtle full-screen crimson wash + stronger border strips to keep center vista readable.
    ui_rect(ctx, 0.0f, 0.0f, kVirtualW, kVirtualH, 0.82f, 0.06f, 0.05f, v * 0.20f);
    const float band = 20.0f;
    const float edge_a = v * 0.26f;
    ui_rect(ctx, 0.0f, 0.0f, kVirtualW, band, 0.86f, 0.05f, 0.04f, edge_a);
    ui_rect(ctx, 0.0f, kVirtualH - band, kVirtualW, band, 0.86f, 0.05f, 0.04f, edge_a);
    ui_rect(ctx, 0.0f, band, band, kVirtualH - band * 2.0f, 0.86f, 0.05f, 0.04f, edge_a * 0.90f);
    ui_rect(ctx, kVirtualW - band, band, band, kVirtualH - band * 2.0f, 0.86f, 0.05f, 0.04f, edge_a * 0.90f);
}

inline void draw_world_popups(GeaiHostContext* ctx, const CoveState& st) noexcept {
    if (!GEAI_HOST_HAS(ctx, world_to_screen_3d) || !ctx->world_to_screen_3d) {
        return;
    }

    for (uint32_t i = 0u; i < kMaxPopups; ++i) {
        const FloatPopup& p = st.popups[i];
        if (p.active == 0u || !finite_f(p.life) || p.life <= 0.0f) continue;
        if (!finite_f(p.x) || !finite_f(p.y) || !finite_f(p.z)) continue;

        float sx = 0.0f;
        float sy = 0.0f;
        float ndc_z = -1.0f;
        if (ctx->world_to_screen_3d(ctx->render_user, p.x, p.y, p.z, &sx, &sy, &ndc_z) == 0) {
            continue;
        }
        if (ndc_z < 0.0f || ndc_z > 1.0f || !finite_f(sx) || !finite_f(sy)) continue;
        if (sx < -40.0f || sx > kVirtualW + 40.0f || sy < -20.0f || sy > kVirtualH + 20.0f) {
            continue;
        }

        const float max_l = (finite_f(p.max_life) && p.max_life > 0.05f) ? p.max_life : 1.0f;
        const float life_ratio = clampf(p.life / max_l, 0.0f, 1.0f);
        const float alpha = clampf(life_ratio * 1.9f, 0.0f, 1.0f);
        const float age = maxf(0.0f, max_l - p.life);
        const float pop_boost = (age < 0.14f) ? ((1.0f - age / 0.14f) * 0.24f) : 0.0f;

        char buf[32]{};
        float base_scale = 1.0f;
        float cr = p.r, cg = p.g, cb = p.b;
        const bool has_rgb = (finite_f(cr) && finite_f(cg) && finite_f(cb) &&
                              (cr + cg + cb) > 0.08f);

        switch (p.kind) {
        case kPopScore:
            std::snprintf(buf, sizeof(buf), "+%u", p.value);
            base_scale = 1.04f;
            if (!has_rgb) { cr = 1.00f; cg = 0.96f; cb = 0.72f; }
            break;
        case kPopGold:
            std::snprintf(buf, sizeof(buf), "+%uG", p.value);
            base_scale = 1.06f;
            if (!has_rgb) { cr = 1.00f; cg = 0.84f; cb = 0.22f; }
            break;
        case kPopBoom:
            std::snprintf(buf, sizeof(buf), "BOOM!");
            base_scale = 1.28f;
            if (!has_rgb) { cr = 1.00f; cg = 0.56f; cb = 0.14f; }
            break;
        default: // kPopDamage
            std::snprintf(buf, sizeof(buf), "-%u", p.value);
            base_scale = 0.98f;
            if (!has_rgb) { cr = 1.00f; cg = 0.36f; cb = 0.26f; }
            break;
        }
        buf[sizeof(buf) - 1u] = '\0';

        draw_text_ex(ctx,
                     sx, sy - 6.0f,
                     base_scale + pop_boost,
                     cr, cg, cb, alpha,
                     buf,
                     GEAI_TEXT_ALIGN_CENTER,
                     GEAI_TEXT_EFFECT_OUTLINE,
                     0.09f, 0.04f, 0.02f, alpha * 0.96f,
                     1.10f);
    }
}

inline void draw_sleek_bar(GeaiHostContext* ctx,
                           float x, float y, float w, float h,
                           float ratio,
                           float bg_r, float bg_g, float bg_b,
                           float fill_r, float fill_g, float fill_b,
                           float hi_r, float hi_g, float hi_b,
                           bool beacon_tip) noexcept {
    if (w <= 0.0f || h <= 0.0f) return;
    // Compact wood bezel surrounding exact-size bar trough
    ui_rect(ctx, x - 2.0f, y - 2.0f, w + 4.0f, h + 4.0f, kWoodDarkR, kWoodDarkG, kWoodDarkB, 0.90f);
    ui_rect(ctx, x - 1.0f, y - 1.0f, w + 2.0f, 1.0f, kWoodHiR, kWoodHiG, kWoodHiB, 0.85f);
    ui_rect(ctx, x - 1.0f, y + h, w + 2.0f, 1.0f, 0.09f, 0.05f, 0.02f, 0.92f);
    ui_rect(ctx, x, y, w, h, bg_r, bg_g, bg_b, 0.88f);

    const float fill_w = w * clampf(ratio, 0.0f, 1.0f);
    if (fill_w > 0.0f) {
        ui_rect(ctx, x, y, fill_w, h, fill_r, fill_g, fill_b, 0.96f);
        const float hi_h = minf(3.0f, maxf(1.0f, h * 0.34f));
        ui_rect(ctx, x, y, fill_w, hi_h, hi_r, hi_g, hi_b, 0.62f);
        if (beacon_tip && fill_w > 7.0f) {
            const float tip_w = minf(6.0f, fill_w);
            ui_rect(ctx, x + fill_w - tip_w, y, tip_w, h, 0.98f, 0.84f, 0.28f, 0.88f);
        }
    }
}

inline void draw_top_left_hud(GeaiHostContext* ctx, const CoveState& st) noexcept {
    // Title
    draw_text_ex(ctx,
                 14.0f, 9.0f, 1.25f,
                 kCreamR, kCreamG, kCreamB, 1.0f,
                 "BASTION COVE",
                 GEAI_TEXT_ALIGN_LEFT,
                 GEAI_TEXT_EFFECT_OUTLINE,
                 kWoodDarkR, kWoodDarkG, kWoodDarkB, 0.98f,
                 1.15f);
    ui_rect(ctx, 14.0f, 22.5f, 112.0f, 1.5f, kBrassR, kBrassG, kBrassB, 0.80f);

    // Hero HP row (exact 96px bar)
    const float hp_ratio = safe_ratio(st.hp, st.max_hp);
    const float pulse = (hp_ratio < 0.30f && finite_f(st.time_sec))
                            ? (0.5f + 0.5f * std::sin(st.time_sec * 10.0f))
                            : 0.0f;
    draw_hud_icon(ctx, st.tex_ui_heart, 13.0f, 26.5f, 14.0f, 0u, 1.0f);
    draw_sleek_bar(ctx, 30.0f, 29.0f, 96.0f, 9.0f, hp_ratio,
                   0.14f, 0.06f, 0.05f,
                   0.84f + pulse * 0.14f, 0.16f + pulse * 0.14f, 0.14f,
                   1.00f, 0.48f, 0.38f,
                   false);
    char hp_buf[16]{};
    const uint32_t hp_val = (finite_f(st.hp) && st.hp > 0.0f) ? static_cast<uint32_t>(st.hp + 0.5f) : 0u;
    std::snprintf(hp_buf, sizeof(hp_buf), "%u", hp_val);
    hp_buf[sizeof(hp_buf) - 1u] = '\0';
    float num_w = 0.0f, num_h = 0.0f;
    measure_text_safe(ctx, hp_buf, 0.78f, num_w, num_h);
    (void)num_w;
    draw_text_ex(ctx, 131.0f, center_text_y(29.0f, 9.0f, num_h), 0.78f,
                 1.00f, 0.92f, 0.88f, 0.96f,
                 hp_buf,
                 GEAI_TEXT_ALIGN_LEFT,
                 GEAI_TEXT_EFFECT_OUTLINE,
                 kInkR, kInkG, kInkB, 0.92f,
                 0.90f);

    // Lighthouse Keep integrity row (exact 96px bar)
    const float lh_ratio = safe_ratio(st.lighthouse_hp, st.lighthouse_max_hp);
    const bool lh_low = (lh_ratio <= 0.35f);
    draw_hud_icon(ctx, st.tex_ui_lighthouse, 13.0f, 42.5f, 14.0f, 1u, 1.0f);
    draw_sleek_bar(ctx, 30.0f, 45.0f, 96.0f, 9.0f, lh_ratio,
                   0.07f, 0.11f, 0.15f,
                   lh_low ? 0.90f : 0.14f, lh_low ? 0.38f : 0.74f, lh_low ? 0.14f : 0.76f,
                   lh_low ? 1.00f : 0.95f, lh_low ? 0.68f : 0.86f, lh_low ? 0.30f : 0.38f,
                   !lh_low);
    char lh_buf[16]{};
    const uint32_t lh_val = (finite_f(st.lighthouse_hp) && st.lighthouse_hp > 0.0f)
                                ? static_cast<uint32_t>(st.lighthouse_hp + 0.5f)
                                : 0u;
    std::snprintf(lh_buf, sizeof(lh_buf), "%u", lh_val);
    lh_buf[sizeof(lh_buf) - 1u] = '\0';
    measure_text_safe(ctx, lh_buf, 0.78f, num_w, num_h);
    (void)num_w;
    draw_text_ex(ctx, 131.0f, center_text_y(45.0f, 9.0f, num_h), 0.78f,
                 0.88f, 0.98f, 0.94f, 0.96f,
                 lh_buf,
                 GEAI_TEXT_ALIGN_LEFT,
                 GEAI_TEXT_EFFECT_OUTLINE,
                 kInkR, kInkG, kInkB, 0.92f,
                 0.90f);

    // Compact Wave & active raider pill (uses tex_ui_parchment + tex_ui_skull)
    uint32_t active_raiders = 0u;
    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        if (st.raiders[i].active != 0u) ++active_raiders;
    }
    const uint32_t wave_num = clamp_u32(st.wave, 1u, kMaxWaves);
    const uint32_t foes_remaining = active_raiders + st.wave_spawns_left;
    char wave_buf[48]{};
    if (st.victory != 0u) {
        std::snprintf(wave_buf, sizeof(wave_buf), "WAVE %u/%u \xE2\x80\xA2 CLEAR", kMaxWaves, kMaxWaves);
    } else {
        std::snprintf(wave_buf, sizeof(wave_buf), "WAVE %u/%u \xE2\x80\xA2 %u %s",
                      wave_num, kMaxWaves, foes_remaining, (foes_remaining == 1u) ? "FOE" : "FOES");
    }
    wave_buf[sizeof(wave_buf) - 1u] = '\0';

    const float wave_scale = 0.78f;
    float tw = 0.0f, th = 0.0f;
    measure_text_safe(ctx, wave_buf, wave_scale, tw, th);
    const float pill_h = 17.0f;
    const float pill_w = maxf(96.0f, 22.0f + tw + 9.0f);
    draw_parchment_plaque(ctx, st.tex_ui_parchment, 13.0f, 60.0f, pill_w, pill_h, 0.90f);
    draw_hud_icon(ctx, st.tex_ui_skull, 17.0f, 62.0f, 13.0f, 2u, 1.0f);
    draw_text_ex(ctx, 33.0f, center_text_y(60.0f, pill_h, th), wave_scale,
                 kInkR, kInkG, kInkB, 0.98f,
                 wave_buf,
                 GEAI_TEXT_ALIGN_LEFT,
                 GEAI_TEXT_EFFECT_SHADOW,
                 1.0f, 0.96f, 0.84f, 0.50f,
                 0.60f);
}

inline void draw_top_right_hud(GeaiHostContext* ctx, const CoveState& st) noexcept {
    constexpr float kRightX = 626.0f;

    // Best score (warm gold, shadow)
    const uint32_t best_val = max_u32(st.highscore, st.score);
    char best_buf[24]{};
    std::snprintf(best_buf, sizeof(best_buf), "BEST %06u", best_val);
    best_buf[sizeof(best_buf) - 1u] = '\0';
    draw_text_ex(ctx, kRightX, 9.0f, 0.86f,
                 0.99f, 0.81f, 0.28f, 0.98f,
                 best_buf,
                 GEAI_TEXT_ALIGN_RIGHT,
                 GEAI_TEXT_EFFECT_SHADOW,
                 kInkR, kInkG, kInkB, 0.90f,
                 1.00f);

    // Current score (pure white, thick dark outline, scale 1.38)
    char score_buf[24]{};
    std::snprintf(score_buf, sizeof(score_buf), "SCORE %06u", st.score);
    score_buf[sizeof(score_buf) - 1u] = '\0';
    draw_text_ex(ctx, kRightX, 21.0f, 1.38f,
                 1.00f, 1.00f, 1.00f, 1.00f,
                 score_buf,
                 GEAI_TEXT_ALIGN_RIGHT,
                 GEAI_TEXT_EFFECT_OUTLINE,
                 0.09f, 0.05f, 0.02f, 0.98f,
                 1.25f);

    // Gold doubloons pill (right-aligned at x = 626)
    char gold_buf[20]{};
    std::snprintf(gold_buf, sizeof(gold_buf), "%u", st.gold);
    gold_buf[sizeof(gold_buf) - 1u] = '\0';
    const float gold_scale = 1.02f;
    float gw = 0.0f, gh = 0.0f;
    measure_text_safe(ctx, gold_buf, gold_scale, gw, gh);
    const float gp_h = 17.0f;
    const float gp_w = maxf(46.0f, gw + 28.0f);
    const float gp_x = kRightX - gp_w;
    const float gp_y = 39.0f;
    ui_rect(ctx, gp_x, gp_y, gp_w, gp_h, kWoodDarkR, kWoodDarkG, kWoodDarkB, 0.66f);
    ui_rect(ctx, gp_x, gp_y, gp_w, 1.0f, kBrassR, kBrassG, kBrassB, 0.72f);
    ui_rect(ctx, gp_x, gp_y + gp_h - 1.0f, gp_w, 1.0f, 0.08f, 0.04f, 0.02f, 0.80f);
    draw_hud_icon(ctx, st.tex_ui_doubloon, gp_x + 5.0f, gp_y + 2.0f, 13.0f, 3u, 1.0f);
    draw_text_ex(ctx, kRightX - 6.0f, center_text_y(gp_y, gp_h, gh), gold_scale,
                 1.00f, 0.86f, 0.28f, 1.00f,
                 gold_buf,
                 GEAI_TEXT_ALIGN_RIGHT,
                 GEAI_TEXT_EFFECT_OUTLINE,
                 kInkR, kInkG, kInkB, 0.94f,
                 0.95f);

    // Compact time-of-day & camera badge ("NOON | 3P")
    const char* tod_str = "NOON";
    if (st.time_of_day == kTodSunset) tod_str = "SUNSET";
    else if (st.time_of_day == kTodTwilight) tod_str = "TWILIGHT";

    const char* cam_str = "3P";
    if (st.camera_mode == kCamTactical) cam_str = "TAC";
    else if (st.camera_mode == kCamBayVista) cam_str = "VISTA";

    char badge_buf[32]{};
    std::snprintf(badge_buf, sizeof(badge_buf), "%s | %s", tod_str, cam_str);
    badge_buf[sizeof(badge_buf) - 1u] = '\0';

    const float b_scale = 0.74f;
    float bw = 0.0f, bh = 0.0f;
    measure_text_safe(ctx, badge_buf, b_scale, bw, bh);
    const float bp_w = maxf(54.0f, bw + 12.0f);
    const float bp_h = 14.0f;
    const float bp_x = kRightX - bp_w;
    const float bp_y = 60.0f;
    ui_rect(ctx, bp_x, bp_y, bp_w, bp_h, 0.11f, 0.14f, 0.18f, 0.74f);
    ui_rect(ctx, bp_x, bp_y, bp_w, 1.0f, kBrassR, kBrassG, kBrassB, 0.55f);
    ui_rect(ctx, bp_x, bp_y + bp_h - 1.0f, bp_w, 1.0f, 0.06f, 0.08f, 0.10f, 0.80f);
    draw_text_ex(ctx, bp_x + bp_w * 0.5f, center_text_y(bp_y, bp_h, bh), b_scale,
                 kCreamR, kCreamG, kCreamB, 0.96f,
                 badge_buf,
                 GEAI_TEXT_ALIGN_CENTER,
                 GEAI_TEXT_EFFECT_SHADOW,
                 0.05f, 0.05f, 0.08f, 0.86f,
                 0.75f);
}

inline void draw_weapon_slot(GeaiHostContext* ctx,
                             float x, float y, float slot_w,
                             const char* label, float label_scale, float label_h,
                             float ratio,
                             float fill_r, float fill_g, float fill_b,
                             float ready_r, float ready_g, float ready_b,
                             bool is_ready) noexcept {
    if (slot_w <= 0.0f) return;
    const float tr = is_ready ? ready_r : 0.82f;
    const float tg = is_ready ? ready_g : 0.78f;
    const float tb = is_ready ? ready_b : 0.70f;
    draw_text_ex(ctx, x + slot_w * 0.5f, y + 3.0f, label_scale,
                 tr, tg, tb, 0.98f,
                 label,
                 GEAI_TEXT_ALIGN_CENTER,
                 GEAI_TEXT_EFFECT_SHADOW,
                 0.08f, 0.04f, 0.02f, 0.90f,
                 0.75f);

    const float bar_y = y + 3.0f + label_h * 0.82f + 3.0f;
    const float bar_h = 5.5f;
    const float bar_w = maxf(24.0f, slot_w - 4.0f);
    const float bar_x = x + (slot_w - bar_w) * 0.5f;
    ui_rect(ctx, bar_x - 1.0f, bar_y - 1.0f, bar_w + 2.0f, bar_h + 2.0f, 0.08f, 0.05f, 0.03f, 0.92f);
    ui_rect(ctx, bar_x, bar_y, bar_w, bar_h, 0.14f, 0.10f, 0.07f, 0.90f);

    const float fill_w = bar_w * clampf(ratio, 0.0f, 1.0f);
    if (fill_w > 0.0f) {
        const float fr = is_ready ? ready_r : fill_r;
        const float fg = is_ready ? ready_g : fill_g;
        const float fb = is_ready ? ready_b : fill_b;
        ui_rect(ctx, bar_x, bar_y, fill_w, bar_h, fr, fg, fb, 0.96f);
        ui_rect(ctx, bar_x, bar_y, fill_w, 1.5f, 1.0f, 0.96f, 0.84f, is_ready ? 0.65f : 0.35f);
    }
}

inline void draw_bottom_dock(GeaiHostContext* ctx, const CoveState& st) noexcept {
    // Auto-sized controls hint pill directly underneath the weapon dock
    static const char* kControlsHint = "[WASD] Move  [Space] Jump  [C] Cam  [L] Sky  [R] Retry";
    const float hint_scale = 0.72f;
    float hw = 0.0f, hh = 0.0f;
    measure_text_safe(ctx, kControlsHint, hint_scale, hw, hh);
    const float hp_w = clampf(hw + 18.0f, 120.0f, kVirtualW - 16.0f);
    const float hp_h = maxf(13.0f, hh + 3.0f);
    const float hp_x = (kVirtualW - hp_w) * 0.5f;
    const float hp_y = kVirtualH - hp_h - 6.0f;
    ui_rect(ctx, hp_x, hp_y, hp_w, hp_h, 0.08f, 0.06f, 0.04f, 0.68f);
    ui_rect(ctx, hp_x, hp_y, hp_w, 1.0f, kBrassR, kBrassG, kBrassB, 0.42f);
    ui_rect(ctx, hp_x, hp_y + hp_h - 1.0f, hp_w, 1.0f, 0.04f, 0.03f, 0.02f, 0.70f);
    draw_text_ex(ctx, kVirtualW * 0.5f, center_text_y(hp_y, hp_h, hh), hint_scale,
                 0.94f, 0.90f, 0.80f, 0.94f,
                 kControlsHint,
                 GEAI_TEXT_ALIGN_CENTER,
                 GEAI_TEXT_EFFECT_SHADOW,
                 0.04f, 0.03f, 0.02f, 0.86f,
                 0.70f);

    // Weapon dock plaque auto-sized via measure_text so nothing clips or overflows
    static const char* kLblCannon = "[LMB/F] CANNON";
    static const char* kLblMortar = "[RMB/Q] MORTAR";
    static const char* kLblDash   = "[SHIFT] DASH";
    const float l_scale = 0.70f;
    float w_can = 0.0f, h_can = 0.0f;
    float w_mor = 0.0f, h_mor = 0.0f;
    float w_dsh = 0.0f, h_dsh = 0.0f;
    measure_text_safe(ctx, kLblCannon, l_scale, w_can, h_can);
    measure_text_safe(ctx, kLblMortar, l_scale, w_mor, h_mor);
    measure_text_safe(ctx, kLblDash,   l_scale, w_dsh, h_dsh);

    const float slot_can_w = maxf(68.0f, w_can + 10.0f);
    const float slot_mor_w = maxf(68.0f, w_mor + 10.0f);
    const float slot_dsh_w = maxf(54.0f, w_dsh + 10.0f);
    const float lbl_max_h  = maxf(h_can, maxf(h_mor, h_dsh));

    const float icon_box_w = 24.0f;
    const float dock_h = maxf(27.0f, lbl_max_h * 0.82f + 16.5f);
    const float dock_w = 8.0f + icon_box_w + 6.0f + slot_can_w + 7.0f + slot_mor_w + 7.0f + slot_dsh_w + 8.0f;
    const float dock_x = (kVirtualW - dock_w) * 0.5f;
    const float dock_y = hp_y - dock_h - 4.0f;

    draw_bevel_frame(ctx, dock_x, dock_y, dock_w, dock_h,
                     0.15f, 0.10f, 0.06f, 0.88f,
                     kWoodMidR, kWoodMidG, kWoodMidB, 0.94f);
    // Subtle corner brass rivets
    ui_rect(ctx, dock_x + 2.0f, dock_y + 2.0f, 2.0f, 2.0f, kBrassR, kBrassG, kBrassB, 0.88f);
    ui_rect(ctx, dock_x + dock_w - 4.0f, dock_y + 2.0f, 2.0f, 2.0f, kBrassR, kBrassG, kBrassB, 0.88f);
    ui_rect(ctx, dock_x + 2.0f, dock_y + dock_h - 4.0f, 2.0f, 2.0f, kBrassR, kBrassG, kBrassB, 0.88f);
    ui_rect(ctx, dock_x + dock_w - 4.0f, dock_y + dock_h - 4.0f, 2.0f, 2.0f, kBrassR, kBrassG, kBrassB, 0.88f);

    // Compact parchment crest backing solely behind tex_ui_cannon (no excessive stretching)
    const float crest_x = dock_x + 6.0f;
    const float crest_y = dock_y + 4.0f;
    const float crest_h = dock_h - 8.0f;
    draw_parchment_plaque(ctx, st.tex_ui_parchment, crest_x, crest_y, icon_box_w, crest_h, 0.94f);
    const float icon_s = minf(18.0f, minf(icon_box_w - 4.0f, crest_h - 2.0f));
    draw_hud_icon(ctx, st.tex_ui_cannon,
                  crest_x + (icon_box_w - icon_s) * 0.5f,
                  crest_y + (crest_h - icon_s) * 0.5f,
                  icon_s, 4u, 1.0f);

    // Readiness ratios
    const float fire_cd = (finite_f(st.fire_cd) && st.fire_cd > 0.0f) ? st.fire_cd : 0.0f;
    const float mortar_cd = (finite_f(st.mortar_cd) && st.mortar_cd > 0.0f) ? st.mortar_cd : 0.0f;
    const float dash_t = (finite_f(st.dash_timer) && st.dash_timer > 0.0f) ? st.dash_timer : 0.0f;

    const float can_ready = clampf(1.0f - (fire_cd / kCannonCdRef), 0.0f, 1.0f);
    const float mor_ready = clampf(1.0f - (mortar_cd / kMortarCdRef), 0.0f, 1.0f);
    const float dsh_active = clampf(dash_t / kDashActiveRef, 0.0f, 1.0f);
    const float dsh_ratio = (dash_t > 0.001f) ? maxf(0.25f, dsh_active) : 1.0f;

    float sx = crest_x + icon_box_w + 6.0f;
    draw_weapon_slot(ctx, sx, dock_y + 2.0f, slot_can_w,
                     kLblCannon, l_scale, lbl_max_h,
                     can_ready,
                     0.72f, 0.44f, 0.14f,
                     0.98f, 0.82f, 0.24f,
                     fire_cd <= 0.005f);
    sx += slot_can_w + 3.0f;
    ui_rect(ctx, sx, dock_y + 5.0f, 1.0f, dock_h - 10.0f, kBrassR, kBrassG, kBrassB, 0.40f);
    sx += 4.0f;

    draw_weapon_slot(ctx, sx, dock_y + 2.0f, slot_mor_w,
                     kLblMortar, l_scale, lbl_max_h,
                     mor_ready,
                     0.74f, 0.26f, 0.12f,
                     1.00f, 0.62f, 0.18f,
                     mortar_cd <= 0.005f);
    sx += slot_mor_w + 3.0f;
    ui_rect(ctx, sx, dock_y + 5.0f, 1.0f, dock_h - 10.0f, kBrassR, kBrassG, kBrassB, 0.40f);
    sx += 4.0f;

    draw_weapon_slot(ctx, sx, dock_y + 2.0f, slot_dsh_w,
                     kLblDash, l_scale, lbl_max_h,
                     dsh_ratio,
                     0.14f, 0.72f, 0.78f,
                     (dash_t > 0.001f) ? 0.74f : 0.24f,
                     (dash_t > 0.001f) ? 0.98f : 0.86f,
                     0.92f,
                     true);
}

inline void draw_end_modal(GeaiHostContext* ctx, CoveState& st) noexcept {
    const bool is_victory = (st.victory != 0u);

    // Translucent backdrop tint
    ui_rect(ctx, 0.0f, 0.0f, kVirtualW, kVirtualH, 0.04f, 0.05f, 0.08f, 0.56f);

    // Sharp beveled maritime wood-and-parchment card (no stretched small texture)
    constexpr float mw = 278.0f;
    constexpr float mh = 168.0f;
    constexpr float mx = (kVirtualW - mw) * 0.5f;
    constexpr float my = (kVirtualH - mh) * 0.5f;

    // Grounded drop shadow
    ui_rect(ctx, mx + 4.0f, my + 5.0f, mw, mh, 0.02f, 0.02f, 0.03f, 0.52f);
    // Outer oak casing with crisp highlights & shadows
    ui_rect(ctx, mx, my, mw, mh, kWoodDarkR, kWoodDarkG, kWoodDarkB, 0.98f);
    ui_rect(ctx, mx + 1.0f, my + 1.0f, mw - 2.0f, 2.0f, kWoodHiR, kWoodHiG, kWoodHiB, 0.98f);
    ui_rect(ctx, mx + 1.0f, my + 1.0f, 2.0f, mh - 2.0f, kWoodMidR, kWoodMidG, kWoodMidB, 0.96f);
    ui_rect(ctx, mx + 1.0f, my + mh - 3.0f, mw - 2.0f, 2.0f, 0.09f, 0.05f, 0.02f, 0.98f);
    ui_rect(ctx, mx + mw - 3.0f, my + 1.0f, 2.0f, mh - 2.0f, 0.11f, 0.06f, 0.03f, 0.98f);
    // Inner brass trim
    ui_rect(ctx, mx + 5.0f, my + 5.0f, mw - 10.0f, mh - 10.0f, kBrassR, kBrassG, kBrassB, 0.94f);
    // Solid warm parchment body
    ui_rect(ctx, mx + 7.0f, my + 7.0f, mw - 14.0f, mh - 14.0f, kParchR, kParchG, kParchB, 0.98f);
    // Top subtle warm cream sheen inside card
    ui_rect(ctx, mx + 7.0f, my + 7.0f, mw - 14.0f, 4.0f, 1.00f, 0.96f, 0.86f, 0.50f);

    // Hammered brass corner rivets
    ui_rect(ctx, mx + 2.0f, my + 2.0f, 3.0f, 3.0f, kBrassR, kBrassG, kBrassB, 0.96f);
    ui_rect(ctx, mx + mw - 5.0f, my + 2.0f, 3.0f, 3.0f, kBrassR, kBrassG, kBrassB, 0.96f);
    ui_rect(ctx, mx + 2.0f, my + mh - 5.0f, 3.0f, 3.0f, kBrassR, kBrassG, kBrassB, 0.96f);
    ui_rect(ctx, mx + mw - 5.0f, my + mh - 5.0f, 3.0f, 3.0f, kBrassR, kBrassG, kBrassB, 0.96f);

    // Header banner
    const float ban_x = mx + 7.0f;
    const float ban_y = my + 7.0f;
    const float ban_w = mw - 14.0f;
    const float ban_h = 34.0f;
    if (is_victory) {
        ui_rect(ctx, ban_x, ban_y, ban_w, ban_h, 0.09f, 0.38f, 0.36f, 0.98f);
    } else {
        ui_rect(ctx, ban_x, ban_y, ban_w, ban_h, 0.48f, 0.11f, 0.09f, 0.98f);
    }
    ui_rect(ctx, ban_x, ban_y + ban_h - 2.0f, ban_w, 2.0f, kBrassR, kBrassG, kBrassB, 0.95f);

    const char* title = is_victory ? "BASTION SAVED!" : "LIGHTHOUSE FALLEN";
    float tw = 0.0f, th = 0.0f;
    measure_text_safe(ctx, title, 1.42f, tw, th);
    (void)tw;
    draw_text_ex(ctx, kVirtualW * 0.5f, center_text_y(ban_y, ban_h - 2.0f, th), 1.42f,
                 1.00f,
                 is_victory ? 0.90f : 0.80f,
                 is_victory ? 0.38f : 0.66f,
                 1.00f,
                 title,
                 GEAI_TEXT_ALIGN_CENTER,
                 GEAI_TEXT_EFFECT_OUTLINE,
                 0.10f, 0.05f, 0.02f, 0.98f,
                 1.25f);

    // Stat rows inside parchment body
    constexpr float lbl_x = mx + 36.0f;
    constexpr float val_x = mx + mw - 30.0f;
    float ry = my + 52.0f;

    char buf[32]{};
    float rh = 0.0f, rw = 0.0f;

    // Score row
    std::snprintf(buf, sizeof(buf), "%06u", st.score);
    buf[sizeof(buf) - 1u] = '\0';
    measure_text_safe(ctx, "SCORE", 1.02f, rw, rh);
    (void)rw;
    draw_hud_icon(ctx, st.tex_ui_lighthouse, mx + 18.0f, ry - 1.0f, 13.0f, 1u, 1.0f);
    draw_text_ex(ctx, lbl_x, center_text_y(ry, 12.0f, rh), 1.02f,
                 kInkR, kInkG, kInkB, 0.96f, "SCORE",
                 GEAI_TEXT_ALIGN_LEFT, GEAI_TEXT_EFFECT_NONE, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
    draw_text_ex(ctx, val_x, center_text_y(ry, 12.0f, rh), 1.02f,
                 0.10f, 0.05f, 0.02f, 1.00f, buf,
                 GEAI_TEXT_ALIGN_RIGHT, GEAI_TEXT_EFFECT_NONE, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
    ry += 20.0f;

    // Wave reached row
    const uint32_t wave_shown = is_victory ? kMaxWaves : clamp_u32(st.wave, 1u, kMaxWaves);
    std::snprintf(buf, sizeof(buf), "%u / %u", wave_shown, kMaxWaves);
    buf[sizeof(buf) - 1u] = '\0';
    draw_hud_icon(ctx, st.tex_ui_skull, mx + 18.0f, ry - 1.0f, 13.0f, 2u, 1.0f);
    draw_text_ex(ctx, lbl_x, center_text_y(ry, 12.0f, rh), 1.02f,
                 kInkR, kInkG, kInkB, 0.96f, "WAVE",
                 GEAI_TEXT_ALIGN_LEFT, GEAI_TEXT_EFFECT_NONE, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
    draw_text_ex(ctx, val_x, center_text_y(ry, 12.0f, rh), 1.02f,
                 0.10f, 0.05f, 0.02f, 1.00f, buf,
                 GEAI_TEXT_ALIGN_RIGHT, GEAI_TEXT_EFFECT_NONE, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
    ry += 20.0f;

    // Gold collected row
    std::snprintf(buf, sizeof(buf), "%u", st.gold);
    buf[sizeof(buf) - 1u] = '\0';
    draw_hud_icon(ctx, st.tex_ui_doubloon, mx + 18.0f, ry - 1.0f, 13.0f, 3u, 1.0f);
    draw_text_ex(ctx, lbl_x, center_text_y(ry, 12.0f, rh), 1.02f,
                 kInkR, kInkG, kInkB, 0.96f, "GOLD",
                 GEAI_TEXT_ALIGN_LEFT, GEAI_TEXT_EFFECT_NONE, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
    draw_text_ex(ctx, val_x, center_text_y(ry, 12.0f, rh), 1.02f,
                 0.56f, 0.36f, 0.04f, 1.00f, buf,
                 GEAI_TEXT_ALIGN_RIGHT, GEAI_TEXT_EFFECT_NONE, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);

    // Subtle sepia rule above button
    ui_rect(ctx, mx + 22.0f, my + mh - 50.0f, mw - 44.0f, 1.0f, 0.56f, 0.44f, 0.28f, 0.65f);

    // Clickable PLAY AGAIN button
    constexpr float bw = 128.0f;
    constexpr float bh = 25.0f;
    constexpr float bx = (kVirtualW - bw) * 0.5f;
    constexpr float by = my + mh - 40.0f;
    draw_bevel_frame(ctx, bx - 2.0f, by - 2.0f, bw + 4.0f, bh + 4.0f,
                     kBrassR, kBrassG, kBrassB, 0.92f,
                     kWoodHiR, kWoodHiG, kWoodHiB, 0.96f);

    const float btn_r = is_victory ? 0.14f : 0.68f;
    const float btn_g = is_victory ? 0.50f : 0.24f;
    const float btn_b = is_victory ? 0.40f : 0.14f;
    if (GEAI_HOST_HAS(ctx, ui_button) && ctx->ui_button != nullptr) {
        if (ctx->ui_button(ctx->render_user, 4001u, bx, by, bw, bh, "PLAY AGAIN", btn_r, btn_g, btn_b) != 0) {
            st.req_restart = 1u;
        }
    } else {
        ui_rect(ctx, bx, by, bw, bh, btn_r, btn_g, btn_b, 0.94f);
        float pw = 0.0f, ph = 0.0f;
        measure_text_safe(ctx, "PLAY AGAIN", 1.0f, pw, ph);
        draw_text_ex(ctx, bx + bw * 0.5f, center_text_y(by, bh, ph), 1.0f,
                     1.0f, 1.0f, 1.0f, 1.0f, "PLAY AGAIN",
                     GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_NONE, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
    }
}

} // namespace

int bc_tick_cove_hud(GeaiHostContext* ctx) {
    CoveState* st = get_state(ctx);
    if (!st) return -1;
    if (st->initialized == 0u) return 0;

    draw_damage_vignette(ctx, st->hit_vignette);

    if (st->game_over == 0u && st->victory == 0u) {
        draw_world_popups(ctx, *st);
    }

    draw_top_left_hud(ctx, *st);
    draw_top_right_hud(ctx, *st);
    draw_bottom_dock(ctx, *st);

    if (st->game_over != 0u || st->victory != 0u) {
        draw_end_modal(ctx, *st);
    }

    return 0;
}

} // namespace bastion_cove
