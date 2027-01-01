#include "../solaris_citadel_state.hpp"

namespace {

using namespace solaris;

constexpr uint32_t GEAI_TEXT_EFFECT_NONE = 0u;
constexpr uint32_t GEAI_TEXT_EFFECT_SHADOW = 1u;
constexpr uint32_t GEAI_TEXT_EFFECT_OUTLINE = 2u;

// Gold, Ivory & Slate-Sapphire Mediterranean UI palette
constexpr float kSlateBgR = 0.055f, kSlateBgG = 0.082f, kSlateBgB = 0.135f, kSlateBgA = 0.84f;
constexpr float kSlateDkR = 0.032f, kSlateDkG = 0.048f, kSlateDkB = 0.086f, kSlateDkA = 0.90f;
constexpr float kGoldR    = 0.87f,  kGoldG    = 0.70f,  kGoldB    = 0.34f,  kGoldA    = 0.95f;
constexpr float kGoldDimR = 0.62f,  kGoldDimG = 0.49f,  kGoldDimB = 0.24f,  kGoldDimA = 0.70f;
constexpr float kIvoryR   = 0.97f,  kIvoryG   = 0.94f,  kIvoryB   = 0.86f,  kIvoryA   = 1.00f;
constexpr float kSubTxtR  = 0.80f,  kSubTxtG  = 0.77f,  kSubTxtB  = 0.68f,  kSubTxtA  = 0.95f;
constexpr float kHpR      = 0.84f,  kHpG      = 0.24f,  kHpB      = 0.24f,  kHpA      = 0.96f;
constexpr float kEnR      = 0.94f,  kEnG      = 0.72f,  kEnB      = 0.22f,  kEnA      = 0.96f;
constexpr float kObeliskR = 0.30f,  kObeliskG = 0.74f,  kObeliskB = 0.80f,  kObeliskA = 0.95f;
constexpr float kOutlineR = 0.02f,  kOutlineG = 0.03f,  kOutlineB = 0.06f,  kOutlineA = 0.95f;

constexpr float kBorderT = 1.25f;

inline void draw_rect(GeaiHostContext* ctx, float x, float y, float w, float h,
                      float r, float g, float b, float a) {
    if (ctx && ctx->emit_ui_rect && w > 1.0f && h > 1.0f) {
        ctx->emit_ui_rect(ctx->render_user, x, y, w, h, r, g, b, a);
    }
}

inline void draw_bordered_panel(GeaiHostContext* ctx, float x, float y, float w, float h,
                                float fr, float fg, float fb, float fa,
                                float br, float bg, float bb, float ba) {
    if (w <= 1.0f || h <= 1.0f) return;
    draw_rect(ctx, x, y, w, h, fr, fg, fb, fa);
    draw_rect(ctx, x, y, w, kBorderT, br, bg, bb, ba);
    draw_rect(ctx, x, y + h - kBorderT, w, kBorderT, br, bg, bb, ba);
    draw_rect(ctx, x, y + kBorderT, kBorderT, h - 2.0f * kBorderT, br, bg, bb, ba);
    draw_rect(ctx, x + w - kBorderT, y + kBorderT, kBorderT, h - 2.0f * kBorderT, br, bg, bb, ba);
}

inline void draw_image(GeaiHostContext* ctx, float x, float y, float w, float h,
                       uint32_t tex_id, float r, float g, float b, float a) {
    if (ctx && GEAI_HOST_HAS(ctx, emit_ui_image) && ctx->emit_ui_image &&
        tex_id != 0u && w > 1.0f && h > 1.0f) {
        ctx->emit_ui_image(ctx->render_user, x, y, w, h, tex_id, 0.0f, 0.0f, 1.0f, 1.0f, r, g, b, a);
    }
}

inline void draw_line(GeaiHostContext* ctx, float x0, float y0, float x1, float y1,
                      float r, float g, float b) {
    if (ctx && GEAI_HOST_HAS(ctx, emit_line_2d) && ctx->emit_line_2d) {
        ctx->emit_line_2d(ctx->render_user, x0, y0, x1, y1, r, g, b);
    }
}

inline void draw_text_ex(GeaiHostContext* ctx, float x, float y, float scale,
                         const char* text, float r, float g, float b, float a,
                         uint32_t align = GEAI_TEXT_ALIGN_LEFT,
                         uint32_t effect = GEAI_TEXT_EFFECT_OUTLINE,
                         float eff_offset = 0.75f) {
    if (!ctx || !text || text[0] == '\0') return;
    if (GEAI_HOST_HAS(ctx, emit_text_ex) && ctx->emit_text_ex) {
        GeaiTextStyle t{};
        t.x = x;
        t.y = y;
        t.scale = scale;
        t.r = r; t.g = g; t.b = b; t.a = a;
        t.align = align;
        if (effect == GEAI_TEXT_EFFECT_OUTLINE) {
            t.outline_thickness = eff_offset;
            t.outline_r = kOutlineR;
            t.outline_g = kOutlineG;
            t.outline_b = kOutlineB;
            t.outline_a = kOutlineA * a;
        } else if (effect == GEAI_TEXT_EFFECT_SHADOW) {
            t.shadow_dx = eff_offset;
            t.shadow_dy = eff_offset;
            t.shadow_r = kOutlineR;
            t.shadow_g = kOutlineG;
            t.shadow_b = kOutlineB;
            t.shadow_a = kOutlineA * a;
        }
        ctx->emit_text_ex(ctx->render_user, &t, text);
    } else if (ctx->emit_text) {
        GeaiDrawText t{};
        t.x = x;
        t.y = y;
        t.scale = scale;
        t.r = r; t.g = g; t.b = b; t.a = a;
        t.text = text;
        ctx->emit_text(ctx->render_user, &t);
    }
}

inline bool project_w2s(GeaiHostContext* ctx, float wx, float wy, float wz,
                        float* out_sx, float* out_sy, uint32_t* out_in_front) {
    if (!ctx || !GEAI_HOST_HAS(ctx, world_to_screen_3d) || !ctx->world_to_screen_3d) {
        return false;
    }
    float ndc_z = -1.0f;
    const int ok = ctx->world_to_screen_3d(ctx->render_user, wx, wy, wz, out_sx, out_sy, &ndc_z);
    if (out_in_front != nullptr) {
        *out_in_front = (ok != 0 && ndc_z >= 0.0f && ndc_z <= 1.0f) ? 1u : 0u;
    }
    return ok != 0;
}

inline void draw_bar(GeaiHostContext* ctx, float x, float y, float w, float h, float frac,
                     float fr, float fg, float fb, float fa) {
    draw_rect(ctx, x, y, w, h, kSlateDkR, kSlateDkG, kSlateDkB, 0.92f);
    const float fill_w = w * clampf(frac, 0.0f, 1.0f);
    if (fill_w > 1.0f && h > 1.0f) {
        draw_rect(ctx, x, y, fill_w, h, fr, fg, fb, fa);
        // Subtle specular sheen along top edge of bar
        if (h >= 4.0f) {
            draw_rect(ctx, x, y, fill_w, 1.2f,
                      clampf(fr + 0.16f, 0.0f, 1.0f),
                      clampf(fg + 0.16f, 0.0f, 1.0f),
                      clampf(fb + 0.16f, 0.0f, 1.0f),
                      0.45f * fa);
        }
    }
}

inline void draw_hero_card(GeaiHostContext* ctx, const SolarisState* st) {
    const float cx = 10.0f, cy = 10.0f, cw = 158.0f, ch = 46.0f;
    draw_bordered_panel(ctx, cx, cy, cw, ch,
                        kSlateBgR, kSlateBgG, kSlateBgB, kSlateBgA,
                        kGoldR, kGoldG, kGoldB, kGoldA);
    // Ornamental top accent bar
    draw_rect(ctx, cx + 2.0f, cy + 1.5f, cw - 4.0f, 1.6f, kGoldR, kGoldG, kGoldB, 0.45f);

    // Portrait frame
    const float px = cx + 6.0f, py = cy + 7.0f, ps = 32.0f;
    draw_bordered_panel(ctx, px, py, ps, ps,
                        kSlateDkR, kSlateDkG, kSlateDkB, 0.95f,
                        kGoldDimR, kGoldDimG, kGoldDimB, 0.90f);
    if (st->assets.tex_icon_hero != 0u) {
        draw_image(ctx, px + 2.0f, py + 2.0f, ps - 4.0f, ps - 4.0f,
                   st->assets.tex_icon_hero, 1.0f, 1.0f, 1.0f, 1.0f);
    } else {
        draw_rect(ctx, px + 6.0f, py + 6.0f, ps - 12.0f, ps - 12.0f,
                  kGoldR, kGoldG, kGoldB, 0.55f);
    }

    // Name & numeric HP
    const float tx = px + ps + 6.0f;
    const float bw = cw - (tx - cx) - 8.0f;
    draw_text_ex(ctx, tx, cy + 6.5f, 0.72f, "SOLARIS KNIGHT",
                 kGoldR, kGoldG, kGoldB, 1.0f,
                 GEAI_TEXT_ALIGN_LEFT, GEAI_TEXT_EFFECT_OUTLINE, 0.65f);

    char hp_buf[32];
    const int hp_cur = static_cast<int>(clampf(st->hp, 0.0f, st->max_hp) + 0.5f);
    const int hp_max = static_cast<int>(st->max_hp + 0.5f);
    std::snprintf(hp_buf, sizeof(hp_buf), "%d/%d", hp_cur, hp_max);
    draw_text_ex(ctx, tx + bw, cy + 15.0f, 0.62f, hp_buf,
                 kIvoryR, kIvoryG, kIvoryB, 0.95f,
                 GEAI_TEXT_ALIGN_RIGHT, GEAI_TEXT_EFFECT_SHADOW, 0.6f);

    // HP bar (crimson-coral)
    const float hp_frac = (st->max_hp > 0.0f) ? (st->hp / st->max_hp) : 0.0f;
    draw_text_ex(ctx, tx, cy + 15.0f, 0.60f, "HP",
                 kSubTxtR, kSubTxtG, kSubTxtB, 0.95f,
                 GEAI_TEXT_ALIGN_LEFT, GEAI_TEXT_EFFECT_SHADOW, 0.5f);
    draw_bar(ctx, tx, cy + 23.0f, bw, 6.5f, hp_frac, kHpR, kHpG, kHpB, kHpA);

    // Energy bar (solar-gold)
    const float en_frac = (st->max_energy > 0.0f) ? (st->energy / st->max_energy) : 0.0f;
    draw_bar(ctx, tx, cy + 32.5f, bw, 4.8f, en_frac, kEnR, kEnG, kEnB, kEnA);

    // Compact gold/kills line below card
    char meta_buf[40];
    std::snprintf(meta_buf, sizeof(meta_buf), "GOLD %u   KILLS %u", st->gold, st->kills);
    draw_text_ex(ctx, cx + 4.0f, cy + ch + 3.0f, 0.62f, meta_buf,
                 kSubTxtR, kSubTxtG, kSubTxtB, 0.95f,
                 GEAI_TEXT_ALIGN_LEFT, GEAI_TEXT_EFFECT_OUTLINE, 0.6f);
}

inline void draw_compass_and_objective(GeaiHostContext* ctx, const SolarisState* st) {
    // Dynamic scrolling horizontal Compass Bar centered at x=320, y=10, w=160, h=14
    const float cx = 320.0f;
    const float w = 160.0f;
    const float h = 14.0f;
    const float left = cx - w * 0.5f;
    const float top = 10.0f;

    draw_bordered_panel(ctx, left, top, w, h,
                        kSlateBgR, kSlateBgG, kSlateBgB, 0.80f,
                        kGoldDimR, kGoldDimG, kGoldDimB, 0.85f);

    // Center reticle tick
    draw_line(ctx, cx, top - 1.5f, cx, top + 3.5f, kGoldR, kGoldG, kGoldB);
    draw_line(ctx, cx, top + h - 3.0f, cx, top + h + 1.5f, kGoldR, kGoldG, kGoldB);

    struct Cardinal {
        float yaw;
        const char* label;
        bool is_north;
        bool is_major;
    };
    const Cardinal cardinals[8] = {
        {  0.0f,           "N",  true,  true  },
        {  kPi * 0.25f,    "NE", false, false },
        {  kPi * 0.5f,     "E",  false, true  },
        {  kPi * 0.75f,    "SE", false, false },
        {  kPi,            "S",  false, true  },
        { -kPi * 0.75f,    "SW", false, false },
        { -kPi * 0.5f,     "W",  false, true  },
        { -kPi * 0.25f,    "NW", false, false }
    };

    const float half_fov_rad = 1.35f;
    const float usable_half_w = w * 0.5f - 10.0f;
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float rel = wrap_angle(cardinals[i].yaw - st->cam_yaw);
        if (std::fabs(rel) > half_fov_rad) continue;
        const float sx = cx + (rel / half_fov_rad) * usable_half_w;
        const float edge_fade = 1.0f - clampf((std::fabs(rel) / half_fov_rad - 0.72f) / 0.28f, 0.0f, 1.0f);
        if (cardinals[i].is_major) {
            const float tr = cardinals[i].is_north ? kGoldR : kIvoryR;
            const float tg = cardinals[i].is_north ? kGoldG : kIvoryG;
            const float tb = cardinals[i].is_north ? kGoldB : kIvoryB;
            draw_text_ex(ctx, sx, top + 2.8f, 0.72f, cardinals[i].label,
                         tr, tg, tb, edge_fade,
                         GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.6f);
        } else {
            draw_line(ctx, sx, top + 4.5f, sx, top + 9.5f,
                      kGoldDimR * edge_fade, kGoldDimG * edge_fade, kGoldDimB * edge_fade);
        }
    }

    // Objective pill below compass: WAVE X/5, SCORE, Obelisk HP bar
    const float pw = 148.0f, ph = 23.0f;
    const float px = cx - pw * 0.5f;
    const float py = top + h + 3.0f;
    draw_bordered_panel(ctx, px, py, pw, ph,
                        kSlateBgR, kSlateBgG, kSlateBgB, 0.80f,
                        kGoldDimR, kGoldDimG, kGoldDimB, 0.80f);

    char wave_buf[24];
    std::snprintf(wave_buf, sizeof(wave_buf), "WAVE %u/%u", st->wave, kMaxWaves);
    draw_text_ex(ctx, px + 6.0f, py + 3.5f, 0.64f, wave_buf,
                 kGoldR, kGoldG, kGoldB, 1.0f,
                 GEAI_TEXT_ALIGN_LEFT, GEAI_TEXT_EFFECT_OUTLINE, 0.55f);

    char score_buf[28];
    std::snprintf(score_buf, sizeof(score_buf), "SCORE %u", st->score);
    draw_text_ex(ctx, px + pw - 6.0f, py + 3.5f, 0.64f, score_buf,
                 kIvoryR, kIvoryG, kIvoryB, 1.0f,
                 GEAI_TEXT_ALIGN_RIGHT, GEAI_TEXT_EFFECT_OUTLINE, 0.55f);

    const float ob_frac = (st->obelisk_max_hp > 0.0f) ? (st->obelisk_hp / st->obelisk_max_hp) : 0.0f;
    draw_bar(ctx, px + 6.0f, py + 14.0f, pw - 12.0f, 4.5f, ob_frac,
             kObeliskR, kObeliskG, kObeliskB, kObeliskA);
}

inline void world_to_minimap(float wx, float wz, float mcx, float mcy, float scale,
                             float* out_x, float* out_y) {
    *out_x = clampf(mcx + wx * scale, mcx - 29.0f, mcx + 29.0f);
    *out_y = clampf(mcy - (wz - 2.0f) * scale, mcy - 29.0f, mcy + 29.0f);
}

inline void draw_minimap_rect(GeaiHostContext* ctx, float min_x, float min_z,
                              float max_x, float max_z,
                              float mcx, float mcy, float scale,
                              float r, float g, float b, float a) {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    world_to_minimap(min_x, max_z, mcx, mcy, scale, &x0, &y0);
    world_to_minimap(max_x, min_z, mcx, mcy, scale, &x1, &y1);
    const float w = x1 - x0;
    const float h = y1 - y0;
    if (w > 1.0f && h > 1.0f) {
        draw_rect(ctx, x0, y0, w, h, r, g, b, a);
    }
}

inline void draw_minimap_and_toggle(GeaiHostContext* ctx, SolarisState* st) {
    const float mcx = 592.0f, mcy = 46.0f;
    const float ms = 64.0f;
    const float mx = mcx - ms * 0.5f;
    const float my = mcy - ms * 0.5f;
    const float scale = 0.90f;

    draw_bordered_panel(ctx, mx, my, ms, ms,
                        0.040f, 0.068f, 0.118f, 0.88f,
                        kGoldR, kGoldG, kGoldB, kGoldA);

    // Subtle sea horizon tint & architecture geometry
    draw_minimap_rect(ctx, -kViaductHalfW, kViaductZMin, kViaductHalfW, kViaductZMax,
                      mcx, mcy, scale, 0.34f, 0.39f, 0.48f, 0.85f);
    draw_minimap_rect(ctx, -kPlazaHalfW, kPlazaZMin, kPlazaHalfW, kPlazaZMax,
                      mcx, mcy, scale, 0.42f, 0.47f, 0.56f, 0.90f);
    draw_minimap_rect(ctx, -kFlankOuterX, kFlankZMin, -kFlankInnerX, kFlankZMax,
                      mcx, mcy, scale, 0.34f, 0.40f, 0.48f, 0.85f);
    draw_minimap_rect(ctx, kFlankInnerX, kFlankZMin, kFlankOuterX, kFlankZMax,
                      mcx, mcy, scale, 0.34f, 0.40f, 0.48f, 0.85f);
    draw_minimap_rect(ctx, -kStairHalfW, kStairZMin, kStairHalfW, kStairZMax,
                      mcx, mcy, scale, 0.50f, 0.52f, 0.58f, 0.90f);
    draw_minimap_rect(ctx, -kUpperHalfW, kUpperZMin, kUpperHalfW, kUpperZMax,
                      mcx, mcy, scale, 0.56f, 0.54f, 0.48f, 0.92f);

    // Sun Obelisk gold dot
    float ox = 0.0f, oy = 0.0f;
    world_to_minimap(kObeliskX, kObeliskZ, mcx, mcy, scale, &ox, &oy);
    draw_rect(ctx, ox - 2.2f, oy - 2.2f, 4.4f, 4.4f, kGoldR, kGoldG, kGoldB, 1.0f);

    // Relic Chest dots (cyan when closed, dim gold when opened)
    for (uint32_t i = 0u; i < kMaxChests; ++i) {
        float cx = 0.0f, cy = 0.0f;
        world_to_minimap(st->chests[i].x, st->chests[i].z, mcx, mcy, scale, &cx, &cy);
        if (st->chests[i].opened) {
            draw_rect(ctx, cx - 1.4f, cy - 1.4f, 2.8f, 2.8f, kGoldDimR, kGoldDimG, kGoldDimB, 0.70f);
        } else {
            draw_rect(ctx, cx - 1.6f, cy - 1.6f, 3.2f, 3.2f, 0.32f, 0.86f, 0.88f, 0.98f);
        }
    }

    // Living Enemy crimson dots
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        if (!st->enemies[i].alive) continue;
        float ex = 0.0f, ey = 0.0f;
        world_to_minimap(st->enemies[i].x, st->enemies[i].z, mcx, mcy, scale, &ex, &ey);
        if (st->enemies[i].kind == kEnemySkyDrake) {
            draw_rect(ctx, ex - 1.4f, ey - 1.4f, 2.8f, 2.8f, 0.96f, 0.42f, 0.24f, 0.98f);
        } else {
            draw_rect(ctx, ex - 1.6f, ey - 1.6f, 3.2f, 3.2f, 0.90f, 0.20f, 0.22f, 0.98f);
        }
    }

    // Hero dot & camera view cone rotated by st->cam_yaw
    float hx = 0.0f, hy = 0.0f;
    world_to_minimap(st->hx, st->hz, mcx, mcy, scale, &hx, &hy);
    const float cone_len = 13.0f;
    const float half_ang = 0.46f;
    const float a_l = st->cam_yaw - half_ang;
    const float a_r = st->cam_yaw + half_ang;
    const float lx = clampf(hx + std::sin(a_l) * cone_len, mcx - 30.0f, mcx + 30.0f);
    const float ly = clampf(hy - std::cos(a_l) * cone_len, mcy - 30.0f, mcy + 30.0f);
    const float rx = clampf(hx + std::sin(a_r) * cone_len, mcx - 30.0f, mcx + 30.0f);
    const float ry = clampf(hy - std::cos(a_r) * cone_len, mcy - 30.0f, mcy + 30.0f);
    draw_line(ctx, hx, hy, lx, ly, kGoldR, kGoldG, kGoldB);
    draw_line(ctx, hx, hy, rx, ry, kGoldR, kGoldG, kGoldB);
    draw_line(ctx, lx, ly, rx, ry, kGoldDimR, kGoldDimG, kGoldDimB);
    draw_rect(ctx, hx - 1.8f, hy - 1.8f, 3.6f, 3.6f, kIvoryR, kIvoryG, kIvoryB, 1.0f);

    // Compact Studio toggle button right below minimap
    if (GEAI_HOST_HAS(ctx, ui_button) && ctx->ui_button) {
        if (ctx->ui_button(ctx->render_user, 100u, mx, my + ms + 4.0f, ms, 15.0f,
                           "STUDIO [H]", 0.14f, 0.20f, 0.32f) != 0) {
            st->show_studio_panel = st->show_studio_panel ? 0u : 1u;
        }
    }
}

inline void draw_studio_panel(GeaiHostContext* ctx, SolarisState* st) {
    if (!st->show_studio_panel) return;
    const float px = 490.0f, py = 104.0f, pw = 142.0f, ph = 211.0f;
    draw_bordered_panel(ctx, px, py, pw, ph,
                        kSlateBgR, kSlateBgG, kSlateBgB, 0.90f,
                        kGoldR, kGoldG, kGoldB, kGoldA);
    draw_rect(ctx, px + 2.0f, py + 2.0f, pw - 4.0f, 15.0f,
              kSlateDkR, kSlateDkG, kSlateDkB, 0.95f);
    draw_text_ex(ctx, px + pw * 0.5f, py + 5.0f, 0.66f, "STUDIO CONTROLS",
                 kGoldR, kGoldG, kGoldB, 1.0f,
                 GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.55f);

    const float ix = px + 8.0f;
    const float iw = pw - 16.0f;
    float cur_y = py + 22.0f;

    if (GEAI_HOST_HAS(ctx, ui_slider) && ctx->ui_slider) {
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "TIME %.1fh", st->time_of_day);
        ctx->ui_slider(ctx->render_user, 101u, ix, cur_y, iw, 18.0f,
                       lbl, &st->time_of_day, 0.0f, 24.0f);
        cur_y += 23.0f;

        std::snprintf(lbl, sizeof(lbl), "DIST %.1fm", st->cam_dist);
        ctx->ui_slider(ctx->render_user, 102u, ix, cur_y, iw, 18.0f,
                       lbl, &st->cam_dist, 4.0f, 26.0f);
        cur_y += 23.0f;

        std::snprintf(lbl, sizeof(lbl), "FOV %.0f", st->cam_fov);
        ctx->ui_slider(ctx->render_user, 103u, ix, cur_y, iw, 18.0f,
                       lbl, &st->cam_fov, 45.0f, 85.0f);
        cur_y += 24.0f;
    } else {
        cur_y += 70.0f;
    }

    if (GEAI_HOST_HAS(ctx, ui_button) && ctx->ui_button) {
        static const char* const kCamNames[kCamModeCount] = {
            "CAM: ORBIT", "CAM: AIM", "CAM: FPS", "CAM: FREE"
        };
        const uint32_t cm = (st->cam_mode < kCamModeCount) ? st->cam_mode : 0u;
        if (ctx->ui_button(ctx->render_user, 104u, ix, cur_y, iw, 16.5f,
                           kCamNames[cm], 0.16f, 0.24f, 0.36f) != 0) {
            st->cam_mode = (st->cam_mode + 1u) % kCamModeCount;
            emit_event_safe(ctx, EV_MODE_CHANGED, 0u,
                            static_cast<float>(st->cam_mode),
                            static_cast<float>(st->shading_mode), 0.0f, 0.0f);
        }
        cur_y += 19.5f;

        const char* shade_lbl = (st->shading_mode == GEAI_SHADING_TOON) ? "SHADE: TOON" : "SHADE: PBR";
        if (ctx->ui_button(ctx->render_user, 105u, ix, cur_y, iw, 16.5f,
                           shade_lbl, 0.18f, 0.22f, 0.34f) != 0) {
            st->shading_mode = (st->shading_mode == GEAI_SHADING_TOON)
                ? static_cast<uint32_t>(GEAI_SHADING_PBR)
                : static_cast<uint32_t>(GEAI_SHADING_TOON);
            emit_event_safe(ctx, EV_MODE_CHANGED, 0u,
                            static_cast<float>(st->cam_mode),
                            static_cast<float>(st->shading_mode), 0.0f, 0.0f);
        }
        cur_y += 19.5f;

        const char* lock_lbl = st->cursor_locked ? "CURSOR: LOCKED" : "CURSOR: FREE";
        if (ctx->ui_button(ctx->render_user, 106u, ix, cur_y, iw, 16.5f,
                           lock_lbl, 0.15f, 0.21f, 0.32f) != 0) {
            st->cursor_toggle_req = 1u;
        }
        cur_y += 19.5f;

        if (ctx->ui_button(ctx->render_user, 107u, ix, cur_y, iw, 16.5f,
                           "SPAWN TOWER", 0.34f, 0.26f, 0.12f) != 0) {
            st->spawn_tower_req = 1u;
        }
        cur_y += 19.5f;

        const char* giz_lbl = st->show_debug_gizmos ? "GIZMOS: ON" : "GIZMOS: OFF";
        if (ctx->ui_button(ctx->render_user, 108u, ix, cur_y, iw, 16.5f,
                           giz_lbl, 0.16f, 0.22f, 0.30f) != 0) {
            st->show_debug_gizmos = st->show_debug_gizmos ? 0u : 1u;
        }
        cur_y += 19.5f;

        const uint32_t is_fs = (GEAI_HOST_HAS(ctx, window_info) && ctx->window_info != nullptr)
                                   ? ctx->window_info->is_fullscreen
                                   : 0u;
        const char* fs_lbl = is_fs ? "WINDOWED [F11]" : "FULLSCREEN [F11]";
        if (ctx->ui_button(ctx->render_user, 109u, ix, cur_y, iw, 16.5f,
                           fs_lbl, 0.14f, 0.26f, 0.34f) != 0) {
            if (GEAI_HOST_HAS(ctx, set_fullscreen) && ctx->set_fullscreen) {
                ctx->set_fullscreen(ctx->render_user, is_fs ? 0u : 1u);
            }
        }
    }
}

inline void draw_ability_dock_and_hints(GeaiHostContext* ctx, const SolarisState* st) {
    const float slot_s = 32.0f;
    const float gap = 8.0f;
    const float total_w = slot_s * 3.0f + gap * 2.0f;
    const float start_x = 320.0f - total_w * 0.5f;
    const float sy = 307.0f;

    const uint32_t icons[3] = {
        st->assets.tex_icon_bolt,
        st->assets.tex_icon_push,
        st->assets.tex_icon_meteor
    };
    static const char* const kKeys[3]  = { "1", "2", "3" };
    static const char* const kNames[3] = { "BOLT", "PUSH", "METEOR" };
    static const float kMaxCd[3] = { kAbilityCooldown[0], kAbilityCooldown[1], kAbilityCooldown[2] };

    for (uint32_t i = 0u; i < 3u; ++i) {
        const float sx = start_x + static_cast<float>(i) * (slot_s + gap);
        const bool active = (st->selected_ability == i);
        draw_bordered_panel(ctx, sx, sy, slot_s, slot_s,
                            kSlateBgR, kSlateBgG, kSlateBgB, 0.88f,
                            active ? kGoldR : kGoldDimR,
                            active ? kGoldG : kGoldDimG,
                            active ? kGoldB : kGoldDimB,
                            active ? 1.0f : 0.72f);

        if (icons[i] != 0u) {
            draw_image(ctx, sx + 3.0f, sy + 3.0f, slot_s - 6.0f, slot_s - 6.0f,
                       icons[i], 1.0f, 1.0f, 1.0f, active ? 1.0f : 0.82f);
        }

        // Cooldown overlay rising from bottom (guarded h > 1.0f!)
        const float cd = st->cooldown[i];
        if (cd > 0.01f && kMaxCd[i] > 0.0f) {
            const float cd_frac = clampf(cd / kMaxCd[i], 0.0f, 1.0f);
            const float cd_h = (slot_s - 4.0f) * cd_frac;
            if (cd_h > 1.0f) {
                draw_rect(ctx, sx + 2.0f, sy + slot_s - 2.0f - cd_h, slot_s - 4.0f, cd_h,
                          0.02f, 0.03f, 0.07f, 0.72f);
            }
            char cd_buf[16];
            std::snprintf(cd_buf, sizeof(cd_buf), "%.1f", cd);
            draw_text_ex(ctx, sx + slot_s * 0.5f, sy + slot_s * 0.5f - 4.0f, 0.68f, cd_buf,
                         kIvoryR, kIvoryG, kIvoryB, 1.0f,
                         GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.6f);
        }

        // Key badge
        draw_rect(ctx, sx + 2.0f, sy + 2.0f, 9.0f, 9.0f, kSlateDkR, kSlateDkG, kSlateDkB, 0.90f);
        draw_text_ex(ctx, sx + 6.5f, sy + 3.0f, 0.56f, kKeys[i],
                     active ? kGoldR : kIvoryR,
                     active ? kGoldG : kIvoryG,
                     active ? kGoldB : kIvoryB, 1.0f,
                     GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_NONE, 0.0f);

        // Short name below key
        draw_text_ex(ctx, sx + slot_s * 0.5f, sy + slot_s - 7.5f, 0.48f, kNames[i],
                     kSubTxtR, kSubTxtG, kSubTxtB, 0.92f,
                     GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.5f);
    }

    // Thin bottom controls bar centered using measure_text
    const char* hint = "Mouse: Look | LMB: Fire | Space: Jump | Wheel: Zoom | C: Cam | F11: Fullscreen | H: Studio";
    const float hint_scale = 0.60f;
    float tw = 360.0f;
    float th = 8.0f;
    if (GEAI_HOST_HAS(ctx, measure_text) && ctx->measure_text) {
        ctx->measure_text(ctx->render_user, hint, hint_scale, &tw, &th);
    }
    const float bar_w = clampf(tw + 16.0f, 120.0f, 628.0f);
    const float bar_h = clampf(th + 5.0f, 11.0f, 16.0f);
    const float bar_x = 320.0f - bar_w * 0.5f;
    const float bar_y = 356.0f - bar_h;
    draw_bordered_panel(ctx, bar_x, bar_y, bar_w, bar_h,
                        kSlateDkR, kSlateDkG, kSlateDkB, 0.80f,
                        kGoldDimR, kGoldDimG, kGoldDimB, 0.55f);
    draw_text_ex(ctx, 320.0f, bar_y + 2.8f, hint_scale, hint,
                 kSubTxtR, kSubTxtG, kSubTxtB, 0.96f,
                 GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_SHADOW, 0.5f);
}

inline void draw_crosshair(GeaiHostContext* ctx, const SolarisState* st) {
    if (st->cam_mode != kCamShoulderAim && st->cam_mode != kCamFirstPerson) return;
    const float cx = 320.0f, cy = 180.0f;
    const float gap = 4.0f, len = 5.5f;
    draw_line(ctx, cx - gap - len, cy, cx - gap, cy, kGoldR, kGoldG, kGoldB);
    draw_line(ctx, cx + gap, cy, cx + gap + len, cy, kGoldR, kGoldG, kGoldB);
    draw_line(ctx, cx, cy - gap - len, cx, cy - gap, kGoldR, kGoldG, kGoldB);
    draw_line(ctx, cx, cy + gap, cx, cy + gap + len, kGoldR, kGoldG, kGoldB);
    draw_rect(ctx, cx - 1.1f, cy - 1.1f, 2.2f, 2.2f, kIvoryR, kIvoryG, kIvoryB, 0.88f);
}

inline void draw_world_projections(GeaiHostContext* ctx, const SolarisState* st) {
    // Floating damage / score popups
    for (uint32_t i = 0u; i < kMaxPopups; ++i) {
        const FloatText& p = st->popups[i];
        if (!p.alive || p.max_life <= 0.0f) continue;
        float sx = 0.0f, sy = 0.0f;
        uint32_t in_front = 0u;
        if (!project_w2s(ctx, p.x, p.y, p.z, &sx, &sy, &in_front) || !in_front) continue;
        if (sx < 8.0f || sx > 632.0f || sy < 8.0f || sy > 352.0f) continue;
        const float alpha = clampf(1.0f - (p.life / p.max_life), 0.0f, 1.0f);
        draw_text_ex(ctx, sx, sy, 0.72f, p.text, p.r, p.g, p.b, alpha,
                     GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.65f);
    }

    // Compact HP bars above wounded enemies
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        const EnemyEntity& e = st->enemies[i];
        if (!e.alive || e.max_hp <= 0.0f || e.hp >= e.max_hp - 0.01f) continue;
        float sx = 0.0f, sy = 0.0f;
        uint32_t in_front = 0u;
        const float head_y = e.y + (e.kind == kEnemySkyDrake ? 1.4f : 2.65f);
        if (!project_w2s(ctx, e.x, head_y, e.z, &sx, &sy, &in_front) || !in_front) continue;
        if (sx < 16.0f || sx > 624.0f || sy < 16.0f || sy > 340.0f) continue;
        const float bw = 28.0f, bh = 3.8f;
        draw_bordered_panel(ctx, sx - bw * 0.5f - 1.2f, sy - 1.2f, bw + 2.4f, bh + 2.4f,
                            kSlateDkR, kSlateDkG, kSlateDkB, 0.85f,
                            kGoldDimR, kGoldDimG, kGoldDimB, 0.70f);
        draw_bar(ctx, sx - bw * 0.5f, sy, bw, bh, e.hp / e.max_hp, kHpR, kHpG, kHpB, 0.96f);
    }

    // [E] RELIC CHEST prompt above any closed chest within 4.0m of hero
    for (uint32_t i = 0u; i < kMaxChests; ++i) {
        const RelicChest& c = st->chests[i];
        if (c.opened) continue;
        const float dx = c.x - st->hx;
        const float dy = c.y - st->hy;
        const float dz = c.z - st->hz;
        if (dx * dx + dy * dy + dz * dz > 16.0f) continue;
        float sx = 0.0f, sy = 0.0f;
        uint32_t in_front = 0u;
        if (!project_w2s(ctx, c.x, c.y + 1.45f, c.z, &sx, &sy, &in_front) || !in_front) continue;
        if (sx < 40.0f || sx > 600.0f || sy < 20.0f || sy > 330.0f) continue;
        const float pw = 76.0f, ph = 13.0f;
        draw_bordered_panel(ctx, sx - pw * 0.5f, sy - ph * 0.5f, pw, ph,
                            kSlateBgR, kSlateBgG, kSlateBgB, 0.90f,
                            kGoldR, kGoldG, kGoldB, 0.95f);
        draw_text_ex(ctx, sx, sy - 3.6f, 0.62f, "[E] RELIC CHEST",
                     kGoldR, kGoldG, kGoldB, 1.0f,
                     GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.5f);
    }
}

inline void draw_end_modal(GeaiHostContext* ctx, SolarisState* st) {
    if (!st->game_over && !st->victory) return;

    // Soft translucent slate scrim
    draw_rect(ctx, 0.0f, 0.0f, 640.0f, 360.0f, 0.02f, 0.03f, 0.06f, 0.62f);

    const float mw = 240.0f, mh = 142.0f;
    const float mx = 320.0f - mw * 0.5f;
    const float my = 180.0f - mh * 0.5f;

    draw_bordered_panel(ctx, mx, my, mw, mh,
                        kSlateBgR, kSlateBgG, kSlateBgB, 0.96f,
                        kGoldR, kGoldG, kGoldB, 1.0f);
    draw_bordered_panel(ctx, mx + 4.0f, my + 4.0f, mw - 8.0f, mh - 8.0f,
                        kSlateDkR, kSlateDkG, kSlateDkB, 0.45f,
                        kGoldDimR, kGoldDimG, kGoldDimB, 0.72f);

    const bool win = (st->victory != 0u);
    draw_text_ex(ctx, 320.0f, my + 18.0f, 1.35f,
                 win ? "VICTORY!" : "CITADEL FALLEN",
                 win ? kGoldR : kHpR,
                 win ? kGoldG : kHpG,
                 win ? kGoldB : kHpB,
                 1.0f, GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.9f);

    draw_rect(ctx, mx + 36.0f, my + 44.0f, mw - 72.0f, 1.4f, kGoldDimR, kGoldDimG, kGoldDimB, 0.85f);

    char line1[48];
    std::snprintf(line1, sizeof(line1), "SCORE: %u   BEST: %u", st->score, st->high_score);
    draw_text_ex(ctx, 320.0f, my + 56.0f, 0.80f, line1,
                 kIvoryR, kIvoryG, kIvoryB, 1.0f,
                 GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.6f);

    char line2[48];
    std::snprintf(line2, sizeof(line2), "WAVE: %u/%u   KILLS: %u", st->wave, kMaxWaves, st->kills);
    draw_text_ex(ctx, 320.0f, my + 74.0f, 0.76f, line2,
                 kSubTxtR, kSubTxtG, kSubTxtB, 1.0f,
                 GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.55f);

    if (GEAI_HOST_HAS(ctx, ui_button) && ctx->ui_button) {
        if (ctx->ui_button(ctx->render_user, 200u, 320.0f - 54.0f, my + 98.0f, 108.0f, 24.0f,
                           "PLAY AGAIN", 0.34f, 0.26f, 0.12f) != 0) {
            st->restart_req = 1u;
        }
    }
}

} // namespace

namespace solaris {

int solaris_tick_hud(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 1;

    draw_world_projections(ctx, st);
    draw_crosshair(ctx, st);
    draw_hero_card(ctx, st);
    draw_compass_and_objective(ctx, st);
    if (GEAI_HOST_HAS(ctx, window_info) && ctx->window_info && ctx->window_info->framebuffer_w > 0u &&
        st->cursor_locked == 0u && st->show_studio_panel == 0u && !st->game_over && !st->victory) {
        const char* banner = "CURSOR FREE - CLICK SCREEN OR PRESS ESC/TAB TO LOOK";
        const float bscale = 0.62f;
        float btw = 240.0f;
        float bth = 8.0f;
        if (GEAI_HOST_HAS(ctx, measure_text) && ctx->measure_text) {
            ctx->measure_text(ctx->render_user, banner, bscale, &btw, &bth);
        }
        const float bw = clampf(btw + 18.0f, 160.0f, 420.0f);
        const float bh = clampf(bth + 6.0f, 13.0f, 18.0f);
        draw_bordered_panel(ctx, 320.0f - bw * 0.5f, 58.0f, bw, bh,
                            kSlateBgR, kSlateBgG, kSlateBgB, 0.88f,
                            kGoldR, kGoldG, kGoldB, 0.92f);
        draw_text_ex(ctx, 320.0f, 61.0f, bscale, banner,
                     kGoldR, kGoldG, kGoldB, 1.0f,
                     GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_OUTLINE, 0.55f);
    }
    draw_minimap_and_toggle(ctx, st);
    draw_studio_panel(ctx, st);
    draw_ability_dock_and_hints(ctx, st);
    draw_end_modal(ctx, st);

    return 0;
}

} // namespace solaris
