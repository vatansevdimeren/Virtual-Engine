#pragma once

#include "geai/types.hpp"

#include <cmath>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace geai::ui {

// ============================================================================
// Immediate-Mode UI Draw Commands & Theme
// ============================================================================

inline constexpr u32 kMouseLeft = 1u;

enum class DrawCmdKind : u8 {
    Rect = 0,
    BorderRect = 1,
    Text = 2,
};

struct UiDrawCmd {
    DrawCmdKind kind = DrawCmdKind::Rect;
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 w = 0.0f;
    f32 h = 0.0f;
    f32 scale = 1.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    char text[64]{};
};

static_assert(std::is_trivially_copyable_v<UiDrawCmd>, "UiDrawCmd must be trivially copyable");

struct UiInput {
    f32 mouse_x = 0.0f;
    f32 mouse_y = 0.0f;
    f32 screen_w = 640.0f;
    f32 screen_h = 360.0f;
    u32 mouse_buttons = 0u;
    u32 prev_mouse_buttons = 0u;
};

struct UiTheme {
    f32 panel[4]{0.07f, 0.09f, 0.14f, 0.92f};
    f32 border[4]{0.25f, 0.35f, 0.52f, 1.0f};
    f32 button[4]{0.14f, 0.18f, 0.28f, 1.0f};
    f32 hover[4]{0.22f, 0.32f, 0.48f, 1.0f};
    f32 active[4]{0.12f, 0.75f, 0.88f, 1.0f};
    f32 text[4]{0.95f, 0.96f, 1.0f, 1.0f};
    f32 padding = 8.0f;
    f32 font_scale = 1.0f;
};

// ============================================================================
// Zero-Heap Immediate-Mode UI Context
// ============================================================================

class UiContext {
public:
    void begin(const UiInput& in,
               UiDrawCmd* buf,
               u32 cap,
               const UiTheme& theme = {}) noexcept {
        input_ = in;
        buf_ = buf;
        cap_ = cap;
        count_ = 0u;
        theme_ = theme;
        hot_id_ = 0u;
        in_panel_ = false;
        cursor_x_ = theme_.padding;
        cursor_y_ = theme_.padding;
        content_w_ = (in.screen_w > 2.0f * theme_.padding)
                         ? (in.screen_w - 2.0f * theme_.padding)
                         : 0.0f;

        // Clear stale active widget if mouse is completely idle across frames.
        if (!mouse_down() && !prev_mouse_down()) {
            active_id_ = 0u;
        }
    }

    void begin_panel(f32 x, f32 y, f32 w, f32 h, const char* title = nullptr) noexcept {
        push_rect(x, y, w, h, theme_.panel);
        push_border_rect(x, y, w, h, theme_.border);

        in_panel_ = true;
        cursor_x_ = x + theme_.padding;
        cursor_y_ = y + theme_.padding;
        content_w_ = (w > 2.0f * theme_.padding) ? (w - 2.0f * theme_.padding) : 0.0f;

        if (title != nullptr && title[0] != '\0') {
            push_text(cursor_x_, cursor_y_, theme_.font_scale, theme_.text, title);
            cursor_y_ += line_height() + theme_.padding * 0.5f;
            push_rect(cursor_x_, cursor_y_, content_w_, 1.0f, theme_.border);
            cursor_y_ += theme_.padding * 0.5f + 1.0f;
        }
    }

    void end_panel() noexcept {
        in_panel_ = false;
    }

    void label(const char* text) noexcept {
        if (text != nullptr && text[0] != '\0') {
            push_text(cursor_x_, cursor_y_, theme_.font_scale, theme_.text, text);
        }
        cursor_y_ += line_height() + theme_.padding * 0.5f;
    }

    bool button(u32 id, const char* label_text, f32 w = 0.0f, f32 h = 24.0f) noexcept {
        const f32 bw = (w > 0.0f) ? w : (content_w_ > 0.0f ? content_w_ : 120.0f);
        const f32 bh = (h > 0.0f) ? h : 24.0f;
        const f32 bx = cursor_x_;
        const f32 by = cursor_y_;

        const bool hovered = point_in_rect(input_.mouse_x, input_.mouse_y, bx, by, bw, bh);
        if (hovered) {
            hot_id_ = id;
            if (mouse_pressed()) {
                active_id_ = id;
            }
        }

        bool clicked = false;
        if (active_id_ == id && mouse_released()) {
            clicked = hovered;
            active_id_ = 0u;
        }

        const f32* bg = theme_.button;
        if (active_id_ == id && hovered) {
            bg = theme_.active;
        } else if (hovered) {
            bg = theme_.hover;
        }

        push_rect(bx, by, bw, bh, bg);
        push_border_rect(bx, by, bw, bh, theme_.border);

        if (label_text != nullptr && label_text[0] != '\0') {
            const f32 text_y = by + (bh - line_height()) * 0.5f;
            push_text(bx + theme_.padding, text_y, theme_.font_scale, theme_.text, label_text);
        }

        cursor_y_ += bh + theme_.padding;
        return clicked;
    }

    bool slider(u32 id,
                const char* label_text,
                f32& value,
                f32 min_v,
                f32 max_v,
                f32 w = 160.0f) noexcept {
        if (label_text != nullptr && label_text[0] != '\0') {
            push_text(cursor_x_, cursor_y_, theme_.font_scale, theme_.text, label_text);
            cursor_y_ += line_height() + 2.0f;
        }

        const f32 sw = (w > 0.0f) ? w : (content_w_ > 0.0f ? content_w_ : 160.0f);
        const f32 sh = 16.0f;
        const f32 sx = cursor_x_;
        const f32 sy = cursor_y_;

        const bool hovered = point_in_rect(input_.mouse_x, input_.mouse_y, sx, sy, sw, sh);
        if (hovered) {
            hot_id_ = id;
            if (mouse_pressed()) {
                active_id_ = id;
            }
        }

        bool changed = false;
        if (active_id_ == id) {
            if (mouse_down()) {
                const f32 t = clamp01((input_.mouse_x - sx) / sw);
                const f32 new_val = min_v + (max_v - min_v) * t;
                if (new_val != value) {
                    value = new_val;
                    changed = true;
                }
            }
            if (mouse_released() || !mouse_down()) {
                active_id_ = 0u;
            }
        }

        const f32 span = max_v - min_v;
        const f32 ratio = (span > 0.0f) ? clamp01((value - min_v) / span) : 0.0f;

        push_rect(sx, sy, sw, sh, theme_.button);
        if (ratio > 0.0f) {
            push_rect(sx, sy, sw * ratio, sh,
                      (active_id_ == id || hovered) ? theme_.active : theme_.hover);
        }
        push_border_rect(sx, sy, sw, sh, theme_.border);

        const f32 knob_w = 6.0f;
        const f32 knob_x = sx + (sw - knob_w) * ratio;
        push_rect(knob_x, sy, knob_w, sh, theme_.text);

        cursor_y_ += sh + theme_.padding;
        return changed;
    }

    bool checkbox(u32 id, const char* label_text, bool& checked) noexcept {
        const f32 box = 16.0f;
        const f32 bx = cursor_x_;
        const f32 by = cursor_y_;

        f32 hit_w = box;
        if (label_text != nullptr && label_text[0] != '\0') {
            const usize len = std::strlen(label_text);
            hit_w += 6.0f + static_cast<f32>(len) * 8.0f * theme_.font_scale;
        }

        const bool hovered = point_in_rect(input_.mouse_x, input_.mouse_y, bx, by, hit_w, box);
        if (hovered) {
            hot_id_ = id;
            if (mouse_pressed()) {
                active_id_ = id;
            }
        }

        bool toggled = false;
        if (active_id_ == id && mouse_released()) {
            if (hovered) {
                checked = !checked;
                toggled = true;
            }
            active_id_ = 0u;
        }

        push_rect(bx, by, box, box, hovered ? theme_.hover : theme_.button);
        push_border_rect(bx, by, box, box, theme_.border);
        if (checked) {
            push_rect(bx + 3.0f, by + 3.0f, box - 6.0f, box - 6.0f, theme_.active);
        }

        if (label_text != nullptr && label_text[0] != '\0') {
            const f32 text_y = by + (box - line_height()) * 0.5f;
            push_text(bx + box + 6.0f, text_y, theme_.font_scale, theme_.text, label_text);
        }

        cursor_y_ += box + theme_.padding;
        return toggled;
    }

    void progress_bar(f32 ratio,
                      f32 w,
                      f32 h,
                      f32 r,
                      f32 g,
                      f32 b,
                      const char* overlay = nullptr) noexcept {
        const f32 clamped = clamp01(ratio);
        const f32 bw = (w > 0.0f) ? w : (content_w_ > 0.0f ? content_w_ : 160.0f);
        const f32 bh = (h > 0.0f) ? h : 16.0f;
        const f32 bx = cursor_x_;
        const f32 by = cursor_y_;

        push_rect(bx, by, bw, bh, theme_.button);
        if (clamped > 0.0f) {
            const f32 fill[4]{r, g, b, 1.0f};
            push_rect(bx, by, bw * clamped, bh, fill);
        }
        push_border_rect(bx, by, bw, bh, theme_.border);

        if (overlay != nullptr && overlay[0] != '\0') {
            const f32 text_y = by + (bh - line_height()) * 0.5f;
            push_text(bx + 4.0f, text_y, theme_.font_scale, theme_.text, overlay);
        }

        cursor_y_ += bh + theme_.padding;
    }

    i32 slot_grid(u32 base_id,
                  u32 cols,
                  u32 rows,
                  f32 cell_px,
                  const u16* counts,
                  i32 selected_idx = -1) noexcept {
        if (cols == 0u || rows == 0u || cell_px <= 0.0f) {
            return -1;
        }

        constexpr f32 kGap = 4.0f;
        i32 clicked_idx = -1;

        for (u32 row = 0u; row < rows; ++row) {
            for (u32 col = 0u; col < cols; ++col) {
                const u32 flat_u = row * cols + col;
                const i32 idx = static_cast<i32>(flat_u);
                const u32 cid = base_id + flat_u;
                const f32 cx = cursor_x_ + static_cast<f32>(col) * (cell_px + kGap);
                const f32 cy = cursor_y_ + static_cast<f32>(row) * (cell_px + kGap);

                const bool hovered = point_in_rect(input_.mouse_x, input_.mouse_y, cx, cy, cell_px, cell_px);
                if (hovered) {
                    hot_id_ = cid;
                    if (mouse_pressed()) {
                        active_id_ = cid;
                    }
                }

                if (active_id_ == cid && mouse_released()) {
                    if (hovered) {
                        clicked_idx = idx;
                    }
                    active_id_ = 0u;
                }

                const f32* bg = theme_.button;
                if (active_id_ == cid && hovered) {
                    bg = theme_.active;
                } else if (hovered) {
                    bg = theme_.hover;
                }

                push_rect(cx, cy, cell_px, cell_px, bg);
                push_border_rect(cx, cy, cell_px, cell_px,
                                 (idx == selected_idx) ? theme_.active : theme_.border);

                if (counts != nullptr && counts[flat_u] > 0u) {
                    char num_buf[16]{};
                    format_u16(counts[flat_u], num_buf);
                    push_text(cx + 3.0f, cy + 3.0f, theme_.font_scale, theme_.text, num_buf);
                }
            }
        }

        cursor_y_ += static_cast<f32>(rows) * (cell_px + kGap) + theme_.padding;
        return clicked_idx;
    }

    u32 command_count() const noexcept { return count_; }
    const UiDrawCmd* commands() const noexcept { return buf_; }

    template <typename RendererT>
    void flush_to_renderer(RendererT& renderer) const {
        if (buf_ == nullptr) {
            return;
        }
        for (u32 i = 0u; i < count_; ++i) {
            const UiDrawCmd& c = buf_[i];
            if (c.kind == DrawCmdKind::Rect) {
                renderer.draw_ui_rect_screen(c.x, c.y, c.w, c.h, c.r, c.g, c.b, c.a);
            } else if (c.kind == DrawCmdKind::BorderRect) {
                renderer.draw_ui_rect_screen(c.x, c.y, c.w, 1.0f, c.r, c.g, c.b, c.a);
                renderer.draw_ui_rect_screen(c.x, c.y + c.h - 1.0f, c.w, 1.0f, c.r, c.g, c.b, c.a);
                renderer.draw_ui_rect_screen(c.x, c.y, 1.0f, c.h, c.r, c.g, c.b, c.a);
                renderer.draw_ui_rect_screen(c.x + c.w - 1.0f, c.y, 1.0f, c.h, c.r, c.g, c.b, c.a);
            } else if (c.kind == DrawCmdKind::Text) {
                renderer.draw_text_screen(c.x, c.y, c.scale, c.r, c.g, c.b, c.a,
                                          std::string_view{c.text});
            }
        }
    }

private:
    static f32 clamp01(f32 v) noexcept {
        if (std::isnan(v) || v <= 0.0f) {
            return 0.0f;
        }
        if (v >= 1.0f) {
            return 1.0f;
        }
        return v;
    }

    static bool point_in_rect(f32 px, f32 py, f32 rx, f32 ry, f32 rw, f32 rh) noexcept {
        return px >= rx && px <= (rx + rw) && py >= ry && py <= (ry + rh);
    }

    static void format_u16(u16 val, char (&out)[16]) noexcept {
        char rev[8]{};
        u32 n = 0u;
        if (val == 0u) {
            rev[n++] = '0';
        } else {
            while (val > 0u) {
                rev[n++] = static_cast<char>('0' + (val % 10u));
                val = static_cast<u16>(val / 10u);
            }
        }
        for (u32 i = 0u; i < n; ++i) {
            out[i] = rev[n - 1u - i];
        }
        out[n] = '\0';
    }

    f32 line_height() const noexcept {
        return 10.0f * theme_.font_scale;
    }

    bool mouse_down() const noexcept { return (input_.mouse_buttons & kMouseLeft) != 0u; }
    bool prev_mouse_down() const noexcept { return (input_.prev_mouse_buttons & kMouseLeft) != 0u; }
    bool mouse_pressed() const noexcept { return mouse_down() && !prev_mouse_down(); }
    bool mouse_released() const noexcept { return !mouse_down() && prev_mouse_down(); }

    void push_rect(f32 x, f32 y, f32 w, f32 h, const f32 rgba[4]) noexcept {
        if (buf_ == nullptr || count_ >= cap_) {
            return;
        }
        UiDrawCmd& c = buf_[count_++];
        c.kind = DrawCmdKind::Rect;
        c.x = x;
        c.y = y;
        c.w = w;
        c.h = h;
        c.scale = 1.0f;
        c.r = rgba[0];
        c.g = rgba[1];
        c.b = rgba[2];
        c.a = rgba[3];
        c.text[0] = '\0';
    }

    void push_border_rect(f32 x, f32 y, f32 w, f32 h, const f32 rgba[4]) noexcept {
        if (buf_ == nullptr || count_ >= cap_) {
            return;
        }
        UiDrawCmd& c = buf_[count_++];
        c.kind = DrawCmdKind::BorderRect;
        c.x = x;
        c.y = y;
        c.w = w;
        c.h = h;
        c.scale = 1.0f;
        c.r = rgba[0];
        c.g = rgba[1];
        c.b = rgba[2];
        c.a = rgba[3];
        c.text[0] = '\0';
    }

    void push_text(f32 x, f32 y, f32 scale, const f32 rgba[4], const char* text) noexcept {
        if (buf_ == nullptr || count_ >= cap_ || text == nullptr) {
            return;
        }
        UiDrawCmd& c = buf_[count_++];
        c.kind = DrawCmdKind::Text;
        c.x = x;
        c.y = y;
        c.w = 0.0f;
        c.h = 0.0f;
        c.scale = scale;
        c.r = rgba[0];
        c.g = rgba[1];
        c.b = rgba[2];
        c.a = rgba[3];

        usize i = 0u;
        for (; i + 1u < sizeof(c.text) && text[i] != '\0'; ++i) {
            c.text[i] = text[i];
        }
        c.text[i] = '\0';
    }

    UiInput input_{};
    UiTheme theme_{};
    UiDrawCmd* buf_ = nullptr;
    u32 cap_ = 0u;
    u32 count_ = 0u;
    u32 hot_id_ = 0u;
    u32 active_id_ = 0u;
    f32 cursor_x_ = 0.0f;
    f32 cursor_y_ = 0.0f;
    f32 content_w_ = 0.0f;
    bool in_panel_ = false;
};

}  // namespace geai::ui
