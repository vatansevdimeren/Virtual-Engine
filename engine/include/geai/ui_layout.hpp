#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace geai::ui_hd {

// ============================================================================
// Core Geometry & Color Types
// ============================================================================

struct Rect {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 w = 0.0f;
    f32 h = 0.0f;

    constexpr bool contains(f32 px, f32 py) const noexcept {
        return px >= x && px < (x + w) && py >= y && py < (y + h);
    }

    constexpr f32 right() const noexcept { return x + w; }
    constexpr f32 bottom() const noexcept { return y + h; }

    constexpr Rect inset(f32 p) const noexcept {
        const f32 nw = w - 2.0f * p;
        const f32 nh = h - 2.0f * p;
        return {
            x + p,
            y + p,
            nw > 0.0f ? nw : 0.0f,
            nh > 0.0f ? nh : 0.0f,
        };
    }

    constexpr bool operator==(const Rect& rhs) const noexcept = default;
};

struct ColorRGBA {
    f32 r = 0.0f;
    f32 g = 0.0f;
    f32 b = 0.0f;
    f32 a = 1.0f;

    constexpr bool operator==(const ColorRGBA& rhs) const noexcept = default;
};

struct Padding {
    f32 left = 0.0f;
    f32 top = 0.0f;
    f32 right = 0.0f;
    f32 bottom = 0.0f;

    static constexpr Padding uniform(f32 p) noexcept { return {p, p, p, p}; }

    constexpr f32 horizontal() const noexcept { return left + right; }
    constexpr f32 vertical() const noexcept { return top + bottom; }
};

// ============================================================================
// Draw Commands & Input
// ============================================================================

struct UiDrawCmd {
    enum class Kind : u8 {
        Rect,
        NineSlice,
        Text,
        ClipPush,
        ClipPop,
    };

    Kind kind = Kind::Rect;
    Rect rect{};
    ColorRGBA color{};
    u32 texture_id = 0;
    f32 border_px = 0.0f;
    f32 text_scale = 1.0f;
    std::string text;
};

struct UiInput {
    f32 mouse_x = 0.0f;
    f32 mouse_y = 0.0f;
    bool mouse_down = false;
    bool mouse_pressed = false;
    bool mouse_released = false;
    f32 wheel_delta = 0.0f;
};

// ============================================================================
// Flex & Grid Layout System
// ============================================================================

enum class LayoutDirection : u8 {
    Row,
    Column,
};

enum class Align : u8 {
    Start,
    Center,
    End,
    Stretch,
};

struct LayoutNode {
    f32 min_w = 0.0f;
    f32 min_h = 0.0f;
    f32 fixed_w = 0.0f;
    f32 fixed_h = 0.0f;
    f32 flex_grow = 0.0f;
    Rect resolved{};
};

struct FlexContainer {
    LayoutDirection direction = LayoutDirection::Row;
    Align align_items = Align::Stretch;
    Padding padding{};
    f32 gap = 0.0f;
    std::vector<LayoutNode> children;
};

struct GridLayout {
    u32 columns = 1;
    f32 row_height = 32.0f;
    f32 gap = 0.0f;
    Padding padding{};
};

inline std::vector<Rect> resolve_layout(const Rect& bounds, FlexContainer& container) {
    const usize count = container.children.size();
    std::vector<Rect> results;
    results.reserve(count);
    if (count == 0u) {
        return results;
    }

    const f32 inner_x = bounds.x + container.padding.left;
    const f32 inner_y = bounds.y + container.padding.top;
    const f32 inner_w = std::max(0.0f, bounds.w - container.padding.horizontal());
    const f32 inner_h = std::max(0.0f, bounds.h - container.padding.vertical());

    const bool is_row = (container.direction == LayoutDirection::Row);
    const f32 total_gap = container.gap * static_cast<f32>(count > 1u ? count - 1u : 0u);
    const f32 main_avail = std::max(0.0f, (is_row ? inner_w : inner_h) - total_gap);
    const f32 cross_avail = is_row ? inner_h : inner_w;
    const f32 cross_origin = is_row ? inner_y : inner_x;

    f32 used_base = 0.0f;
    f32 total_grow = 0.0f;
    for (const LayoutNode& child : container.children) {
        const f32 base_main = is_row ? std::max(child.fixed_w, child.min_w)
                                     : std::max(child.fixed_h, child.min_h);
        used_base += base_main;
        if (child.flex_grow > 0.0f) {
            total_grow += child.flex_grow;
        }
    }

    const f32 remaining = std::max(0.0f, main_avail - used_base);
    f32 cursor = is_row ? inner_x : inner_y;

    for (LayoutNode& child : container.children) {
        const f32 base_main = is_row ? std::max(child.fixed_w, child.min_w)
                                     : std::max(child.fixed_h, child.min_h);
        const f32 grow = child.flex_grow > 0.0f ? child.flex_grow : 0.0f;
        const f32 extra = (total_grow > 0.0f && grow > 0.0f)
                              ? remaining * (grow / total_grow)
                              : 0.0f;
        const f32 main_size = base_main + extra;

        const f32 base_cross = is_row ? std::max(child.fixed_h, child.min_h)
                                      : std::max(child.fixed_w, child.min_w);

        f32 cross_size = cross_avail;
        if (container.align_items == Align::Stretch) {
            cross_size = std::max(base_cross, cross_avail);
        } else {
            cross_size = base_cross > 0.0f ? std::min(base_cross, cross_avail) : cross_avail;
        }

        f32 cross_pos = cross_origin;
        switch (container.align_items) {
            case Align::Start:
            case Align::Stretch:
                cross_pos = cross_origin;
                break;
            case Align::Center:
                cross_pos = cross_origin + (cross_avail - cross_size) * 0.5f;
                break;
            case Align::End:
                cross_pos = cross_origin + (cross_avail - cross_size);
                break;
        }

        const Rect r = is_row ? Rect{cursor, cross_pos, main_size, cross_size}
                              : Rect{cross_pos, cursor, cross_size, main_size};
        child.resolved = r;
        results.push_back(r);
        cursor += main_size + container.gap;
    }

    return results;
}

inline std::vector<Rect> resolve_layout(const Rect& bounds, const GridLayout& grid, usize item_count) {
    std::vector<Rect> results;
    results.reserve(item_count);
    if (item_count == 0u) {
        return results;
    }

    const u32 cols = grid.columns > 0u ? grid.columns : 1u;
    const f32 inner_x = bounds.x + grid.padding.left;
    const f32 inner_y = bounds.y + grid.padding.top;
    const f32 inner_w = std::max(0.0f, bounds.w - grid.padding.horizontal());
    const f32 total_gap_x = grid.gap * static_cast<f32>(cols > 1u ? cols - 1u : 0u);
    const f32 cell_w = std::max(0.0f, (inner_w - total_gap_x) / static_cast<f32>(cols));
    const f32 cell_h = std::max(0.0f, grid.row_height);

    for (usize i = 0; i < item_count; ++i) {
        const u32 col = static_cast<u32>(i % cols);
        const u32 row = static_cast<u32>(i / cols);
        results.push_back(Rect{
            inner_x + static_cast<f32>(col) * (cell_w + grid.gap),
            inner_y + static_cast<f32>(row) * (cell_h + grid.gap),
            cell_w,
            cell_h,
        });
    }

    return results;
}

// ============================================================================
// Immediate-Mode UI Context
// ============================================================================

struct UiTheme {
    ColorRGBA panel_bg{0.11f, 0.13f, 0.17f, 0.95f};
    ColorRGBA panel_border{0.32f, 0.37f, 0.46f, 1.0f};
    ColorRGBA button_normal{0.20f, 0.24f, 0.30f, 1.0f};
    ColorRGBA button_hovered{0.30f, 0.36f, 0.46f, 1.0f};
    ColorRGBA button_active{0.16f, 0.46f, 0.80f, 1.0f};
    ColorRGBA accent{0.22f, 0.62f, 0.96f, 1.0f};
    ColorRGBA track_bg{0.08f, 0.10f, 0.14f, 1.0f};
    ColorRGBA row_hover{0.24f, 0.28f, 0.36f, 1.0f};
    ColorRGBA row_selected{0.18f, 0.42f, 0.72f, 1.0f};
    ColorRGBA text_color{0.94f, 0.96f, 0.98f, 1.0f};
};

class UiContext {
public:
    UiTheme theme{};

    void begin_frame(f32 screen_w, f32 screen_h, const UiInput& input) {
        m_screen_w = screen_w;
        m_screen_h = screen_h;
        m_input = input;
        m_hot_id = 0u;
        m_cmds.clear();
        m_frame_open = true;
    }

    const std::vector<UiDrawCmd>& end_frame() {
        if (m_input.mouse_released || !m_input.mouse_down) {
            m_active_id = 0u;
        }
        m_frame_open = false;
        return m_cmds;
    }

    u32 hot_id() const noexcept { return m_hot_id; }
    u32 active_id() const noexcept { return m_active_id; }
    f32 screen_width() const noexcept { return m_screen_w; }
    f32 screen_height() const noexcept { return m_screen_h; }
    bool is_frame_open() const noexcept { return m_frame_open; }

    void panel(Rect r, ColorRGBA bg, ColorRGBA border, f32 border_px = 2.0f) {
        emit_rect(r, bg);
        if (border_px > 0.0f && border.a > 0.0f) {
            const f32 t = std::min({border_px, r.w * 0.5f, r.h * 0.5f});
            if (t > 0.0f) {
                emit_rect({r.x, r.y, r.w, t}, border);                   // top
                emit_rect({r.x, r.bottom() - t, r.w, t}, border);        // bottom
                emit_rect({r.x, r.y + t, t, r.h - 2.0f * t}, border);    // left
                emit_rect({r.right() - t, r.y + t, t, r.h - 2.0f * t}, border); // right
            }
        }
    }

    void nine_slice(Rect r, u32 tex_id, f32 border_px, ColorRGBA tint) {
        UiDrawCmd cmd{};
        cmd.kind = UiDrawCmd::Kind::NineSlice;
        cmd.rect = r;
        cmd.color = tint;
        cmd.texture_id = tex_id;
        cmd.border_px = border_px;
        m_cmds.push_back(std::move(cmd));
    }

    void label(Rect r, std::string_view text, f32 scale, ColorRGBA color) {
        UiDrawCmd cmd{};
        cmd.kind = UiDrawCmd::Kind::Text;
        cmd.rect = r;
        cmd.color = color;
        cmd.text_scale = scale;
        cmd.text.assign(text);
        m_cmds.push_back(std::move(cmd));
    }

    bool button(u32 id, Rect r, std::string_view text) {
        const bool hovered = r.contains(m_input.mouse_x, m_input.mouse_y);
        if (hovered) {
            m_hot_id = id;
            if (m_input.mouse_pressed && m_active_id == 0u) {
                m_active_id = id;
            }
        }

        const bool active = (m_active_id == id);
        const bool clicked = active && m_input.mouse_released && hovered;

        ColorRGBA bg = theme.button_normal;
        if (active) {
            bg = theme.button_active;
        } else if (hovered) {
            bg = theme.button_hovered;
        }

        panel(r, bg, theme.panel_border, 1.5f);
        if (!text.empty()) {
            label(r, text, 1.0f, theme.text_color);
        }
        return clicked;
    }

    bool slider(u32 id, Rect r, f32& value, f32 min_v, f32 max_v, std::string_view text) {
        const f32 span = max_v - min_v;
        const bool valid_range = (span > 0.0f);

        const bool hovered = r.contains(m_input.mouse_x, m_input.mouse_y);
        if (hovered) {
            m_hot_id = id;
            if (m_input.mouse_pressed && m_active_id == 0u) {
                m_active_id = id;
            }
        }

        bool changed = false;
        if (valid_range && m_active_id == id && (m_input.mouse_down || m_input.mouse_pressed)) {
            const f32 t = r.w > 0.0f ? std::clamp((m_input.mouse_x - r.x) / r.w, 0.0f, 1.0f) : 0.0f;
            const f32 new_value = min_v + t * span;
            if (std::fabs(new_value - value) > 1e-6f) {
                value = new_value;
                changed = true;
            }
        }

        const f32 frac = valid_range ? std::clamp((value - min_v) / span, 0.0f, 1.0f) : 0.0f;
        panel(r, theme.track_bg, theme.panel_border, 1.0f);

        const Rect fill{r.x, r.y, r.w * frac, r.h};
        if (fill.w > 0.0f) {
            emit_rect(fill, (m_active_id == id) ? theme.button_active : theme.accent);
        }

        const f32 thumb_w = std::min(12.0f, r.w);
        const f32 thumb_x = std::clamp(r.x + r.w * frac - thumb_w * 0.5f, r.x, r.right() - thumb_w);
        emit_rect({thumb_x, r.y, thumb_w, r.h}, hovered ? theme.button_hovered : theme.text_color);

        if (!text.empty()) {
            label(r, text, 1.0f, theme.text_color);
        }
        return changed;
    }

    bool checkbox(u32 id, Rect r, bool& checked, std::string_view text) {
        const bool hovered = r.contains(m_input.mouse_x, m_input.mouse_y);
        if (hovered) {
            m_hot_id = id;
            if (m_input.mouse_pressed && m_active_id == 0u) {
                m_active_id = id;
            }
        }

        const bool active = (m_active_id == id);
        const bool toggled = active && m_input.mouse_released && hovered;
        if (toggled) {
            checked = !checked;
        }

        const f32 box_size = std::min(r.w, r.h);
        const Rect box{r.x, r.y + (r.h - box_size) * 0.5f, box_size, box_size};
        panel(box, hovered ? theme.button_hovered : theme.track_bg, theme.panel_border, 1.5f);
        if (checked) {
            emit_rect(box.inset(std::max(2.0f, box_size * 0.22f)), theme.accent);
        }

        if (!text.empty()) {
            const f32 gap = 6.0f;
            const Rect text_rect{
                box.right() + gap,
                r.y,
                std::max(0.0f, r.right() - (box.right() + gap)),
                r.h,
            };
            label(text_rect, text, 1.0f, theme.text_color);
        }
        return toggled;
    }

    void progress_bar(Rect r, f32 fraction, ColorRGBA fill, ColorRGBA bg) {
        const f32 clamped = std::clamp(fraction, 0.0f, 1.0f);
        emit_rect(r, bg);
        if (clamped > 0.0f && r.w > 0.0f && r.h > 0.0f) {
            emit_rect({r.x, r.y, r.w * clamped, r.h}, fill);
        }
    }

    bool scroll_list(u32 id,
                     Rect r,
                     f32& scroll_y,
                     f32 item_height,
                     const std::vector<std::string>& items,
                     i32& selected_index) {
        const f32 safe_item_h = item_height > 0.0f ? item_height : 1.0f;
        const f32 content_h = static_cast<f32>(items.size()) * safe_item_h;
        const f32 max_scroll = std::max(0.0f, content_h - r.h);

        bool changed = false;
        const bool hovered = r.contains(m_input.mouse_x, m_input.mouse_y);
        if (hovered) {
            m_hot_id = id;
            if (m_input.wheel_delta != 0.0f) {
                const f32 old_scroll = scroll_y;
                scroll_y = std::clamp(scroll_y - m_input.wheel_delta * safe_item_h, 0.0f, max_scroll);
                if (std::fabs(scroll_y - old_scroll) > 1e-6f) {
                    changed = true;
                }
            }
        }
        scroll_y = std::clamp(scroll_y, 0.0f, max_scroll);

        panel(r, theme.panel_bg, theme.panel_border, 1.5f);

        UiDrawCmd clip_push{};
        clip_push.kind = UiDrawCmd::Kind::ClipPush;
        clip_push.rect = r;
        m_cmds.push_back(std::move(clip_push));

        for (usize i = 0; i < items.size(); ++i) {
            const Rect item_rect{
                r.x,
                r.y + static_cast<f32>(i) * safe_item_h - scroll_y,
                r.w,
                safe_item_h,
            };

            if (item_rect.bottom() <= r.y || item_rect.y >= r.bottom()) {
                continue;
            }

            const bool item_hovered = hovered && item_rect.contains(m_input.mouse_x, m_input.mouse_y);
            if (item_hovered && m_input.mouse_pressed && (m_active_id == 0u || m_active_id == id)) {
                selected_index = static_cast<i32>(i);
                changed = true;
            }

            const bool is_selected = (static_cast<i32>(i) == selected_index);
            if (is_selected) {
                emit_rect(item_rect, theme.row_selected);
            } else if (item_hovered) {
                emit_rect(item_rect, theme.row_hover);
            }

            label(item_rect, items[i], 1.0f, theme.text_color);
        }

        UiDrawCmd clip_pop{};
        clip_pop.kind = UiDrawCmd::Kind::ClipPop;
        clip_pop.rect = r;
        m_cmds.push_back(std::move(clip_pop));

        return changed;
    }

private:
    void emit_rect(Rect r, ColorRGBA color) {
        UiDrawCmd cmd{};
        cmd.kind = UiDrawCmd::Kind::Rect;
        cmd.rect = r;
        cmd.color = color;
        m_cmds.push_back(std::move(cmd));
    }

    f32 m_screen_w = 0.0f;
    f32 m_screen_h = 0.0f;
    UiInput m_input{};
    u32 m_hot_id = 0u;
    u32 m_active_id = 0u;
    bool m_frame_open = false;
    std::vector<UiDrawCmd> m_cmds;
};

} // namespace geai::ui_hd
