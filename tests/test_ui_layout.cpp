#include "test_support.hpp"

#include "geai/ui_layout.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace {

using namespace geai;
using namespace geai::ui_hd;

bool approx(f32 a, f32 b, f32 eps = 1e-3f) noexcept {
    return std::fabs(a - b) <= eps;
}

bool color_eq(ColorRGBA a, ColorRGBA b, f32 eps = 1e-4f) noexcept {
    return approx(a.r, b.r, eps) && approx(a.g, b.g, eps) &&
           approx(a.b, b.b, eps) && approx(a.a, b.a, eps);
}

void test_rect_and_padding() {
    const Rect r{10.0f, 20.0f, 100.0f, 50.0f};
    CHECK(r.contains(10.0f, 20.0f));
    CHECK(r.contains(50.0f, 40.0f));
    CHECK(!r.contains(9.9f, 20.0f));
    CHECK(!r.contains(110.0f, 40.0f));
    CHECK(!r.contains(50.0f, 70.0f));
    CHECK(approx(r.right(), 110.0f));
    CHECK(approx(r.bottom(), 70.0f));

    const Rect in = r.inset(5.0f);
    CHECK(approx(in.x, 15.0f));
    CHECK(approx(in.y, 25.0f));
    CHECK(approx(in.w, 90.0f));
    CHECK(approx(in.h, 40.0f));

    const Rect collapsed = r.inset(100.0f);
    CHECK(approx(collapsed.w, 0.0f));
    CHECK(approx(collapsed.h, 0.0f));
}

void test_flex_row_layout() {
    FlexContainer row{};
    row.direction = LayoutDirection::Row;
    row.align_items = Align::Stretch;
    row.padding = Padding::uniform(10.0f);
    row.gap = 8.0f;

    LayoutNode a{};
    a.fixed_w = 100.0f;
    LayoutNode b{};
    b.flex_grow = 1.0f;
    LayoutNode c{};
    c.flex_grow = 2.0f;
    row.children = {a, b, c};

    // Bounds: 400 x 80 -> inner: 380 x 60, total_gap: 16, main_avail: 364, remaining: 264
    // b gets 264 * (1/3) = 88, c gets 264 * (2/3) = 176
    const Rect bounds{20.0f, 30.0f, 400.0f, 80.0f};
    const std::vector<Rect> rects = resolve_layout(bounds, row);
    CHECK(rects.size() == 3u);

    CHECK(approx(rects[0].x, 30.0f));
    CHECK(approx(rects[0].y, 40.0f));
    CHECK(approx(rects[0].w, 100.0f));
    CHECK(approx(rects[0].h, 60.0f));

    CHECK(approx(rects[1].x, 138.0f));
    CHECK(approx(rects[1].w, 88.0f));
    CHECK(approx(rects[1].h, 60.0f));

    CHECK(approx(rects[2].x, 234.0f));
    CHECK(approx(rects[2].w, 176.0f));
    CHECK(approx(rects[2].h, 60.0f));

    // In-place resolved fields match returned vector.
    CHECK(row.children[0].resolved == rects[0]);
    CHECK(row.children[1].resolved == rects[1]);
    CHECK(row.children[2].resolved == rects[2]);
}

void test_flex_column_and_align() {
    FlexContainer col{};
    col.direction = LayoutDirection::Column;
    col.align_items = Align::Center;
    col.padding = Padding{5.0f, 10.0f, 5.0f, 10.0f};
    col.gap = 10.0f;

    LayoutNode n1{};
    n1.fixed_w = 80.0f;
    n1.fixed_h = 30.0f;
    LayoutNode n2{};
    n2.fixed_w = 40.0f;
    n2.flex_grow = 1.0f;
    col.children = {n1, n2};

    // Bounds: 200 x 150 -> inner: (5,10) 190 x 130, total_gap: 10, main_avail: 120, n2.h = 90
    const std::vector<Rect> rects = resolve_layout({0.0f, 0.0f, 200.0f, 150.0f}, col);
    CHECK(rects.size() == 2u);

    CHECK(approx(rects[0].x, 5.0f + (190.0f - 80.0f) * 0.5f));
    CHECK(approx(rects[0].y, 10.0f));
    CHECK(approx(rects[0].w, 80.0f));
    CHECK(approx(rects[0].h, 30.0f));

    CHECK(approx(rects[1].x, 5.0f + (190.0f - 40.0f) * 0.5f));
    CHECK(approx(rects[1].y, 50.0f));
    CHECK(approx(rects[1].w, 40.0f));
    CHECK(approx(rects[1].h, 90.0f));

    col.align_items = Align::End;
    const std::vector<Rect> end_rects = resolve_layout({0.0f, 0.0f, 200.0f, 150.0f}, col);
    CHECK(approx(end_rects[0].x, 5.0f + 190.0f - 80.0f));
}

void test_grid_layout() {
    GridLayout grid{};
    grid.columns = 3u;
    grid.row_height = 40.0f;
    grid.gap = 10.0f;
    grid.padding = Padding::uniform(10.0f);

    // Bounds: 340 x 200 -> inner_w = 320, total_gap_x = 20, cell_w = 100
    const std::vector<Rect> cells = resolve_layout({0.0f, 0.0f, 340.0f, 200.0f}, grid, 5u);
    CHECK(cells.size() == 5u);

    CHECK(approx(cells[0].x, 10.0f) && approx(cells[0].y, 10.0f));
    CHECK(approx(cells[0].w, 100.0f) && approx(cells[0].h, 40.0f));
    CHECK(approx(cells[1].x, 120.0f) && approx(cells[1].y, 10.0f));
    CHECK(approx(cells[2].x, 230.0f) && approx(cells[2].y, 10.0f));
    CHECK(approx(cells[3].x, 10.0f) && approx(cells[3].y, 60.0f));
    CHECK(approx(cells[4].x, 120.0f) && approx(cells[4].y, 60.0f));
}

void test_button_hover_active_click() {
    UiContext ui;
    const Rect btn{50.0f, 50.0f, 120.0f, 40.0f};

    // Frame 1: Idle (mouse outside)
    ui.begin_frame(1280.0f, 720.0f, UiInput{0.0f, 0.0f, false, false, false, 0.0f});
    CHECK(!ui.button(1u, btn, "Play"));
    CHECK(ui.hot_id() == 0u);
    const auto& cmds_idle = ui.end_frame();
    CHECK(!cmds_idle.empty());
    CHECK(cmds_idle[0].kind == UiDrawCmd::Kind::Rect);
    CHECK(color_eq(cmds_idle[0].color, ui.theme.button_normal));

    // Frame 2: Hover
    ui.begin_frame(1280.0f, 720.0f, UiInput{80.0f, 70.0f, false, false, false, 0.0f});
    CHECK(!ui.button(1u, btn, "Play"));
    CHECK(ui.hot_id() == 1u);
    CHECK(ui.active_id() == 0u);
    const auto& cmds_hover = ui.end_frame();
    CHECK(color_eq(cmds_hover[0].color, ui.theme.button_hovered));

    // Frame 3: Press
    ui.begin_frame(1280.0f, 720.0f, UiInput{80.0f, 70.0f, true, true, false, 0.0f});
    CHECK(!ui.button(1u, btn, "Play"));
    CHECK(ui.active_id() == 1u);
    const auto& cmds_active = ui.end_frame();
    CHECK(color_eq(cmds_active[0].color, ui.theme.button_active));

    // Frame 4: Release inside -> click!
    ui.begin_frame(1280.0f, 720.0f, UiInput{80.0f, 70.0f, false, false, true, 0.0f});
    CHECK(ui.button(1u, btn, "Play"));
    (void)ui.end_frame();
    CHECK(ui.active_id() == 0u);

    // Frame 5: Press inside, release outside -> no click
    ui.begin_frame(1280.0f, 720.0f, UiInput{80.0f, 70.0f, true, true, false, 0.0f});
    CHECK(!ui.button(1u, btn, "Play"));
    (void)ui.end_frame();

    ui.begin_frame(1280.0f, 720.0f, UiInput{300.0f, 300.0f, false, false, true, 0.0f});
    CHECK(!ui.button(1u, btn, "Play"));
    (void)ui.end_frame();
}

void test_slider_drag() {
    UiContext ui;
    const Rect sl{100.0f, 100.0f, 200.0f, 24.0f};
    f32 val = 0.0f;

    // Press at 25% (x = 150)
    ui.begin_frame(1280.0f, 720.0f, UiInput{150.0f, 110.0f, true, true, false, 0.0f});
    CHECK(ui.slider(2u, sl, val, 0.0f, 100.0f, "Volume"));
    CHECK(approx(val, 25.0f));
    (void)ui.end_frame();

    // Drag to 75% (x = 250) even when mouse_y is outside slider rect
    ui.begin_frame(1280.0f, 720.0f, UiInput{250.0f, 300.0f, true, false, false, 0.0f});
    CHECK(ui.slider(2u, sl, val, 0.0f, 100.0f, "Volume"));
    CHECK(approx(val, 75.0f));
    (void)ui.end_frame();

    // Drag past right edge -> clamp to 100
    ui.begin_frame(1280.0f, 720.0f, UiInput{500.0f, 110.0f, true, false, false, 0.0f});
    CHECK(ui.slider(2u, sl, val, 0.0f, 100.0f, "Volume"));
    CHECK(approx(val, 100.0f));
    (void)ui.end_frame();

    // Release
    ui.begin_frame(1280.0f, 720.0f, UiInput{500.0f, 110.0f, false, false, true, 0.0f});
    (void)ui.slider(2u, sl, val, 0.0f, 100.0f, "Volume");
    (void)ui.end_frame();
    CHECK(ui.active_id() == 0u);
}

void test_checkbox_toggle() {
    UiContext ui;
    const Rect cb{20.0f, 20.0f, 160.0f, 24.0f};
    bool checked = false;

    ui.begin_frame(1280.0f, 720.0f, UiInput{30.0f, 30.0f, true, true, false, 0.0f});
    CHECK(!ui.checkbox(3u, cb, checked, "Mute"));
    (void)ui.end_frame();

    ui.begin_frame(1280.0f, 720.0f, UiInput{30.0f, 30.0f, false, false, true, 0.0f});
    CHECK(ui.checkbox(3u, cb, checked, "Mute"));
    CHECK(checked);
    const auto& cmds_checked = ui.end_frame();
    // Should contain a label command with "Mute"
    bool found_label = false;
    for (const UiDrawCmd& c : cmds_checked) {
        if (c.kind == UiDrawCmd::Kind::Text && c.text == "Mute") {
            found_label = true;
        }
    }
    CHECK(found_label);

    // Click again to uncheck
    ui.begin_frame(1280.0f, 720.0f, UiInput{30.0f, 30.0f, true, true, false, 0.0f});
    (void)ui.checkbox(3u, cb, checked, "Mute");
    (void)ui.end_frame();
    ui.begin_frame(1280.0f, 720.0f, UiInput{30.0f, 30.0f, false, false, true, 0.0f});
    CHECK(ui.checkbox(3u, cb, checked, "Mute"));
    CHECK(!checked);
    (void)ui.end_frame();
}

void test_scroll_list_and_clip() {
    UiContext ui;
    const Rect list_rect{10.0f, 10.0f, 200.0f, 60.0f}; // shows 3 items of height 20
    const std::vector<std::string> items = {
        "Item 0", "Item 1", "Item 2", "Item 3", "Item 4", "Item 5",
    };
    f32 scroll_y = 0.0f;
    i32 selected = -1;

    // Wheel down (-2.0) -> scroll_y = 40.0 (shows Items 2, 3, 4)
    ui.begin_frame(1280.0f, 720.0f, UiInput{50.0f, 30.0f, false, false, false, -2.0f});
    CHECK(ui.scroll_list(10u, list_rect, scroll_y, 20.0f, items, selected));
    CHECK(approx(scroll_y, 40.0f));
    const auto& cmds = ui.end_frame();

    u32 push_count = 0u;
    u32 pop_count = 0u;
    bool saw_item0 = false;
    bool saw_item2 = false;
    bool saw_item5 = false;
    for (const UiDrawCmd& c : cmds) {
        if (c.kind == UiDrawCmd::Kind::ClipPush) {
            ++push_count;
            CHECK(c.rect == list_rect);
        } else if (c.kind == UiDrawCmd::Kind::ClipPop) {
            ++pop_count;
        } else if (c.kind == UiDrawCmd::Kind::Text) {
            if (c.text == "Item 0") {
                saw_item0 = true;
            } else if (c.text == "Item 2") {
                saw_item2 = true;
            } else if (c.text == "Item 5") {
                saw_item5 = true;
            }
        }
    }
    CHECK(push_count == 1u);
    CHECK(pop_count == 1u);
    CHECK(!saw_item0);
    CHECK(saw_item2);
    CHECK(!saw_item5);

    // Click middle row (y = 35 -> Item 3 at scroll_y = 40)
    ui.begin_frame(1280.0f, 720.0f, UiInput{50.0f, 35.0f, true, true, false, 0.0f});
    CHECK(ui.scroll_list(10u, list_rect, scroll_y, 20.0f, items, selected));
    CHECK(selected == 3);
    (void)ui.end_frame();

    // Clamp wheel scroll to max (content 120 - view 60 = 60)
    ui.begin_frame(1280.0f, 720.0f, UiInput{50.0f, 30.0f, false, false, false, -10.0f});
    (void)ui.scroll_list(10u, list_rect, scroll_y, 20.0f, items, selected);
    CHECK(approx(scroll_y, 60.0f));
    (void)ui.end_frame();
}

void test_draw_commands_misc() {
    UiContext ui;
    ui.begin_frame(1920.0f, 1080.0f, UiInput{});
    ui.nine_slice({10.0f, 10.0f, 100.0f, 80.0f}, 42u, 8.0f, {1.0f, 1.0f, 1.0f, 1.0f});
    ui.progress_bar({10.0f, 100.0f, 200.0f, 20.0f}, 1.5f,
                    {0.1f, 0.9f, 0.2f, 1.0f}, {0.1f, 0.1f, 0.1f, 1.0f});
    ui.label({10.0f, 130.0f, 200.0f, 20.0f}, "HP", 1.25f, {1.0f, 1.0f, 1.0f, 1.0f});
    const auto& cmds = ui.end_frame();

    CHECK(cmds.size() == 4u);
    CHECK(cmds[0].kind == UiDrawCmd::Kind::NineSlice);
    CHECK(cmds[0].texture_id == 42u);
    CHECK(approx(cmds[0].border_px, 8.0f));
    // Progress bar clamped to 1.0 -> fill width == 200
    CHECK(cmds[1].kind == UiDrawCmd::Kind::Rect);
    CHECK(cmds[2].kind == UiDrawCmd::Kind::Rect);
    CHECK(approx(cmds[2].rect.w, 200.0f));
    CHECK(cmds[3].kind == UiDrawCmd::Kind::Text);
    CHECK(cmds[3].text == "HP");
    CHECK(approx(cmds[3].text_scale, 1.25f));
}

} // namespace

int main() {
    test_rect_and_padding();
    test_flex_row_layout();
    test_flex_column_and_align();
    test_grid_layout();
    test_button_hover_active_click();
    test_slider_drag();
    test_checkbox_toggle();
    test_scroll_list_and_clip();
    test_draw_commands_misc();
    return ::test::finish("test_ui_layout");
}
