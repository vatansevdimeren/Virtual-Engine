#include "heap_check.hpp"
#include "test_support.hpp"

#include "geai/anim.hpp"
#include "geai/ui.hpp"

#include <cmath>
#include <limits>
#include <string_view>

namespace {

bool approx(geai::f32 a, geai::f32 b, geai::f32 eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void test_easing_curves() {
    using namespace geai::anim;

    const Ease all_curves[14] = {
        Ease::Linear,
        Ease::InQuad,
        Ease::OutQuad,
        Ease::InOutQuad,
        Ease::InCubic,
        Ease::OutCubic,
        Ease::InOutCubic,
        Ease::InSine,
        Ease::OutSine,
        Ease::InOutSine,
        Ease::InBack,
        Ease::OutBack,
        Ease::OutBounce,
        Ease::OutElastic,
    };

    const geai::f32 nan_v = std::numeric_limits<geai::f32>::quiet_NaN();

    for (const Ease e : all_curves) {
        CHECK(eval_ease(e, 0.0f) == 0.0f);
        CHECK(eval_ease(e, 1.0f) == 1.0f);
        CHECK(eval_ease(e, -0.5f) == 0.0f);
        CHECK(eval_ease(e, 2.5f) == 1.0f);
        CHECK(eval_ease(e, nan_v) == 0.0f);
        const geai::f32 mid = eval_ease(e, 0.5f);
        CHECK(!std::isnan(mid));
    }

    CHECK(approx(eval_ease(Ease::Linear, 0.25f), 0.25f));
    CHECK(approx(eval_ease(Ease::InQuad, 0.5f), 0.25f));
    CHECK(approx(eval_ease(Ease::OutQuad, 0.5f), 0.75f));
    CHECK(approx(eval_ease(Ease::InOutQuad, 0.5f), 0.5f));
    CHECK(approx(eval_ease(Ease::InCubic, 0.5f), 0.125f));
    CHECK(approx(eval_ease(Ease::OutCubic, 0.5f), 0.875f));
    CHECK(approx(eval_ease(Ease::InOutCubic, 0.5f), 0.5f));
    CHECK(approx(eval_ease(Ease::InOutSine, 0.5f), 0.5f));
    CHECK(eval_ease(Ease::InBack, 0.2f) < 0.0f);
    CHECK(eval_ease(Ease::OutBack, 0.8f) > 1.0f);
    CHECK(eval_ease(Ease::OutBounce, 0.5f) > 0.7f);
    CHECK(eval_ease(Ease::OutElastic, 0.15f) > 1.0f);
    CHECK(eval_ease(Ease::OutElastic, 0.30f) < 1.0f);
}

void test_tween_bank() {
    using namespace geai::anim;

    TweenBank<32> bank{};
    CHECK(bank.active_count() == 0u);

    // LoopMode::Once
    const geai::u32 id_once = bank.start(10.0f, 30.0f, 1.0f, Ease::Linear, LoopMode::Once);
    CHECK(id_once != 0u);
    CHECK(bank.active_count() == 1u);
    CHECK(!bank.is_finished(id_once));
    CHECK(approx(bank.value(id_once), 10.0f));

    bank.tick(0.5f);
    CHECK(approx(bank.value(id_once), 20.0f));
    CHECK(!bank.is_finished(id_once));

    bank.tick(0.6f);
    CHECK(approx(bank.value(id_once), 30.0f));
    CHECK(bank.is_finished(id_once));
    CHECK(bank.active_count() == 0u);

    // LoopMode::Loop
    const geai::u32 id_loop = bank.start(0.0f, 100.0f, 1.0f, Ease::Linear, LoopMode::Loop);
    CHECK(bank.active_count() == 1u);
    bank.tick(0.25f);
    CHECK(approx(bank.value(id_loop), 25.0f));
    bank.tick(1.0f);
    CHECK(!bank.is_finished(id_loop));
    CHECK(approx(bank.value(id_loop), 25.0f));

    // LoopMode::PingPong
    const geai::u32 id_pp = bank.start(0.0f, 100.0f, 1.0f, Ease::Linear, LoopMode::PingPong);
    CHECK(bank.active_count() == 2u);
    bank.tick(0.5f);
    CHECK(approx(bank.value(id_pp), 50.0f));
    bank.tick(0.5f);
    CHECK(approx(bank.value(id_pp), 100.0f));
    bank.tick(0.25f);
    CHECK(approx(bank.value(id_pp), 75.0f));
    bank.tick(0.75f);
    CHECK(approx(bank.value(id_pp), 0.0f));
    CHECK(!bank.is_finished(id_pp));

    // Cancel & generational handle invalidation
    bank.cancel(id_loop);
    CHECK(bank.is_finished(id_loop));
    CHECK(bank.active_count() == 1u);
    bank.cancel(id_pp);
    CHECK(bank.active_count() == 0u);

    // Fill all 32 slots and verify overflow returns 0
    geai::u32 ids[32]{};
    for (geai::u32 i = 0u; i < 32u; ++i) {
        ids[i] = bank.start(0.0f, 1.0f, 2.0f, Ease::Linear, LoopMode::Loop);
        CHECK(ids[i] != 0u);
    }
    CHECK(bank.active_count() == 32u);
    CHECK(bank.start(0.0f, 1.0f, 2.0f) == 0u);

    for (geai::u32 i = 0u; i < 32u; ++i) {
        bank.cancel(ids[i]);
    }
    CHECK(bank.active_count() == 0u);
}

void test_sprite_anim() {
    using namespace geai::anim;

    const SpriteClip clips[3] = {
        {0u, 3u, 10.0f, LoopMode::Once},
        {4u, 3u, 10.0f, LoopMode::Loop},
        {10u, 3u, 10.0f, LoopMode::PingPong},
    };

    SpriteAnimPlayer p{};

    // Once
    play_clip(p, 0u);
    CHECK(p.finished == 0u);
    tick_sprite_anim(p, clips, 3u, 0.05f);
    CHECK(p.frame == 0u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 1u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 2u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 2u);
    CHECK(p.finished == 1u);

    // Loop with non-zero start_frame
    play_clip(p, 1u);
    tick_sprite_anim(p, clips, 3u, 0.01f);
    CHECK(p.frame == 4u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 5u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 6u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 4u);
    CHECK(p.finished == 0u);

    // PingPong: 10 -> 11 -> 12 -> 11 -> 10 -> 11
    play_clip(p, 2u);
    tick_sprite_anim(p, clips, 3u, 0.01f);
    CHECK(p.frame == 10u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 11u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 12u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 11u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 10u);
    tick_sprite_anim(p, clips, 3u, 0.10f);
    CHECK(p.frame == 11u);
}

void test_state_machine() {
    using namespace geai::anim;

    StateMachine sm{};
    CHECK(sm.state == 0u);
    CHECK(sm.just_entered);
    CHECK(sm.state_ticks == 0u);

    CHECK(tick_fsm(sm));
    CHECK(!sm.just_entered);
    CHECK(sm.state_ticks == 1u);

    transition(sm, 2u);
    CHECK(sm.prev_state == 0u);
    CHECK(sm.state == 2u);
    CHECK(sm.state_ticks == 0u);
    CHECK(sm.just_entered);

    // Same-state transition is a no-op
    CHECK(tick_fsm(sm));
    CHECK(sm.state_ticks == 1u);
    transition(sm, 2u);
    CHECK(sm.state_ticks == 1u);
    CHECK(!sm.just_entered);

    // Hitstop freezes state_ticks and returns false
    trigger_hitstop(sm, 3u);
    CHECK(!tick_fsm(sm));
    CHECK(sm.state_ticks == 1u);
    CHECK(!tick_fsm(sm));
    CHECK(sm.state_ticks == 1u);
    CHECK(!tick_fsm(sm));
    CHECK(sm.state_ticks == 1u);

    // Resumes cleanly
    CHECK(tick_fsm(sm));
    CHECK(sm.state_ticks == 2u);
}

struct MockRenderer {
    geai::u32 rect_calls = 0u;
    geai::u32 text_calls = 0u;

    void draw_ui_rect_screen(geai::f32,
                             geai::f32,
                             geai::f32,
                             geai::f32,
                             geai::f32,
                             geai::f32,
                             geai::f32,
                             geai::f32) {
        ++rect_calls;
    }

    void draw_text_screen(geai::f32,
                          geai::f32,
                          geai::f32,
                          geai::f32,
                          geai::f32,
                          geai::f32,
                          geai::f32,
                          std::string_view) {
        ++text_calls;
    }
};

void test_ui_widgets() {
    using namespace geai::ui;

    UiDrawCmd cmds[256]{};
    UiContext ui{};

    // --- 1. Panel + Button click (press then release inside) ---
    // Panel at (10, 10, 200, 220) with no title:
    // padding = 8 => first widget starts at (18, 18), button w=100, h=24 => [18..118] x [18..42]
    UiInput in{};
    in.mouse_x = 40.0f;
    in.mouse_y = 28.0f;
    in.mouse_buttons = kMouseLeft;
    in.prev_mouse_buttons = 0u;

    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 200.0f, 220.0f, nullptr);
    CHECK(!ui.button(1u, "Play", 100.0f, 24.0f));
    ui.end_panel();
    CHECK(ui.command_count() > 0u);

    // Release inside button -> returns true
    in.mouse_buttons = 0u;
    in.prev_mouse_buttons = kMouseLeft;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 200.0f, 220.0f, nullptr);
    CHECK(ui.button(1u, "Play", 100.0f, 24.0f));
    ui.end_panel();

    // Press inside, release outside -> returns false
    in.mouse_x = 40.0f;
    in.mouse_y = 28.0f;
    in.mouse_buttons = kMouseLeft;
    in.prev_mouse_buttons = 0u;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 200.0f, 220.0f, nullptr);
    CHECK(!ui.button(1u, "Play", 100.0f, 24.0f));
    ui.end_panel();

    in.mouse_x = 300.0f;
    in.mouse_y = 300.0f;
    in.mouse_buttons = 0u;
    in.prev_mouse_buttons = kMouseLeft;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 200.0f, 220.0f, nullptr);
    CHECK(!ui.button(1u, "Play", 100.0f, 24.0f));
    ui.end_panel();

    // --- 2. Slider drag ---
    // Panel at (10, 10, 220, 120), no title -> slider without label starts at (18, 18), w=160, h=16
    geai::f32 vol = 0.0f;
    in.mouse_x = 18.0f + 80.0f;  // 50%
    in.mouse_y = 24.0f;
    in.mouse_buttons = kMouseLeft;
    in.prev_mouse_buttons = 0u;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 220.0f, 120.0f, nullptr);
    CHECK(ui.slider(2u, nullptr, vol, 0.0f, 100.0f, 160.0f));
    CHECK(approx(vol, 50.0f, 0.5f));
    ui.end_panel();

    // Drag to 75%
    in.mouse_x = 18.0f + 120.0f;
    in.mouse_buttons = kMouseLeft;
    in.prev_mouse_buttons = kMouseLeft;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 220.0f, 120.0f, nullptr);
    CHECK(ui.slider(2u, nullptr, vol, 0.0f, 100.0f, 160.0f));
    CHECK(approx(vol, 75.0f, 0.5f));
    ui.end_panel();

    // Release slider
    in.mouse_buttons = 0u;
    in.prev_mouse_buttons = kMouseLeft;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 220.0f, 120.0f, nullptr);
    CHECK(!ui.slider(2u, nullptr, vol, 0.0f, 100.0f, 160.0f));
    ui.end_panel();

    // --- 3. Checkbox toggle ---
    bool god_mode = false;
    in.mouse_x = 24.0f;
    in.mouse_y = 24.0f;
    in.mouse_buttons = kMouseLeft;
    in.prev_mouse_buttons = 0u;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 220.0f, 120.0f, nullptr);
    CHECK(!ui.checkbox(3u, "God Mode", god_mode));
    CHECK(!god_mode);
    ui.end_panel();

    in.mouse_buttons = 0u;
    in.prev_mouse_buttons = kMouseLeft;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(10.0f, 10.0f, 220.0f, 120.0f, nullptr);
    CHECK(ui.checkbox(3u, "God Mode", god_mode));
    CHECK(god_mode);
    ui.end_panel();

    // --- 4. Progress bar & Label & Slot Grid ---
    const geai::u16 counts[4] = {1u, 12u, 0u, 99u};
    // Panel at (0, 0, 200, 200), no title -> slot_grid starts at (8, 8), cell_px=32, gap=4
    // Cell (1, 1) => idx 3 is at x = 8 + 36 = 44..76, y = 8 + 36 = 44..76
    in.mouse_x = 55.0f;
    in.mouse_y = 55.0f;
    in.mouse_buttons = kMouseLeft;
    in.prev_mouse_buttons = 0u;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(0.0f, 0.0f, 200.0f, 200.0f, nullptr);
    CHECK(ui.slot_grid(100u, 2u, 2u, 32.0f, counts, 1) == -1);
    ui.progress_bar(0.65f, 120.0f, 14.0f, 0.2f, 0.9f, 0.3f, "HP 65%");
    ui.label("Inventory");
    ui.end_panel();

    in.mouse_buttons = 0u;
    in.prev_mouse_buttons = kMouseLeft;
    ui.begin(in, cmds, 256u);
    ui.begin_panel(0.0f, 0.0f, 200.0f, 200.0f, nullptr);
    CHECK(ui.slot_grid(100u, 2u, 2u, 32.0f, counts, 1) == 3);
    ui.progress_bar(std::numeric_limits<geai::f32>::quiet_NaN(), 120.0f, 14.0f, 1.0f, 0.0f, 0.0f, "HP 0%");
    ui.end_panel();

    // Flush to mock renderer
    MockRenderer mock{};
    ui.flush_to_renderer(mock);
    CHECK(mock.rect_calls > 0u);
    CHECK(mock.text_calls > 0u);

    // --- 5. Buffer cap safety ---
    UiDrawCmd tiny[3]{};
    in.mouse_buttons = 0u;
    in.prev_mouse_buttons = 0u;
    ui.begin(in, tiny, 3u);
    ui.begin_panel(0.0f, 0.0f, 300.0f, 200.0f, "Capped Panel");
    ui.label("Line 1");
    (void)ui.button(10u, "Btn", 100.0f, 24.0f);
    ui.progress_bar(0.5f, 100.0f, 12.0f, 1.0f, 1.0f, 1.0f, "50%");
    ui.end_panel();
    CHECK(ui.command_count() == 3u);
    CHECK(ui.commands() == tiny);
}

}  // namespace

int main() {
    test_easing_curves();
    test_tween_bank();
    test_sprite_anim();
    test_state_machine();
    test_ui_widgets();
    return test::finish("test_anim_ui");
}
