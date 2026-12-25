#include "geai/combat_frames.hpp"
#include "test_support.hpp"

#include <cmath>
#include <limits>

namespace {

using namespace geai;
using namespace geai::combat;

bool approx_eq(f32 a, f32 b, f32 eps = 1e-4f) noexcept {
    return std::fabs(a - b) <= eps;
}

void test_input_buffer() {
    constexpr u32 kBtnLight = 1u << 0;
    constexpr u32 kBtnHeavy = 1u << 1;
    constexpr u32 kBtnGuard = 1u << 2;

    InputBuffer buf;
    CHECK(buf.size() == 0u);
    CHECK(InputBuffer::capacity() == 32u);
    CHECK(!buf.consume_pressed(0u, kBtnLight, 6u));

    // Tick 0: neutral, Tick 1: press Light, Tick 2..4: hold Light.
    buf.push(0u, 0u);
    buf.push(1u, kBtnLight);
    buf.push(2u, kBtnLight);
    buf.push(3u, kBtnLight);
    buf.push(4u, kBtnLight);

    CHECK(buf.is_held(kBtnLight));
    CHECK(!buf.is_held(kBtnHeavy));

    // Consume at tick 5 with 6-tick window (age = 4 <= 6) -> succeeds once.
    CHECK(buf.consume_pressed(5u, kBtnLight, 6u));
    // Must NOT double-fire on immediate retry or subsequent tick while still held.
    CHECK(!buf.consume_pressed(5u, kBtnLight, 6u));
    CHECK(!buf.consume_pressed(6u, kBtnLight, 6u));

    // Release on tick 6, press Heavy on tick 7, check expiration at tick 15 with window 6 (age = 8 > 6).
    buf.push(6u, 0u);
    buf.push(7u, kBtnHeavy);
    CHECK(!buf.consume_pressed(15u, kBtnHeavy, 6u));
    // Still consumable if queried with a wider window (age = 8 <= 8).
    CHECK(buf.consume_pressed(15u, kBtnHeavy, 8u));
    CHECK(!buf.consume_pressed(15u, kBtnHeavy, 8u));

    // Two buttons pressed on the same tick: consuming one leaves the other available.
    buf.push(16u, 0u);
    buf.push(17u, kBtnLight | kBtnGuard);
    CHECK(buf.consume_pressed(17u, kBtnLight, 0u));
    CHECK(!buf.consume_pressed(17u, kBtnLight, 0u));
    CHECK(buf.consume_pressed(18u, kBtnGuard, 2u));
    CHECK(!buf.consume_pressed(18u, kBtnGuard, 2u));

    // Ring wrap-around past 32 ticks.
    buf.clear();
    CHECK(buf.size() == 0u);
    for (u64 t = 1u; t <= 50u; ++t) {
        const u32 mask = (t == 5u || t == 48u) ? kBtnLight : 0u;
        buf.push(t, mask);
    }
    CHECK(buf.size() == 32u);
    // Tick 5 was evicted (buffer holds ticks 19..50), tick 48 is present.
    CHECK(!buf.consume_pressed(10u, kBtnLight, 10u));
    CHECK(buf.consume_pressed(50u, kBtnLight, 4u));
    CHECK(!buf.consume_pressed(50u, kBtnLight, 4u));
}

void test_move_runner_phases_and_cancel() {
    const MoveData jab{
        /*id=*/101u,
        /*startup_frames=*/3u,
        /*active_frames=*/2u,
        /*recovery_frames=*/4u,
        /*cancel_start_frame=*/5u,
        /*hitstop_frames=*/4u,
        /*damage=*/15.0f,
        /*knockback=*/6.0f,
        /*box_offset=*/{1.0f, 0.5f, 0.0f},
        /*box_half_extents=*/{0.6f, 0.4f, 0.4f},
    };
    CHECK(jab.total_frames() == 9u);

    MoveRunner runner;
    CHECK(runner.phase() == MovePhase::Idle);
    CHECK(runner.current_frame() == 0u);
    CHECK(!runner.is_active());
    CHECK(runner.can_cancel());

    runner.start_move(jab);
    CHECK(runner.move_id() == 101u);

    // Exact Startup frames: 0, 1, 2
    for (u32 expected_frame = 0u; expected_frame < 3u; ++expected_frame) {
        CHECK(runner.phase() == MovePhase::Startup);
        CHECK(runner.current_frame() == expected_frame);
        CHECK(!runner.is_active());
        CHECK(!runner.can_cancel());
        runner.tick();
    }

    // Exact Active frames: 3, 4
    for (u32 expected_frame = 3u; expected_frame < 5u; ++expected_frame) {
        CHECK(runner.phase() == MovePhase::Active);
        CHECK(runner.current_frame() == expected_frame);
        CHECK(runner.is_active());
        CHECK(!runner.can_cancel());
        runner.tick();
    }

    // Exact Recovery frames: 5, 6, 7, 8 (cancelable starting at frame 5)
    for (u32 expected_frame = 5u; expected_frame < 9u; ++expected_frame) {
        CHECK(runner.phase() == MovePhase::Recovery);
        CHECK(runner.current_frame() == expected_frame);
        CHECK(!runner.is_active());
        CHECK(runner.can_cancel());
        runner.tick();
    }

    // After 9th tick -> Idle
    CHECK(runner.phase() == MovePhase::Idle);
    CHECK(runner.current_frame() == 0u);
    CHECK(!runner.is_active());
    CHECK(runner.can_cancel());
    CHECK(runner.move_id() == 0u);

    // Extra ticks while Idle keep it Idle.
    runner.tick();
    CHECK(runner.phase() == MovePhase::Idle);

    // Zero-startup move starts immediately in Active.
    const MoveData instant_poke{202u, 0u, 1u, 1u, kNoCancel, 2u, 5.0f, 1.0f, {}, {}};
    runner.start_move(instant_poke);
    CHECK(runner.phase() == MovePhase::Active);
    CHECK(runner.is_active());
    CHECK(!runner.can_cancel());
    runner.tick();
    CHECK(runner.phase() == MovePhase::Recovery);
    CHECK(!runner.can_cancel());
    runner.tick();
    CHECK(runner.phase() == MovePhase::Idle);

    // Zero-length move stays Idle.
    const MoveData empty_move{};
    runner.start_move(empty_move);
    CHECK(runner.phase() == MovePhase::Idle);
}

void test_move_runner_hit_tracking() {
    const MoveData slash{303u, 1u, 3u, 2u, 4u, 5u, 25.0f, 8.0f, {1.2f, 0.0f, 0.0f}, {0.8f, 0.5f, 0.5f}};
    MoveRunner runner;
    runner.start_move(slash);

    CHECK(!runner.has_hit_target(10u));
    CHECK(runner.mark_hit_target(10u));
    CHECK(runner.has_hit_target(10u));
    // Marking same target again on same swing must return false (prevents multi-hit).
    CHECK(!runner.mark_hit_target(10u));

    // Different target on same swing is allowed.
    CHECK(runner.mark_hit_target(11u));
    CHECK(runner.has_hit_target(11u));
    CHECK(runner.hit_target_count() == 2u);

    // Starting a new swing resets hit tracking.
    runner.start_move(slash);
    CHECK(!runner.has_hit_target(10u));
    CHECK(!runner.has_hit_target(11u));
    CHECK(runner.hit_target_count() == 0u);
}

void test_resolve_hit_outcomes() {
    Hitbox3D hb{};
    hb.owner_id = 1u;
    hb.center = {1.0f, 1.0f, 0.0f};
    hb.half_extents = {0.75f, 0.75f, 0.75f};
    hb.damage = 40.0f;
    hb.knockback = 10.0f;
    hb.hitstop_frames = 6u;
    hb.knockback_dir = {1.0f, 0.0f, 0.0f};
    hb.chip_damage_ratio = 0.25f;
    hb.block_knockback_scale = 0.4f;

    Hurtbox3D hurt{};
    hurt.owner_id = 2u;
    hurt.center = {1.5f, 1.0f, 0.0f};
    hurt.half_extents = {0.5f, 1.0f, 0.5f};

    // 1. Clean Hit
    {
        const HitResult r = resolve_hit(hb, hurt);
        CHECK(r.outcome == HitOutcome::Hit);
        CHECK(approx_eq(r.final_damage, 40.0f));
        CHECK(r.hitstop_frames == 6u);
        CHECK(approx_eq(r.knockback_vec.x, 10.0f));
        CHECK(approx_eq(r.knockback_vec.y, 0.0f));
        CHECK(approx_eq(r.knockback_vec.z, 0.0f));
    }

    // 2. Blocked
    {
        Hurtbox3D guarding = hurt;
        guarding.guarding = true;
        const HitResult r = resolve_hit(hb, guarding);
        CHECK(r.outcome == HitOutcome::Blocked);
        CHECK(approx_eq(r.final_damage, 10.0f));
        CHECK(r.hitstop_frames == 6u);
        CHECK(approx_eq(r.knockback_vec.x, 4.0f));
        CHECK(approx_eq(r.knockback_vec.y, 0.0f));
        CHECK(approx_eq(r.knockback_vec.z, 0.0f));
    }

    // 3. Parried (takes precedence over guarding)
    {
        Hurtbox3D parrying = hurt;
        parrying.guarding = true;
        parrying.parry_window_frames = 3u;
        const HitResult r = resolve_hit(hb, parrying);
        CHECK(r.outcome == HitOutcome::Parried);
        CHECK(approx_eq(r.final_damage, 0.0f));
        CHECK(r.hitstop_frames == 6u);
        CHECK(approx_eq(r.knockback_vec.x, 0.0f));
        CHECK(approx_eq(r.knockback_vec.y, 0.0f));
        CHECK(approx_eq(r.knockback_vec.z, 0.0f));
    }

    // 4. Invulnerable (takes precedence over parry and guarding)
    {
        Hurtbox3D invuln = hurt;
        invuln.invuln_frames = 5u;
        invuln.guarding = true;
        invuln.parry_window_frames = 2u;
        const HitResult r = resolve_hit(hb, invuln);
        CHECK(r.outcome == HitOutcome::Invulnerable);
        CHECK(approx_eq(r.final_damage, 0.0f));
        CHECK(r.hitstop_frames == 0u);
        CHECK(approx_eq(r.knockback_vec.x, 0.0f));
        CHECK(approx_eq(r.knockback_vec.y, 0.0f));
        CHECK(approx_eq(r.knockback_vec.z, 0.0f));
    }

    // 5. No overlap -> None
    {
        Hurtbox3D far_away = hurt;
        far_away.center = {10.0f, 1.0f, 0.0f};
        const HitResult r = resolve_hit(hb, far_away);
        CHECK(r.outcome == HitOutcome::None);
        CHECK(approx_eq(r.final_damage, 0.0f));
        CHECK(r.hitstop_frames == 0u);
    }

    // 6. Self-hit ignored -> None
    {
        Hurtbox3D self_hurt = hurt;
        self_hurt.owner_id = hb.owner_id;
        const HitResult r = resolve_hit(hb, self_hurt);
        CHECK(r.outcome == HitOutcome::None);
    }

    // 7. Derived knockback direction when knockback_dir is zero
    {
        Hitbox3D derived_hb = hb;
        derived_hb.knockback_dir = {0.0f, 0.0f, 0.0f};
        derived_hb.center = {0.0f, 0.0f, 0.0f};
        Hurtbox3D target = hurt;
        target.center = {0.0f, 0.0f, -0.5f};
        const HitResult r = resolve_hit(derived_hb, target);
        CHECK(r.outcome == HitOutcome::Hit);
        CHECK(approx_eq(r.knockback_vec.x, 0.0f));
        CHECK(approx_eq(r.knockback_vec.y, 0.0f));
        CHECK(approx_eq(r.knockback_vec.z, -10.0f));
    }

    // 8. Hitbox3D::from_move facing left vs right
    {
        const MoveData kick{7u, 2u, 2u, 3u, 4u, 3u, 20.0f, 5.0f, {1.0f, 0.5f, 0.0f}, {0.5f, 0.5f, 0.5f}};
        const Hitbox3D left_hb = Hitbox3D::from_move(1u, {2.0f, 0.0f, 0.0f}, -1.0f, kick);
        CHECK(approx_eq(left_hb.center.x, 1.0f));
        CHECK(approx_eq(left_hb.center.y, 0.5f));
        CHECK(approx_eq(left_hb.knockback_dir.x, -1.0f));
    }

    // 9. NaN safety
    {
        Hitbox3D nan_hb = hb;
        nan_hb.center.x = std::numeric_limits<f32>::quiet_NaN();
        const HitResult r = resolve_hit(nan_hb, hurt);
        CHECK(r.outcome == HitOutcome::None);
    }
}

void test_end_to_end_combo_and_single_hit() {
    constexpr u32 kBtnAttack = 1u << 0;
    const MoveData light{1u, 2u, 3u, 3u, 5u, 4u, 12.0f, 3.0f, {1.0f, 0.0f, 0.0f}, {0.6f, 0.6f, 0.6f}};
    const MoveData heavy{2u, 3u, 2u, 4u, kNoCancel, 7u, 30.0f, 9.0f, {1.2f, 0.0f, 0.0f}, {0.8f, 0.6f, 0.6f}};

    InputBuffer input;
    MoveRunner runner;
    Hurtbox3D enemy{};
    enemy.owner_id = 42u;
    enemy.center = {1.2f, 0.0f, 0.0f};
    enemy.half_extents = {0.5f, 1.0f, 0.5f};

    runner.start_move(light);
    u32 hits_landed = 0u;
    f32 total_damage = 0.0f;

    // Simulate 16 ticks: player buffers another attack at tick 3 (during active frames)
    // and it should fire cleanly on tick 5 when `can_cancel()` becomes true.
    for (u64 tick = 0u; tick < 16u; ++tick) {
        const u32 buttons = (tick == 3u) ? kBtnAttack : 0u;
        input.push(tick, buttons);

        if (runner.can_cancel() && runner.move_id() == light.id &&
            input.consume_pressed(tick, kBtnAttack, 4u)) {
            runner.start_move(heavy);
        }

        if (runner.is_active() && !runner.has_hit_target(enemy.owner_id)) {
            const Hitbox3D hb =
                Hitbox3D::from_move(1u, {0.0f, 0.0f, 0.0f}, 1.0f, runner.active_move());
            const HitResult res = resolve_hit(hb, enemy);
            if (res.outcome == HitOutcome::Hit) {
                CHECK(runner.mark_hit_target(enemy.owner_id));
                ++hits_landed;
                total_damage += res.final_damage;
            }
        }

        runner.tick();
    }

    // Light hit once (12 dmg) + canceled Heavy hit once (30 dmg) = 2 hits, 42 total damage.
    CHECK(hits_landed == 2u);
    CHECK(approx_eq(total_damage, 42.0f));
    CHECK(runner.phase() == MovePhase::Idle);
}

}  // namespace

int main() {
    test_input_buffer();
    test_move_runner_phases_and_cancel();
    test_move_runner_hit_tracking();
    test_resolve_hit_outcomes();
    test_end_to_end_combo_and_single_hit();
    return ::test::finish("test_combat_frames");
}
