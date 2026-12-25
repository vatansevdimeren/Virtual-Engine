#include "test_support.hpp"

#include "geai/behavior_ai.hpp"

#include <array>
#include <cmath>
#include <limits>

namespace {

using namespace geai;
using namespace geai::ai_behav;

bool near_f32(f32 a, f32 b, f32 eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void test_blackboard() {
    Blackboard bb{};
    CHECK(bb.size() == 0);
    CHECK(!bb.has("health"));

    CHECK(bb.set_f32("health", 82.5f));
    CHECK(bb.set_i32("ammo", 12));
    CHECK(bb.set_bool("in_combat", true));
    CHECK(bb.set_vec3("target_pos", Vec3f{10.0f, 20.0f, -5.0f}));
    CHECK(bb.set_vec2("home_2d", Vec2{3.0f, 4.0f}));

    CHECK(bb.size() == 5);
    CHECK(bb.has("health"));
    CHECK(bb.type_of("health") == BbValueType::F32);
    CHECK(bb.type_of("ammo") == BbValueType::I32);
    CHECK(bb.type_of("in_combat") == BbValueType::Bool);
    CHECK(bb.type_of("target_pos") == BbValueType::Vec3);

    CHECK(near_f32(bb.get_f32("health"), 82.5f));
    CHECK(bb.get_i32("ammo") == 12);
    CHECK(bb.get_bool("in_combat") == true);
    const Vec3f tp = bb.get_vec3("target_pos");
    CHECK(near_f32(tp.x, 10.0f) && near_f32(tp.y, 20.0f) && near_f32(tp.z, -5.0f));
    const Vec2 h2 = bb.get_vec2("home_2d");
    CHECK(near_f32(h2.x, 3.0f) && near_f32(h2.y, 4.0f));

    // Type mismatch returns default value safely.
    CHECK(bb.get_i32("health", -1) == -1);
    CHECK(near_f32(bb.get_f32("ammo", 99.0f), 99.0f));

    // Overwrite existing key does not increase entry count.
    CHECK(bb.set_f32("health", 40.0f));
    CHECK(bb.size() == 5);
    CHECK(near_f32(bb.get_f32("health"), 40.0f));

    // Erase & clear.
    CHECK(bb.erase("ammo"));
    CHECK(!bb.has("ammo"));
    CHECK(bb.size() == 4);
    CHECK(!bb.erase("nonexistent"));

    bb.clear();
    CHECK(bb.size() == 0);
    CHECK(!bb.has("health"));
}

void test_behavior_tree_selector_sequence_inverter() {
    Blackboard bb{};
    bb.set_bool("has_target", false);
    bb.set_i32("action_taken", 0);

    BehaviorTree bt{};
    const BtNodeId cond_target = bt.add_condition([](const Blackboard& b) {
        return b.get_bool("has_target");
    });
    const BtNodeId act_attack = bt.add_action([](Blackboard& b, f32) {
        b.set_i32("action_taken", 1);
        return BtStatus::Success;
    });
    const BtNodeId seq_attack = bt.add_sequence({cond_target, act_attack});

    const BtNodeId inv_no_target = bt.add_inverter(cond_target);
    const BtNodeId act_patrol = bt.add_action([](Blackboard& b, f32) {
        b.set_i32("action_taken", 2);
        return BtStatus::Success;
    });
    const BtNodeId seq_patrol = bt.add_sequence({inv_no_target, act_patrol});

    const BtNodeId root = bt.add_selector({seq_attack, seq_patrol});
    bt.set_root(root);

    // No target -> seq_attack fails, Inverter(has_target) succeeds -> patrol runs.
    CHECK(bt.tick(bb, 0.016f) == BtStatus::Success);
    CHECK(bb.get_i32("action_taken") == 2);

    // Target acquired -> seq_attack succeeds -> attack runs.
    bb.set_bool("has_target", true);
    CHECK(bt.tick(bb, 0.016f) == BtStatus::Success);
    CHECK(bb.get_i32("action_taken") == 1);
}

void test_behavior_tree_running_and_cooldown_and_repeater() {
    Blackboard bb{};
    bb.set_i32("step1_calls", 0);
    bb.set_i32("step2_ticks", 0);
    bb.set_i32("step3_calls", 0);

    BehaviorTree bt{};
    const BtNodeId step1 = bt.add_action([](Blackboard& b, f32) {
        b.set_i32("step1_calls", b.get_i32("step1_calls") + 1);
        return BtStatus::Success;
    });
    const BtNodeId step2 = bt.add_action([](Blackboard& b, f32) {
        const i32 t = b.get_i32("step2_ticks") + 1;
        b.set_i32("step2_ticks", t);
        return (t < 3) ? BtStatus::Running : BtStatus::Success;
    });
    const BtNodeId step3 = bt.add_action([](Blackboard& b, f32) {
        b.set_i32("step3_calls", b.get_i32("step3_calls") + 1);
        return BtStatus::Success;
    });

    const BtNodeId seq = bt.add_sequence({step1, step2, step3});
    const BtNodeId cd = bt.add_cooldown(seq, 1.0f);
    bt.set_root(cd);

    // Tick 1: step1 runs once, step2 returns Running.
    CHECK(bt.tick(bb, 0.1f) == BtStatus::Running);
    CHECK(bb.get_i32("step1_calls") == 1);
    CHECK(bb.get_i32("step2_ticks") == 1);
    CHECK(bb.get_i32("step3_calls") == 0);

    // Tick 2: resumes at step2 (step1 NOT re-executed), still Running.
    CHECK(bt.tick(bb, 0.1f) == BtStatus::Running);
    CHECK(bb.get_i32("step1_calls") == 1);
    CHECK(bb.get_i32("step2_ticks") == 2);

    // Tick 3: step2 completes -> step3 completes -> Cooldown arms (1.0s).
    CHECK(bt.tick(bb, 0.1f) == BtStatus::Success);
    CHECK(bb.get_i32("step1_calls") == 1);
    CHECK(bb.get_i32("step2_ticks") == 3);
    CHECK(bb.get_i32("step3_calls") == 1);

    // Tick 4 (dt=0.4s): still on cooldown (0.6s left) -> Failure.
    CHECK(bt.tick(bb, 0.4f) == BtStatus::Failure);
    CHECK(bb.get_i32("step1_calls") == 1);

    // Tick 5 (dt=0.6s): cooldown reaches 0.0 -> executes again.
    bb.set_i32("step2_ticks", 2);  // Complete in 1 tick this time.
    CHECK(bt.tick(bb, 0.6f) == BtStatus::Success);
    CHECK(bb.get_i32("step1_calls") == 2);
    CHECK(bb.get_i32("step3_calls") == 2);

    // Test Repeater & Parallel.
    BehaviorTree rep_bt{};
    bb.set_i32("rep_count", 0);
    const BtNodeId inc = rep_bt.add_action([](Blackboard& b, f32) {
        b.set_i32("rep_count", b.get_i32("rep_count") + 1);
        return BtStatus::Success;
    });
    const BtNodeId rep = rep_bt.add_repeater(inc, 3);
    rep_bt.set_root(rep);
    CHECK(rep_bt.tick(bb, 0.016f) == BtStatus::Running);
    CHECK(rep_bt.tick(bb, 0.016f) == BtStatus::Running);
    CHECK(rep_bt.tick(bb, 0.016f) == BtStatus::Success);
    CHECK(bb.get_i32("rep_count") == 3);

    BehaviorTree par_bt{};
    const BtNodeId ok_node = par_bt.add_condition([](const Blackboard&) { return true; });
    const BtNodeId fail_node = par_bt.add_condition([](const Blackboard&) { return false; });
    const BtNodeId par_all = par_bt.add_parallel(ParallelPolicy::RequireAll, {ok_node, fail_node});
    const BtNodeId par_one = par_bt.add_parallel(ParallelPolicy::RequireOne, {ok_node, fail_node});
    par_bt.set_root(par_all);
    CHECK(par_bt.tick(bb, 0.016f) == BtStatus::Failure);
    par_bt.set_root(par_one);
    CHECK(par_bt.tick(bb, 0.016f) == BtStatus::Success);
}

void test_utility_ai() {
    // Verify all 4 response curve types produce finite values in [0, 1].
    const ResponseCurve lin = ResponseCurve::linear(1.0f);
    const ResponseCurve quad = ResponseCurve::quadratic(2.0f);
    const ResponseCurve logi = ResponseCurve::logistic(10.0f, 0.5f);
    const ResponseCurve inv = ResponseCurve::inverse(1.0f);

    CHECK(near_f32(lin.evaluate(0.25f), 0.25f));
    CHECK(near_f32(quad.evaluate(0.5f), 0.25f));
    CHECK(near_f32(logi.evaluate(0.5f), 0.5f));
    CHECK(logi.evaluate(0.9f) > 0.9f && logi.evaluate(0.1f) < 0.1f);
    CHECK(near_f32(inv.evaluate(0.25f), 0.75f));
    CHECK(near_f32(lin.evaluate(std::numeric_limits<f32>::quiet_NaN()), 0.0f));

    constexpr ActionId kActionAttack = 1;
    constexpr ActionId kActionHeal = 2;
    constexpr ActionId kActionPatrol = 3;

    UtilityScorer scorer{};
    scorer.add_action(kActionAttack, {
        Consideration::make("enemy_dist", 0.0f, 30.0f, ResponseCurve::inverse(), 2.0f, 30.0f),
        Consideration::make("health", 0.0f, 100.0f, ResponseCurve::linear(), 1.0f, 100.0f),
    });
    scorer.add_action(kActionHeal, {
        Consideration::make("health", 0.0f, 100.0f, ResponseCurve::inverse(), 3.0f, 100.0f),
        Consideration::make("has_medkit", 0.0f, 1.0f, ResponseCurve::linear(), 1.0f, 0.0f),
    });
    scorer.add_action(kActionPatrol, {
        Consideration::make("enemy_dist", 0.0f, 30.0f, ResponseCurve::quadratic(2.0f), 1.0f, 30.0f),
    }, 0.7f);

    Blackboard bb{};
    // Scenario 1: Healthy, enemy very close -> Attack wins.
    bb.set_f32("health", 90.0f);
    bb.set_f32("enemy_dist", 3.0f);
    bb.set_bool("has_medkit", true);
    CHECK(scorer.select_best(bb) == kActionAttack);

    // Scenario 2: Low health with medkit -> Heal wins.
    bb.set_f32("health", 10.0f);
    bb.set_f32("enemy_dist", 15.0f);
    CHECK(scorer.select_best(bb) == kActionHeal);

    // Scenario 3: Healthy, enemy far away -> Patrol wins.
    bb.set_f32("health", 100.0f);
    bb.set_f32("enemy_dist", 30.0f);
    bb.set_bool("has_medkit", false);
    CHECK(scorer.select_best(bb) == kActionPatrol);
}

void test_steering_behaviors() {
    const Vec3f pos{0.0f, 0.0f, 0.0f};
    const Vec3f vel{1.0f, 0.0f, 0.0f};
    const f32 max_speed = 10.0f;
    const f32 max_force = 5.0f;

    // Seek toward +X.
    const Vec3f f_seek = steering::seek(pos, vel, Vec3f{20.0f, 0.0f, 0.0f}, max_speed, max_force);
    CHECK(f_seek.is_finite());
    CHECK(f_seek.x > 0.0f && near_f32(f_seek.y, 0.0f));
    CHECK(f_seek.length() <= max_force + 1e-4f);

    // Flee from +X steers toward -X.
    const Vec3f f_flee = steering::flee(pos, vel, Vec3f{10.0f, 0.0f, 0.0f}, max_speed, max_force);
    CHECK(f_flee.is_finite());
    CHECK(f_flee.x < 0.0f);
    CHECK(f_flee.length() <= max_force + 1e-4f);

    // Arrive slows down inside slowing radius.
    const Vec3f f_arrive_far = steering::arrive(pos, Vec3f{}, Vec3f{20.0f, 0.0f, 0.0f}, max_speed, 20.0f, 5.0f);
    const Vec3f f_arrive_near = steering::arrive(pos, Vec3f{}, Vec3f{1.0f, 0.0f, 0.0f}, max_speed, 20.0f, 5.0f);
    CHECK(f_arrive_far.is_finite() && f_arrive_near.is_finite());
    CHECK(f_arrive_near.x > 0.0f && f_arrive_near.x < f_arrive_far.x);

    // Pursue leads moving target; Evade flees predicted position.
    const Vec3f f_pursue = steering::pursue(
        pos, Vec3f{2.0f, 0.0f, 0.0f}, Vec3f{10.0f, 0.0f, 0.0f}, Vec3f{0.0f, 5.0f, 0.0f}, max_speed, max_force);
    CHECK(f_pursue.is_finite());
    CHECK(f_pursue.y > 0.0f);

    const Vec3f f_evade = steering::evade(
        pos, Vec3f{2.0f, 0.0f, 0.0f}, Vec3f{5.0f, 0.0f, 0.0f}, Vec3f{-3.0f, 0.0f, 0.0f}, max_speed, max_force);
    CHECK(f_evade.is_finite());
    CHECK(f_evade.length() <= max_force + 1e-4f);

    // Wander is deterministic for identical PCG32 seeds.
    PCG32 rng_a{12345ULL};
    PCG32 rng_b{12345ULL};
    steering::WanderState ws_a{};
    steering::WanderState ws_b{};
    for (int i = 0; i < 16; ++i) {
        const Vec3f wa = steering::wander(pos, vel, max_speed, max_force, 4.0f, 2.0f, 0.5f, ws_a, rng_a, true);
        const Vec3f wb = steering::wander(pos, vel, max_speed, max_force, 4.0f, 2.0f, 0.5f, ws_b, rng_b, true);
        CHECK(wa.is_finite() && wb.is_finite());
        CHECK(wa == wb);
        CHECK(wa.length() <= max_force + 1e-4f);
    }

    // Flocking: separation, alignment, cohesion.
    const std::array<steering::Neighbor, 3> neighbors = {{
        {Vec3f{1.0f, 0.0f, 0.0f}, Vec3f{0.0f, 6.0f, 0.0f}},
        {Vec3f{1.5f, 0.5f, 0.0f}, Vec3f{0.0f, 8.0f, 0.0f}},
        {Vec3f{2.0f, -0.5f, 0.0f}, Vec3f{0.0f, 7.0f, 0.0f}},
    }};
    const std::span<const steering::Neighbor> span{neighbors};

    const Vec3f f_sep = steering::separation(pos, Vec3f{}, span, 3.0f, max_speed, max_force);
    const Vec3f f_ali = steering::alignment(pos, Vec3f{}, span, 5.0f, max_speed, max_force);
    const Vec3f f_coh = steering::cohesion(pos, Vec3f{}, span, 5.0f, max_speed, max_force);

    CHECK(f_sep.is_finite() && f_ali.is_finite() && f_coh.is_finite());
    CHECK(f_sep.x < 0.0f);  // Pushed away from neighbors on +X.
    CHECK(f_ali.y > 0.0f);  // Aligns with +Y neighbor velocities.
    CHECK(f_coh.x > 0.0f);  // Pulled toward +X neighbor centroid.
    CHECK(f_sep.length() <= max_force + 1e-4f);
    CHECK(f_ali.length() <= max_force + 1e-4f);
    CHECK(f_coh.length() <= max_force + 1e-4f);

    // Degenerate / NaN inputs produce finite zero force.
    const f32 nan = std::numeric_limits<f32>::quiet_NaN();
    const Vec3f f_nan = steering::seek(Vec3f{nan, 0.0f, 0.0f}, vel, Vec3f{1.0f, 0.0f, 0.0f}, max_speed, max_force);
    CHECK(f_nan.is_finite() && f_nan == Vec3f{});
}

}  // namespace

int main() {
    test_blackboard();
    test_behavior_tree_selector_sequence_inverter();
    test_behavior_tree_running_and_cooldown_and_repeater();
    test_utility_ai();
    test_steering_behaviors();
    return ::test::finish("test_behavior_ai");
}
