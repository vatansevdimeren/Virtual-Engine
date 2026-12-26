#include "test_support.hpp"

#include "geai/ai_tactical.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace geai::ai_tac;

enum Fact : geai::u32 {
    kHasAmmo = 0u,
    kLoaded = 1u,
    kInCover = 2u,
    kEnemyAlive = 3u,
    kHasGrenade = 4u,
};

bool approx_eq(geai::f32 a, geai::f32 b, geai::f32 eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void test_world_state_basics() {
    WorldState s{};
    CHECK(!s.has(kHasAmmo));
    CHECK(!s.get(kHasAmmo, false));

    s.set(kHasAmmo, true);
    s.set(kEnemyAlive, true);
    CHECK(s.has(kHasAmmo));
    CHECK(s.get(kHasAmmo));
    CHECK(s.get(kEnemyAlive));

    WorldState goal{};
    goal.set(kEnemyAlive, false);
    CHECK(!s.satisfies(goal));

    WorldState eff{};
    eff.set(kEnemyAlive, false);
    const WorldState next = s.apply(eff);
    CHECK(next.satisfies(goal));
    CHECK(next.get(kHasAmmo));
    CHECK(!next.get(kEnemyAlive));
}

void test_goap_multistep_and_cheaper_alt() {
    WorldState initial{};
    initial.set(kHasAmmo, false);
    initial.set(kLoaded, false);
    initial.set(kInCover, false);
    initial.set(kEnemyAlive, true);

    WorldState goal{};
    goal.set(kEnemyAlive, false);

    // Already satisfied check.
    {
        const GoapPlan trivial = plan_goap(initial, initial, {});
        CHECK(trivial.found);
        CHECK(trivial.action_indices.empty());
        CHECK(approx_eq(trivial.total_cost, 0.0f));
    }

    // Multi-step chain: FindAmmo(2) -> Reload(1) -> TakeCover(2) -> Shoot(1) = 6.0
    std::vector<GoapAction> actions;
    {
        GoapAction find_ammo{"FindAmmo", 2.0f};
        find_ammo.precond.set(kHasAmmo, false);
        find_ammo.effects.set(kHasAmmo, true);
        actions.push_back(find_ammo);

        GoapAction reload{"Reload", 1.0f};
        reload.precond.set(kHasAmmo, true);
        reload.precond.set(kLoaded, false);
        reload.effects.set(kLoaded, true);
        actions.push_back(reload);

        GoapAction take_cover{"TakeCover", 2.0f};
        take_cover.precond.set(kInCover, false);
        take_cover.effects.set(kInCover, true);
        actions.push_back(take_cover);

        GoapAction shoot{"Shoot", 1.0f};
        shoot.precond.set(kLoaded, true);
        shoot.precond.set(kInCover, true);
        shoot.effects.set(kEnemyAlive, false);
        actions.push_back(shoot);
    }

    const GoapPlan plan1 = plan_goap(initial, goal, actions);
    CHECK(plan1.found);
    CHECK(approx_eq(plan1.total_cost, 6.0f));
    CHECK(plan1.action_indices.size() == 4u);
    if (plan1.action_indices.size() == 4u) {
        CHECK(actions[plan1.action_indices[0]].name == "FindAmmo" ||
              actions[plan1.action_indices[0]].name == "TakeCover");
        CHECK(actions[plan1.action_indices[3]].name == "Shoot");
    }

    // Determinism check.
    const GoapPlan plan1_repeat = plan_goap(initial, goal, actions);
    CHECK(plan1_repeat.found);
    CHECK(plan1_repeat.action_indices == plan1.action_indices);
    CHECK(approx_eq(plan1_repeat.total_cost, plan1.total_cost));

    // Add a cheaper alternative: ThrowGrenade(3.5) beats the 6.0 chain.
    GoapAction grenade{"ThrowGrenade", 3.5f};
    grenade.precond.set(kHasGrenade, true);
    grenade.effects.set(kEnemyAlive, false);
    actions.push_back(grenade);

    WorldState with_grenade = initial;
    with_grenade.set(kHasGrenade, true);

    const GoapPlan plan2 = plan_goap(with_grenade, goal, actions);
    CHECK(plan2.found);
    CHECK(approx_eq(plan2.total_cost, 3.5f));
    CHECK(plan2.action_indices.size() == 1u);
    if (plan2.action_indices.size() == 1u) {
        CHECK(actions[plan2.action_indices[0]].name == "ThrowGrenade");
    }

    // Expansion budget exhaustion returns not found.
    const GoapPlan no_budget = plan_goap(initial, goal, actions, 0u);
    CHECK(!no_budget.found);

    // Impossible goal rejection.
    WorldState impossible_goal{};
    impossible_goal.set(42u, true);
    const GoapPlan impossible = plan_goap(initial, impossible_goal, actions);
    CHECK(!impossible.found);
    CHECK(impossible.action_indices.empty());
}

void test_eqs_grid_and_ring() {
    // Grid generation: half_extent=4, step=2 -> 5x5 = 25 candidates.
    auto grid = generate_grid_candidates({0.0f, 1.0f, 0.0f}, 4.0f, 2.0f);
    CHECK(grid.size() == 25u);
    CHECK(generate_grid_candidates({0.0f, 0.0f, 0.0f}, 4.0f, 0.0f).empty());

    // Prefer tactical cover ~6m from enemy at (6, 1, 0), aligned forward (+X), excluding origin.
    const Vec3 enemy{6.0f, 1.0f, 0.0f};
    score_distance(grid, enemy, 6.0f, 2.0f, 10.0f);
    score_dot_alignment(grid, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1.0f, -0.5f);
    filter_custom(grid, [](const EqCandidate& c) {
        return !(approx_eq(c.pos.x, 4.0f) && approx_eq(c.pos.z, 0.0f));
    });

    EqCandidate best_grid{};
    CHECK(select_best_candidate(grid, best_grid));
    CHECK(best_grid.valid);
    CHECK(best_grid.pos.x >= 0.0f);
    CHECK(!(approx_eq(best_grid.pos.x, 4.0f) && approx_eq(best_grid.pos.z, 0.0f)));

    // Ring generation: 8 candidates on radius 5.
    auto ring = generate_ring_candidates({0.0f, 0.0f, 0.0f}, 5.0f, 8u);
    CHECK(ring.size() == 8u);
    CHECK(generate_ring_candidates({0.0f, 0.0f, 0.0f}, 5.0f, 0u).empty());
    for (const EqCandidate& c : ring) {
        CHECK(approx_eq(c.pos.length(), 5.0f, 1e-3f));
    }

    // Best candidate directly along +X should be (5, 0, 0).
    score_dot_alignment(ring, {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1.0f, 0.5f);
    EqCandidate best_ring{};
    CHECK(select_best_candidate(ring, best_ring));
    CHECK(approx_eq(best_ring.pos.x, 5.0f, 1e-3f));
    CHECK(approx_eq(best_ring.pos.z, 0.0f, 1e-3f));

    // Deterministic tie-breaking: first equal-score valid candidate wins.
    std::vector<EqCandidate> tied{
        {{1.0f, 0.0f, 0.0f}, 5.0f, true},
        {{2.0f, 0.0f, 0.0f}, 5.0f, true},
        {{3.0f, 0.0f, 0.0f}, 4.0f, true},
    };
    EqCandidate best_tied{};
    CHECK(select_best_candidate(tied, best_tied));
    CHECK(approx_eq(best_tied.pos.x, 1.0f));

    // All invalid returns false.
    filter_custom(tied, [](const EqCandidate&) { return false; });
    CHECK(!select_best_candidate(tied, best_tied));
}

void test_perception_sight_hearing_memory() {
    PerceptionSystem perception;
    const Vec3 eye{0.0f, 1.7f, 0.0f};
    const Vec3 fwd{0.0f, 0.0f, 1.0f};
    const geai::f32 fov_deg = 90.0f;
    const geai::f32 sight_range = 20.0f;
    const geai::f32 hearing_range = 10.0f;
    const geai::f32 memory_sec = 4.0f;

    CHECK(perception.highest_threat() == nullptr);

    // Target 1: in front within sight range (visual only).
    // Target 2: behind eye, silent (should NOT be perceived).
    // Target 3: behind eye, loud within hearing range (should be heard, not visible).
    // Target 4: in front beyond sight range, silent (should NOT be perceived).
    const std::vector<Stimulus> stimuli{
        {1u, {0.0f, 1.7f, 10.0f}, 0.0f, true},
        {2u, {0.0f, 1.7f, -5.0f}, 0.0f, true},
        {3u, {0.0f, 1.7f, -6.0f}, 1.0f, true},
        {4u, {0.0f, 1.7f, 35.0f}, 0.0f, true},
    };

    perception.update(eye, fwd, fov_deg, sight_range, hearing_range, stimuli, 0.5f, memory_sec);
    CHECK(perception.targets().size() == 2u);

    const PerceivedTarget* top = perception.highest_threat();
    CHECK(top != nullptr);
    if (top != nullptr) {
        CHECK(top->source_id == 1u);
        CHECK(top->currently_visible);
        CHECK(approx_eq(top->awareness, 1.0f));
        CHECK(approx_eq(top->time_since_seen, 0.0f));
    }

    // Verify heard target 3 is present and not currently visible.
    bool saw_target_3 = false;
    for (const PerceivedTarget& t : perception.targets()) {
        if (t.source_id == 3u) {
            saw_target_3 = true;
            CHECK(!t.currently_visible);
            CHECK(t.awareness > 0.0f && t.awareness < 1.0f);
            CHECK(approx_eq(t.last_known_pos.z, -6.0f));
        }
    }
    CHECK(saw_target_3);

    // Partial decay: no stimuli for 2.0s (half of memory_sec=4.0s).
    perception.update(eye, fwd, fov_deg, sight_range, hearing_range, {}, 2.0f, memory_sec);
    CHECK(!perception.targets().empty());
    top = perception.highest_threat();
    CHECK(top != nullptr);
    if (top != nullptr) {
        CHECK(top->source_id == 1u);
        CHECK(!top->currently_visible);
        CHECK(approx_eq(top->time_since_seen, 2.0f));
        CHECK(approx_eq(top->awareness, 0.5f));
    }

    // Full decay: another 2.5s elapses -> all targets forgotten.
    perception.update(eye, fwd, fov_deg, sight_range, hearing_range, {}, 2.5f, memory_sec);
    CHECK(perception.targets().empty());
    CHECK(perception.highest_threat() == nullptr);
}

void test_eqs_and_perception_edge_cases() {
    const geai::f32 inf = std::numeric_limits<geai::f32>::infinity();
    const geai::f32 qnan = std::numeric_limits<geai::f32>::quiet_NaN();

    // Non-finite or excessive grid extent/step ratio returns empty safely without UB/OOM.
    CHECK(generate_grid_candidates({0.0f, 0.0f, 0.0f}, inf, 1.0f).empty());
    CHECK(generate_grid_candidates({0.0f, 0.0f, 0.0f}, 4.0f, inf).empty());
    CHECK(generate_grid_candidates({0.0f, 0.0f, 0.0f}, qnan, 1.0f).empty());
    CHECK(generate_grid_candidates({0.0f, 0.0f, 0.0f}, 1e10f, 1.0f).empty());

    // Zero effective hearing range at dist == 0 must not trigger 0/0 = NaN.
    PerceptionSystem perception;
    const Vec3 eye{0.0f, 1.7f, 0.0f};
    const Vec3 fwd{0.0f, 0.0f, 1.0f};
    const std::vector<Stimulus> tiny_audio{
        {7u, eye, 1e-20f, false},
    };
    perception.update(eye, fwd, 90.0f, 20.0f, 1e-20f, tiny_audio, 0.1f, 4.0f);
    CHECK(perception.targets().empty());
}

}  // namespace

int main() {
    test_world_state_basics();
    test_goap_multistep_and_cheaper_alt();
    test_eqs_grid_and_ring();
    test_perception_sight_hearing_memory();
    test_eqs_and_perception_edge_cases();
    return ::test::finish("ai_tactical");
}
