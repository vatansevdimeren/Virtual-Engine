#include "test_support.hpp"

#include "geai/navmesh_3d.hpp"

#include <cmath>
#include <limits>
#include <vector>

using geai::f32;
using geai::i32;
using geai::u16;
using geai::u32;
using geai::usize;
using geai::nav3d::CrowdAgent;
using geai::nav3d::NavMesh3D;
using geai::nav3d::Vec3;

namespace {

bool approx(f32 a, f32 b, f32 eps = 1e-4f) noexcept {
    return std::fabs(a - b) <= eps;
}

f32 path_length(const std::vector<Vec3>& pts) noexcept {
    f32 total = 0.0f;
    for (usize i = 0; i + 1u < pts.size(); ++i) {
        total += Vec3::dist(pts[i], pts[i + 1u]);
    }
    return total;
}

void add_quad(NavMesh3D& nav, f32 x0, f32 z0, f32 x1, f32 z1, f32 y = 0.0f, u16 flags = 1u, f32 cost = 1.0f) {
    nav.add_polygon(
        {
            Vec3{x0, y, z0},
            Vec3{x1, y, z0},
            Vec3{x1, y, z1},
            Vec3{x0, y, z1},
        },
        flags,
        cost);
}

void test_vec3_math() {
    const Vec3 a{1.0f, 2.0f, 3.0f};
    const Vec3 b{4.0f, -1.0f, 2.0f};

    CHECK(approx((a + b).x, 5.0f));
    CHECK(approx((a - b).y, 3.0f));
    CHECK(approx((a * 2.0f).z, 6.0f));
    CHECK(approx((3.0f * a).x, 3.0f));
    CHECK(approx(a.dot(b), 8.0f));

    const Vec3 cx = Vec3{1.0f, 0.0f, 0.0f}.cross(Vec3{0.0f, 1.0f, 0.0f});
    CHECK(approx(cx.x, 0.0f) && approx(cx.y, 0.0f) && approx(cx.z, 1.0f));

    const Vec3 n = Vec3{3.0f, 0.0f, 4.0f}.normalized();
    CHECK(approx(n.x, 0.6f) && approx(n.z, 0.8f));
    CHECK(approx(Vec3::dist(Vec3{0.0f, 0.0f, 0.0f}, Vec3{3.0f, 4.0f, 0.0f}), 5.0f));

    const Vec3 mid = Vec3::lerp(Vec3{0.0f, 0.0f, 0.0f}, Vec3{10.0f, 2.0f, 4.0f}, 0.5f);
    CHECK(approx(mid.x, 5.0f) && approx(mid.y, 1.0f) && approx(mid.z, 2.0f));
}

void test_adjacency_and_weld() {
    NavMesh3D nav;
    // Poly 0: [0,4] x [0,4]
    add_quad(nav, 0.0f, 0.0f, 4.0f, 4.0f);
    // Poly 1: slightly shifted by 0.005 (within default weld_eps = 0.01)
    add_quad(nav, 4.005f, 0.0f, 8.0f, 4.0f);
    // Poly 2: separated by 0.5 (outside weld_eps)
    add_quad(nav, 8.5f, 0.0f, 12.5f, 4.0f);

    nav.build_adjacency(0.01f);

    CHECK(nav.poly_count() == 3u);
    CHECK(nav.poly(0u).neighbors[1] == 1);
    CHECK(nav.poly(1u).neighbors[3] == 0);
    CHECK(nav.poly(1u).neighbors[1] == -1);
    CHECK(nav.poly(2u).neighbors[3] == -1);
}

void test_straight_funnel_collapses_waypoints() {
    NavMesh3D nav;
    for (int i = 0; i < 5; ++i) {
        const f32 x0 = static_cast<f32>(i) * 4.0f;
        add_quad(nav, x0, 0.0f, x0 + 4.0f, 4.0f);
    }
    nav.build_adjacency();

    const Vec3 start{0.5f, 0.0f, 0.5f};
    const Vec3 goal{19.5f, 0.0f, 3.5f};

    std::vector<u32> corridor;
    CHECK(nav.find_poly_corridor(start, goal, corridor));
    CHECK(corridor.size() == 5u);

    std::vector<Vec3> waypoints;
    CHECK(nav.find_path(start, goal, waypoints));
    CHECK(waypoints.size() == 2u);
    CHECK(approx(waypoints.front().x, start.x) && approx(waypoints.front().z, start.z));
    CHECK(approx(waypoints.back().x, goal.x) && approx(waypoints.back().z, goal.z));
}

void test_l_corridor_astar_and_funnel() {
    NavMesh3D nav;
    // L-shaped corridor of 5 rooms:
    // Horizontal leg along +X: poly 0, 1, 2
    // Corner poly 2 connects north (+Z) to poly 3, 4
    add_quad(nav, 0.0f, 0.0f, 4.0f, 4.0f);   // 0
    add_quad(nav, 4.0f, 0.0f, 8.0f, 4.0f);   // 1
    add_quad(nav, 8.0f, 0.0f, 12.0f, 4.0f);  // 2 (corner)
    add_quad(nav, 8.0f, 4.0f, 12.0f, 8.0f);  // 3
    add_quad(nav, 8.0f, 8.0f, 12.0f, 12.0f); // 4

    nav.build_adjacency();

    const Vec3 start{1.0f, 0.0f, 3.0f};
    const Vec3 goal{9.0f, 0.0f, 11.0f};

    std::vector<u32> corridor;
    CHECK(nav.find_poly_corridor(start, goal, corridor));
    CHECK(corridor.size() == 5u);
    CHECK(corridor[0] == 0u && corridor[1] == 1u && corridor[2] == 2u && corridor[3] == 3u && corridor[4] == 4u);

    // Compare funnel path against naive center-to-center path.
    std::vector<Vec3> center_path;
    center_path.push_back(start);
    for (const u32 pid : corridor) {
        center_path.push_back(nav.poly(pid).center);
    }
    center_path.push_back(goal);

    std::vector<Vec3> funnel_path;
    CHECK(nav.find_path(start, goal, funnel_path));
    CHECK(funnel_path.size() < center_path.size());
    CHECK(funnel_path.size() == 3u);  // start -> inner corner (8, 0, 4) -> goal
    CHECK(approx(funnel_path[0].x, start.x) && approx(funnel_path[0].z, start.z));
    CHECK(approx(funnel_path[1].x, 8.0f) && approx(funnel_path[1].z, 4.0f));
    CHECK(approx(funnel_path[2].x, goal.x) && approx(funnel_path[2].z, goal.z));
    CHECK(path_length(funnel_path) < path_length(center_path));
}

void test_area_mask_filtering() {
    constexpr u16 kWalkable = 0x0001u;
    constexpr u16 kBridge = 0x0002u;

    NavMesh3D nav;
    // Start room 0: [0,4] x [0,4]
    add_quad(nav, 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, kWalkable);
    // Goal room 1: [8,12] x [0,4]
    add_quad(nav, 8.0f, 0.0f, 12.0f, 4.0f, 0.0f, kWalkable);
    // Short locked bridge 2: [4,8] x [0,4]
    add_quad(nav, 4.0f, 0.0f, 8.0f, 4.0f, 0.0f, kBridge);
    // Longer walkable detour around the north: 3 -> 4 -> 5
    add_quad(nav, 0.0f, 4.0f, 4.0f, 8.0f, 0.0f, kWalkable);
    add_quad(nav, 4.0f, 4.0f, 8.0f, 8.0f, 0.0f, kWalkable);
    add_quad(nav, 8.0f, 4.0f, 12.0f, 8.0f, 0.0f, kWalkable);

    nav.build_adjacency();

    const Vec3 start{2.0f, 0.0f, 2.0f};
    const Vec3 goal{10.0f, 0.0f, 2.0f};

    std::vector<u32> corridor_all;
    CHECK(nav.find_poly_corridor(start, goal, corridor_all, 0xFFFFu));
    CHECK(corridor_all.size() == 3u);
    CHECK(corridor_all[1] == 2u);  // took short bridge

    std::vector<u32> corridor_no_bridge;
    CHECK(nav.find_poly_corridor(start, goal, corridor_no_bridge, kWalkable));
    CHECK(corridor_no_bridge.size() == 5u);  // took detour 0 -> 3 -> 4 -> 5 -> 1
    for (const u32 pid : corridor_no_bridge) {
        CHECK(pid != 2u);
    }

    // Disconnected bridge-only test: bridge disabled => unreachable.
    NavMesh3D split;
    add_quad(split, 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, kWalkable);
    add_quad(split, 4.0f, 0.0f, 8.0f, 4.0f, 0.0f, kBridge);
    add_quad(split, 8.0f, 0.0f, 12.0f, 4.0f, 0.0f, kWalkable);
    split.build_adjacency();

    std::vector<Vec3> blocked_path;
    CHECK(!split.find_path(Vec3{2.0f, 0.0f, 2.0f}, Vec3{10.0f, 0.0f, 2.0f}, blocked_path, kWalkable));
    CHECK(split.find_path(Vec3{2.0f, 0.0f, 2.0f}, Vec3{10.0f, 0.0f, 2.0f}, blocked_path, kWalkable | kBridge));
}

void simulate_crowd_to_goals(std::vector<CrowdAgent>& agents,
                             const std::vector<Vec3>& goals,
                             int ticks,
                             f32 dt,
                             f32& out_min_dist) {
    out_min_dist = std::numeric_limits<f32>::max();
    for (int t = 0; t < ticks; ++t) {
        for (usize i = 0; i < agents.size(); ++i) {
            const Vec3 to_goal = goals[i] - agents[i].pos;
            const f32 d = to_goal.length_xz();
            if (d > 0.05f) {
                const f32 speed = std::min(agents[i].max_speed, d * 2.5f);
                agents[i].pref_vel = Vec3{(to_goal.x / d) * speed, 0.0f, (to_goal.z / d) * speed};
            } else {
                agents[i].pref_vel = Vec3{};
            }
        }

        geai::nav3d::step_rvo_crowd(agents, dt, 4.5f, 1.5f);

        for (usize i = 0; i < agents.size(); ++i) {
            for (usize j = i + 1u; j < agents.size(); ++j) {
                const f32 dx = agents[j].pos.x - agents[i].pos.x;
                const f32 dz = agents[j].pos.z - agents[i].pos.z;
                const f32 d = std::sqrt(dx * dx + dz * dz);
                if (d < out_min_dist) {
                    out_min_dist = d;
                }
            }
        }
    }
}

void test_rvo_two_agent_swap() {
    auto make_scenario = [](std::vector<CrowdAgent>& agents, std::vector<Vec3>& goals) {
        agents = {
            CrowdAgent{0u, Vec3{-5.0f, 0.0f, 0.0f}, Vec3{}, Vec3{}, 0.5f, 4.0f},
            CrowdAgent{1u, Vec3{5.0f, 0.0f, 0.0f}, Vec3{}, Vec3{}, 0.5f, 4.0f},
        };
        goals = {
            Vec3{5.0f, 0.0f, 0.0f},
            Vec3{-5.0f, 0.0f, 0.0f},
        };
    };

    std::vector<CrowdAgent> agents_a;
    std::vector<Vec3> goals_a;
    make_scenario(agents_a, goals_a);
    f32 min_dist_a = 0.0f;
    simulate_crowd_to_goals(agents_a, goals_a, 360, 1.0f / 60.0f, min_dist_a);

    CHECK(min_dist_a >= 0.99f);
    CHECK(Vec3::dist(agents_a[0].pos, goals_a[0]) < 0.35f);
    CHECK(Vec3::dist(agents_a[1].pos, goals_a[1]) < 0.35f);

    // Determinism check: identical inputs produce identical positions.
    std::vector<CrowdAgent> agents_b;
    std::vector<Vec3> goals_b;
    make_scenario(agents_b, goals_b);
    f32 min_dist_b = 0.0f;
    simulate_crowd_to_goals(agents_b, goals_b, 360, 1.0f / 60.0f, min_dist_b);

    CHECK(agents_a[0].pos == agents_b[0].pos);
    CHECK(agents_a[1].pos == agents_b[1].pos);
}

void test_rvo_eight_agent_circle_swap() {
    constexpr usize kCount = 8u;
    constexpr f32 kRingRadius = 6.0f;
    constexpr f32 kTwoPi = 6.28318530717958647692f;

    std::vector<CrowdAgent> agents;
    std::vector<Vec3> goals;
    agents.reserve(kCount);
    goals.reserve(kCount);

    for (usize i = 0; i < kCount; ++i) {
        const f32 angle = (static_cast<f32>(i) / static_cast<f32>(kCount)) * kTwoPi;
        const Vec3 start{std::cos(angle) * kRingRadius, 0.0f, std::sin(angle) * kRingRadius};
        const Vec3 goal{-start.x, 0.0f, -start.z};
        agents.push_back(CrowdAgent{static_cast<u32>(i), start, Vec3{}, Vec3{}, 0.45f, 4.0f});
        goals.push_back(goal);
    }

    f32 min_dist = 0.0f;
    simulate_crowd_to_goals(agents, goals, 540, 1.0f / 60.0f, min_dist);

    CHECK(min_dist >= 0.88f);
    for (usize i = 0; i < kCount; ++i) {
        CHECK(Vec3::dist(agents[i].pos, goals[i]) < 0.5f);
    }
}

void test_rvo_nan_dt_leaves_agents_intact() {
    std::vector<CrowdAgent> agents = {
        CrowdAgent{0u, Vec3{-2.0f, 0.0f, 1.0f}, Vec3{1.0f, 0.0f, 0.0f}, Vec3{2.0f, 0.0f, 0.0f}, 0.5f, 4.0f},
        CrowdAgent{1u, Vec3{2.0f, 0.0f, -1.0f}, Vec3{-1.0f, 0.0f, 0.0f}, Vec3{-2.0f, 0.0f, 0.0f}, 0.5f, 4.0f},
    };
    const std::vector<CrowdAgent> snapshot = agents;

    geai::nav3d::step_rvo_crowd(agents, std::numeric_limits<f32>::quiet_NaN());
    geai::nav3d::step_rvo_crowd(agents, std::numeric_limits<f32>::infinity());
    geai::nav3d::step_rvo_crowd(agents, -std::numeric_limits<f32>::infinity());

    CHECK(agents.size() == snapshot.size());
    for (usize i = 0; i < agents.size(); ++i) {
        CHECK(agents[i].pos == snapshot[i].pos);
        CHECK(agents[i].vel == snapshot[i].vel);
        CHECK(std::isfinite(agents[i].pos.x) && std::isfinite(agents[i].pos.z));
        CHECK(std::isfinite(agents[i].vel.x) && std::isfinite(agents[i].vel.z));
    }
}

void test_point_in_poly_and_low_cost_astar() {
    geai::nav3d::NavPoly degenerate{};
    degenerate.verts = {Vec3{0.0f, 0.0f, 0.0f}, Vec3{2.0f, 0.0f, 0.0f}, Vec3{4.0f, 0.0f, 0.0f}};
    CHECK(!geai::nav3d::detail::point_in_poly_xz(degenerate, Vec3{1.0f, 0.0f, 0.0f}));

    geai::nav3d::NavPoly quad{};
    quad.verts = {Vec3{0.0f, 0.0f, 0.0f}, Vec3{4.0f, 0.0f, 0.0f}, Vec3{4.0f, 0.0f, 4.0f}, Vec3{0.0f, 0.0f, 4.0f}};
    CHECK(!geai::nav3d::detail::point_in_poly_xz(quad, Vec3{std::numeric_limits<f32>::quiet_NaN(), 0.0f, 1.0f}));
    CHECK(geai::nav3d::detail::point_in_poly_xz(quad, Vec3{2.0f, 0.0f, 2.0f}));

    // A* must choose the cheaper express lane (cost_mult = 0.25) even though it is geometrically longer.
    NavMesh3D nav;
    const u32 start_p = nav.add_polygon({{0, 0, 0}, {4, 0, 0}, {4, 0, 4}, {0, 0, 4}}, 1u, 1.0f);
    // Direct bridge (cost 1.0, total center dist 8.0)
    const u32 slow_p = nav.add_polygon({{4, 0, 0}, {8, 0, 0}, {8, 0, 4}, {4, 0, 4}}, 1u, 1.0f);
    const u32 goal_p = nav.add_polygon({{8, 0, 0}, {12, 0, 0}, {12, 0, 4}, {8, 0, 4}}, 1u, 1.0f);
    // Express detour north (cost 0.1 each -> much lower weighted cost despite longer distance)
    const u32 fast_1 = nav.add_polygon({{0, 0, 4}, {4, 0, 4}, {4, 0, 8}, {0, 0, 8}}, 1u, 0.1f);
    const u32 fast_2 = nav.add_polygon({{4, 0, 4}, {8, 0, 4}, {8, 0, 8}, {4, 0, 8}}, 1u, 0.1f);
    const u32 fast_3 = nav.add_polygon({{8, 0, 4}, {12, 0, 4}, {12, 0, 8}, {8, 0, 8}}, 1u, 0.1f);
    (void)start_p;
    (void)slow_p;
    (void)goal_p;
    (void)fast_1;
    (void)fast_2;
    (void)fast_3;
    nav.build_adjacency();

    std::vector<u32> corridor;
    CHECK(nav.find_poly_corridor(Vec3{2.0f, 0.0f, 2.0f}, Vec3{10.0f, 0.0f, 2.0f}, corridor));
    CHECK(corridor.size() == 5u && corridor[1] == fast_1 && corridor[2] == fast_2 && corridor[3] == fast_3);
}

}  // namespace

int main() {
    test_vec3_math();
    test_adjacency_and_weld();
    test_straight_funnel_collapses_waypoints();
    test_l_corridor_astar_and_funnel();
    test_area_mask_filtering();
    test_rvo_two_agent_swap();
    test_rvo_eight_agent_circle_swap();
    test_rvo_nan_dt_leaves_agents_intact();
    test_point_in_poly_and_low_cost_astar();
    return ::test::finish("navmesh_3d");
}
