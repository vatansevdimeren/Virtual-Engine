#include "geai/splines_triggers.hpp"
#include "test_support.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

using geai::f32;
using geai::u32;
using geai::gpu::Vec3;

bool approx(f32 a, f32 b, f32 eps = 1e-4f) noexcept {
    return std::fabs(a - b) <= eps;
}

bool approx_vec3(Vec3 a, Vec3 b, f32 eps = 1e-4f) noexcept {
    return approx(a.x, b.x, eps) && approx(a.y, b.y, eps) && approx(a.z, b.z, eps);
}

f32 vec3_dist(Vec3 a, Vec3 b) noexcept {
    const f32 dx = b.x - a.x;
    const f32 dy = b.y - a.y;
    const f32 dz = b.z - a.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

f32 vec3_len(Vec3 v) noexcept {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

void test_catmull_rom_endpoints_and_tangents() {
    geai::spline::Spline3D spline;
    CHECK(spline.point_count() == 0u);
    CHECK(approx_vec3(spline.evaluate(0.5f), {0.0f, 0.0f, 0.0f}));

    spline.add_point({0.0f, 0.0f, 0.0f});
    CHECK(spline.point_count() == 1u);
    CHECK(approx_vec3(spline.evaluate(0.5f), {0.0f, 0.0f, 0.0f}));

    spline.add_point({2.0f, 1.0f, 0.0f});
    spline.add_point({5.0f, -1.0f, 3.0f});
    spline.add_point({8.0f, 2.0f, 4.0f});
    CHECK(spline.point_count() == 4u);

    // Exact endpoint interpolation.
    CHECK(approx_vec3(spline.evaluate(0.0f), {0.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3(spline.evaluate(1.0f), {8.0f, 2.0f, 4.0f}));

    // Interior knot interpolation at segment boundaries (3 segments -> t = 1/3, 2/3).
    CHECK(approx_vec3(spline.evaluate(1.0f / 3.0f), {2.0f, 1.0f, 0.0f}, 1e-3f));
    CHECK(approx_vec3(spline.evaluate(2.0f / 3.0f), {5.0f, -1.0f, 3.0f}, 1e-3f));

    // Clamping outside [0, 1] for open splines.
    CHECK(approx_vec3(spline.evaluate(-0.5f), {0.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3(spline.evaluate(1.5f), {8.0f, 2.0f, 4.0f}));

    // Tangents must be unit length and point generally forward (+X).
    for (u32 i = 0u; i <= 10u; ++i) {
        const f32 t = static_cast<f32>(i) * 0.1f;
        const Vec3 tan = spline.tangent(t);
        CHECK(approx(vec3_len(tan), 1.0f, 1e-3f));
        CHECK(tan.x > 0.0f);
    }

    // Clear resets points and LUT.
    spline.rebuild_lut(16u);
    CHECK(spline.total_length() > 8.0f);
    spline.clear();
    CHECK(spline.point_count() == 0u);
    CHECK(approx(spline.total_length(), 0.0f));
}

void test_closed_loop_continuity() {
    geai::spline::Spline3D loop;
    loop.add_point({10.0f, 0.0f, 0.0f});
    loop.add_point({0.0f, 0.0f, 10.0f});
    loop.add_point({-10.0f, 0.0f, 0.0f});
    loop.add_point({0.0f, 0.0f, -10.0f});
    loop.set_closed(true);

    // Position and tangent continuity across the t=0 / t=1 seam.
    const Vec3 p_start = loop.evaluate(0.0f);
    const Vec3 p_end = loop.evaluate(1.0f);
    CHECK(approx_vec3(p_start, {10.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3(p_start, p_end, 1e-4f));

    const Vec3 t_start = loop.tangent(0.0f);
    const Vec3 t_end = loop.tangent(1.0f);
    CHECK(approx(vec3_len(t_start), 1.0f, 1e-3f));
    CHECK(approx_vec3(t_start, t_end, 1e-3f));

    // Smooth approach from both sides of the seam.
    const Vec3 p_before = loop.evaluate(0.999f);
    const Vec3 p_after = loop.evaluate(0.001f);
    CHECK(vec3_dist(p_before, p_start) < 0.2f);
    CHECK(vec3_dist(p_after, p_start) < 0.2f);

    // Wrapping parameter t outside [0, 1].
    CHECK(approx_vec3(loop.evaluate(1.25f), loop.evaluate(0.25f), 1e-4f));
    CHECK(approx_vec3(loop.evaluate(-0.25f), loop.evaluate(0.75f), 1e-4f));

    // Distance wrapping on closed loop.
    loop.rebuild_lut(32u);
    const f32 len = loop.total_length();
    CHECK(len > 55.0f && len < 70.0f);
    CHECK(approx_vec3(loop.sample_at_distance(0.0f), loop.sample_at_distance(len), 1e-2f));
    CHECK(approx_vec3(loop.sample_at_distance(len * 0.25f), loop.sample_at_distance(len * 1.25f), 1e-2f));
}

void test_constant_speed_arc_length_lut() {
    // Deliberately uneven control point spacing: 1 unit, 10 units, 2 units.
    geai::spline::Spline3D rail;
    rail.add_point({0.0f, 0.0f, 0.0f});
    rail.add_point({1.0f, 0.0f, 0.0f});
    rail.add_point({11.0f, 0.0f, 0.0f});
    rail.add_point({13.0f, 0.0f, 0.0f});
    rail.rebuild_lut(32u);

    const f32 total_len = rail.total_length();
    CHECK(approx(total_len, 13.0f, 0.05f));

    constexpr u32 kSteps = 26u;
    const f32 step_dist = total_len / static_cast<f32>(kSteps);
    Vec3 prev = rail.sample_at_distance(0.0f);
    CHECK(approx_vec3(prev, {0.0f, 0.0f, 0.0f}, 1e-3f));

    for (u32 i = 1u; i <= kSteps; ++i) {
        const f32 d = static_cast<f32>(i) * step_dist;
        const Vec3 cur = rail.sample_at_distance(d);
        const f32 seg_len = vec3_dist(prev, cur);
        CHECK(approx(seg_len, step_dist, 0.05f));
        prev = cur;
    }

    CHECK(approx_vec3(rail.sample_at_distance(total_len), {13.0f, 0.0f, 0.0f}, 1e-3f));
    // Open spline clamps distance beyond ends.
    CHECK(approx_vec3(rail.sample_at_distance(-5.0f), {0.0f, 0.0f, 0.0f}, 1e-3f));
    CHECK(approx_vec3(rail.sample_at_distance(total_len + 10.0f), {13.0f, 0.0f, 0.0f}, 1e-3f));
}

void test_cubic_bezier() {
    const Vec3 p0{0.0f, 0.0f, 0.0f};
    const Vec3 p1{0.0f, 4.0f, 0.0f};
    const Vec3 p2{4.0f, 4.0f, 2.0f};
    const Vec3 p3{4.0f, 0.0f, 2.0f};

    CHECK(approx_vec3(geai::spline::eval_cubic_bezier(p0, p1, p2, p3, 0.0f), p0));
    CHECK(approx_vec3(geai::spline::eval_cubic_bezier(p0, p1, p2, p3, 1.0f), p3));

    // Exact midpoint: 0.125*p0 + 0.375*p1 + 0.375*p2 + 0.125*p3 = (2.0, 3.0, 1.0).
    const Vec3 mid = geai::spline::eval_cubic_bezier(p0, p1, p2, p3, 0.5f);
    CHECK(approx_vec3(mid, {2.0f, 3.0f, 1.0f}, 1e-5f));

    // Midpoint tangent should be horizontal (y == 0) and unit length.
    const Vec3 mid_tan = geai::spline::eval_cubic_bezier_tangent(p0, p1, p2, p3, 0.5f);
    CHECK(approx(vec3_len(mid_tan), 1.0f, 1e-4f));
    CHECK(approx(mid_tan.y, 0.0f, 1e-4f));
    CHECK(mid_tan.x > 0.0f && mid_tan.z > 0.0f);
}

void test_trigger_world() {
    geai::trigger::TriggerWorld world;
    constexpr u32 kMaskPlayer = 1u << 0u;
    constexpr u32 kMaskEnemy = 1u << 1u;

    world.add_box(10u, {0.0f, 0.0f, 0.0f}, {2.0f, 2.0f, 2.0f}, kMaskPlayer);
    world.add_sphere(20u, {10.0f, 0.0f, 0.0f}, 3.0f, kMaskPlayer | kMaskEnemy);
    CHECK(world.volume_count() == 2u);

    std::vector<geai::trigger::TriggerEvent> events;

    // Tick 1: Actor 1 outside both volumes -> no events.
    world.update_actor(1u, {-5.0f, 0.0f, 0.0f}, kMaskPlayer, events);
    CHECK(events.empty());

    // Tick 2: Actor 1 enters Box 10 -> Enter.
    events.clear();
    world.update_actor(1u, {1.5f, 0.0f, -1.0f}, kMaskPlayer, events);
    CHECK(events.size() == 1u);
    CHECK(events[0].trigger_id == 10u);
    CHECK(events[0].actor_id == 1u);
    CHECK(events[0].type == geai::trigger::TriggerEventType::Enter);

    // Tick 3: Actor 1 remains inside Box 10 -> Stay.
    events.clear();
    world.update_actor(1u, {0.0f, 1.0f, 0.5f}, kMaskPlayer, events);
    CHECK(events.size() == 1u);
    CHECK(events[0].trigger_id == 10u);
    CHECK(events[0].type == geai::trigger::TriggerEventType::Stay);

    // Tick 4: Actor 1 leaves Box 10 -> Exit.
    events.clear();
    world.update_actor(1u, {3.0f, 0.0f, 0.0f}, kMaskPlayer, events);
    CHECK(events.size() == 1u);
    CHECK(events[0].trigger_id == 10u);
    CHECK(events[0].type == geai::trigger::TriggerEventType::Exit);

    // Tick 5: Actor 1 still outside -> no events.
    events.clear();
    world.update_actor(1u, {4.0f, 0.0f, 0.0f}, kMaskPlayer, events);
    CHECK(events.empty());

    // Mask filtering: Enemy (actor 2) inside Box 10 (player-only) -> no event.
    events.clear();
    world.update_actor(2u, {0.0f, 0.0f, 0.0f}, kMaskEnemy, events);
    CHECK(events.empty());

    // Enemy enters Sphere 20 (player | enemy) -> Enter.
    events.clear();
    world.update_actor(2u, {11.0f, 1.0f, 0.0f}, kMaskEnemy, events);
    CHECK(events.size() == 1u);
    CHECK(events[0].trigger_id == 20u);
    CHECK(events[0].actor_id == 2u);
    CHECK(events[0].type == geai::trigger::TriggerEventType::Enter);

    // Disabled volume exit: disable Sphere 20 while actor 2 is still inside -> Exit.
    world.set_enabled(20u, false);
    events.clear();
    world.update_actor(2u, {11.0f, 1.0f, 0.0f}, kMaskEnemy, events);
    CHECK(events.size() == 1u);
    CHECK(events[0].trigger_id == 20u);
    CHECK(events[0].actor_id == 2u);
    CHECK(events[0].type == geai::trigger::TriggerEventType::Exit);

    // Subsequent tick while still disabled -> no events.
    events.clear();
    world.update_actor(2u, {11.0f, 1.0f, 0.0f}, kMaskEnemy, events);
    CHECK(events.empty());

    // Re-enabling Sphere 20 while actor 2 is still inside -> Enter again.
    world.set_enabled(20u, true);
    events.clear();
    world.update_actor(2u, {11.0f, 1.0f, 0.0f}, kMaskEnemy, events);
    CHECK(events.size() == 1u);
    CHECK(events[0].trigger_id == 20u);
    CHECK(events[0].type == geai::trigger::TriggerEventType::Enter);

    // Non-finite position safely exits active overlap.
    const f32 nan_val = std::numeric_limits<f32>::quiet_NaN();
    events.clear();
    world.update_actor(2u, {nan_val, 0.0f, 0.0f}, kMaskEnemy, events);
    CHECK(events.size() == 1u);
    CHECK(events[0].trigger_id == 20u);
    CHECK(events[0].type == geai::trigger::TriggerEventType::Exit);
}

}  // namespace

int main() {
    test_catmull_rom_endpoints_and_tangents();
    test_closed_loop_continuity();
    test_constant_speed_arc_length_lut();
    test_cubic_bezier();
    test_trigger_world();
    return ::test::finish("test_splines_triggers");
}
