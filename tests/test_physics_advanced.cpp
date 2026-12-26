#include "test_support.hpp"

#include "geai/physics_advanced.hpp"

#include <cmath>

namespace {

using namespace geai;
using namespace geai::phys_adv;

constexpr f32 kPi = 3.14159265358979323846f;

bool approx_eq(f32 a, f32 b, f32 eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

bool vec_approx_eq(Vec3f a, Vec3f b, f32 eps = 1e-4f) {
    return approx_eq(a.x, b.x, eps) && approx_eq(a.y, b.y, eps) && approx_eq(a.z, b.z, eps);
}

void test_vec3f_and_obb_euler() {
    const Vec3f a{1.0f, 2.0f, 3.0f};
    const Vec3f b{4.0f, -5.0f, 6.0f};

    CHECK(vec_approx_eq(a + b, {5.0f, -3.0f, 9.0f}));
    CHECK(vec_approx_eq(a - b, {-3.0f, 7.0f, -3.0f}));
    CHECK(vec_approx_eq(a * 2.0f, {2.0f, 4.0f, 6.0f}));
    CHECK(vec_approx_eq(2.0f * a, {2.0f, 4.0f, 6.0f}));
    CHECK(approx_eq(a.dot(b), 12.0f));
    CHECK(vec_approx_eq(Vec3f{1.0f, 0.0f, 0.0f}.cross({0.0f, 1.0f, 0.0f}), {0.0f, 0.0f, 1.0f}));
    CHECK(approx_eq(Vec3f{3.0f, 4.0f, 0.0f}.length(), 5.0f));
    CHECK(vec_approx_eq(Vec3f{0.0f, 5.0f, 0.0f}.normalized(), {0.0f, 1.0f, 0.0f}));
    CHECK(vec_approx_eq(Vec3f{0.0f, 0.0f, 0.0f}.normalized(), {0.0f, 0.0f, 0.0f}));

    const OBB3D obb = OBB3D::from_euler({1.0f, 2.0f, 3.0f}, {0.5f, 1.0f, 1.5f}, 0.3f, 0.7f, -0.4f);
    CHECK(approx_eq(obb.axes[0].length(), 1.0f));
    CHECK(approx_eq(obb.axes[1].length(), 1.0f));
    CHECK(approx_eq(obb.axes[2].length(), 1.0f));
    CHECK(approx_eq(obb.axes[0].dot(obb.axes[1]), 0.0f));
    CHECK(approx_eq(obb.axes[1].dot(obb.axes[2]), 0.0f));
    CHECK(approx_eq(obb.axes[2].dot(obb.axes[0]), 0.0f));
}

void test_obb_obb_sat() {
    // 1. Axis-aligned overlapping boxes (parallel axes guard exercised)
    const OBB3D a = OBB3D::from_euler({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 0.0f, 0.0f, 0.0f);
    const OBB3D b = OBB3D::from_euler({1.5f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 0.0f, 0.0f, 0.0f);
    const ContactInfo c1 = intersect_obb_obb(a, b);
    CHECK(c1.hit);
    CHECK(approx_eq(c1.penetration, 0.5f, 1e-3f));
    CHECK(approx_eq(c1.normal.x, -1.0f, 1e-3f));

    // Push A out by normal * penetration -> should barely touch / no longer deeply overlap.
    OBB3D a_sep = a;
    a_sep.center += c1.normal * (c1.penetration + 0.01f);
    CHECK(!intersect_obb_obb(a_sep, b).hit);

    // 2. Rotated 45 degrees around Y: diagonal half-extent is sqrt(2) ~= 1.4142.
    // Center distance 2.2 < 1.4142 + 1.0 = 2.4142 -> hit!
    const OBB3D r1 = OBB3D::from_euler({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 0.0f, kPi * 0.25f, 0.0f);
    const OBB3D r2 = OBB3D::from_euler({2.2f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 0.0f, 0.0f, 0.0f);
    const ContactInfo c2 = intersect_obb_obb(r1, r2);
    CHECK(c2.hit);
    CHECK(c2.penetration > 0.1f && c2.penetration < 0.3f);

    // Center distance 2.5 > 2.4142 -> miss!
    const OBB3D r3 = OBB3D::from_euler({2.5f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 0.0f, 0.0f, 0.0f);
    CHECK(!intersect_obb_obb(r1, r3).hit);

    // 3. Arbitrarily rotated non-overlapping pair separated along a rotated axis
    const OBB3D t1 = OBB3D::from_euler({0.0f, 0.0f, 0.0f}, {1.0f, 0.5f, 2.0f}, 0.4f, 0.9f, 0.2f);
    const OBB3D t2 = OBB3D::from_euler({5.0f, 0.0f, 0.0f}, {1.0f, 0.5f, 2.0f}, -0.3f, 0.5f, 0.7f);
    CHECK(!intersect_obb_obb(t1, t2).hit);
}

void test_sphere_obb() {
    const OBB3D box = OBB3D::from_euler({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 0.0f, kPi * 0.25f, 0.0f);

    // Clearly separated
    CHECK(!intersect_sphere_obb({5.0f, 0.0f, 0.0f}, 0.5f, box).hit);

    // Hitting the rotated +X/+Z corner at x = sqrt(2) ~= 1.4142
    const ContactInfo c_corner = intersect_sphere_obb({1.6f, 0.0f, 0.0f}, 0.5f, box);
    CHECK(c_corner.hit);
    CHECK(c_corner.penetration > 0.2f);
    CHECK(approx_eq(c_corner.normal.x, 1.0f, 1e-2f));

    // Sphere center strictly inside the OBB
    const ContactInfo c_in = intersect_sphere_obb({0.0f, 0.8f, 0.0f}, 0.5f, box);
    CHECK(c_in.hit);
    CHECK(approx_eq(c_in.penetration, 0.7f, 1e-3f));
    CHECK(vec_approx_eq(c_in.normal, {0.0f, 1.0f, 0.0f}, 1e-3f));
}

void test_triangle_queries() {
    const Triangle3D tri{
        {0.0f, 0.0f, 0.0f},
        {2.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 2.0f},
    };

    // Closest point: interior, edge, vertex
    CHECK(vec_approx_eq(closest_point_on_triangle({0.5f, 3.0f, 0.5f}, tri), {0.5f, 0.0f, 0.5f}));
    CHECK(vec_approx_eq(closest_point_on_triangle({-1.0f, 0.0f, -1.0f}, tri), {0.0f, 0.0f, 0.0f}));
    CHECK(vec_approx_eq(closest_point_on_triangle({1.0f, 0.0f, -1.0f}, tri), {1.0f, 0.0f, 0.0f}));
    CHECK(vec_approx_eq(closest_point_on_triangle({2.0f, 0.0f, 2.0f}, tri), {1.0f, 0.0f, 1.0f}));

    // Sphere-triangle intersection
    const ContactInfo cs = intersect_sphere_triangle({0.5f, 0.3f, 0.5f}, 0.5f, tri);
    CHECK(cs.hit);
    CHECK(approx_eq(cs.penetration, 0.2f, 1e-3f));
    CHECK(vec_approx_eq(cs.normal, {0.0f, 1.0f, 0.0f}, 1e-3f));
    CHECK(!intersect_sphere_triangle({0.5f, 1.0f, 0.5f}, 0.5f, tri).hit);

    // Moller-Trumbore raycast
    f32 hit_t = -1.0f;
    CHECK(raycast_triangle({0.5f, 5.0f, 0.5f}, {0.0f, -1.0f, 0.0f}, tri, 10.0f, hit_t));
    CHECK(approx_eq(hit_t, 5.0f, 1e-3f));

    // Max distance cutoff
    CHECK(!raycast_triangle({0.5f, 5.0f, 0.5f}, {0.0f, -1.0f, 0.0f}, tri, 4.0f, hit_t));
    // Parallel ray
    CHECK(!raycast_triangle({0.5f, 1.0f, 0.5f}, {1.0f, 0.0f, 0.0f}, tri, 10.0f, hit_t));
    // Miss outside triangle
    CHECK(!raycast_triangle({1.5f, 5.0f, 1.5f}, {0.0f, -1.0f, 0.0f}, tri, 10.0f, hit_t));

    // Degenerate triangles (zero-length edges) must return finite closest points without NaN/Inf.
    const Triangle3D deg_ab{{1.0f, 2.0f, 3.0f}, {1.0f, 2.0f, 3.0f}, {4.0f, 2.0f, 3.0f}};
    const Triangle3D deg_ac{{1.0f, 2.0f, 3.0f}, {4.0f, 2.0f, 3.0f}, {1.0f, 2.0f, 3.0f}};
    const Triangle3D deg_bc{{1.0f, 2.0f, 3.0f}, {4.0f, 2.0f, 3.0f}, {4.0f, 2.0f, 3.0f}};
    const Triangle3D deg_pt{{1.0f, 2.0f, 3.0f}, {1.0f, 2.0f, 3.0f}, {1.0f, 2.0f, 3.0f}};
    for (const Triangle3D& dt : {deg_ab, deg_ac, deg_bc, deg_pt}) {
        const Vec3f cp = closest_point_on_triangle({2.5f, 5.0f, 3.0f}, dt);
        CHECK(std::isfinite(cp.x) && std::isfinite(cp.y) && std::isfinite(cp.z));
    }
}

void test_heightmap_collider() {
    HeightmapCollider hm{};
    hm.width = 4;
    hm.height = 4;
    hm.cell_size = 1.0f;
    hm.heights.resize(16, 0.0f);

    // 45-degree slope rising along +X: h(x, z) = x
    for (u32 z = 0; z < hm.height; ++z) {
        for (u32 x = 0; x < hm.width; ++x) {
            hm.heights[z * hm.width + x] = static_cast<f32>(x);
        }
    }

    // Bilinear sampling
    CHECK(approx_eq(hm.sample_height(1.5f, 1.5f), 1.5f));
    CHECK(approx_eq(hm.sample_height(2.25f, 0.75f), 2.25f));

    // Slope normal: dh/dx = 1, dh/dz = 0 -> normalize(-1, 1, 0)
    const Vec3f expected_n = Vec3f{-1.0f, 1.0f, 0.0f}.normalized();
    const Vec3f n = hm.sample_normal(1.5f, 1.5f);
    CHECK(vec_approx_eq(n, expected_n, 1e-3f));

    // Sphere collision & bounce velocity reflection off slope
    const ContactInfo c = hm.collide_sphere({1.5f, 1.7f, 1.5f}, 0.5f);
    CHECK(c.hit);
    CHECK(c.penetration > 0.0f);
    CHECK(vec_approx_eq(c.normal, expected_n, 1e-3f));

    const Vec3f vel_in{0.0f, -10.0f, 0.0f};
    const Vec3f vel_out = vel_in - c.normal * (2.0f * vel_in.dot(c.normal));
    // Falling straight down onto a 45-degree slope facing (-1, 1, 0) reflects purely along -X!
    CHECK(vec_approx_eq(vel_out, {-10.0f, 0.0f, 0.0f}, 1e-2f));

    // High above the terrain -> no collision
    CHECK(!hm.collide_sphere({1.5f, 10.0f, 1.5f}, 0.5f).hit);
}

void test_ccd_sweeps() {
    // 1. Fast bullet hitting a very thin AABB wall (thickness 0.02, bullet travels 100 units in 1 step!)
    const Vec3f wall_min{10.0f, -5.0f, -5.0f};
    const Vec3f wall_max{10.02f, 5.0f, 5.0f};
    const SweepResult sw = sweep_sphere_aabb({0.0f, 0.0f, 0.0f}, {100.0f, 0.0f, 0.0f}, 0.25f, wall_min, wall_max);
    CHECK(sw.hit);
    CHECK(approx_eq(sw.toi, (10.0f - 0.25f) / 100.0f, 1e-3f));
    CHECK(vec_approx_eq(sw.normal, {-1.0f, 0.0f, 0.0f}, 1e-3f));
    CHECK(approx_eq(sw.hit_point.x, 10.0f, 1e-3f));

    // Bullet missing the wall
    CHECK(!sweep_sphere_aabb({0.0f, 20.0f, 0.0f}, {100.0f, 0.0f, 0.0f}, 0.25f, wall_min, wall_max).hit);

    // Already overlapping at t = 0
    const SweepResult sw0 = sweep_sphere_aabb({10.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 0.25f, wall_min, wall_max);
    CHECK(sw0.hit);
    CHECK(approx_eq(sw0.toi, 0.0f));

    // 2. Fast bullet hitting a zero-thickness triangle (travels 1000 units in 1 step!)
    const Triangle3D wall_tri{
        {25.0f, -5.0f, -5.0f},
        {25.0f, 5.0f, -5.0f},
        {25.0f, 0.0f, 10.0f},
    };
    const SweepResult st = sweep_sphere_triangle({0.0f, 0.0f, 0.0f}, {1000.0f, 0.0f, 0.0f}, 0.5f, wall_tri);
    CHECK(st.hit);
    CHECK(approx_eq(st.toi, (25.0f - 0.5f) / 1000.0f, 1e-3f));
    CHECK(vec_approx_eq(st.normal, {-1.0f, 0.0f, 0.0f}, 1e-2f));
    CHECK(approx_eq(st.hit_point.x, 25.0f, 1e-2f));

    // Bullet missing the triangle
    CHECK(!sweep_sphere_triangle({0.0f, 50.0f, 0.0f}, {1000.0f, 0.0f, 0.0f}, 0.5f, wall_tri).hit);
    // Bullet parallel to the triangle plane outside radius slab
    CHECK(!sweep_sphere_triangle({0.0f, 0.0f, 0.0f}, {0.0f, 100.0f, 0.0f}, 0.5f, wall_tri).hit);

    // Extreme delta magnitude must clamp sample count in f32 before casting to u32 (no UB/overflow).
    const SweepResult huge = sweep_sphere_triangle({0.0f, 0.0f, 0.0f}, {1e20f, 0.0f, 0.0f}, 0.5f, wall_tri);
    CHECK(std::isfinite(huge.toi));
}

}  // namespace

int main() {
    test_vec3f_and_obb_euler();
    test_obb_obb_sat();
    test_sphere_obb();
    test_triangle_queries();
    test_heightmap_collider();
    test_ccd_sweeps();
    return ::test::finish("test_physics_advanced");
}
