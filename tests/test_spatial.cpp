#include "geai/spatial.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

using geai::PCG32;
using geai::f32;
using geai::u32;
using geai::gpu::Vec3;
using geai::spatial::Aabb3D;
using geai::spatial::Bvh3D;
using geai::spatial::Item2D;
using geai::spatial::Item3D;
using geai::spatial::Quadtree2D;

std::vector<u32> brute_quadtree_aabb(
    const std::vector<Item2D>& items,
    f32 min_x,
    f32 min_y,
    f32 max_x,
    f32 max_y) {
    std::vector<u32> ids;
    for (const Item2D& it : items) {
        if (it.min_x <= max_x && it.max_x >= min_x &&
            it.min_y <= max_y && it.max_y >= min_y) {
            ids.push_back(it.id);
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

std::vector<u32> brute_quadtree_radius(
    const std::vector<Item2D>& items,
    f32 cx,
    f32 cy,
    f32 radius) {
    std::vector<u32> ids;
    if (radius < 0.0f) {
        return ids;
    }
    const f32 r2 = radius * radius;
    for (const Item2D& it : items) {
        const f32 qx = (cx < it.min_x) ? it.min_x : ((cx > it.max_x) ? it.max_x : cx);
        const f32 qy = (cy < it.min_y) ? it.min_y : ((cy > it.max_y) ? it.max_y : cy);
        const f32 dx = cx - qx;
        const f32 dy = cy - qy;
        if ((dx * dx + dy * dy) <= r2) {
            ids.push_back(it.id);
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

bool brute_ray_box(Vec3 o, Vec3 d, f32 max_dist, const Aabb3D& b) {
    if (max_dist < 0.0f) {
        return false;
    }
    const f32 len_sq = d.x * d.x + d.y * d.y + d.z * d.z;
    if (len_sq <= 1e-24f) {
        return false;
    }
    f32 tmin = 0.0f;
    f32 tmax = max_dist;

    const f32 ov[3] = {o.x, o.y, o.z};
    const f32 dv[3] = {d.x, d.y, d.z};
    const f32 bmin[3] = {b.min_p.x, b.min_p.y, b.min_p.z};
    const f32 bmax[3] = {b.max_p.x, b.max_p.y, b.max_p.z};

    for (u32 axis = 0u; axis < 3u; ++axis) {
        if (std::fabs(dv[axis]) <= 1e-12f) {
            if (ov[axis] < bmin[axis] || ov[axis] > bmax[axis]) {
                return false;
            }
        } else {
            const f32 inv = 1.0f / dv[axis];
            f32 t0 = (bmin[axis] - ov[axis]) * inv;
            f32 t1 = (bmax[axis] - ov[axis]) * inv;
            if (t0 > t1) {
                std::swap(t0, t1);
            }
            if (t0 > tmin) tmin = t0;
            if (t1 < tmax) tmax = t1;
            if (tmin > tmax) {
                return false;
            }
        }
    }
    return true;
}

std::vector<u32> brute_bvh_aabb(const std::vector<Item3D>& items, const Aabb3D& box) {
    std::vector<u32> ids;
    for (const Item3D& it : items) {
        if (it.bounds.overlaps(box)) {
            ids.push_back(it.id);
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

std::vector<u32> brute_bvh_ray(const std::vector<Item3D>& items, Vec3 o, Vec3 d, f32 max_dist) {
    std::vector<u32> ids;
    for (const Item3D& it : items) {
        if (brute_ray_box(o, d, max_dist, it.bounds)) {
            ids.push_back(it.id);
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

void test_quadtree_2d() {
    PCG32 rng(0x51A71A12DULL);
    Quadtree2D qt;
    qt.init(-100.0f, -100.0f, 100.0f, 100.0f, 6u, 8u);
    CHECK(qt.empty());
    CHECK(qt.node_count() == 1u);

    std::vector<Item2D> items;
    items.reserve(500u);

    for (u32 i = 0u; i < 500u; ++i) {
        // Place 490 items inside root bounds and 10 items straddling/outside root bounds.
        const f32 range = (i < 490u) ? 95.0f : 115.0f;
        const f32 cx = rng.range_f32(-range, range);
        const f32 cy = rng.range_f32(-range, range);
        const f32 hw = rng.range_f32(0.25f, 6.0f);
        const f32 hh = rng.range_f32(0.25f, 6.0f);

        const Item2D item{i + 1u, cx - hw, cy - hh, cx + hw, cy + hh};
        items.push_back(item);
        qt.insert(item);
    }

    CHECK(qt.item_count() == 500u);
    CHECK(qt.node_count() > 1u);

    // 1. Compare 32 deterministic AABB queries against brute-force ground truth.
    std::vector<u32> qt_ids;
    for (u32 q = 0u; q < 32u; ++q) {
        const f32 cx = rng.range_f32(-110.0f, 110.0f);
        const f32 cy = rng.range_f32(-110.0f, 110.0f);
        const f32 hw = rng.range_f32(1.0f, 35.0f);
        const f32 hh = rng.range_f32(1.0f, 35.0f);

        qt.query_aabb(cx - hw, cy - hh, cx + hw, cy + hh, qt_ids);
        const std::vector<u32> expected = brute_quadtree_aabb(items, cx - hw, cy - hh, cx + hw, cy + hh);
        CHECK(qt_ids == expected);
    }

    // Full-world AABB query must return all 500 unique IDs in sorted order.
    qt.query_aabb(-200.0f, -200.0f, 200.0f, 200.0f, qt_ids);
    CHECK(qt_ids.size() == 500u);
    CHECK(qt_ids.front() == 1u);
    CHECK(qt_ids.back() == 500u);

    // Far-away AABB query must return empty.
    qt.query_aabb(500.0f, 500.0f, 600.0f, 600.0f, qt_ids);
    CHECK(qt_ids.empty());

    // 2. Compare 32 deterministic radius queries against brute-force ground truth.
    for (u32 q = 0u; q < 32u; ++q) {
        const f32 cx = rng.range_f32(-110.0f, 110.0f);
        const f32 cy = rng.range_f32(-110.0f, 110.0f);
        const f32 r = rng.range_f32(0.0f, 40.0f);

        qt.query_radius(cx, cy, r, qt_ids);
        const std::vector<u32> expected = brute_quadtree_radius(items, cx, cy, r);
        CHECK(qt_ids == expected);
    }

    // 3. Edge cases: NaN/Inf queries, negative radius, NaN item ignored, clear & rebuild.
    const f32 nan_v = std::numeric_limits<f32>::quiet_NaN();
    qt.query_aabb(nan_v, 0.0f, 10.0f, 10.0f, qt_ids);
    CHECK(qt_ids.empty());
    qt.query_radius(0.0f, 0.0f, -5.0f, qt_ids);
    CHECK(qt_ids.empty());
    qt.query_radius(nan_v, 0.0f, 10.0f, qt_ids);
    CHECK(qt_ids.empty());

    qt.insert(Item2D{9999u, nan_v, 0.0f, 1.0f, 1.0f});
    CHECK(qt.item_count() == 500u);

    qt.clear();
    CHECK(qt.empty());
    CHECK(qt.node_count() == 1u);
    qt.query_aabb(-200.0f, -200.0f, 200.0f, 200.0f, qt_ids);
    CHECK(qt_ids.empty());
}

void test_bvh_3d() {
    PCG32 rng(0xB743D999ULL);
    std::vector<Item3D> items;
    items.reserve(300u);

    for (u32 i = 0u; i < 300u; ++i) {
        const f32 cx = rng.range_f32(-50.0f, 50.0f);
        const f32 cy = rng.range_f32(-50.0f, 50.0f);
        const f32 cz = rng.range_f32(-50.0f, 50.0f);
        const f32 hx = rng.range_f32(0.3f, 4.5f);
        const f32 hy = rng.range_f32(0.3f, 4.5f);
        const f32 hz = rng.range_f32(0.3f, 4.5f);

        items.push_back(Item3D{
            i + 100u,
            Aabb3D{{cx - hx, cy - hy, cz - hz}, {cx + hx, cy + hy, cz + hz}},
        });
    }

    Bvh3D bvh;
    bvh.build(items);
    CHECK(!bvh.empty());
    CHECK(bvh.item_count() == 300u);
    CHECK(bvh.node_count() > 1u);

    // 1. Compare 32 deterministic 3D AABB queries against brute-force ground truth.
    std::vector<u32> bvh_ids;
    for (u32 q = 0u; q < 32u; ++q) {
        const f32 cx = rng.range_f32(-55.0f, 55.0f);
        const f32 cy = rng.range_f32(-55.0f, 55.0f);
        const f32 cz = rng.range_f32(-55.0f, 55.0f);
        const f32 hx = rng.range_f32(1.0f, 20.0f);
        const f32 hy = rng.range_f32(1.0f, 20.0f);
        const f32 hz = rng.range_f32(1.0f, 20.0f);

        const Aabb3D query{{cx - hx, cy - hy, cz - hz}, {cx + hx, cy + hy, cz + hz}};
        bvh.query_aabb(query, bvh_ids);
        const std::vector<u32> expected = brute_bvh_aabb(items, query);
        CHECK(bvh_ids == expected);
    }

    // Full-world AABB query returns all 300 items.
    bvh.query_aabb(Aabb3D{{-100.0f, -100.0f, -100.0f}, {100.0f, 100.0f, 100.0f}}, bvh_ids);
    CHECK(bvh_ids.size() == 300u);

    // 2. Compare 48 random 3D raycasts against brute-force ground truth.
    for (u32 r = 0u; r < 48u; ++r) {
        const Vec3 origin{
            rng.range_f32(-60.0f, 60.0f),
            rng.range_f32(-60.0f, 60.0f),
            rng.range_f32(-60.0f, 60.0f),
        };
        Vec3 dir{
            rng.range_f32(-1.0f, 1.0f),
            rng.range_f32(-1.0f, 1.0f),
            rng.range_f32(-1.0f, 1.0f),
        };
        const f32 len = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
        if (len > 1e-6f) {
            dir.x /= len;
            dir.y /= len;
            dir.z /= len;
        } else {
            dir = {1.0f, 0.0f, 0.0f};
        }
        const f32 max_dist = rng.range_f32(5.0f, 160.0f);

        bvh.raycast(origin, dir, max_dist, bvh_ids);
        const std::vector<u32> expected = brute_bvh_ray(items, origin, dir, max_dist);
        CHECK(bvh_ids == expected);
    }

    // 3. Axis-aligned rays (testing zero-component direction slab handling).
    const Vec3 axis_dirs[6] = {
        {1.0f, 0.0f, 0.0f},
        {-1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, -1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, -1.0f},
    };
    for (u32 k = 0u; k < 6u; ++k) {
        const Vec3 origin{
            rng.range_f32(-20.0f, 20.0f),
            rng.range_f32(-20.0f, 20.0f),
            rng.range_f32(-20.0f, 20.0f),
        };
        bvh.raycast(origin, axis_dirs[k], 150.0f, bvh_ids);
        const std::vector<u32> expected = brute_bvh_ray(items, origin, axis_dirs[k], 150.0f);
        CHECK(bvh_ids == expected);
    }

    // 4. Guards: zero direction, NaN/Inf, negative max_dist, empty BVH.
    const f32 nan_v = std::numeric_limits<f32>::quiet_NaN();
    const f32 inf_v = std::numeric_limits<f32>::infinity();

    bvh.raycast({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 100.0f, bvh_ids);
    CHECK(bvh_ids.empty());
    bvh.raycast({nan_v, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 100.0f, bvh_ids);
    CHECK(bvh_ids.empty());
    bvh.raycast({0.0f, 0.0f, 0.0f}, {nan_v, 1.0f, 0.0f}, 100.0f, bvh_ids);
    CHECK(bvh_ids.empty());
    bvh.raycast({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -1.0f, bvh_ids);
    CHECK(bvh_ids.empty());
    bvh.raycast({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, inf_v, bvh_ids);
    CHECK(bvh_ids.empty());

    bvh.query_aabb(Aabb3D{{nan_v, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}}, bvh_ids);
    CHECK(bvh_ids.empty());

    // 5. Determinism: rebuilding produces identical structure and query results.
    const geai::usize first_node_count = bvh.node_count();
    Bvh3D bvh2;
    bvh2.build(items);
    CHECK(bvh2.node_count() == first_node_count);

    std::vector<u32> ids_a;
    std::vector<u32> ids_b;
    bvh.raycast({-55.0f, 0.0f, 0.0f}, {1.0f, 0.05f, -0.02f}, 150.0f, ids_a);
    bvh2.raycast({-55.0f, 0.0f, 0.0f}, {1.0f, 0.05f, -0.02f}, 150.0f, ids_b);
    CHECK(ids_a == ids_b);

    bvh.clear();
    CHECK(bvh.empty());
    bvh.raycast({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 100.0f, bvh_ids);
    CHECK(bvh_ids.empty());
}

}  // namespace

int main() {
    test_quadtree_2d();
    test_bvh_3d();
    return ::test::finish("test_spatial");
}
