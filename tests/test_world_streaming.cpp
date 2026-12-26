#include "test_support.hpp"

#include "geai/world_streaming.hpp"

#include <cmath>
#include <vector>

namespace {

using namespace geai;
using namespace geai::world_stream;

// DirectX LH row-major perspective projection (row-vector convention: [x,y,z,1] * M, depth [0, w]).
void make_perspective_lh(f32 fov_y_rad, f32 aspect, f32 z_near, f32 z_far, f32 out[16]) noexcept {
    const f32 y_scale = 1.0f / std::tan(fov_y_rad * 0.5f);
    const f32 x_scale = y_scale / aspect;
    const f32 q = z_far / (z_far - z_near);
    for (u32 i = 0; i < 16u; ++i) {
        out[i] = 0.0f;
    }
    out[0] = x_scale;
    out[5] = y_scale;
    out[10] = q;
    out[11] = 1.0f;
    out[14] = -z_near * q;
}

void mul_mat4(const f32 a[16], const f32 b[16], f32 out[16]) noexcept {
    for (u32 r = 0; r < 4u; ++r) {
        for (u32 c = 0; c < 4u; ++c) {
            out[r * 4u + c] =
                a[r * 4u + 0u] * b[0u * 4u + c] +
                a[r * 4u + 1u] * b[1u * 4u + c] +
                a[r * 4u + 2u] * b[2u * 4u + c] +
                a[r * 4u + 3u] * b[3u * 4u + c];
        }
    }
}

void test_frustum_extraction_and_culling() {
    constexpr f32 kHalfPi = 1.5707963267948966f;
    f32 proj[16]{};
    make_perspective_lh(kHalfPi, 1.0f, 1.0f, 100.0f, proj);

    const Frustum3D f = extract_frustum_lh(proj);

    // All 6 planes should have unit normals.
    for (u32 i = 0; i < 6u; ++i) {
        const Plane& p = f.planes[i];
        const f32 len = std::sqrt(p.a * p.a + p.b * p.b + p.c * p.c);
        CHECK(std::fabs(len - 1.0f) < 1e-4f);
    }

    // Sphere tests (fovY=90 deg, aspect=1 -> frustum half-width/height at depth z is z).
    CHECK(test_sphere(f, 0.0f, 0.0f, 10.0f, 1.0f));
    CHECK(!test_sphere(f, 0.0f, 0.0f, -5.0f, 1.0f));   // behind camera
    CHECK(test_sphere(f, 0.0f, 0.0f, 0.5f, 0.6f));     // crosses near plane z=1
    CHECK(!test_sphere(f, 0.0f, 0.0f, 105.0f, 2.0f));  // beyond far plane z=100
    CHECK(!test_sphere(f, -15.0f, 0.0f, 10.0f, 1.0f)); // outside left
    CHECK(!test_sphere(f, 15.0f, 0.0f, 10.0f, 1.0f));  // outside right
    CHECK(!test_sphere(f, 0.0f, 15.0f, 10.0f, 1.0f));  // outside top
    CHECK(!test_sphere(f, 0.0f, -15.0f, 10.0f, 1.0f)); // outside bottom
    CHECK(test_sphere(f, 10.5f, 0.0f, 10.0f, 1.0f));   // intersects right plane

    // AABB tests.
    CHECK(test_aabb(f, -1.0f, -1.0f, 5.0f, 1.0f, 1.0f, 15.0f));
    CHECK(!test_aabb(f, -1.0f, -1.0f, -10.0f, 1.0f, 1.0f, -2.0f));
    CHECK(!test_aabb(f, -2.0f, -2.0f, 101.0f, 2.0f, 2.0f, 110.0f));
    CHECK(!test_aabb(f, 20.0f, -1.0f, 5.0f, 25.0f, 1.0f, 10.0f));
    CHECK(test_aabb(f, 8.0f, -1.0f, 5.0f, 12.0f, 1.0f, 10.0f));

    // Translated camera view matrix: camera at (10, 0, 20) looking toward +Z.
    const f32 view[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        -10.0f, 0.0f, -20.0f, 1.0f,
    };
    f32 vp[16]{};
    mul_mat4(view, proj, vp);
    const Frustum3D fv = extract_frustum_lh(vp);
    CHECK(test_sphere(fv, 10.0f, 0.0f, 30.0f, 1.0f));
    CHECK(!test_sphere(fv, 10.0f, 0.0f, 15.0f, 1.0f));
    CHECK(!test_sphere(fv, 0.0f, 0.0f, 25.0f, 1.0f));

    // Null matrix pointer should not crash.
    const Frustum3D fn = extract_frustum_lh(nullptr);
    CHECK(fn.planes[0].b == 1.0f);
}

void test_lod_hysteresis() {
    LodThresholds cfg{};
    cfg.dist[0] = 15.0f;
    cfg.dist[1] = 40.0f;
    cfg.dist[2] = 90.0f;
    cfg.dist[3] = 200.0f;
    cfg.hysteresis = 2.5f;
    cfg.lod_count = 4u;

    // Monotonic outward sweep from LOD 0.
    u32 lod = 0u;
    lod = select_lod(10.0f, lod, cfg);
    CHECK(lod == 0u);
    lod = select_lod(17.4f, lod, cfg); // within hysteresis band [12.5, 17.5]
    CHECK(lod == 0u);
    lod = select_lod(17.6f, lod, cfg);
    CHECK(lod == 1u);

    // Oscillating across threshold 15.0f within [12.5, 17.5] must not thrash.
    for (u32 i = 0; i < 10u; ++i) {
        lod = select_lod(13.0f, lod, cfg);
        CHECK(lod == 1u);
        lod = select_lod(17.0f, lod, cfg);
        CHECK(lod == 1u);
    }

    // Moving clearly inside 15.0f - 2.5f drops back to LOD 0.
    lod = select_lod(12.4f, lod, cfg);
    CHECK(lod == 0u);

    // Large jumps in both directions.
    CHECK(select_lod(150.0f, 0u, cfg) == 3u);
    CHECK(select_lod(2.0f, 3u, cfg) == 0u);

    // Edge cases: single LOD and NaN distance.
    LodThresholds single_cfg = cfg;
    single_cfg.lod_count = 1u;
    CHECK(select_lod(500.0f, 2u, single_cfg) == 0u);
    CHECK(select_lod(std::numeric_limits<f32>::quiet_NaN(), 2u, cfg) == 2u);
}

void test_world_partition_manager() {
    WorldPartitionManager mgr(64.0f, 1, 2, 4u);
    CHECK(mgr.loaded_count() == 0u);
    CHECK(mgr.cell_state({0, 0}) == CellState::Unloaded);

    std::vector<CellCoord> to_load;
    std::vector<CellCoord> to_unload;

    // Tick 1: max_loads_per_tick=4, closest cell {0, 0} must load first.
    mgr.update(10.0f, 10.0f, to_load, to_unload);
    CHECK(to_load.size() == 4u);
    CHECK(to_unload.empty());
    CHECK(to_load[0] == (CellCoord{0, 0}));
    CHECK(mgr.cell_state({0, 0}) == CellState::Loaded);
    CHECK(mgr.loaded_count() == 4u);

    // Remaining ticks load all 9 cells in load radius 1.
    mgr.update(10.0f, 10.0f, to_load, to_unload);
    CHECK(to_load.size() == 4u);
    CHECK(to_unload.empty());
    CHECK(mgr.loaded_count() == 8u);

    mgr.update(10.0f, 10.0f, to_load, to_unload);
    CHECK(to_load.size() == 1u);
    CHECK(to_unload.empty());
    CHECK(mgr.loaded_count() == 9u);

    // Next tick in same cell is steady-state.
    mgr.update(10.0f, 10.0f, to_load, to_unload);
    CHECK(to_load.empty());
    CHECK(to_unload.empty());

    // Move focus to cell {1, 0}. Old x=-1 cells are at Chebyshev distance 2 == unload_radius,
    // so they MUST remain loaded due to hysteresis.
    mgr.update(70.0f, 10.0f, to_load, to_unload);
    CHECK(to_unload.empty());
    CHECK(mgr.cell_state({-1, 0}) == CellState::Loaded);
    CHECK(to_load.size() == 3u); // {2,-1}, {2,0}, {2,1}
    CHECK(mgr.loaded_count() == 12u);

    // Move focus to cell {2, 0}. Old x=-1 cells are now at Chebyshev distance 3 > unload_radius,
    // so they must unload cleanly.
    mgr.update(140.0f, 10.0f, to_load, to_unload);
    CHECK(to_unload.size() == 3u);
    CHECK(mgr.cell_state({-1, -1}) == CellState::Unloaded);
    CHECK(mgr.cell_state({-1, 0}) == CellState::Unloaded);
    CHECK(mgr.cell_state({-1, 1}) == CellState::Unloaded);

    // Negative world coordinates map cleanly via floor.
    CHECK(mgr.world_to_cell(-1.0f, -65.0f) == (CellCoord{-1, -2}));

    // Config sanitization: unload_radius < load_radius is clamped to >= load_radius.
    WorldPartitionManager clamped(64.0f, 2, 0, 2u);
    CHECK(clamped.config().unload_radius_cells == 2);
}

}  // namespace

int main() {
    test_frustum_extraction_and_culling();
    test_lod_hysteresis();
    test_world_partition_manager();
    return ::test::finish("test_world_streaming");
}
