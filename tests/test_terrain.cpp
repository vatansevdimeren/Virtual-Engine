#include "heap_check.hpp"
#include "test_support.hpp"

#include "geai/terrain.hpp"

#include <cmath>
#include <limits>
#include <vector>

using namespace geai;

namespace {

bool approx_eq(f32 a, f32 b, f32 eps = 1e-4f) noexcept {
    return std::fabs(a - b) <= eps;
}

void test_deterministic_generation_and_clamping() {
    terrain::TerrainConfig cfg{};
    cfg.grid_x = 32u;
    cfg.grid_z = 32u;
    cfg.cell_size = 1.5f;
    cfg.max_height = 14.0f;
    cfg.noise_scale = 0.07f;
    cfg.octaves = 4u;
    cfg.seed = 4242u;
    cfg.island_falloff = false;

    terrain::TerrainGrid a;
    terrain::TerrainGrid b;
    a.generate(cfg);
    b.generate(cfg);

    CHECK(a.is_valid());
    CHECK(b.is_valid());
    CHECK(a.grid_x() == 32u);
    CHECK(a.grid_z() == 32u);
    CHECK(a.heights().size() == 32u * 32u);
    CHECK(a.heights() == b.heights());

    // Different seed produces different terrain.
    terrain::TerrainConfig cfg_other = cfg;
    cfg_other.seed = 9999u;
    terrain::TerrainGrid c;
    c.generate(cfg_other);
    CHECK(c.heights() != a.heights());

    // Dimension clamping (2..256).
    terrain::TerrainConfig tiny_cfg{};
    tiny_cfg.grid_x = 0u;
    tiny_cfg.grid_z = 1u;
    terrain::TerrainGrid tiny;
    tiny.generate(tiny_cfg);
    CHECK(tiny.is_valid());
    CHECK(tiny.grid_x() == terrain::kMinGridDim);
    CHECK(tiny.grid_z() == terrain::kMinGridDim);

    terrain::TerrainConfig huge_cfg{};
    huge_cfg.grid_x = 1024u;
    huge_cfg.grid_z = 512u;
    terrain::TerrainGrid huge;
    huge.generate(huge_cfg);
    CHECK(huge.is_valid());
    CHECK(huge.grid_x() == terrain::kMaxGridDim);
    CHECK(huge.grid_z() == terrain::kMaxGridDim);

    // Island falloff forces border vertices to 0 while interior has elevation.
    terrain::TerrainConfig island_cfg = cfg;
    island_cfg.island_falloff = true;
    terrain::TerrainGrid island;
    island.generate(island_cfg);
    CHECK(approx_eq(island.height_at(0u, 0u), 0.0f, 1e-5f));
    CHECK(approx_eq(island.height_at(island.grid_x() - 1u, 0u), 0.0f, 1e-5f));
    CHECK(approx_eq(island.height_at(0u, island.grid_z() - 1u), 0.0f, 1e-5f));
    CHECK(approx_eq(island.height_at(island.grid_x() - 1u, island.grid_z() - 1u), 0.0f, 1e-5f));
    CHECK(island.height_at(island.grid_x() / 2u, island.grid_z() / 2u) > 0.0f);
}

void test_bilinear_height_and_normals() {
    terrain::TerrainConfig cfg{};
    cfg.grid_x = 24u;
    cfg.grid_z = 20u;
    cfg.cell_size = 2.0f;
    cfg.max_height = 10.0f;
    cfg.noise_scale = 0.08f;
    cfg.octaves = 4u;
    cfg.seed = 1337u;

    terrain::TerrainGrid grid;
    grid.generate(cfg);

    // Exact match at every grid corner.
    for (u32 iz = 0u; iz < grid.grid_z(); ++iz) {
        for (u32 ix = 0u; ix < grid.grid_x(); ++ix) {
            const f32 wx = static_cast<f32>(ix) * cfg.cell_size;
            const f32 wz = static_cast<f32>(iz) * cfg.cell_size;
            const f32 sampled = grid.sample_height(wx, wz);
            const f32 exact = grid.height_at(ix, iz);
            CHECK(std::isfinite(sampled));
            CHECK(approx_eq(sampled, exact, 1e-5f));
        }
    }

    // Cell center equals exact average of the four cell corners.
    for (u32 iz = 0u; iz + 1u < grid.grid_z(); iz += 3u) {
        for (u32 ix = 0u; ix + 1u < grid.grid_x(); ix += 3u) {
            const f32 wx = (static_cast<f32>(ix) + 0.5f) * cfg.cell_size;
            const f32 wz = (static_cast<f32>(iz) + 0.5f) * cfg.cell_size;
            const f32 avg = 0.25f * (grid.height_at(ix, iz) +
                                     grid.height_at(ix + 1u, iz) +
                                     grid.height_at(ix, iz + 1u) +
                                     grid.height_at(ix + 1u, iz + 1u));
            CHECK(approx_eq(grid.sample_height(wx, wz), avg, 1e-5f));
        }
    }

    // Out-of-bounds clamping and NaN guard.
    CHECK(approx_eq(grid.sample_height(-50.0f, -50.0f), grid.height_at(0u, 0u), 1e-5f));
    CHECK(approx_eq(grid.sample_height(9999.0f, 9999.0f),
                    grid.height_at(grid.grid_x() - 1u, grid.grid_z() - 1u), 1e-5f));
    CHECK(approx_eq(grid.sample_height(std::numeric_limits<f32>::quiet_NaN(), 1.0f), 0.0f, 1e-5f));

    // Surface normals: unit length, upward-facing, finite across corners, edges, and interior.
    const f32 max_x = grid.world_width();
    const f32 max_z = grid.world_depth();
    for (u32 iz = 0u; iz <= 8u; ++iz) {
        for (u32 ix = 0u; ix <= 8u; ++ix) {
            const f32 wx = max_x * (static_cast<f32>(ix) / 8.0f);
            const f32 wz = max_z * (static_cast<f32>(iz) / 8.0f);
            const gpu::Vec3 n = grid.sample_normal(wx, wz);
            CHECK(std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z));
            const f32 len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
            CHECK(approx_eq(len, 1.0f, 1e-4f));
            CHECK(n.y > 0.0f);
        }
    }
}

void test_build_mesh() {
    terrain::TerrainConfig cfg{};
    cfg.grid_x = 32u;
    cfg.grid_z = 24u;
    cfg.cell_size = 1.0f;
    cfg.max_height = 16.0f;
    cfg.noise_scale = 0.08f;
    cfg.octaves = 4u;
    cfg.seed = 2025u;
    cfg.island_falloff = true;

    terrain::TerrainGrid grid;
    grid.generate(cfg);

    std::vector<gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
    grid.build_mesh(verts, indices);

    const usize expected_verts = static_cast<usize>(cfg.grid_x) * static_cast<usize>(cfg.grid_z);
    const usize expected_indices = static_cast<usize>(cfg.grid_x - 1u) * static_cast<usize>(cfg.grid_z - 1u) * 6u;
    CHECK(verts.size() == expected_verts);
    CHECK(indices.size() == expected_indices);

    for (const u32 idx : indices) {
        CHECK(idx < static_cast<u32>(verts.size()));
    }

    for (const gpu::MeshVertex3D& v : verts) {
        CHECK(std::isfinite(v.px) && std::isfinite(v.py) && std::isfinite(v.pz));
        CHECK(std::isfinite(v.nx) && std::isfinite(v.ny) && std::isfinite(v.nz));
        CHECK(std::isfinite(v.r) && std::isfinite(v.g) && std::isfinite(v.b) && std::isfinite(v.a));
        CHECK(std::isfinite(v.u) && std::isfinite(v.v));

        const f32 nlen = std::sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
        CHECK(approx_eq(nlen, 1.0f, 1e-4f));
        CHECK(v.ny > 0.0f);

        CHECK(v.r >= 0.0f && v.r <= 1.0f);
        CHECK(v.g >= 0.0f && v.g <= 1.0f);
        CHECK(v.b >= 0.0f && v.b <= 1.0f);
        CHECK(v.a == 1.0f);
        CHECK(v.u >= 0.0f && v.u <= 1.0f);
        CHECK(v.v >= 0.0f && v.v <= 1.0f);
    }

    // Verify biome shading differs between water level, grass, rock slope, and snow peak.
    const gpu::Vec3 water_col = terrain::detail::evaluate_biome_color(0.02f, 1.0f);
    const gpu::Vec3 grass_col = terrain::detail::evaluate_biome_color(0.45f, 1.0f);
    const gpu::Vec3 rock_col = terrain::detail::evaluate_biome_color(0.45f, 0.45f);
    const gpu::Vec3 snow_col = terrain::detail::evaluate_biome_color(0.95f, 1.0f);
    CHECK(water_col.z > water_col.x);      // Water is blue-dominant.
    CHECK(grass_col.y > grass_col.x);      // Grass is green-dominant.
    CHECK(rock_col.x > grass_col.x);       // Rock shifts away from green toward grey.
    CHECK(snow_col.x > 0.9f && snow_col.y > 0.9f && snow_col.z > 0.9f);
}

void test_scatter_props() {
    terrain::TerrainConfig cfg{};
    cfg.grid_x = 64u;
    cfg.grid_z = 64u;
    cfg.cell_size = 1.0f;
    cfg.max_height = 12.0f;
    cfg.noise_scale = 0.06f;
    cfg.octaves = 4u;
    cfg.seed = 777u;

    terrain::TerrainGrid grid;
    grid.generate(cfg);

    const f32 min_h = 3.0f;
    const f32 max_h = 9.0f;
    const f32 max_slope_cos = 0.85f;

    PCG32 rng_a(12345ULL);
    PCG32 rng_b(12345ULL);
    std::vector<terrain::PropInstance> props_a;
    std::vector<terrain::PropInstance> props_b;

    grid.scatter_props(rng_a, 128u, min_h, max_h, max_slope_cos, props_a);
    grid.scatter_props(rng_b, 128u, min_h, max_h, max_slope_cos, props_b);

    CHECK(!props_a.empty());
    CHECK(props_a.size() <= 128u);
    CHECK(props_a.size() == props_b.size());

    for (usize i = 0u; i < props_a.size(); ++i) {
        const terrain::PropInstance& pa = props_a[i];
        const terrain::PropInstance& pb = props_b[i];
        CHECK(pa.x == pb.x && pa.y == pb.y && pa.z == pb.z);
        CHECK(pa.yaw == pb.yaw && pa.scale == pb.scale);

        CHECK(std::isfinite(pa.x) && std::isfinite(pa.y) && std::isfinite(pa.z));
        CHECK(std::isfinite(pa.yaw) && std::isfinite(pa.scale));
        CHECK(pa.x >= 0.0f && pa.x <= grid.world_width());
        CHECK(pa.z >= 0.0f && pa.z <= grid.world_depth());
        CHECK(pa.y >= min_h && pa.y <= max_h);
        CHECK(approx_eq(pa.y, grid.sample_height(pa.x, pa.z), 1e-5f));
        CHECK(grid.sample_normal(pa.x, pa.z).y >= max_slope_cos - 1e-5f);
        CHECK(pa.yaw >= 0.0f && pa.yaw <= terrain::kTwoPi);
        CHECK(pa.scale > 0.0f);
    }

    // Impossible height filter produces empty output cleanly.
    std::vector<terrain::PropInstance> empty_props;
    grid.scatter_props(rng_a, 32u, 100.0f, 200.0f, 0.5f, empty_props);
    CHECK(empty_props.empty());
}

}  // namespace

int main() {
    test_deterministic_generation_and_clamping();
    test_bilinear_height_and_normals();
    test_build_mesh();
    test_scatter_props();
    return ::test::finish("test_terrain");
}
