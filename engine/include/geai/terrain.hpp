#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/procgen.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <type_traits>
#include <vector>

namespace geai::terrain {

// ============================================================================
// Constants & Configuration
// ============================================================================

inline constexpr u32 kMinGridDim = 2u;
inline constexpr u32 kMaxGridDim = 256u;
inline constexpr u32 kMaxOctaves = 12u;
inline constexpr f32 kTwoPi = 6.28318530717958647692f;

struct TerrainConfig {
    u32 grid_x = 64u;
    u32 grid_z = 64u;
    f32 cell_size = 1.0f;
    f32 max_height = 12.0f;
    f32 noise_scale = 0.06f;
    u32 octaves = 4u;
    u32 seed = 1337u;
    bool island_falloff = false;
};

struct PropInstance {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
    f32 yaw = 0.0f;
    f32 scale = 1.0f;
};

static_assert(std::is_trivially_copyable_v<PropInstance>, "PropInstance must be trivially copyable");

// ============================================================================
// Internal Math & Biome Shading Helpers
// ============================================================================

namespace detail {

inline constexpr f32 clamp_f32(f32 v, f32 lo, f32 hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline constexpr u32 clamp_u32(u32 v, u32 lo, u32 hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline constexpr f32 lerp_f32(f32 a, f32 b, f32 t) noexcept {
    return a + (b - a) * t;
}

inline constexpr gpu::Vec3 lerp_vec3(gpu::Vec3 a, gpu::Vec3 b, f32 t) noexcept {
    return {
        lerp_f32(a.x, b.x, t),
        lerp_f32(a.y, b.y, t),
        lerp_f32(a.z, b.z, t),
    };
}

inline constexpr f32 smoothstep(f32 edge0, f32 edge1, f32 x) noexcept {
    const f32 denom = edge1 - edge0;
    if (denom <= 1e-12f && denom >= -1e-12f) {
        return (x >= edge1) ? 1.0f : 0.0f;
    }
    const f32 t = clamp_f32((x - edge0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Compute RGB biome vertex color from normalized altitude [0, 1] and upward normal Y [0, 1].
// Transitions: water -> sand -> grass -> highland -> snow on peaks, with rock blended onto steep slopes.
inline constexpr gpu::Vec3 evaluate_biome_color(f32 height_norm, f32 normal_y) noexcept {
    const f32 h = clamp_f32(height_norm, 0.0f, 1.0f);
    const f32 ny = clamp_f32(normal_y, 0.0f, 1.0f);

    const gpu::Vec3 kWater{0.12f, 0.34f, 0.60f};
    const gpu::Vec3 kSand{0.78f, 0.72f, 0.52f};
    const gpu::Vec3 kGrass{0.24f, 0.54f, 0.22f};
    const gpu::Vec3 kHighland{0.34f, 0.45f, 0.24f};
    const gpu::Vec3 kRock{0.46f, 0.44f, 0.42f};
    const gpu::Vec3 kSnow{0.94f, 0.96f, 0.98f};

    gpu::Vec3 col = kWater;
    col = lerp_vec3(col, kSand, smoothstep(0.10f, 0.20f, h));
    col = lerp_vec3(col, kGrass, smoothstep(0.22f, 0.34f, h));
    col = lerp_vec3(col, kHighland, smoothstep(0.55f, 0.72f, h));
    col = lerp_vec3(col, kSnow, smoothstep(0.76f, 0.88f, h));

    // Blend toward rock on steeper slopes (lower normal_y), above water level.
    const f32 above_water = smoothstep(0.14f, 0.22f, h);
    const f32 rock_blend = smoothstep(0.86f, 0.62f, ny) * above_water;
    col = lerp_vec3(col, kRock, rock_blend);

    return {
        clamp_f32(col.x, 0.0f, 1.0f),
        clamp_f32(col.y, 0.0f, 1.0f),
        clamp_f32(col.z, 0.0f, 1.0f),
    };
}

}  // namespace detail

// ============================================================================
// Deterministic 3D Heightmap Terrain Grid
// ============================================================================

class TerrainGrid {
public:
    TerrainGrid() noexcept = default;

    // Generate deterministic heightfield from config using procgen::fbm_2d.
    // Grid dimensions are safely clamped to [kMinGridDim, kMaxGridDim] (2..256).
    void generate(const TerrainConfig& cfg) {
        TerrainConfig sanitized = cfg;
        sanitized.grid_x = detail::clamp_u32(cfg.grid_x, kMinGridDim, kMaxGridDim);
        sanitized.grid_z = detail::clamp_u32(cfg.grid_z, kMinGridDim, kMaxGridDim);
        if (!std::isfinite(sanitized.cell_size) || sanitized.cell_size <= 1e-4f) {
            sanitized.cell_size = 1.0f;
        }
        if (!std::isfinite(sanitized.max_height) || sanitized.max_height < 0.0f) {
            sanitized.max_height = 0.0f;
        }
        if (!std::isfinite(sanitized.noise_scale) || sanitized.noise_scale < 0.0f) {
            sanitized.noise_scale = 0.06f;
        }
        if (sanitized.octaves > kMaxOctaves) {
            sanitized.octaves = kMaxOctaves;
        }

        cfg_ = sanitized;
        const usize total = static_cast<usize>(cfg_.grid_x) * static_cast<usize>(cfg_.grid_z);
        heights_.assign(total, 0.0f);

        const f32 inv_max_ix = 1.0f / static_cast<f32>(cfg_.grid_x - 1u);
        const f32 inv_max_iz = 1.0f / static_cast<f32>(cfg_.grid_z - 1u);
        const u64 seed64 = static_cast<u64>(cfg_.seed);

        for (u32 iz = 0u; iz < cfg_.grid_z; ++iz) {
            const f32 wz = static_cast<f32>(iz) * cfg_.cell_size;
            const f32 v = static_cast<f32>(iz) * inv_max_iz;
            const f32 dz = v * 2.0f - 1.0f;

            for (u32 ix = 0u; ix < cfg_.grid_x; ++ix) {
                const f32 wx = static_cast<f32>(ix) * cfg_.cell_size;
                const f32 n = procgen::fbm_2d(
                    wx * cfg_.noise_scale,
                    wz * cfg_.noise_scale,
                    seed64,
                    cfg_.octaves);
                f32 h_norm = 0.5f * (n + 1.0f);

                if (cfg_.island_falloff) {
                    const f32 u = static_cast<f32>(ix) * inv_max_ix;
                    const f32 dx = u * 2.0f - 1.0f;
                    const f32 dist = detail::clamp_f32(std::sqrt(dx * dx + dz * dz), 0.0f, 1.0f);
                    const f32 falloff = 1.0f - (dist * dist * (3.0f - 2.0f * dist));
                    h_norm *= falloff;
                }

                h_norm = detail::clamp_f32(h_norm, 0.0f, 1.0f);
                const f32 h = h_norm * cfg_.max_height;
                heights_[static_cast<usize>(iz) * static_cast<usize>(cfg_.grid_x) + static_cast<usize>(ix)] =
                    std::isfinite(h) ? h : 0.0f;
            }
        }
    }

    bool is_valid() const noexcept {
        return cfg_.grid_x >= kMinGridDim && cfg_.grid_z >= kMinGridDim &&
               heights_.size() == static_cast<usize>(cfg_.grid_x) * static_cast<usize>(cfg_.grid_z);
    }

    const TerrainConfig& config() const noexcept { return cfg_; }
    u32 grid_x() const noexcept { return cfg_.grid_x; }
    u32 grid_z() const noexcept { return cfg_.grid_z; }
    f32 cell_size() const noexcept { return cfg_.cell_size; }
    f32 max_height() const noexcept { return cfg_.max_height; }

    f32 world_width() const noexcept {
        return is_valid() ? static_cast<f32>(cfg_.grid_x - 1u) * cfg_.cell_size : 0.0f;
    }

    f32 world_depth() const noexcept {
        return is_valid() ? static_cast<f32>(cfg_.grid_z - 1u) * cfg_.cell_size : 0.0f;
    }

    const std::vector<f32>& heights() const noexcept { return heights_; }

    f32 height_at(u32 ix, u32 iz) const noexcept {
        if (!is_valid()) {
            return 0.0f;
        }
        const u32 cx = (ix < cfg_.grid_x) ? ix : (cfg_.grid_x - 1u);
        const u32 cz = (iz < cfg_.grid_z) ? iz : (cfg_.grid_z - 1u);
        return heights_[static_cast<usize>(cz) * static_cast<usize>(cfg_.grid_x) + static_cast<usize>(cx)];
    }

    // Exact bilinear interpolation of terrain height at any world (x, z) coordinate.
    f32 sample_height(f32 world_x, f32 world_z) const noexcept {
        if (!is_valid() || !std::isfinite(world_x) || !std::isfinite(world_z)) {
            return 0.0f;
        }

        const f32 max_gx = static_cast<f32>(cfg_.grid_x - 1u);
        const f32 max_gz = static_cast<f32>(cfg_.grid_z - 1u);
        const f32 gx = detail::clamp_f32(world_x / cfg_.cell_size, 0.0f, max_gx);
        const f32 gz = detail::clamp_f32(world_z / cfg_.cell_size, 0.0f, max_gz);

        const u32 x0 = static_cast<u32>(std::floor(gx));
        const u32 z0 = static_cast<u32>(std::floor(gz));
        const u32 x1 = (x0 + 1u < cfg_.grid_x) ? (x0 + 1u) : x0;
        const u32 z1 = (z0 + 1u < cfg_.grid_z) ? (z0 + 1u) : z0;

        const f32 fx = gx - static_cast<f32>(x0);
        const f32 fz = gz - static_cast<f32>(z0);

        const f32 h00 = height_at(x0, z0);
        const f32 h10 = height_at(x1, z0);
        const f32 h01 = height_at(x0, z1);
        const f32 h11 = height_at(x1, z1);

        const f32 hx0 = detail::lerp_f32(h00, h10, fx);
        const f32 hx1 = detail::lerp_f32(h01, h11, fx);
        return detail::lerp_f32(hx0, hx1, fz);
    }

    // Central-difference normalized upward surface normal at world (x, z).
    gpu::Vec3 sample_normal(f32 world_x, f32 world_z) const noexcept {
        if (!is_valid() || !std::isfinite(world_x) || !std::isfinite(world_z)) {
            return {0.0f, 1.0f, 0.0f};
        }

        const f32 max_x = world_width();
        const f32 max_z = world_depth();
        const f32 cx = detail::clamp_f32(world_x, 0.0f, max_x);
        const f32 cz = detail::clamp_f32(world_z, 0.0f, max_z);
        const f32 eps = cfg_.cell_size * 0.5f;

        const f32 xm = (cx - eps > 0.0f) ? (cx - eps) : 0.0f;
        const f32 xp = (cx + eps < max_x) ? (cx + eps) : max_x;
        const f32 zm = (cz - eps > 0.0f) ? (cz - eps) : 0.0f;
        const f32 zp = (cz + eps < max_z) ? (cz + eps) : max_z;

        const f32 dx = xp - xm;
        const f32 dz = zp - zm;
        const f32 dh_dx = (dx > 1e-6f) ? ((sample_height(xp, cz) - sample_height(xm, cz)) / dx) : 0.0f;
        const f32 dh_dz = (dz > 1e-6f) ? ((sample_height(cx, zp) - sample_height(cx, zm)) / dz) : 0.0f;

        const f32 nx = -dh_dx;
        const f32 ny = 1.0f;
        const f32 nz = -dh_dz;
        const f32 len_sq = nx * nx + ny * ny + nz * nz;
        if (!std::isfinite(len_sq) || len_sq <= 1e-12f) {
            return {0.0f, 1.0f, 0.0f};
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        return {nx * inv_len, ny * inv_len, nz * inv_len};
    }

    // Build indexed triangle mesh with smooth normals, UVs, and height/slope biome vertex colors.
    void build_mesh(std::vector<gpu::MeshVertex3D>& out_v, std::vector<u32>& out_i) const {
        out_v.clear();
        out_i.clear();
        if (!is_valid()) {
            return;
        }

        const usize vert_count = static_cast<usize>(cfg_.grid_x) * static_cast<usize>(cfg_.grid_z);
        const usize quad_count = static_cast<usize>(cfg_.grid_x - 1u) * static_cast<usize>(cfg_.grid_z - 1u);
        out_v.reserve(vert_count);
        out_i.reserve(quad_count * 6u);

        const f32 inv_u = 1.0f / static_cast<f32>(cfg_.grid_x - 1u);
        const f32 inv_v = 1.0f / static_cast<f32>(cfg_.grid_z - 1u);
        const f32 inv_max_h = (cfg_.max_height > 1e-6f) ? (1.0f / cfg_.max_height) : 0.0f;

        for (u32 iz = 0u; iz < cfg_.grid_z; ++iz) {
            const f32 pz = static_cast<f32>(iz) * cfg_.cell_size;
            const f32 v = static_cast<f32>(iz) * inv_v;
            for (u32 ix = 0u; ix < cfg_.grid_x; ++ix) {
                const f32 px = static_cast<f32>(ix) * cfg_.cell_size;
                const f32 py = height_at(ix, iz);
                const f32 u = static_cast<f32>(ix) * inv_u;
                const gpu::Vec3 n = sample_normal(px, pz);
                const f32 h_norm = detail::clamp_f32(py * inv_max_h, 0.0f, 1.0f);
                const gpu::Vec3 col = detail::evaluate_biome_color(h_norm, n.y);

                gpu::MeshVertex3D vert{};
                vert.px = px;
                vert.py = py;
                vert.pz = pz;
                vert.nx = n.x;
                vert.ny = n.y;
                vert.nz = n.z;
                vert.r = col.x;
                vert.g = col.y;
                vert.b = col.z;
                vert.a = 1.0f;
                vert.u = u;
                vert.v = v;
                out_v.push_back(vert);
            }
        }

        for (u32 iz = 0u; iz + 1u < cfg_.grid_z; ++iz) {
            for (u32 ix = 0u; ix + 1u < cfg_.grid_x; ++ix) {
                const u32 i00 = iz * cfg_.grid_x + ix;
                const u32 i10 = iz * cfg_.grid_x + (ix + 1u);
                const u32 i01 = (iz + 1u) * cfg_.grid_x + ix;
                const u32 i11 = (iz + 1u) * cfg_.grid_x + (ix + 1u);

                out_i.push_back(i00);
                out_i.push_back(i01);
                out_i.push_back(i10);

                out_i.push_back(i10);
                out_i.push_back(i01);
                out_i.push_back(i11);
            }
        }
    }

    // Deterministic foliage/rock prop scatter filtered by altitude [min_height, max_height]
    // and maximum slope angle (normal.y >= max_slope_cos, where 1.0 = flat, 0.0 = vertical).
    void scatter_props(PCG32& rng,
                       u32 count,
                       f32 min_height,
                       f32 max_height,
                       f32 max_slope_cos,
                       std::vector<PropInstance>& out) const {
        out.clear();
        if (!is_valid() || count == 0u ||
            !std::isfinite(min_height) || !std::isfinite(max_height) || !std::isfinite(max_slope_cos) ||
            min_height > max_height) {
            return;
        }

        const f32 max_x = world_width();
        const f32 max_z = world_depth();
        const f32 clamped_cos = detail::clamp_f32(max_slope_cos, 0.0f, 1.0f);
        const u64 max_attempts = static_cast<u64>(count) * 16ULL;

        out.reserve(count);
        for (u64 attempt = 0ULL; attempt < max_attempts && out.size() < static_cast<usize>(count); ++attempt) {
            const f32 x = rng.range_f32(0.0f, max_x);
            const f32 z = rng.range_f32(0.0f, max_z);
            const f32 y = sample_height(x, z);
            if (y < min_height || y > max_height) {
                continue;
            }
            const gpu::Vec3 n = sample_normal(x, z);
            if (n.y < clamped_cos) {
                continue;
            }
            PropInstance inst{};
            inst.x = x;
            inst.y = y;
            inst.z = z;
            inst.yaw = rng.range_f32(0.0f, kTwoPi);
            inst.scale = rng.range_f32(0.75f, 1.35f);
            out.push_back(inst);
        }
    }

private:
    TerrainConfig cfg_{};
    std::vector<f32> heights_{};
};

}  // namespace geai::terrain
