#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace geai::destruct {

// ============================================================================
// 1. Voronoi 2D/3D Box Fracture & Debris Physics
// ============================================================================

struct Vec3 {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
};

static_assert(std::is_trivially_copyable_v<Vec3>, "Vec3 must be trivially copyable");

struct FractureShard {
    u32 id = 0u;
    Vec3 pos{};
    Vec3 vel{};
    Vec3 half_extents{};
    Vec3 ang_vel{};
    f32 mass = 1.0f;
    f32 life = 4.0f;
};

static_assert(std::is_trivially_copyable_v<FractureShard>, "FractureShard must be trivially copyable");

namespace detail {

inline f32 sanitize_f32(f32 v, f32 fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

inline f32 clamp_f32(f32 v, f32 lo, f32 hi) noexcept {
    if (!std::isfinite(v)) {
        return lo;
    }
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline constexpr Vec3 v3_add(Vec3 a, Vec3 b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline constexpr Vec3 v3_sub(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline constexpr Vec3 v3_mul(Vec3 a, f32 s) noexcept {
    return {a.x * s, a.y * s, a.z * s};
}

inline constexpr f32 v3_dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline constexpr f32 v3_len_sq(Vec3 a) noexcept {
    return v3_dot(a, a);
}

inline f32 v3_len(Vec3 a) noexcept {
    return std::sqrt(v3_len_sq(a));
}

inline Vec3 v3_normalize_safe(Vec3 a, Vec3 fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const f32 len_sq = v3_len_sq(a);
    if (!std::isfinite(len_sq) || len_sq <= 1e-12f) {
        return fallback;
    }
    const f32 inv = 1.0f / std::sqrt(len_sq);
    return {a.x * inv, a.y * inv, a.z * inv};
}

inline Vec3 random_unit_vec3(PCG32& rng) noexcept {
    for (int attempt = 0; attempt < 8; ++attempt) {
        const Vec3 v{
            rng.range_f32(-1.0f, 1.0f),
            rng.range_f32(-1.0f, 1.0f),
            rng.range_f32(-1.0f, 1.0f),
        };
        const f32 lsq = v3_len_sq(v);
        if (lsq > 1e-4f && lsq <= 1.0f) {
            const f32 inv = 1.0f / std::sqrt(lsq);
            return {v.x * inv, v.y * inv, v.z * inv};
        }
    }
    return {0.0f, 1.0f, 0.0f};
}

inline Vec3 sanitize_vec3(Vec3 v) noexcept {
    return {
        sanitize_f32(v.x, 0.0f),
        sanitize_f32(v.y, 0.0f),
        sanitize_f32(v.z, 0.0f),
    };
}

inline bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

struct VoronoiAccum {
    u32 count = 0u;
    Vec3 sum{};
    Vec3 min_p{};
    Vec3 max_p{};
};

}  // namespace detail

inline std::vector<FractureShard> fracture_box(
    Vec3 box_center,
    Vec3 box_half_extents,
    Vec3 impact_point,
    f32 impact_impulse,
    u32 shard_count,
    u64 seed) {
    std::vector<FractureShard> shards;
    if (shard_count == 0u) {
        return shards;
    }

    const Vec3 center = detail::sanitize_vec3(box_center);
    const Vec3 he{
        std::fabs(detail::sanitize_f32(box_half_extents.x, 0.0f)),
        std::fabs(detail::sanitize_f32(box_half_extents.y, 0.0f)),
        std::fabs(detail::sanitize_f32(box_half_extents.z, 0.0f)),
    };
    const Vec3 impact = detail::sanitize_vec3(impact_point);
    const f32 impulse = detail::sanitize_f32(impact_impulse, 0.0f);

    const f32 raw_volume = (2.0f * he.x) * (2.0f * he.y) * (2.0f * he.z);
    const f32 total_mass = (std::isfinite(raw_volume) && raw_volume > 1e-6f) ? raw_volume : 1.0f;

    PCG32 rng(seed);
    shards.reserve(shard_count);

    // Compute normalized impact direction (from impact point toward box center).
    const Vec3 to_center = detail::v3_sub(center, impact);
    const f32 to_center_len_sq = detail::v3_len_sq(to_center);
    const Vec3 impact_dir = (to_center_len_sq > 1e-8f)
                                ? detail::v3_mul(to_center, 1.0f / std::sqrt(to_center_len_sq))
                                : Vec3{0.0f, 0.0f, 0.0f};

    auto apply_impulse = [&](FractureShard& s) {
        const Vec3 delta = detail::v3_sub(s.pos, impact);
        const f32 dist = detail::v3_len(delta);
        const Vec3 radial_dir = (dist > 1e-5f)
                                    ? detail::v3_mul(delta, 1.0f / dist)
                                    : detail::random_unit_vec3(rng);

        // Weight radial dispersion predominantly so shards always push outward from the impact.
        const Vec3 blended = detail::v3_add(
            detail::v3_mul(radial_dir, 0.85f),
            detail::v3_mul(impact_dir, 0.15f));
        const Vec3 dir = detail::v3_normalize_safe(blended, radial_dir);

        const f32 falloff = 1.0f / (1.0f + dist * 0.5f);
        const f32 inv_mass = 1.0f / std::max(s.mass, 1e-4f);
        const f32 speed = detail::clamp_f32(
            impulse * inv_mass * (0.4f + 0.6f * falloff),
            -250.0f,
            250.0f);

        s.vel = detail::sanitize_vec3(detail::v3_mul(dir, speed));

        const f32 spin_mag = detail::clamp_f32(
            std::fabs(impulse) * 0.35f * (0.5f + falloff),
            0.0f,
            40.0f);
        const Vec3 spin_axis = detail::random_unit_vec3(rng);
        s.ang_vel = detail::sanitize_vec3(detail::v3_mul(spin_axis, spin_mag));
        s.life = rng.range_f32(3.2f, 4.8f);
    };

    if (shard_count == 1u) {
        FractureShard single{};
        single.id = 0u;
        single.pos = center;
        single.half_extents = {
            std::max(he.x, 1e-4f),
            std::max(he.y, 1e-4f),
            std::max(he.z, 1e-4f),
        };
        single.mass = total_mass;
        apply_impulse(single);
        shards.push_back(single);
        return shards;
    }

    // Generate deterministic Voronoi sites inside box-local space [-he, +he].
    std::vector<Vec3> sites(shard_count);
    for (u32 i = 0u; i < shard_count; ++i) {
        sites[i] = {
            (he.x > 0.0f) ? rng.range_f32(-he.x, he.x) : 0.0f,
            (he.y > 0.0f) ? rng.range_f32(-he.y, he.y) : 0.0f,
            (he.z > 0.0f) ? rng.range_f32(-he.z, he.z) : 0.0f,
        };
    }

    // Partition the box via a deterministic 3D sampling lattice.
    const f32 target_samples = static_cast<f32>(std::min<u32>(4096u, std::max<u32>(shard_count * 24u, 216u)));
    const bool flat_x = he.x <= 1e-5f;
    const bool flat_y = he.y <= 1e-5f;
    const bool flat_z = he.z <= 1e-5f;
    const u32 active_axes = (!flat_x ? 1u : 0u) + (!flat_y ? 1u : 0u) + (!flat_z ? 1u : 0u);

    u32 base_res = 1u;
    if (active_axes == 3u) {
        base_res = static_cast<u32>(std::ceil(std::cbrt(static_cast<f64>(target_samples))));
    } else if (active_axes == 2u) {
        base_res = static_cast<u32>(std::ceil(std::sqrt(static_cast<f64>(target_samples))));
    } else if (active_axes == 1u) {
        base_res = static_cast<u32>(std::ceil(static_cast<f64>(target_samples)));
    }
    base_res = std::clamp(base_res, 2u, 24u);

    const u32 nx = flat_x ? 1u : base_res;
    const u32 ny = flat_y ? 1u : base_res;
    const u32 nz = flat_z ? 1u : base_res;

    std::vector<detail::VoronoiAccum> cells(shard_count);
    u32 total_samples = 0u;

    for (u32 iz = 0u; iz < nz; ++iz) {
        const f32 tz = (nz == 1u) ? 0.5f : (static_cast<f32>(iz) + 0.5f) / static_cast<f32>(nz);
        const f32 pz = (nz == 1u) ? 0.0f : (-he.z + 2.0f * he.z * tz);
        for (u32 iy = 0u; iy < ny; ++iy) {
            const f32 ty = (ny == 1u) ? 0.5f : (static_cast<f32>(iy) + 0.5f) / static_cast<f32>(ny);
            const f32 py = (ny == 1u) ? 0.0f : (-he.y + 2.0f * he.y * ty);
            for (u32 ix = 0u; ix < nx; ++ix) {
                const f32 tx = (nx == 1u) ? 0.5f : (static_cast<f32>(ix) + 0.5f) / static_cast<f32>(nx);
                const f32 px = (nx == 1u) ? 0.0f : (-he.x + 2.0f * he.x * tx);

                const Vec3 sample{px, py, pz};
                u32 best_idx = 0u;
                f32 best_dist_sq = detail::v3_len_sq(detail::v3_sub(sample, sites[0]));
                for (u32 s = 1u; s < shard_count; ++s) {
                    const f32 d_sq = detail::v3_len_sq(detail::v3_sub(sample, sites[s]));
                    if (d_sq < best_dist_sq) {
                        best_dist_sq = d_sq;
                        best_idx = s;
                    }
                }

                detail::VoronoiAccum& c = cells[best_idx];
                if (c.count == 0u) {
                    c.min_p = sample;
                    c.max_p = sample;
                } else {
                    c.min_p.x = std::min(c.min_p.x, sample.x);
                    c.min_p.y = std::min(c.min_p.y, sample.y);
                    c.min_p.z = std::min(c.min_p.z, sample.z);
                    c.max_p.x = std::max(c.max_p.x, sample.x);
                    c.max_p.y = std::max(c.max_p.y, sample.y);
                    c.max_p.z = std::max(c.max_p.z, sample.z);
                }
                c.sum = detail::v3_add(c.sum, sample);
                ++c.count;
                ++total_samples;
            }
        }
    }

    const Vec3 cell_pad{
        (nx > 1u) ? (he.x / static_cast<f32>(nx)) : std::max(he.x, 1e-3f),
        (ny > 1u) ? (he.y / static_cast<f32>(ny)) : std::max(he.y, 1e-3f),
        (nz > 1u) ? (he.z / static_cast<f32>(nz)) : std::max(he.z, 1e-3f),
    };

    // Build shards; give empty cells a small guaranteed weight so every shard has positive mass.
    f32 weight_sum = 0.0f;
    std::vector<f32> weights(shard_count, 0.0f);
    for (u32 i = 0u; i < shard_count; ++i) {
        if (cells[i].count > 0u) {
            weights[i] = static_cast<f32>(cells[i].count);
        } else {
            weights[i] = 0.25f;
        }
        weight_sum += weights[i];
    }
    if (weight_sum <= 0.0f || total_samples == 0u) {
        const f32 equal = 1.0f / static_cast<f32>(shard_count);
        std::fill(weights.begin(), weights.end(), equal);
        weight_sum = 1.0f;
    }

    f32 accumulated_mass = 0.0f;
    for (u32 i = 0u; i < shard_count; ++i) {
        FractureShard s{};
        s.id = i;

        if (cells[i].count > 0u) {
            const f32 inv_c = 1.0f / static_cast<f32>(cells[i].count);
            const Vec3 local_centroid = detail::v3_mul(cells[i].sum, inv_c);
            s.pos = detail::v3_add(center, local_centroid);
            s.half_extents = {
                std::max((cells[i].max_p.x - cells[i].min_p.x) * 0.5f + cell_pad.x * 0.5f, 1e-3f),
                std::max((cells[i].max_p.y - cells[i].min_p.y) * 0.5f + cell_pad.y * 0.5f, 1e-3f),
                std::max((cells[i].max_p.z - cells[i].min_p.z) * 0.5f + cell_pad.z * 0.5f, 1e-3f),
            };
        } else {
            s.pos = detail::v3_add(center, sites[i]);
            s.half_extents = {
                std::max(cell_pad.x * 0.5f, 1e-3f),
                std::max(cell_pad.y * 0.5f, 1e-3f),
                std::max(cell_pad.z * 0.5f, 1e-3f),
            };
        }

        if (i + 1u == shard_count) {
            s.mass = std::max(total_mass - accumulated_mass, 1e-5f);
        } else {
            s.mass = std::max(total_mass * (weights[i] / weight_sum), 1e-5f);
            accumulated_mass += s.mass;
        }

        apply_impulse(s);
        shards.push_back(s);
    }

    return shards;
}

inline void step_debris(
    std::vector<FractureShard>& shards,
    f32 dt,
    f32 gravity = -18.0f,
    f32 floor_y = 0.0f,
    f32 restitution = 0.35f) {
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return;
    }

    const f32 g = detail::sanitize_f32(gravity, -18.0f);
    const f32 fy = detail::sanitize_f32(floor_y, 0.0f);
    const f32 e = detail::clamp_f32(restitution, 0.0f, 1.0f);
    const f32 ang_drag = detail::clamp_f32(1.0f - 0.1f * dt, 0.0f, 1.0f);

    for (FractureShard& s : shards) {
        s.life = detail::sanitize_f32(s.life, 0.0f) - dt;
        if (s.life <= 0.0f) {
            continue;
        }

        s.vel.x = detail::sanitize_f32(s.vel.x, 0.0f);
        s.vel.y = detail::sanitize_f32(s.vel.y, 0.0f) + g * dt;
        s.vel.z = detail::sanitize_f32(s.vel.z, 0.0f);
        s.pos.x = detail::sanitize_f32(s.pos.x, 0.0f) + s.vel.x * dt;
        s.pos.y = detail::sanitize_f32(s.pos.y, 0.0f) + s.vel.y * dt;
        s.pos.z = detail::sanitize_f32(s.pos.z, 0.0f) + s.vel.z * dt;

        const f32 half_y = std::fabs(detail::sanitize_f32(s.half_extents.y, 0.0f));
        const f32 min_center_y = fy + half_y;
        if (s.pos.y < min_center_y) {
            s.pos.y = min_center_y;
            if (s.vel.y < 0.0f) {
                s.vel.y = -s.vel.y * e;
                if (std::fabs(s.vel.y) < 0.05f) {
                    s.vel.y = 0.0f;
                }
            }
            constexpr f32 kFloorFriction = 0.78f;
            s.vel.x *= kFloorFriction;
            s.vel.z *= kFloorFriction;
            s.ang_vel.x *= 0.80f;
            s.ang_vel.y *= 0.80f;
            s.ang_vel.z *= 0.80f;
        } else {
            s.ang_vel.x *= ang_drag;
            s.ang_vel.y *= ang_drag;
            s.ang_vel.z *= ang_drag;
        }
    }

    std::erase_if(shards, [](const FractureShard& s) noexcept {
        return !std::isfinite(s.life) || s.life <= 0.0f;
    });
}

// ============================================================================
// 2. Surface Material Acoustics & Reverb Zones
// ============================================================================

enum class SurfaceMaterial : u8 {
    Concrete = 0,
    Metal,
    Wood,
    Grass,
    Water,
    Sand,
    Glass,
    Snow,
};

struct AcousticProfile {
    f32 footstep_gain;
    f32 pitch_min;
    f32 pitch_max;
    f32 reflection_coeff;
    f32 impact_spark_prob;
    const char* tag;
};

constexpr AcousticProfile surface_profile(SurfaceMaterial mat) noexcept {
    switch (mat) {
        case SurfaceMaterial::Concrete:
            return {0.90f, 0.90f, 1.08f, 0.72f, 0.18f, "concrete"};
        case SurfaceMaterial::Metal:
            return {1.00f, 1.05f, 1.32f, 0.92f, 0.85f, "metal"};
        case SurfaceMaterial::Wood:
            return {0.78f, 0.82f, 1.02f, 0.45f, 0.02f, "wood"};
        case SurfaceMaterial::Grass:
            return {0.42f, 0.70f, 0.92f, 0.12f, 0.00f, "grass"};
        case SurfaceMaterial::Water:
            return {0.68f, 0.65f, 0.95f, 0.25f, 0.00f, "water"};
        case SurfaceMaterial::Sand:
            return {0.48f, 0.68f, 0.88f, 0.15f, 0.00f, "sand"};
        case SurfaceMaterial::Glass:
            return {0.85f, 1.18f, 1.55f, 0.88f, 0.60f, "glass"};
        case SurfaceMaterial::Snow:
            return {0.35f, 0.60f, 0.82f, 0.08f, 0.00f, "snow"};
        default:
            return {0.90f, 0.90f, 1.08f, 0.72f, 0.18f, "concrete"};
    }
}

struct ReverbZone {
    u32 id = 0u;
    Vec3 min_p{};
    Vec3 max_p{};
    f32 room_size = 0.5f;
    f32 wet_mix = 0.25f;
    f32 damping = 0.5f;
    i32 priority = 0;
};

static_assert(std::is_trivially_copyable_v<ReverbZone>, "ReverbZone must be trivially copyable");

inline bool query_reverb_zone(
    const std::vector<ReverbZone>& zones,
    Vec3 listener_pos,
    ReverbZone& out_zone) noexcept {
    if (!detail::is_finite_vec3(listener_pos)) {
        return false;
    }

    bool found = false;
    i32 best_priority = 0;
    u32 best_id = 0u;
    usize best_index = 0u;

    for (usize i = 0u; i < zones.size(); ++i) {
        const ReverbZone& z = zones[i];
        if (!detail::is_finite_vec3(z.min_p) || !detail::is_finite_vec3(z.max_p)) {
            continue;
        }
        const bool inside =
            listener_pos.x >= z.min_p.x && listener_pos.x <= z.max_p.x &&
            listener_pos.y >= z.min_p.y && listener_pos.y <= z.max_p.y &&
            listener_pos.z >= z.min_p.z && listener_pos.z <= z.max_p.z;
        if (!inside) {
            continue;
        }

        if (!found || z.priority > best_priority ||
            (z.priority == best_priority && z.id < best_id)) {
            found = true;
            best_priority = z.priority;
            best_id = z.id;
            best_index = i;
        }
    }

    if (found) {
        out_zone = zones[best_index];
    }
    return found;
}

}  // namespace geai::destruct
