#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <vector>

namespace geai::world_stream {

// ============================================================================
// 1. Frustum3D (6-Plane Gribb-Hartmann Extraction & Culling, DirectX LH)
// ============================================================================

struct Plane {
    f32 a = 0.0f;
    f32 b = 1.0f;
    f32 c = 0.0f;
    f32 d = 0.0f;
};

struct Frustum3D {
    // Order: 0=Left, 1=Right, 2=Bottom, 3=Top, 4=Near, 5=Far.
    Plane planes[6]{};
};

inline Plane normalize_plane(Plane p) noexcept {
    const f32 len_sq = p.a * p.a + p.b * p.b + p.c * p.c;
    if (len_sq <= 1e-12f) {
        return p;
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    p.a *= inv_len;
    p.b *= inv_len;
    p.c *= inv_len;
    p.d *= inv_len;
    return p;
}

inline f32 plane_distance(const Plane& p, f32 x, f32 y, f32 z) noexcept {
    return p.a * x + p.b * y + p.c * z + p.d;
}

// Extracts 6 normalized inward-facing clip planes from a DirectX left-handed
// row-major view-projection matrix (row-vector convention: clip = [x,y,z,1] * VP,
// depth range [0, w]).
inline Frustum3D extract_frustum_lh(const f32 m[16]) noexcept {
    Frustum3D f{};
    if (m == nullptr) {
        return f;
    }

    // Left: clip.x + clip.w >= 0
    f.planes[0] = normalize_plane({
        m[3] + m[0],
        m[7] + m[4],
        m[11] + m[8],
        m[15] + m[12],
    });
    // Right: clip.w - clip.x >= 0
    f.planes[1] = normalize_plane({
        m[3] - m[0],
        m[7] - m[4],
        m[11] - m[8],
        m[15] - m[12],
    });
    // Bottom: clip.y + clip.w >= 0
    f.planes[2] = normalize_plane({
        m[3] + m[1],
        m[7] + m[5],
        m[11] + m[9],
        m[15] + m[13],
    });
    // Top: clip.w - clip.y >= 0
    f.planes[3] = normalize_plane({
        m[3] - m[1],
        m[7] - m[5],
        m[11] - m[9],
        m[15] - m[13],
    });
    // Near (DirectX LH 0 <= z): clip.z >= 0
    f.planes[4] = normalize_plane({
        m[2],
        m[6],
        m[10],
        m[14],
    });
    // Far: clip.w - clip.z >= 0
    f.planes[5] = normalize_plane({
        m[3] - m[2],
        m[7] - m[6],
        m[11] - m[10],
        m[15] - m[14],
    });
    return f;
}

inline bool test_sphere(const Frustum3D& f, f32 cx, f32 cy, f32 cz, f32 radius) noexcept {
    const f32 r = (radius > 0.0f) ? radius : 0.0f;
    for (u32 i = 0; i < 6u; ++i) {
        if (plane_distance(f.planes[i], cx, cy, cz) < -r) {
            return false;
        }
    }
    return true;
}

inline bool test_aabb(
    const Frustum3D& f,
    f32 min_x,
    f32 min_y,
    f32 min_z,
    f32 max_x,
    f32 max_y,
    f32 max_z) noexcept {
    for (u32 i = 0; i < 6u; ++i) {
        const Plane& p = f.planes[i];
        // Positive vertex (farthest along the inward plane normal).
        const f32 px = (p.a >= 0.0f) ? max_x : min_x;
        const f32 py = (p.b >= 0.0f) ? max_y : min_y;
        const f32 pz = (p.c >= 0.0f) ? max_z : min_z;
        if (plane_distance(p, px, py, pz) < 0.0f) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// 2. Mesh LOD Selector with Hysteresis
// ============================================================================

struct LodThresholds {
    f32 dist[4] = {15.0f, 40.0f, 90.0f, 200.0f};
    f32 hysteresis = 2.5f;
    u32 lod_count = 4u;
};

// Selects an LOD index in [0, min(lod_count, 4) - 1] with symmetric hysteresis
// around each threshold to prevent rapid LOD popping at boundaries.
inline u32 select_lod(f32 distance, u32 prev_lod, const LodThresholds& cfg) noexcept {
    if (cfg.lod_count <= 1u) {
        return 0u;
    }
    const u32 max_lod = std::min<u32>(cfg.lod_count, 4u) - 1u;
    const f32 h = (cfg.hysteresis > 0.0f) ? cfg.hysteresis : 0.0f;

    u32 lod = std::min<u32>(prev_lod, max_lod);

    // Switch to a coarser LOD only once clearly beyond threshold + hysteresis.
    while (lod < max_lod && distance > cfg.dist[lod] + h) {
        ++lod;
    }
    // Switch back to a finer LOD only once clearly inside threshold - hysteresis.
    while (lod > 0u && distance < cfg.dist[lod - 1u] - h) {
        --lod;
    }
    return lod;
}

// ============================================================================
// 3. Cell-Based Open-World Streaming Manager
// ============================================================================

struct CellCoord {
    i32 x = 0;
    i32 z = 0;

    bool operator==(const CellCoord&) const noexcept = default;
    bool operator<(const CellCoord& o) const noexcept {
        return (x != o.x) ? (x < o.x) : (z < o.z);
    }
};

enum class CellState : u8 {
    Unloaded = 0,
    QueuedLoad,
    Loaded,
    QueuedUnload,
};

struct WorldPartitionConfig {
    f32 cell_size = 64.0f;
    i32 load_radius_cells = 2;
    i32 unload_radius_cells = 3;
    usize max_loads_per_tick = 4u;
};

class WorldPartitionManager {
public:
    explicit WorldPartitionManager(const WorldPartitionConfig& cfg = {}) noexcept
        : config_(sanitize_config(cfg)) {}

    WorldPartitionManager(
        f32 cell_size,
        i32 load_radius_cells,
        i32 unload_radius_cells,
        usize max_loads_per_tick = 4u) noexcept
        : config_(sanitize_config({cell_size, load_radius_cells, unload_radius_cells, max_loads_per_tick})) {}

    const WorldPartitionConfig& config() const noexcept { return config_; }

    CellCoord world_to_cell(f32 x, f32 z) const noexcept {
        return {
            floor_to_i32_saturated(x / config_.cell_size),
            floor_to_i32_saturated(z / config_.cell_size),
        };
    }

    CellState cell_state(CellCoord c) const noexcept {
        const auto it = cells_.find(c);
        return (it != cells_.end()) ? it->second : CellState::Unloaded;
    }

    usize loaded_count() const noexcept {
        usize count = 0u;
        for (const auto& [coord, state] : cells_) {
            (void)coord;
            if (state == CellState::Loaded) {
                ++count;
            }
        }
        return count;
    }

    void update(
        f32 focus_x,
        f32 focus_z,
        std::vector<CellCoord>& out_to_load,
        std::vector<CellCoord>& out_to_unload) {
        out_to_load.clear();
        out_to_unload.clear();

        const CellCoord center = world_to_cell(focus_x, focus_z);
        const i32 load_r = config_.load_radius_cells;
        const i32 unload_r = config_.unload_radius_cells;

        struct LoadCandidate {
            CellCoord coord{};
            i64 dist_sq = 0;
        };
        std::vector<LoadCandidate> candidates;
        const usize side = static_cast<usize>(load_r * 2 + 1);
        candidates.reserve(side * side);

        for (i32 dz = -load_r; dz <= load_r; ++dz) {
            for (i32 dx = -load_r; dx <= load_r; ++dx) {
                const CellCoord c{center.x + dx, center.z + dz};
                const CellState st = cell_state(c);
                if (st == CellState::Unloaded) {
                    const i64 ddx = static_cast<i64>(dx);
                    const i64 ddz = static_cast<i64>(dz);
                    candidates.push_back({c, ddx * ddx + ddz * ddz});
                } else if (st == CellState::QueuedUnload) {
                    // Re-entered load radius before unload completed: keep it loaded.
                    cells_[c] = CellState::Loaded;
                }
            }
        }

        // Deterministic priority order: closest cell first, tie-break by CellCoord.
        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const LoadCandidate& a, const LoadCandidate& b) noexcept {
                if (a.dist_sq != b.dist_sq) {
                    return a.dist_sq < b.dist_sq;
                }
                return a.coord < b.coord;
            });

        const usize load_count = std::min(candidates.size(), config_.max_loads_per_tick);
        out_to_load.reserve(load_count);
        for (usize i = 0; i < load_count; ++i) {
            const CellCoord c = candidates[i].coord;
            cells_[c] = CellState::Loaded;
            out_to_load.push_back(c);
        }

        // Unload cells strictly beyond the unload hysteresis radius.
        for (auto it = cells_.begin(); it != cells_.end();) {
            const CellCoord c = it->first;
            const i64 dx = std::abs(static_cast<i64>(c.x) - static_cast<i64>(center.x));
            const i64 dz = std::abs(static_cast<i64>(c.z) - static_cast<i64>(center.z));
            const i64 chebyshev = (dx > dz) ? dx : dz;
            if (chebyshev > static_cast<i64>(unload_r)) {
                out_to_unload.push_back(c);
                it = cells_.erase(it);
            } else {
                ++it;
            }
        }
    }

private:
    static WorldPartitionConfig sanitize_config(WorldPartitionConfig cfg) noexcept {
        if (!(cfg.cell_size > 0.0f) || !std::isfinite(cfg.cell_size)) {
            cfg.cell_size = 64.0f;
        }
        if (cfg.load_radius_cells < 0) {
            cfg.load_radius_cells = 0;
        }
        if (cfg.unload_radius_cells < cfg.load_radius_cells) {
            cfg.unload_radius_cells = cfg.load_radius_cells;
        }
        return cfg;
    }

    WorldPartitionConfig config_{};
    std::map<CellCoord, CellState> cells_{};
};

}  // namespace geai::world_stream
