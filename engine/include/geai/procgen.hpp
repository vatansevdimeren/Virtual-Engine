#pragma once

#include "geai/memory.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <cstring>

namespace geai::procgen {

// ============================================================================
// Deterministic 2D Procedural Noise (Zero-Heap, Reuses geai::splitmix64)
// ============================================================================

namespace detail {

inline u64 hash_coords_2d(i32 x, i32 y, u64 seed) noexcept {
    const u64 packed = (static_cast<u64>(static_cast<u32>(x)) << 32U) |
                       static_cast<u64>(static_cast<u32>(y));
    return splitmix64(seed ^ splitmix64(packed));
}

inline f32 hash_to_unit_f32(u64 h) noexcept {
    return static_cast<f32>(h >> 40U) * (1.0f / 16777216.0f);
}

inline constexpr f32 quintic_fade(f32 t) noexcept {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline constexpr f32 lerp_f32(f32 a, f32 b, f32 t) noexcept {
    return a + (b - a) * t;
}

inline constexpr f32 clamp_f32(f32 v, f32 lo, f32 hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline f32 grad_dot_2d(i32 ix, i32 iy, f32 dx, f32 dy, u64 seed) noexcept {
    static constexpr f32 kDiag = 0.7071067811865475f;
    static constexpr f32 kGrads[8][2] = {
        {1.0f, 0.0f},  {-1.0f, 0.0f}, {0.0f, 1.0f},   {0.0f, -1.0f},
        {kDiag, kDiag}, {kDiag, -kDiag}, {-kDiag, kDiag}, {-kDiag, -kDiag},
    };
    const u32 idx = static_cast<u32>(hash_coords_2d(ix, iy, seed) & 7ULL);
    return kGrads[idx][0] * dx + kGrads[idx][1] * dy;
}

}  // namespace detail

// Deterministic 2D value noise in [0.0f, 1.0f].
inline f32 value_noise_2d(f32 x, f32 y, u64 seed) noexcept {
    const i32 ix = floor_to_i32_saturated(x);
    const i32 iy = floor_to_i32_saturated(y);
    const f32 fx = x - static_cast<f32>(ix);
    const f32 fy = y - static_cast<f32>(iy);

    const f32 u = detail::quintic_fade(fx);
    const f32 v = detail::quintic_fade(fy);

    const f32 v00 = detail::hash_to_unit_f32(detail::hash_coords_2d(ix, iy, seed));
    const f32 v10 = detail::hash_to_unit_f32(detail::hash_coords_2d(ix + 1, iy, seed));
    const f32 v01 = detail::hash_to_unit_f32(detail::hash_coords_2d(ix, iy + 1, seed));
    const f32 v11 = detail::hash_to_unit_f32(detail::hash_coords_2d(ix + 1, iy + 1, seed));

    const f32 nx0 = detail::lerp_f32(v00, v10, u);
    const f32 nx1 = detail::lerp_f32(v01, v11, u);
    return detail::clamp_f32(detail::lerp_f32(nx0, nx1, v), 0.0f, 1.0f);
}

// Deterministic 2D Perlin gradient noise in [-1.0f, 1.0f].
inline f32 gradient_noise_2d(f32 x, f32 y, u64 seed) noexcept {
    const i32 ix = floor_to_i32_saturated(x);
    const i32 iy = floor_to_i32_saturated(y);
    const f32 fx = x - static_cast<f32>(ix);
    const f32 fy = y - static_cast<f32>(iy);

    const f32 u = detail::quintic_fade(fx);
    const f32 v = detail::quintic_fade(fy);

    const f32 n00 = detail::grad_dot_2d(ix, iy, fx, fy, seed);
    const f32 n10 = detail::grad_dot_2d(ix + 1, iy, fx - 1.0f, fy, seed);
    const f32 n01 = detail::grad_dot_2d(ix, iy + 1, fx, fy - 1.0f, seed);
    const f32 n11 = detail::grad_dot_2d(ix + 1, iy + 1, fx - 1.0f, fy - 1.0f, seed);

    const f32 nx0 = detail::lerp_f32(n00, n10, u);
    const f32 nx1 = detail::lerp_f32(n01, n11, u);
    // Scale by sqrt(2) so unit-length 2D gradients span [-1, 1].
    return detail::clamp_f32(detail::lerp_f32(nx0, nx1, v) * 1.4142135623730951f, -1.0f, 1.0f);
}

// Deterministic 2D Worley (cellular F1) noise in [0.0f, 1.0f].
inline f32 worley_noise_2d(f32 x, f32 y, u64 seed) noexcept {
    const i32 ix = floor_to_i32_saturated(x);
    const i32 iy = floor_to_i32_saturated(y);
    const f32 fx = x - static_cast<f32>(ix);
    const f32 fy = y - static_cast<f32>(iy);

    f32 min_dist_sq = 1e9f;
    for (i32 dy = -1; dy <= 1; ++dy) {
        for (i32 dx = -1; dx <= 1; ++dx) {
            const u64 h = detail::hash_coords_2d(ix + dx, iy + dy, seed);
            const f32 px = static_cast<f32>(dx) + detail::hash_to_unit_f32(h);
            const f32 py = static_cast<f32>(dy) + detail::hash_to_unit_f32(splitmix64(h));
            const f32 ddx = px - fx;
            const f32 ddy = py - fy;
            const f32 d2 = ddx * ddx + ddy * ddy;
            if (d2 < min_dist_sq) {
                min_dist_sq = d2;
            }
        }
    }

    // Normalize by 1/sqrt(2) so the theoretical 2D F1 range maps cleanly into [0, 1].
    return detail::clamp_f32(std::sqrt(min_dist_sq) * 0.7071067811865475f, 0.0f, 1.0f);
}

// Deterministic 2D Fractal Brownian Motion (normalized gradient noise) in [-1.0f, 1.0f].
inline f32 fbm_2d(f32 x,
                  f32 y,
                  u64 seed,
                  u32 octaves = 4,
                  f32 lacunarity = 2.0f,
                  f32 gain = 0.5f) noexcept {
    if (octaves == 0u) {
        return 0.0f;
    }
    f32 sum = 0.0f;
    f32 amp = 1.0f;
    f32 freq = 1.0f;
    f32 amp_sum = 0.0f;

    for (u32 i = 0; i < octaves; ++i) {
        const u64 oct_seed = splitmix64(seed + static_cast<u64>(i) * 0x9e3779b97f4a7c15ULL);
        sum += amp * gradient_noise_2d(x * freq, y * freq, oct_seed);
        amp_sum += amp;
        freq *= lacunarity;
        amp *= gain;
    }

    if (amp_sum <= 1e-12f) {
        return 0.0f;
    }
    return detail::clamp_f32(sum / amp_sum, -1.0f, 1.0f);
}

// ============================================================================
// Tilemap & 4-Bit NESW Autotiling
// ============================================================================

struct Tilemap {
    u32 width = 0;
    u32 height = 0;
    u16* tiles = nullptr;
};

inline bool init_tilemap(Tilemap& map,
                         u32 w,
                         u32 h,
                         memory::LinearArena& arena,
                         u16 fill_tile = 0) noexcept {
    if (w == 0 || h == 0) {
        return false;
    }
    const u64 count64 = static_cast<u64>(w) * static_cast<u64>(h);
    if (count64 > 0xFFFFFFFEULL) {
        return false;
    }
    const usize count = static_cast<usize>(count64);
    u16* mem = arena.alloc_array<u16>(count);
    if (!mem) {
        return false;
    }
    for (usize i = 0; i < count; ++i) {
        mem[i] = fill_tile;
    }
    map.width = w;
    map.height = h;
    map.tiles = mem;
    return true;
}

inline bool tilemap_in_bounds(const Tilemap& map, i32 x, i32 y) noexcept {
    return x >= 0 && y >= 0 && static_cast<u32>(x) < map.width && static_cast<u32>(y) < map.height;
}

inline u16 tile_at(const Tilemap& map, i32 x, i32 y, u16 oob_tile = 0) noexcept {
    if (!map.tiles || !tilemap_in_bounds(map, x, y)) {
        return oob_tile;
    }
    return map.tiles[static_cast<usize>(y) * static_cast<usize>(map.width) + static_cast<usize>(x)];
}

inline void set_tile(Tilemap& map, i32 x, i32 y, u16 tile) noexcept {
    if (!map.tiles || !tilemap_in_bounds(map, x, y)) {
        return;
    }
    map.tiles[static_cast<usize>(y) * static_cast<usize>(map.width) + static_cast<usize>(x)] = tile;
}

// 4-bit NESW neighbor bitmask: bit 0 = North (y-1), bit 1 = East (x+1),
// bit 2 = South (y+1), bit 3 = West (x-1). Out-of-bounds neighbors do not match.
inline u8 autotile_mask4(const Tilemap& map, i32 x, i32 y, u16 solid_tile) noexcept {
    if (!map.tiles) {
        return 0u;
    }
    u8 mask = 0u;
    if (tilemap_in_bounds(map, x, y - 1) && tile_at(map, x, y - 1) == solid_tile) {
        mask |= 1u;  // North
    }
    if (tilemap_in_bounds(map, x + 1, y) && tile_at(map, x + 1, y) == solid_tile) {
        mask |= 2u;  // East
    }
    if (tilemap_in_bounds(map, x, y + 1) && tile_at(map, x, y + 1) == solid_tile) {
        mask |= 4u;  // South
    }
    if (tilemap_in_bounds(map, x - 1, y) && tile_at(map, x - 1, y) == solid_tile) {
        mask |= 8u;  // West
    }
    return mask;
}

// ============================================================================
// BSP Dungeon Generator (Zero-Heap, Non-Overlapping Rooms + L-Corridors)
// ============================================================================

struct RoomRect {
    i32 x = 0;
    i32 y = 0;
    i32 w = 0;
    i32 h = 0;

    constexpr i32 center_x() const noexcept { return x + w / 2; }
    constexpr i32 center_y() const noexcept { return y + h / 2; }
};

static_assert(std::is_trivially_copyable_v<RoomRect>, "RoomRect must be trivially copyable");

namespace detail {

inline void carve_rect(Tilemap& map, const RoomRect& r, u16 tile) noexcept {
    for (i32 y = r.y; y < r.y + r.h; ++y) {
        for (i32 x = r.x; x < r.x + r.w; ++x) {
            set_tile(map, x, y, tile);
        }
    }
}

inline void carve_h_corridor(Tilemap& map, i32 x0, i32 x1, i32 y, u16 tile) noexcept {
    const i32 lo = (x0 < x1) ? x0 : x1;
    const i32 hi = (x0 < x1) ? x1 : x0;
    for (i32 x = lo; x <= hi; ++x) {
        set_tile(map, x, y, tile);
    }
}

inline void carve_v_corridor(Tilemap& map, i32 y0, i32 y1, i32 x, u16 tile) noexcept {
    const i32 lo = (y0 < y1) ? y0 : y1;
    const i32 hi = (y0 < y1) ? y1 : y0;
    for (i32 y = lo; y <= hi; ++y) {
        set_tile(map, x, y, tile);
    }
}

inline void carve_l_corridor(Tilemap& map,
                             i32 x0,
                             i32 y0,
                             i32 x1,
                             i32 y1,
                             bool horizontal_first,
                             u16 tile) noexcept {
    if (horizontal_first) {
        carve_h_corridor(map, x0, x1, y0, tile);
        carve_v_corridor(map, y0, y1, x1, tile);
    } else {
        carve_v_corridor(map, y0, y1, x0, tile);
        carve_h_corridor(map, x0, x1, y1, tile);
    }
}

}  // namespace detail

inline u32 generate_bsp_dungeon(Tilemap& map,
                                PCG32& rng,
                                RoomRect* out_rooms,
                                u32 max_rooms,
                                i32 min_room_size = 5,
                                u16 floor_tile = 1,
                                u16 wall_tile = 0) noexcept {
    if (!map.tiles || map.width < 3u || map.height < 3u) {
        return 0u;
    }
    if (min_room_size < 2) {
        min_room_size = 2;
    }

    const usize total = static_cast<usize>(map.width) * static_cast<usize>(map.height);
    for (usize i = 0; i < total; ++i) {
        map.tiles[i] = wall_tile;
    }

    const i32 interior_w = static_cast<i32>(map.width) - 2;
    const i32 interior_h = static_cast<i32>(map.height) - 2;
    if (interior_w < min_room_size || interior_h < min_room_size) {
        return 0u;
    }

    struct BspNode {
        i32 x = 0;
        i32 y = 0;
        i32 w = 0;
        i32 h = 0;
        i32 left = -1;
        i32 right = -1;
        RoomRect room{};
    };

    constexpr u32 kMaxNodes = 255u;
    BspNode nodes[kMaxNodes]{};
    u32 queue[kMaxNodes]{};

    nodes[0] = {1, 1, interior_w, interior_h, -1, -1, {}};
    u32 node_count = 1u;
    u32 leaf_count = 1u;

    u32 q_head = 0u;
    u32 q_tail = 0u;
    queue[q_tail++] = 0u;

    // Leave at least 1 wall tile per partition so sibling rooms never overlap.
    const i32 min_part = min_room_size + 1;
    const i32 min_split = min_part * 2;

    while (q_head < q_tail) {
        if ((max_rooms > 0u && leaf_count >= max_rooms) || node_count + 2u > kMaxNodes) {
            break;
        }
        const u32 idx = queue[q_head++];
        BspNode& cur = nodes[idx];

        const bool can_split_x = cur.w >= min_split;
        const bool can_split_y = cur.h >= min_split;
        if (!can_split_x && !can_split_y) {
            continue;
        }

        bool split_vertical = false;
        if (can_split_x && !can_split_y) {
            split_vertical = true;
        } else if (!can_split_x && can_split_y) {
            split_vertical = false;
        } else if (cur.w * 4 > cur.h * 5) {
            split_vertical = true;
        } else if (cur.h * 4 > cur.w * 5) {
            split_vertical = false;
        } else {
            split_vertical = (rng.bounded_u32(2u) == 0u);
        }

        const u32 left_idx = node_count++;
        const u32 right_idx = node_count++;
        cur.left = static_cast<i32>(left_idx);
        cur.right = static_cast<i32>(right_idx);
        ++leaf_count;

        if (split_vertical) {
            const i32 split = rng.range_i32(min_part, cur.w - min_part);
            nodes[left_idx] = {cur.x, cur.y, split, cur.h, -1, -1, {}};
            nodes[right_idx] = {cur.x + split, cur.y, cur.w - split, cur.h, -1, -1, {}};
        } else {
            const i32 split = rng.range_i32(min_part, cur.h - min_part);
            nodes[left_idx] = {cur.x, cur.y, cur.w, split, -1, -1, {}};
            nodes[right_idx] = {cur.x, cur.y + split, cur.w, cur.h - split, -1, -1, {}};
        }

        queue[q_tail++] = left_idx;
        queue[q_tail++] = right_idx;
    }

    // Post-order traversal (children always have higher indices than parents):
    // carve leaf rooms, then connect sibling subtrees with L-corridors.
    u32 room_count = 0u;
    for (u32 rev = node_count; rev > 0u; --rev) {
        const u32 idx = rev - 1u;
        BspNode& cur = nodes[idx];
        if (cur.left < 0) {
            const i32 avail_w = (cur.w > min_room_size) ? (cur.w - 1) : cur.w;
            const i32 avail_h = (cur.h > min_room_size) ? (cur.h - 1) : cur.h;
            const i32 rw = (avail_w > min_room_size) ? rng.range_i32(min_room_size, avail_w) : avail_w;
            const i32 rh = (avail_h > min_room_size) ? rng.range_i32(min_room_size, avail_h) : avail_h;
            const i32 rx = cur.x + ((avail_w > rw) ? rng.range_i32(0, avail_w - rw) : 0);
            const i32 ry = cur.y + ((avail_h > rh) ? rng.range_i32(0, avail_h - rh) : 0);

            cur.room = {rx, ry, rw, rh};
            detail::carve_rect(map, cur.room, floor_tile);

            if (out_rooms && room_count < max_rooms) {
                out_rooms[room_count] = cur.room;
            }
            ++room_count;
        } else {
            const RoomRect& a = nodes[static_cast<u32>(cur.left)].room;
            const RoomRect& b = nodes[static_cast<u32>(cur.right)].room;
            const bool h_first = (rng.bounded_u32(2u) == 0u);
            detail::carve_l_corridor(map, a.center_x(), a.center_y(), b.center_x(), b.center_y(), h_first, floor_tile);
            cur.room = (rng.bounded_u32(2u) == 0u) ? a : b;
        }
    }

    if (out_rooms && room_count > max_rooms) {
        return max_rooms;
    }
    return room_count;
}

// ============================================================================
// Cellular Automata Cave Generator (Zero-Heap via FrameStackAllocator)
// ============================================================================

inline void generate_cellular_caves(Tilemap& map,
                                    PCG32& rng,
                                    memory::FrameStackAllocator& scratch,
                                    f32 fill_prob = 0.45f,
                                    u32 smooth_steps = 4,
                                    u16 floor_tile = 1,
                                    u16 wall_tile = 0) noexcept {
    if (!map.tiles || map.width == 0u || map.height == 0u) {
        return;
    }

    const u32 w = map.width;
    const u32 h = map.height;
    const usize total = static_cast<usize>(w) * static_cast<usize>(h);

    for (u32 y = 0; y < h; ++y) {
        for (u32 x = 0; x < w; ++x) {
            const usize idx = static_cast<usize>(y) * static_cast<usize>(w) + static_cast<usize>(x);
            if (x == 0u || y == 0u || x + 1u == w || y + 1u == h) {
                map.tiles[idx] = wall_tile;
            } else {
                map.tiles[idx] = (rng.next_f32() < fill_prob) ? wall_tile : floor_tile;
            }
        }
    }

    if (smooth_steps == 0u || w < 3u || h < 3u) {
        return;
    }

    memory::ScopedFrameMark scope(scratch);
    u16* next_buf = scratch.alloc_array<u16>(total);
    if (!next_buf) {
        return;
    }

    for (u32 step = 0; step < smooth_steps; ++step) {
        for (u32 y = 0; y < h; ++y) {
            for (u32 x = 0; x < w; ++x) {
                const usize idx = static_cast<usize>(y) * static_cast<usize>(w) + static_cast<usize>(x);
                if (x == 0u || y == 0u || x + 1u == w || y + 1u == h) {
                    next_buf[idx] = wall_tile;
                    continue;
                }

                u32 wall_neighbors = 0u;
                for (i32 dy = -1; dy <= 1; ++dy) {
                    for (i32 dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) {
                            continue;
                        }
                        const i32 nx = static_cast<i32>(x) + dx;
                        const i32 ny = static_cast<i32>(y) + dy;
                        if (tile_at(map, nx, ny, wall_tile) == wall_tile) {
                            ++wall_neighbors;
                        }
                    }
                }

                if (wall_neighbors > 4u) {
                    next_buf[idx] = wall_tile;
                } else if (wall_neighbors < 4u) {
                    next_buf[idx] = floor_tile;
                } else {
                    next_buf[idx] = map.tiles[idx];
                }
            }
        }
        std::memcpy(map.tiles, next_buf, total * sizeof(u16));
    }
}

// ============================================================================
// Weighted Random Selection Table
// ============================================================================

struct WeightedEntry {
    u32 id = 0;
    f32 weight = 0.0f;
};

static_assert(std::is_trivially_copyable_v<WeightedEntry>, "WeightedEntry must be trivially copyable");

inline u32 pick_weighted(const WeightedEntry* entries, u32 count, PCG32& rng) noexcept {
    if (!entries || count == 0u) {
        return 0u;
    }

    f32 total = 0.0f;
    u32 last_positive_id = entries[0].id;
    for (u32 i = 0; i < count; ++i) {
        if (entries[i].weight > 0.0f) {
            total += entries[i].weight;
            last_positive_id = entries[i].id;
        }
    }

    if (total <= 0.0f) {
        return entries[0].id;
    }

    const f32 sample = rng.next_f32() * total;
    f32 accum = 0.0f;
    for (u32 i = 0; i < count; ++i) {
        if (entries[i].weight > 0.0f) {
            accum += entries[i].weight;
            if (sample < accum) {
                return entries[i].id;
            }
        }
    }

    return last_positive_id;
}

}  // namespace geai::procgen
