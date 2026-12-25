#pragma once

#include "geai/memory.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <cstring>

namespace geai::nav {

// ============================================================================
// Grid Coordinates & Navigation Grid
// ============================================================================

struct GridCoord {
    i32 x = 0;
    i32 y = 0;

    constexpr bool operator==(const GridCoord&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<GridCoord>, "GridCoord must be trivially copyable");

struct NavGrid {
    u32 width = 0;
    u32 height = 0;
    f32 cell_size = 1.0f;
    Vec2 origin{};
    u8* cost = nullptr;  // 0 = blocked, 1..254 = traversal cost

    bool init(u32 w, u32 h, f32 cell_sz, Vec2 orig, memory::LinearArena& arena) noexcept {
        if (w == 0 || h == 0 || cell_sz <= 0.0f) {
            return false;
        }
        const u64 count64 = static_cast<u64>(w) * static_cast<u64>(h);
        if (count64 > 0xFFFFFFFEULL) {
            return false;
        }
        const usize count = static_cast<usize>(count64);
        u8* mem = arena.alloc_array<u8>(count);
        if (!mem) {
            return false;
        }
        std::memset(mem, 1, count);
        width = w;
        height = h;
        cell_size = cell_sz;
        origin = orig;
        cost = mem;
        return true;
    }

    bool in_bounds(i32 x, i32 y) const noexcept {
        return x >= 0 && y >= 0 && static_cast<u32>(x) < width && static_cast<u32>(y) < height;
    }

    bool in_bounds(GridCoord c) const noexcept {
        return in_bounds(c.x, c.y);
    }

    void set_cost(i32 x, i32 y, u8 c) noexcept {
        if (!cost || !in_bounds(x, y)) {
            return;
        }
        cost[static_cast<usize>(y) * static_cast<usize>(width) + static_cast<usize>(x)] = c;
    }

    void set_cost(GridCoord coord, u8 c) noexcept {
        set_cost(coord.x, coord.y, c);
    }

    u8 cost_at(i32 x, i32 y) const noexcept {
        if (!cost || !in_bounds(x, y)) {
            return 0;
        }
        return cost[static_cast<usize>(y) * static_cast<usize>(width) + static_cast<usize>(x)];
    }

    u8 cost_at(GridCoord coord) const noexcept {
        return cost_at(coord.x, coord.y);
    }

    bool is_walkable(i32 x, i32 y) const noexcept {
        return cost_at(x, y) != 0;
    }

    bool is_walkable(GridCoord coord) const noexcept {
        return cost_at(coord.x, coord.y) != 0;
    }

    GridCoord world_to_grid(Vec2 world_pos) const noexcept {
        if (cell_size <= 0.0f) {
            return {0, 0};
        }
        const f32 inv = 1.0f / cell_size;
        return {
            floor_to_i32_saturated((world_pos.x - origin.x) * inv),
            floor_to_i32_saturated((world_pos.y - origin.y) * inv),
        };
    }

    Vec2 grid_to_world(GridCoord c) const noexcept {
        return {
            origin.x + (static_cast<f32>(c.x) + 0.5f) * cell_size,
            origin.y + (static_cast<f32>(c.y) + 0.5f) * cell_size,
        };
    }

    // Deterministic integer Bresenham line-of-sight with diagonal corner-cutting prevention.
    bool line_of_sight(GridCoord a, GridCoord b) const noexcept {
        if (!is_walkable(a) || !is_walkable(b)) {
            return false;
        }
        if (a == b) {
            return true;
        }

        i32 x0 = a.x;
        i32 y0 = a.y;
        const i32 x1 = b.x;
        const i32 y1 = b.y;

        const i32 dx = (x1 >= x0) ? (x1 - x0) : (x0 - x1);
        const i32 dy = (y1 >= y0) ? (y1 - y0) : (y0 - y1);
        const i32 sx = (x0 < x1) ? 1 : -1;
        const i32 sy = (y0 < y1) ? 1 : -1;
        i32 err = dx - dy;

        while (x0 != x1 || y0 != y1) {
            const i32 prev_x = x0;
            const i32 prev_y = y0;
            const i32 e2 = err * 2;
            bool stepped_x = false;
            bool stepped_y = false;

            if (e2 > -dy) {
                err -= dy;
                x0 += sx;
                stepped_x = true;
            }
            if (e2 < dx) {
                err += dx;
                y0 += sy;
                stepped_y = true;
            }

            if (stepped_x && stepped_y) {
                if (!is_walkable(prev_x, y0) || !is_walkable(x0, prev_y)) {
                    return false;
                }
            }
            if (!is_walkable(x0, y0)) {
                return false;
            }
        }
        return true;
    }
};

// ============================================================================
// Internal Indexed Binary Min-Heap (Zero-Heap, FrameStackAllocator Backed)
// ============================================================================

namespace detail {

inline constexpr u32 kInvalidIdx = 0xFFFFFFFFu;
inline constexpr u32 kCostOrtho = 10u;
inline constexpr u32 kCostDiag = 14u;

struct HeapNode {
    u32 priority = 0;   // f-score for A*, distance for Dijkstra
    u32 secondary = 0;  // tie-breaker (smaller wins)
    u32 cell = 0;
};

struct IndexedMinHeap {
    HeapNode* nodes = nullptr;
    u32* pos = nullptr;
    u32 size = 0;
    u32 capacity = 0;

    static bool less(const HeapNode& a, const HeapNode& b) noexcept {
        if (a.priority != b.priority) {
            return a.priority < b.priority;
        }
        if (a.secondary != b.secondary) {
            return a.secondary < b.secondary;
        }
        return a.cell < b.cell;
    }

    void swap_slots(u32 i, u32 j) noexcept {
        const HeapNode tmp = nodes[i];
        nodes[i] = nodes[j];
        nodes[j] = tmp;
        pos[nodes[i].cell] = i;
        pos[nodes[j].cell] = j;
    }

    void sift_up(u32 idx) noexcept {
        while (idx > 0u) {
            const u32 parent = (idx - 1u) >> 1u;
            if (!less(nodes[idx], nodes[parent])) {
                break;
            }
            swap_slots(idx, parent);
            idx = parent;
        }
    }

    void sift_down(u32 idx) noexcept {
        for (;;) {
            const u32 left = (idx << 1u) + 1u;
            if (left >= size) {
                break;
            }
            const u32 right = left + 1u;
            u32 smallest = left;
            if (right < size && less(nodes[right], nodes[left])) {
                smallest = right;
            }
            if (!less(nodes[smallest], nodes[idx])) {
                break;
            }
            swap_slots(idx, smallest);
            idx = smallest;
        }
    }

    void push_or_decrease(u32 cell, u32 priority, u32 secondary) noexcept {
        const u32 existing = pos[cell];
        if (existing == kInvalidIdx) {
            if (size >= capacity) {
                return;
            }
            const u32 idx = size++;
            nodes[idx] = {priority, secondary, cell};
            pos[cell] = idx;
            sift_up(idx);
        } else {
            nodes[existing].priority = priority;
            nodes[existing].secondary = secondary;
            sift_up(existing);
        }
    }

    HeapNode pop() noexcept {
        const HeapNode top = nodes[0];
        pos[top.cell] = kInvalidIdx;
        --size;
        if (size > 0u) {
            nodes[0] = nodes[size];
            pos[nodes[0].cell] = 0u;
            sift_down(0u);
        }
        return top;
    }
};

inline u32 heuristic(GridCoord a, GridCoord b, bool allow_diagonal) noexcept {
    const u32 dx = static_cast<u32>((a.x >= b.x) ? (a.x - b.x) : (b.x - a.x));
    const u32 dy = static_cast<u32>((a.y >= b.y) ? (a.y - b.y) : (b.y - a.y));
    if (!allow_diagonal) {
        return (dx + dy) * kCostOrtho;
    }
    const u32 mn = (dx < dy) ? dx : dy;
    const u32 mx = (dx > dy) ? dx : dy;
    return mx * kCostOrtho + mn * (kCostDiag - kCostOrtho);
}

}  // namespace detail

// ============================================================================
// Zero-Heap A* Pathfinding with Optional LOS String-Pull Smoothing
// ============================================================================

inline u32 find_path_astar(const NavGrid& grid,
                           GridCoord start,
                           GridCoord goal,
                           GridCoord* out_path,
                           u32 max_path,
                           memory::FrameStackAllocator& scratch,
                           bool allow_diagonal = true,
                           bool smooth = true) noexcept {
    if (!grid.cost || grid.width == 0 || grid.height == 0 || !out_path || max_path == 0) {
        return 0;
    }
    if (!grid.is_walkable(start) || !grid.is_walkable(goal)) {
        return 0;
    }
    if (start == goal) {
        out_path[0] = start;
        return 1;
    }

    memory::ScopedFrameMark scope(scratch);

    const u32 w = grid.width;
    const u32 h = grid.height;
    const usize total = static_cast<usize>(w) * static_cast<usize>(h);

    u32* g_score = scratch.alloc_array<u32>(total);
    u32* parent = scratch.alloc_array<u32>(total);
    u8* closed = scratch.alloc_array<u8>(total);
    detail::HeapNode* heap_nodes = scratch.alloc_array<detail::HeapNode>(total);
    u32* heap_pos = scratch.alloc_array<u32>(total);

    if (!g_score || !parent || !closed || !heap_nodes || !heap_pos) {
        return 0;
    }

    for (usize i = 0; i < total; ++i) {
        g_score[i] = detail::kInvalidIdx;
        parent[i] = detail::kInvalidIdx;
        heap_pos[i] = detail::kInvalidIdx;
    }
    std::memset(closed, 0, total);

    detail::IndexedMinHeap open{};
    open.nodes = heap_nodes;
    open.pos = heap_pos;
    open.size = 0;
    open.capacity = static_cast<u32>(total);

    const u32 start_idx = static_cast<u32>(start.y) * w + static_cast<u32>(start.x);
    const u32 goal_idx = static_cast<u32>(goal.y) * w + static_cast<u32>(goal.x);

    const u32 start_h = detail::heuristic(start, goal, allow_diagonal);
    g_score[start_idx] = 0u;
    open.push_or_decrease(start_idx, start_h, start_h);

    static constexpr i32 kDirs[8][2] = {
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
        {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
    };
    const u32 dir_count = allow_diagonal ? 8u : 4u;

    bool found = false;
    while (open.size > 0u) {
        const detail::HeapNode cur = open.pop();
        const u32 cur_idx = cur.cell;
        if (cur_idx == goal_idx) {
            found = true;
            break;
        }
        closed[cur_idx] = 1u;

        const i32 cx = static_cast<i32>(cur_idx % w);
        const i32 cy = static_cast<i32>(cur_idx / w);
        const u32 cur_g = g_score[cur_idx];

        for (u32 d = 0; d < dir_count; ++d) {
            const i32 dx = kDirs[d][0];
            const i32 dy = kDirs[d][1];
            const i32 nx = cx + dx;
            const i32 ny = cy + dy;

            if (!grid.in_bounds(nx, ny)) {
                continue;
            }
            const u8 n_cost = grid.cost_at(nx, ny);
            if (n_cost == 0u) {
                continue;
            }
            // Prevent diagonal corner cutting through blocked orthogonal neighbors.
            if (d >= 4u) {
                if (!grid.is_walkable(cx + dx, cy) || !grid.is_walkable(cx, cy + dy)) {
                    continue;
                }
            }

            const u32 n_idx = static_cast<u32>(ny) * w + static_cast<u32>(nx);
            if (closed[n_idx] != 0u) {
                continue;
            }

            const u32 step = (d < 4u ? detail::kCostOrtho : detail::kCostDiag) * static_cast<u32>(n_cost);
            const u32 tentative_g = cur_g + step;
            if (tentative_g < cur_g) {
                continue;  // overflow guard
            }

            if (tentative_g < g_score[n_idx]) {
                g_score[n_idx] = tentative_g;
                parent[n_idx] = cur_idx;
                const u32 h_val = detail::heuristic({nx, ny}, goal, allow_diagonal);
                const u32 f_val = tentative_g + h_val;
                open.push_or_decrease(n_idx, f_val, h_val);
            }
        }
    }

    if (!found) {
        return 0;
    }

    // Count raw path length from goal back to start.
    u32 raw_len = 0u;
    for (u32 idx = goal_idx; idx != detail::kInvalidIdx; idx = parent[idx]) {
        ++raw_len;
        if (idx == start_idx) {
            break;
        }
    }

    GridCoord* raw_path = scratch.alloc_array<GridCoord>(raw_len);
    if (!raw_path) {
        return 0;
    }

    u32 write_pos = raw_len;
    for (u32 idx = goal_idx; idx != detail::kInvalidIdx && write_pos > 0u; idx = parent[idx]) {
        --write_pos;
        raw_path[write_pos] = {static_cast<i32>(idx % w), static_cast<i32>(idx / w)};
        if (idx == start_idx) {
            break;
        }
    }

    if (!smooth || raw_len <= 2u) {
        const u32 count = (raw_len < max_path) ? raw_len : max_path;
        for (u32 i = 0; i < count; ++i) {
            out_path[i] = raw_path[i];
        }
        return count;
    }

    // Greedy line-of-sight string-pull smoothing.
    u32 out_count = 0u;
    out_path[out_count++] = raw_path[0];
    u32 anchor = 0u;

    while (anchor + 1u < raw_len && out_count < max_path) {
        u32 best = anchor + 1u;
        for (u32 j = raw_len - 1u; j > anchor + 1u; --j) {
            if (grid.line_of_sight(raw_path[anchor], raw_path[j])) {
                best = j;
                break;
            }
        }
        out_path[out_count++] = raw_path[best];
        anchor = best;
    }

    return out_count;
}

// ============================================================================
// Flow Field (Dijkstra Integration + Gradient Vector Field)
// ============================================================================

inline constexpr u16 kFlowUnreachable = 0xFFFFu;

struct FlowField {
    u32 width = 0;
    u32 height = 0;
    u16* dist = nullptr;
    Vec2* dir = nullptr;
};

inline bool init_flow_field(FlowField& field, u32 w, u32 h, memory::LinearArena& arena) noexcept {
    if (w == 0 || h == 0) {
        return false;
    }
    const u64 count64 = static_cast<u64>(w) * static_cast<u64>(h);
    if (count64 > 0xFFFFFFFEULL) {
        return false;
    }
    const usize count = static_cast<usize>(count64);
    u16* dist_mem = arena.alloc_array<u16>(count);
    Vec2* dir_mem = arena.alloc_array<Vec2>(count);
    if (!dist_mem || !dir_mem) {
        return false;
    }
    for (usize i = 0; i < count; ++i) {
        dist_mem[i] = kFlowUnreachable;
        dir_mem[i] = {0.0f, 0.0f};
    }
    field.width = w;
    field.height = h;
    field.dist = dist_mem;
    field.dir = dir_mem;
    return true;
}

inline bool build_flow_field(const NavGrid& grid,
                             GridCoord goal,
                             FlowField& out_field,
                             memory::FrameStackAllocator& scratch) noexcept {
    if (!grid.cost || !out_field.dist || !out_field.dir) {
        return false;
    }
    if (grid.width == 0 || grid.height == 0 ||
        out_field.width != grid.width || out_field.height != grid.height) {
        return false;
    }
    if (!grid.is_walkable(goal)) {
        return false;
    }

    memory::ScopedFrameMark scope(scratch);

    const u32 w = grid.width;
    const u32 h = grid.height;
    const usize total = static_cast<usize>(w) * static_cast<usize>(h);

    u32* dist32 = scratch.alloc_array<u32>(total);
    detail::HeapNode* heap_nodes = scratch.alloc_array<detail::HeapNode>(total);
    u32* heap_pos = scratch.alloc_array<u32>(total);

    if (!dist32 || !heap_nodes || !heap_pos) {
        return false;
    }

    for (usize i = 0; i < total; ++i) {
        dist32[i] = detail::kInvalidIdx;
        heap_pos[i] = detail::kInvalidIdx;
        out_field.dist[i] = kFlowUnreachable;
        out_field.dir[i] = {0.0f, 0.0f};
    }

    detail::IndexedMinHeap open{};
    open.nodes = heap_nodes;
    open.pos = heap_pos;
    open.size = 0;
    open.capacity = static_cast<u32>(total);

    const u32 goal_idx = static_cast<u32>(goal.y) * w + static_cast<u32>(goal.x);
    dist32[goal_idx] = 0u;
    open.push_or_decrease(goal_idx, 0u, 0u);

    static constexpr i32 kDirs[8][2] = {
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
        {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
    };

    // Dijkstra integration from goal outward.
    while (open.size > 0u) {
        const detail::HeapNode cur = open.pop();
        const u32 cur_idx = cur.cell;
        const u32 cur_d = dist32[cur_idx];
        const i32 cx = static_cast<i32>(cur_idx % w);
        const i32 cy = static_cast<i32>(cur_idx / w);

        for (u32 d = 0; d < 8u; ++d) {
            const i32 dx = kDirs[d][0];
            const i32 dy = kDirs[d][1];
            const i32 nx = cx + dx;
            const i32 ny = cy + dy;

            if (!grid.in_bounds(nx, ny)) {
                continue;
            }
            const u8 n_cost = grid.cost_at(nx, ny);
            if (n_cost == 0u) {
                continue;
            }
            if (d >= 4u) {
                if (!grid.is_walkable(cx + dx, cy) || !grid.is_walkable(cx, cy + dy)) {
                    continue;
                }
            }

            const u32 n_idx = static_cast<u32>(ny) * w + static_cast<u32>(nx);
            const u32 step = (d < 4u ? detail::kCostOrtho : detail::kCostDiag) * static_cast<u32>(n_cost);
            const u32 cand = cur_d + step;
            if (cand < cur_d) {
                continue;
            }
            if (cand < dist32[n_idx]) {
                dist32[n_idx] = cand;
                open.push_or_decrease(n_idx, cand, 0u);
            }
        }
    }

    // Store clamped u16 integration distances and compute steepest-descent flow directions.
    for (u32 y = 0; y < h; ++y) {
        for (u32 x = 0; x < w; ++x) {
            const u32 idx = y * w + x;
            const u32 d_self = dist32[idx];
            if (d_self == detail::kInvalidIdx) {
                out_field.dist[idx] = kFlowUnreachable;
                out_field.dir[idx] = {0.0f, 0.0f};
                continue;
            }
            out_field.dist[idx] = (d_self >= 0xFFFEu) ? static_cast<u16>(0xFFFEu) : static_cast<u16>(d_self);
            if (idx == goal_idx) {
                out_field.dir[idx] = {0.0f, 0.0f};
                continue;
            }

            u32 best_d = d_self;
            i32 best_dx = 0;
            i32 best_dy = 0;
            const i32 ix = static_cast<i32>(x);
            const i32 iy = static_cast<i32>(y);

            for (u32 d = 0; d < 8u; ++d) {
                const i32 dx = kDirs[d][0];
                const i32 dy = kDirs[d][1];
                const i32 nx = ix + dx;
                const i32 ny = iy + dy;
                if (!grid.in_bounds(nx, ny)) {
                    continue;
                }
                if (d >= 4u) {
                    if (!grid.is_walkable(ix + dx, iy) || !grid.is_walkable(ix, iy + dy)) {
                        continue;
                    }
                }
                const u32 n_idx = static_cast<u32>(ny) * w + static_cast<u32>(nx);
                const u32 nd = dist32[n_idx];
                if (nd < best_d) {
                    best_d = nd;
                    best_dx = dx;
                    best_dy = dy;
                }
            }

            if (best_dx != 0 || best_dy != 0) {
                out_field.dir[idx] = Vec2{static_cast<f32>(best_dx), static_cast<f32>(best_dy)}.normalized();
            }
        }
    }

    return true;
}

inline Vec2 sample_flow(const FlowField& field, const NavGrid& grid, Vec2 world_pos) noexcept {
    if (!field.dir || field.width == 0 || field.height == 0 ||
        field.width != grid.width || field.height != grid.height) {
        return {0.0f, 0.0f};
    }
    const GridCoord c = grid.world_to_grid(world_pos);
    if (!grid.in_bounds(c)) {
        return {0.0f, 0.0f};
    }
    return field.dir[static_cast<usize>(c.y) * static_cast<usize>(field.width) + static_cast<usize>(c.x)];
}

// ============================================================================
// Local Separation Steering (Crowd / Swarm Avoidance)
// ============================================================================

inline Vec2 compute_separation_steering(Vec2 self_pos,
                                        f32 radius,
                                        const Vec2* neighbor_pos,
                                        u32 count,
                                        f32 strength = 1.0f) noexcept {
    if (radius <= 0.0f || !neighbor_pos || count == 0u || strength == 0.0f) {
        return {0.0f, 0.0f};
    }
    const f32 radius_sq = radius * radius;
    const f32 inv_radius = 1.0f / radius;
    Vec2 steer{0.0f, 0.0f};

    for (u32 i = 0; i < count; ++i) {
        const Vec2 diff = self_pos - neighbor_pos[i];
        const f32 dist_sq = diff.length_sq();
        if (dist_sq <= 1e-12f || dist_sq >= radius_sq) {
            continue;
        }
        const f32 dist = std::sqrt(dist_sq);
        const f32 weight = (radius - dist) * inv_radius;
        steer += (diff / dist) * weight;
    }

    return steer * strength;
}

}  // namespace geai::nav
