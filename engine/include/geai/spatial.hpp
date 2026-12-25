#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace geai::spatial {

// ============================================================================
// Geometry & Validation Helpers
// ============================================================================

inline bool is_finite_f32(f32 v) noexcept {
    return std::isfinite(v);
}

inline bool is_finite_vec3(gpu::Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool aabb_overlaps_2d(
    f32 ax0,
    f32 ay0,
    f32 ax1,
    f32 ay1,
    f32 bx0,
    f32 by0,
    f32 bx1,
    f32 by1) noexcept {
    return (ax0 <= bx1 && ax1 >= bx0) && (ay0 <= by1 && ay1 >= by0);
}

inline bool circle_overlaps_aabb_2d(
    f32 cx,
    f32 cy,
    f32 radius,
    f32 min_x,
    f32 min_y,
    f32 max_x,
    f32 max_y) noexcept {
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(radius) || radius < 0.0f) {
        return false;
    }
    const f32 closest_x = (cx < min_x) ? min_x : ((cx > max_x) ? max_x : cx);
    const f32 closest_y = (cy < min_y) ? min_y : ((cy > max_y) ? max_y : cy);
    const f32 dx = cx - closest_x;
    const f32 dy = cy - closest_y;
    return (dx * dx + dy * dy) <= (radius * radius);
}

// ============================================================================
// 2D Quadtree (Flat Index-Based Node Pool)
// ============================================================================

struct Item2D {
    u32 id = 0u;
    f32 min_x = 0.0f;
    f32 min_y = 0.0f;
    f32 max_x = 0.0f;
    f32 max_y = 0.0f;
};

class Quadtree2D {
public:
    static constexpr u32 kInvalidNode = 0xFFFFFFFFu;
    static constexpr u32 kMaxAllowedDepth = 16u;

    struct Node {
        f32 min_x = 0.0f;
        f32 min_y = 0.0f;
        f32 max_x = 0.0f;
        f32 max_y = 0.0f;
        u32 first_child = kInvalidNode;
        u32 depth = 0u;
        std::vector<u32> item_indices;

        [[nodiscard]] bool is_leaf() const noexcept {
            return first_child == kInvalidNode;
        }
    };

    void init(f32 min_x, f32 min_y, f32 max_x, f32 max_y, u32 max_depth = 6u, u32 leaf_cap = 8u) {
        nodes_.clear();
        items_.clear();
        overflow_.clear();

        if (!is_finite_f32(min_x) || !is_finite_f32(min_y) ||
            !is_finite_f32(max_x) || !is_finite_f32(max_y)) {
            initialized_ = false;
            return;
        }

        if (min_x > max_x) {
            std::swap(min_x, max_x);
        }
        if (min_y > max_y) {
            std::swap(min_y, max_y);
        }

        root_min_x_ = min_x;
        root_min_y_ = min_y;
        root_max_x_ = max_x;
        root_max_y_ = max_y;
        max_depth_ = (max_depth > kMaxAllowedDepth) ? kMaxAllowedDepth : max_depth;
        leaf_cap_ = (leaf_cap == 0u) ? 1u : leaf_cap;
        initialized_ = true;

        Node root{};
        root.min_x = root_min_x_;
        root.min_y = root_min_y_;
        root.max_x = root_max_x_;
        root.max_y = root_max_y_;
        root.first_child = kInvalidNode;
        root.depth = 0u;
        nodes_.push_back(std::move(root));
    }

    void clear() {
        items_.clear();
        overflow_.clear();
        nodes_.clear();
        if (initialized_) {
            Node root{};
            root.min_x = root_min_x_;
            root.min_y = root_min_y_;
            root.max_x = root_max_x_;
            root.max_y = root_max_y_;
            root.first_child = kInvalidNode;
            root.depth = 0u;
            nodes_.push_back(std::move(root));
        }
    }

    void insert(const Item2D& item) {
        if (!is_finite_f32(item.min_x) || !is_finite_f32(item.min_y) ||
            !is_finite_f32(item.max_x) || !is_finite_f32(item.max_y)) {
            return;
        }

        Item2D normalized = item;
        if (normalized.min_x > normalized.max_x) {
            std::swap(normalized.min_x, normalized.max_x);
        }
        if (normalized.min_y > normalized.max_y) {
            std::swap(normalized.min_y, normalized.max_y);
        }

        const u32 item_idx = static_cast<u32>(items_.size());
        items_.push_back(normalized);

        if (!initialized_ || nodes_.empty()) {
            overflow_.push_back(item_idx);
            return;
        }

        // Items not fully contained within root bounds go into overflow_ so queries
        // outside or straddling the root boundary remain 100% exact.
        const bool inside_root =
            normalized.min_x >= root_min_x_ && normalized.max_x <= root_max_x_ &&
            normalized.min_y >= root_min_y_ && normalized.max_y <= root_max_y_;
        if (!inside_root) {
            overflow_.push_back(item_idx);
            return;
        }

        insert_into_node(0u, item_idx);
    }

    void query_aabb(f32 min_x, f32 min_y, f32 max_x, f32 max_y, std::vector<u32>& out_ids) const {
        out_ids.clear();
        if (!is_finite_f32(min_x) || !is_finite_f32(min_y) ||
            !is_finite_f32(max_x) || !is_finite_f32(max_y)) {
            return;
        }
        if (min_x > max_x) {
            std::swap(min_x, max_x);
        }
        if (min_y > max_y) {
            std::swap(min_y, max_y);
        }

        for (const u32 item_idx : overflow_) {
            const Item2D& it = items_[item_idx];
            if (aabb_overlaps_2d(min_x, min_y, max_x, max_y, it.min_x, it.min_y, it.max_x, it.max_y)) {
                out_ids.push_back(it.id);
            }
        }

        if (!nodes_.empty() &&
            aabb_overlaps_2d(min_x, min_y, max_x, max_y,
                             nodes_[0].min_x, nodes_[0].min_y, nodes_[0].max_x, nodes_[0].max_y)) {
            // Max DFS stack entries for depth <= 16 with branching factor 4 is 1 + 3*16 = 49.
            u32 stack[128]{};
            u32 sp = 0u;
            stack[sp++] = 0u;

            while (sp > 0u) {
                const u32 node_idx = stack[--sp];
                const Node& node = nodes_[node_idx];

                if (node.is_leaf()) {
                    for (const u32 item_idx : node.item_indices) {
                        const Item2D& it = items_[item_idx];
                        if (aabb_overlaps_2d(min_x, min_y, max_x, max_y,
                                             it.min_x, it.min_y, it.max_x, it.max_y)) {
                            out_ids.push_back(it.id);
                        }
                    }
                } else {
                    for (u32 c = 0u; c < 4u; ++c) {
                        const u32 child_idx = node.first_child + c;
                        const Node& child = nodes_[child_idx];
                        if (aabb_overlaps_2d(min_x, min_y, max_x, max_y,
                                             child.min_x, child.min_y, child.max_x, child.max_y)) {
                            stack[sp++] = child_idx;
                        }
                    }
                }
            }
        }

        std::sort(out_ids.begin(), out_ids.end());
        out_ids.erase(std::unique(out_ids.begin(), out_ids.end()), out_ids.end());
    }

    void query_radius(f32 cx, f32 cy, f32 radius, std::vector<u32>& out_ids) const {
        out_ids.clear();
        if (!is_finite_f32(cx) || !is_finite_f32(cy) || !is_finite_f32(radius) || radius < 0.0f) {
            return;
        }

        for (const u32 item_idx : overflow_) {
            const Item2D& it = items_[item_idx];
            if (circle_overlaps_aabb_2d(cx, cy, radius, it.min_x, it.min_y, it.max_x, it.max_y)) {
                out_ids.push_back(it.id);
            }
        }

        if (!nodes_.empty() &&
            circle_overlaps_aabb_2d(cx, cy, radius,
                                    nodes_[0].min_x, nodes_[0].min_y, nodes_[0].max_x, nodes_[0].max_y)) {
            u32 stack[128]{};
            u32 sp = 0u;
            stack[sp++] = 0u;

            while (sp > 0u) {
                const u32 node_idx = stack[--sp];
                const Node& node = nodes_[node_idx];

                if (node.is_leaf()) {
                    for (const u32 item_idx : node.item_indices) {
                        const Item2D& it = items_[item_idx];
                        if (circle_overlaps_aabb_2d(cx, cy, radius,
                                                    it.min_x, it.min_y, it.max_x, it.max_y)) {
                            out_ids.push_back(it.id);
                        }
                    }
                } else {
                    for (u32 c = 0u; c < 4u; ++c) {
                        const u32 child_idx = node.first_child + c;
                        const Node& child = nodes_[child_idx];
                        if (circle_overlaps_aabb_2d(cx, cy, radius,
                                                    child.min_x, child.min_y, child.max_x, child.max_y)) {
                            stack[sp++] = child_idx;
                        }
                    }
                }
            }
        }

        std::sort(out_ids.begin(), out_ids.end());
        out_ids.erase(std::unique(out_ids.begin(), out_ids.end()), out_ids.end());
    }

    [[nodiscard]] usize item_count() const noexcept { return items_.size(); }
    [[nodiscard]] usize node_count() const noexcept { return nodes_.size(); }
    [[nodiscard]] u32 max_depth() const noexcept { return max_depth_; }
    [[nodiscard]] u32 leaf_cap() const noexcept { return leaf_cap_; }
    [[nodiscard]] bool empty() const noexcept { return items_.empty(); }

private:
    void insert_into_node(u32 node_idx, u32 item_idx) {
        if (nodes_[node_idx].is_leaf()) {
            nodes_[node_idx].item_indices.push_back(item_idx);
            if (nodes_[node_idx].item_indices.size() > static_cast<usize>(leaf_cap_) &&
                nodes_[node_idx].depth < max_depth_) {
                subdivide(node_idx);
            }
            return;
        }

        const u32 first_child = nodes_[node_idx].first_child;
        const Item2D& it = items_[item_idx];
        for (u32 c = 0u; c < 4u; ++c) {
            const u32 child_idx = first_child + c;
            if (aabb_overlaps_2d(it.min_x, it.min_y, it.max_x, it.max_y,
                                 nodes_[child_idx].min_x, nodes_[child_idx].min_y,
                                 nodes_[child_idx].max_x, nodes_[child_idx].max_y)) {
                insert_into_node(child_idx, item_idx);
            }
        }
    }

    void subdivide(u32 node_idx) {
        const f32 min_x = nodes_[node_idx].min_x;
        const f32 min_y = nodes_[node_idx].min_y;
        const f32 max_x = nodes_[node_idx].max_x;
        const f32 max_y = nodes_[node_idx].max_y;
        const f32 mid_x = min_x + (max_x - min_x) * 0.5f;
        const f32 mid_y = min_y + (max_y - min_y) * 0.5f;
        const u32 child_depth = nodes_[node_idx].depth + 1u;

        std::vector<u32> existing = std::move(nodes_[node_idx].item_indices);
        nodes_[node_idx].item_indices.clear();

        const u32 first_child = static_cast<u32>(nodes_.size());
        nodes_[node_idx].first_child = first_child;

        nodes_.resize(static_cast<usize>(first_child) + 4u);
        nodes_[first_child + 0u] = Node{min_x, min_y, mid_x, mid_y, kInvalidNode, child_depth, {}};
        nodes_[first_child + 1u] = Node{mid_x, min_y, max_x, mid_y, kInvalidNode, child_depth, {}};
        nodes_[first_child + 2u] = Node{min_x, mid_y, mid_x, max_y, kInvalidNode, child_depth, {}};
        nodes_[first_child + 3u] = Node{mid_x, mid_y, max_x, max_y, kInvalidNode, child_depth, {}};

        for (const u32 item_idx : existing) {
            const Item2D& it = items_[item_idx];
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 child_idx = first_child + c;
                if (aabb_overlaps_2d(it.min_x, it.min_y, it.max_x, it.max_y,
                                     nodes_[child_idx].min_x, nodes_[child_idx].min_y,
                                     nodes_[child_idx].max_x, nodes_[child_idx].max_y)) {
                    insert_into_node(child_idx, item_idx);
                }
            }
        }
    }

    f32 root_min_x_ = 0.0f;
    f32 root_min_y_ = 0.0f;
    f32 root_max_x_ = 0.0f;
    f32 root_max_y_ = 0.0f;
    u32 max_depth_ = 6u;
    u32 leaf_cap_ = 8u;
    bool initialized_ = false;

    std::vector<Node> nodes_;
    std::vector<Item2D> items_;
    std::vector<u32> overflow_;
};

// ============================================================================
// 3D AABB & Flat Deterministic BVH
// ============================================================================

struct Aabb3D {
    gpu::Vec3 min_p{};
    gpu::Vec3 max_p{};

    static constexpr Aabb3D empty() noexcept {
        constexpr f32 kInf = std::numeric_limits<f32>::infinity();
        return Aabb3D{{kInf, kInf, kInf}, {-kInf, -kInf, -kInf}};
    }

    [[nodiscard]] bool is_finite() const noexcept {
        return is_finite_vec3(min_p) && is_finite_vec3(max_p);
    }

    [[nodiscard]] Aabb3D normalized() const noexcept {
        Aabb3D out = *this;
        if (out.min_p.x > out.max_p.x) {
            std::swap(out.min_p.x, out.max_p.x);
        }
        if (out.min_p.y > out.max_p.y) {
            std::swap(out.min_p.y, out.max_p.y);
        }
        if (out.min_p.z > out.max_p.z) {
            std::swap(out.min_p.z, out.max_p.z);
        }
        return out;
    }

    void expand(gpu::Vec3 p) noexcept {
        if (p.x < min_p.x) min_p.x = p.x;
        if (p.y < min_p.y) min_p.y = p.y;
        if (p.z < min_p.z) min_p.z = p.z;
        if (p.x > max_p.x) max_p.x = p.x;
        if (p.y > max_p.y) max_p.y = p.y;
        if (p.z > max_p.z) max_p.z = p.z;
    }

    void expand(const Aabb3D& other) noexcept {
        expand(other.min_p);
        expand(other.max_p);
    }

    [[nodiscard]] gpu::Vec3 centroid() const noexcept {
        return {
            min_p.x + (max_p.x - min_p.x) * 0.5f,
            min_p.y + (max_p.y - min_p.y) * 0.5f,
            min_p.z + (max_p.z - min_p.z) * 0.5f,
        };
    }

    [[nodiscard]] gpu::Vec3 extent() const noexcept {
        return {
            max_p.x - min_p.x,
            max_p.y - min_p.y,
            max_p.z - min_p.z,
        };
    }

    [[nodiscard]] bool overlaps(const Aabb3D& other) const noexcept {
        return (min_p.x <= other.max_p.x && max_p.x >= other.min_p.x) &&
               (min_p.y <= other.max_p.y && max_p.y >= other.min_p.y) &&
               (min_p.z <= other.max_p.z && max_p.z >= other.min_p.z);
    }
};

struct Item3D {
    u32 id = 0u;
    Aabb3D bounds{};
};

// Slab ray-AABB intersection for ray P(t) = origin + t * dir, t in [0, max_dist].
// Guards against NaN/Inf inputs and zero direction components without producing NaNs.
inline bool ray_intersects_aabb3d(
    gpu::Vec3 origin,
    gpu::Vec3 dir,
    f32 max_dist,
    const Aabb3D& box,
    f32* out_t_near = nullptr) noexcept {
    if (!is_finite_vec3(origin) || !is_finite_vec3(dir) ||
        !is_finite_f32(max_dist) || max_dist < 0.0f || !box.is_finite()) {
        return false;
    }

    const f32 dir_len_sq = dir.x * dir.x + dir.y * dir.y + dir.z * dir.z;
    if (!is_finite_f32(dir_len_sq) || dir_len_sq <= 1e-24f) {
        return false;
    }

    f32 tmin = 0.0f;
    f32 tmax = max_dist;

    const f32 o[3] = {origin.x, origin.y, origin.z};
    const f32 d[3] = {dir.x, dir.y, dir.z};
    const f32 bmin[3] = {box.min_p.x, box.min_p.y, box.min_p.z};
    const f32 bmax[3] = {box.max_p.x, box.max_p.y, box.max_p.z};

    for (u32 axis = 0u; axis < 3u; ++axis) {
        if (std::fabs(d[axis]) <= 1e-12f) {
            if (o[axis] < bmin[axis] || o[axis] > bmax[axis]) {
                return false;
            }
        } else {
            const f32 inv_d = 1.0f / d[axis];
            f32 t0 = (bmin[axis] - o[axis]) * inv_d;
            f32 t1 = (bmax[axis] - o[axis]) * inv_d;
            if (t0 > t1) {
                std::swap(t0, t1);
            }
            if (t0 > tmin) {
                tmin = t0;
            }
            if (t1 < tmax) {
                tmax = t1;
            }
            if (tmin > tmax) {
                return false;
            }
        }
    }

    if (out_t_near != nullptr) {
        *out_t_near = tmin;
    }
    return true;
}

class Bvh3D {
public:
    static constexpr u32 kMaxLeafItems = 4u;

    struct Node {
        Aabb3D bounds{};
        u32 first_or_right = 0u; // Leaf: first index in items_. Internal: right child index (left is node_idx + 1).
        u32 count = 0u;          // > 0 means leaf node.

        [[nodiscard]] bool is_leaf() const noexcept {
            return count > 0u;
        }
    };

    void clear() noexcept {
        nodes_.clear();
        items_.clear();
    }

    void build(std::span<const Item3D> items) {
        nodes_.clear();
        items_.clear();

        items_.reserve(items.size());
        for (const Item3D& item : items) {
            if (!item.bounds.is_finite()) {
                continue;
            }
            Item3D copy = item;
            copy.bounds = item.bounds.normalized();
            items_.push_back(copy);
        }

        if (items_.empty()) {
            return;
        }

        nodes_.reserve(items_.size() * 2u);
        (void)build_node(0u, static_cast<u32>(items_.size()));
    }

    void query_aabb(const Aabb3D& box, std::vector<u32>& out_ids) const {
        out_ids.clear();
        if (nodes_.empty() || !box.is_finite()) {
            return;
        }

        const Aabb3D q = box.normalized();
        if (!nodes_[0].bounds.overlaps(q)) {
            return;
        }

        u32 stack[128]{};
        u32 sp = 0u;
        stack[sp++] = 0u;

        while (sp > 0u) {
            const u32 node_idx = stack[--sp];
            const Node& node = nodes_[node_idx];

            if (node.is_leaf()) {
                const u32 end = node.first_or_right + node.count;
                for (u32 i = node.first_or_right; i < end; ++i) {
                    if (items_[i].bounds.overlaps(q)) {
                        out_ids.push_back(items_[i].id);
                    }
                }
            } else {
                const u32 left_idx = node_idx + 1u;
                const u32 right_idx = node.first_or_right;
                if (nodes_[right_idx].bounds.overlaps(q)) {
                    stack[sp++] = right_idx;
                }
                if (nodes_[left_idx].bounds.overlaps(q)) {
                    stack[sp++] = left_idx;
                }
            }
        }

        std::sort(out_ids.begin(), out_ids.end());
    }

    void raycast(gpu::Vec3 origin, gpu::Vec3 dir, f32 max_dist, std::vector<u32>& out_ids) const {
        out_ids.clear();
        if (nodes_.empty()) {
            return;
        }
        if (!is_finite_vec3(origin) || !is_finite_vec3(dir) ||
            !is_finite_f32(max_dist) || max_dist < 0.0f) {
            return;
        }
        const f32 dir_len_sq = dir.x * dir.x + dir.y * dir.y + dir.z * dir.z;
        if (!is_finite_f32(dir_len_sq) || dir_len_sq <= 1e-24f) {
            return;
        }

        if (!ray_intersects_aabb3d(origin, dir, max_dist, nodes_[0].bounds)) {
            return;
        }

        u32 stack[128]{};
        u32 sp = 0u;
        stack[sp++] = 0u;

        while (sp > 0u) {
            const u32 node_idx = stack[--sp];
            const Node& node = nodes_[node_idx];

            if (node.is_leaf()) {
                const u32 end = node.first_or_right + node.count;
                for (u32 i = node.first_or_right; i < end; ++i) {
                    if (ray_intersects_aabb3d(origin, dir, max_dist, items_[i].bounds)) {
                        out_ids.push_back(items_[i].id);
                    }
                }
            } else {
                const u32 left_idx = node_idx + 1u;
                const u32 right_idx = node.first_or_right;
                if (ray_intersects_aabb3d(origin, dir, max_dist, nodes_[right_idx].bounds)) {
                    stack[sp++] = right_idx;
                }
                if (ray_intersects_aabb3d(origin, dir, max_dist, nodes_[left_idx].bounds)) {
                    stack[sp++] = left_idx;
                }
            }
        }

        std::sort(out_ids.begin(), out_ids.end());
    }

    [[nodiscard]] usize item_count() const noexcept { return items_.size(); }
    [[nodiscard]] usize node_count() const noexcept { return nodes_.size(); }
    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

    [[nodiscard]] Aabb3D root_bounds() const noexcept {
        return nodes_.empty() ? Aabb3D::empty() : nodes_[0].bounds;
    }

private:
    static f32 axis_centroid(const Aabb3D& b, u32 axis) noexcept {
        if (axis == 0u) {
            return b.min_p.x + (b.max_p.x - b.min_p.x) * 0.5f;
        }
        if (axis == 1u) {
            return b.min_p.y + (b.max_p.y - b.min_p.y) * 0.5f;
        }
        return b.min_p.z + (b.max_p.z - b.min_p.z) * 0.5f;
    }

    u32 build_node(u32 start, u32 end) {
        Aabb3D bounds = Aabb3D::empty();
        Aabb3D centroid_bounds = Aabb3D::empty();

        for (u32 i = start; i < end; ++i) {
            bounds.expand(items_[i].bounds);
            centroid_bounds.expand(items_[i].bounds.centroid());
        }

        const u32 node_idx = static_cast<u32>(nodes_.size());
        nodes_.emplace_back();

        const u32 count = end - start;
        if (count <= kMaxLeafItems) {
            nodes_[node_idx].bounds = bounds;
            nodes_[node_idx].first_or_right = start;
            nodes_[node_idx].count = count;
            return node_idx;
        }

        const gpu::Vec3 ext = centroid_bounds.extent();
        u32 axis = 0u;
        if (ext.y > ext.x && ext.y >= ext.z) {
            axis = 1u;
        } else if (ext.z > ext.x && ext.z > ext.y) {
            axis = 2u;
        }

        const u32 mid = start + (count / 2u);
        auto begin_it = items_.begin() + static_cast<isize>(start);
        auto mid_it = items_.begin() + static_cast<isize>(mid);
        auto end_it = items_.begin() + static_cast<isize>(end);

        std::nth_element(begin_it, mid_it, end_it, [axis](const Item3D& a, const Item3D& b) noexcept {
            const f32 ca = axis_centroid(a.bounds, axis);
            const f32 cb = axis_centroid(b.bounds, axis);
            if (ca != cb) {
                return ca < cb;
            }
            if (a.id != b.id) {
                return a.id < b.id;
            }
            if (a.bounds.min_p.x != b.bounds.min_p.x) return a.bounds.min_p.x < b.bounds.min_p.x;
            if (a.bounds.min_p.y != b.bounds.min_p.y) return a.bounds.min_p.y < b.bounds.min_p.y;
            if (a.bounds.min_p.z != b.bounds.min_p.z) return a.bounds.min_p.z < b.bounds.min_p.z;
            if (a.bounds.max_p.x != b.bounds.max_p.x) return a.bounds.max_p.x < b.bounds.max_p.x;
            if (a.bounds.max_p.y != b.bounds.max_p.y) return a.bounds.max_p.y < b.bounds.max_p.y;
            return a.bounds.max_p.z < b.bounds.max_p.z;
        });

        // Pre-order layout: left child is guaranteed to be at node_idx + 1.
        (void)build_node(start, mid);
        const u32 right_idx = build_node(mid, end);

        nodes_[node_idx].bounds = bounds;
        nodes_[node_idx].first_or_right = right_idx;
        nodes_[node_idx].count = 0u;
        return node_idx;
    }

    std::vector<Node> nodes_;
    std::vector<Item3D> items_;
};

}  // namespace geai::spatial
