#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace geai::nav3d {

// ============================================================================
// 3D Vector (Deterministic, Trivially Copyable)
// ============================================================================

struct Vec3 {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(f32 x_, f32 y_, f32 z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator+(Vec3 rhs) const noexcept { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
    constexpr Vec3 operator-(Vec3 rhs) const noexcept { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(f32 s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(f32 s) const noexcept { return {x / s, y / s, z / s}; }

    constexpr Vec3& operator+=(Vec3 rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }
    constexpr Vec3& operator-=(Vec3 rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        z -= rhs.z;
        return *this;
    }
    constexpr Vec3& operator*=(f32 s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    constexpr Vec3& operator/=(f32 s) noexcept {
        x /= s;
        y /= s;
        z /= s;
        return *this;
    }

    constexpr bool operator==(Vec3 rhs) const noexcept {
        return x == rhs.x && y == rhs.y && z == rhs.z;
    }
    constexpr bool operator!=(Vec3 rhs) const noexcept { return !(*this == rhs); }

    constexpr f32 dot(Vec3 rhs) const noexcept { return x * rhs.x + y * rhs.y + z * rhs.z; }

    constexpr Vec3 cross(Vec3 rhs) const noexcept {
        return {
            y * rhs.z - z * rhs.y,
            z * rhs.x - x * rhs.z,
            x * rhs.y - y * rhs.x,
        };
    }

    constexpr f32 length_sq() const noexcept { return x * x + y * y + z * z; }
    f32 length() const noexcept { return std::sqrt(length_sq()); }

    constexpr f32 length_xz_sq() const noexcept { return x * x + z * z; }
    f32 length_xz() const noexcept { return std::sqrt(length_xz_sq()); }

    Vec3 normalized() const noexcept {
        const f32 len_sq = length_sq();
        if (len_sq <= 1e-12f) {
            return {0.0f, 0.0f, 0.0f};
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        return {x * inv_len, y * inv_len, z * inv_len};
    }

    static constexpr Vec3 min(Vec3 a, Vec3 b) noexcept {
        return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
    }

    static constexpr Vec3 max(Vec3 a, Vec3 b) noexcept {
        return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
    }

    static constexpr f32 dist_sq(Vec3 a, Vec3 b) noexcept { return (b - a).length_sq(); }
    static f32 dist(Vec3 a, Vec3 b) noexcept { return (b - a).length(); }

    static constexpr Vec3 lerp(Vec3 a, Vec3 b, f32 t) noexcept {
        return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
    }
};

constexpr Vec3 operator*(f32 s, Vec3 v) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

static_assert(std::is_trivially_copyable_v<Vec3>, "Vec3 must be trivially copyable");
static_assert(sizeof(Vec3) == 12, "Vec3 must be 12 bytes");

// ============================================================================
// Navigation Polygon & 3D NavMesh
// ============================================================================

struct NavPoly {
    u32 id = 0u;
    std::vector<Vec3> verts;
    std::vector<i32> neighbors;
    Vec3 center{};
    f32 cost_mult = 1.0f;
    u16 area_flags = 1u;
};

namespace detail {

inline bool points_close(Vec3 a, Vec3 b, f32 eps_sq) noexcept {
    return Vec3::dist_sq(a, b) <= eps_sq;
}

inline bool points_close_xz(Vec3 a, Vec3 b, f32 eps_sq = 1e-8f) noexcept {
    const f32 dx = b.x - a.x;
    const f32 dz = b.z - a.z;
    return (dx * dx + dz * dz) <= eps_sq;
}

// Signed double area of triangle (a, b, c) projected onto the XZ plane.
// For top-down (+X right, +Z forward): positive means c is to the left of a->b.
inline f32 tri_area_2_xz(Vec3 a, Vec3 b, Vec3 c) noexcept {
    const f32 ax = b.x - a.x;
    const f32 az = b.z - a.z;
    const f32 bx = c.x - a.x;
    const f32 bz = c.z - a.z;
    return bx * az - ax * bz;
}

inline bool point_in_poly_xz(const NavPoly& poly, Vec3 p) noexcept {
    if (!std::isfinite(p.x) || !std::isfinite(p.z)) {
        return false;
    }
    const usize n = poly.verts.size();
    if (n < 3u) {
        return false;
    }
    constexpr f32 kEps = 1e-5f;
    bool has_pos = false;
    bool has_neg = false;
    for (usize i = 0; i < n; ++i) {
        const Vec3& a = poly.verts[i];
        const Vec3& b = poly.verts[(i + 1u) % n];
        if (!std::isfinite(a.x) || !std::isfinite(a.z) || !std::isfinite(b.x) || !std::isfinite(b.z)) {
            return false;
        }
        const f32 area = tri_area_2_xz(a, b, p);
        if (!std::isfinite(area)) {
            return false;
        }
        if (area > kEps) {
            has_pos = true;
        } else if (area < -kEps) {
            has_neg = true;
        }
        if (has_pos && has_neg) {
            return false;
        }
    }
    return has_pos || has_neg;
}

inline Vec3 closest_point_on_segment(Vec3 p, Vec3 a, Vec3 b) noexcept {
    const Vec3 ab = b - a;
    const f32 len_sq = ab.length_sq();
    if (len_sq <= 1e-12f) {
        return a;
    }
    const f32 t = std::clamp((p - a).dot(ab) / len_sq, 0.0f, 1.0f);
    return a + ab * t;
}

inline f32 dist_sq_to_poly_boundary(const NavPoly& poly, Vec3 p) noexcept {
    const usize n = poly.verts.size();
    if (n == 0u) {
        return std::numeric_limits<f32>::max();
    }
    if (n == 1u) {
        return Vec3::dist_sq(p, poly.verts[0]);
    }
    f32 best = std::numeric_limits<f32>::max();
    for (usize i = 0; i < n; ++i) {
        const Vec3 c = closest_point_on_segment(p, poly.verts[i], poly.verts[(i + 1u) % n]);
        const f32 d2 = Vec3::dist_sq(p, c);
        if (d2 < best) {
            best = d2;
        }
    }
    return best;
}

struct Portal {
    Vec3 left{};
    Vec3 right{};
};

inline void funnel_string_pull(const std::vector<Portal>& portals, std::vector<Vec3>& out_waypoints) {
    out_waypoints.clear();
    if (portals.empty()) {
        return;
    }

    Vec3 portal_apex = portals[0].left;
    Vec3 portal_left = portals[0].left;
    Vec3 portal_right = portals[0].right;
    usize apex_index = 0u;
    usize left_index = 0u;
    usize right_index = 0u;

    out_waypoints.push_back(portal_apex);

    for (usize i = 1u; i < portals.size(); ++i) {
        const Vec3 left = portals[i].left;
        const Vec3 right = portals[i].right;

        // Tighten right edge.
        if (tri_area_2_xz(portal_apex, portal_right, right) <= 0.0f) {
            if (points_close_xz(portal_apex, portal_right) ||
                tri_area_2_xz(portal_apex, portal_left, right) > 0.0f) {
                portal_right = right;
                right_index = i;
            } else {
                // Right crossed over left: emit left as new apex.
                if (!points_close_xz(out_waypoints.back(), portal_left)) {
                    out_waypoints.push_back(portal_left);
                }
                portal_apex = portal_left;
                apex_index = left_index;
                portal_left = portal_apex;
                portal_right = portal_apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index;
                continue;
            }
        }

        // Tighten left edge.
        if (tri_area_2_xz(portal_apex, portal_left, left) >= 0.0f) {
            if (points_close_xz(portal_apex, portal_left) ||
                tri_area_2_xz(portal_apex, portal_right, left) < 0.0f) {
                portal_left = left;
                left_index = i;
            } else {
                // Left crossed over right: emit right as new apex.
                if (!points_close_xz(out_waypoints.back(), portal_right)) {
                    out_waypoints.push_back(portal_right);
                }
                portal_apex = portal_right;
                apex_index = right_index;
                portal_left = portal_apex;
                portal_right = portal_apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index;
                continue;
            }
        }
    }

    const Vec3 goal = portals.back().left;
    if (!points_close_xz(out_waypoints.back(), goal) ||
        std::fabs(out_waypoints.back().y - goal.y) > 1e-4f) {
        out_waypoints.push_back(goal);
    }
}

}  // namespace detail

class NavMesh3D {
public:
    u32 add_polygon(std::vector<Vec3> verts, u16 area_flags = 1u, f32 cost_mult = 1.0f) {
        NavPoly poly{};
        poly.id = static_cast<u32>(polys_.size());
        poly.area_flags = area_flags;
        poly.cost_mult = (std::isfinite(cost_mult) && cost_mult > 0.0f) ? cost_mult : 1.0f;

        Vec3 sum{};
        for (const Vec3& v : verts) {
            sum += v;
        }
        if (!verts.empty()) {
            poly.center = sum / static_cast<f32>(verts.size());
        }

        poly.neighbors.assign(verts.size(), -1);
        poly.verts = std::move(verts);
        polys_.push_back(std::move(poly));
        return polys_.back().id;
    }

    void clear() noexcept { polys_.clear(); }

    usize poly_count() const noexcept { return polys_.size(); }

    const NavPoly& poly(u32 id) const { return polys_[id]; }

    const std::vector<NavPoly>& polys() const noexcept { return polys_; }

    void build_adjacency(f32 weld_eps = 0.01f) {
        const f32 eps_sq = weld_eps * weld_eps;
        for (NavPoly& p : polys_) {
            p.neighbors.assign(p.verts.size(), -1);
        }

        const usize count = polys_.size();
        for (usize a = 0; a < count; ++a) {
            NavPoly& pa = polys_[a];
            const usize na = pa.verts.size();
            if (na < 2u) {
                continue;
            }
            for (usize ea = 0; ea < na; ++ea) {
                if (pa.neighbors[ea] != -1) {
                    continue;
                }
                const Vec3 a0 = pa.verts[ea];
                const Vec3 a1 = pa.verts[(ea + 1u) % na];

                for (usize b = a + 1u; b < count; ++b) {
                    NavPoly& pb = polys_[b];
                    const usize nb = pb.verts.size();
                    if (nb < 2u) {
                        continue;
                    }
                    bool linked = false;
                    for (usize eb = 0; eb < nb; ++eb) {
                        if (pb.neighbors[eb] != -1) {
                            continue;
                        }
                        const Vec3 b0 = pb.verts[eb];
                        const Vec3 b1 = pb.verts[(eb + 1u) % nb];
                        const bool same_dir =
                            detail::points_close(a0, b0, eps_sq) && detail::points_close(a1, b1, eps_sq);
                        const bool opp_dir =
                            detail::points_close(a0, b1, eps_sq) && detail::points_close(a1, b0, eps_sq);
                        if (same_dir || opp_dir) {
                            pa.neighbors[ea] = static_cast<i32>(pb.id);
                            pb.neighbors[eb] = static_cast<i32>(pa.id);
                            linked = true;
                            break;
                        }
                    }
                    if (linked) {
                        break;
                    }
                }
            }
        }
    }

    i32 find_nearest_poly(Vec3 pos, u16 area_mask = 0xFFFFu) const noexcept {
        i32 best_inside = -1;
        f32 best_inside_dy = std::numeric_limits<f32>::max();

        i32 best_outside = -1;
        f32 best_outside_d2 = std::numeric_limits<f32>::max();

        for (const NavPoly& p : polys_) {
            if ((p.area_flags & area_mask) == 0u || p.verts.size() < 3u) {
                continue;
            }
            if (detail::point_in_poly_xz(p, pos)) {
                const f32 dy = std::fabs(pos.y - p.center.y);
                if (dy < best_inside_dy) {
                    best_inside_dy = dy;
                    best_inside = static_cast<i32>(p.id);
                }
            } else {
                const f32 d2 = detail::dist_sq_to_poly_boundary(p, pos);
                if (d2 < best_outside_d2) {
                    best_outside_d2 = d2;
                    best_outside = static_cast<i32>(p.id);
                }
            }
        }
        return (best_inside != -1) ? best_inside : best_outside;
    }

    bool find_poly_corridor(Vec3 start,
                            Vec3 goal,
                            std::vector<u32>& out_poly_ids,
                            u16 area_mask = 0xFFFFu) const {
        out_poly_ids.clear();
        const i32 start_id = find_nearest_poly(start, area_mask);
        const i32 goal_id = find_nearest_poly(goal, area_mask);
        if (start_id < 0 || goal_id < 0) {
            return false;
        }
        if (start_id == goal_id) {
            out_poly_ids.push_back(static_cast<u32>(start_id));
            return true;
        }

        const usize count = polys_.size();
        constexpr f32 kInf = std::numeric_limits<f32>::max();
        std::vector<f32> g_score(count, kInf);
        std::vector<i32> came_from(count, -1);
        std::vector<u8> closed(count, 0u);

        struct Node {
            f32 f = 0.0f;
            f32 g = 0.0f;
            u32 id = 0u;
        };
        struct NodeGreater {
            bool operator()(const Node& a, const Node& b) const noexcept {
                if (a.f != b.f) {
                    return a.f > b.f;
                }
                if (a.g != b.g) {
                    return a.g > b.g;
                }
                return a.id > b.id;
            }
        };

        f32 min_cost_mult = std::numeric_limits<f32>::max();
        for (const NavPoly& p : polys_) {
            if ((p.area_flags & area_mask) != 0u) {
                const f32 cm = (std::isfinite(p.cost_mult) && p.cost_mult > 0.0f) ? std::max(0.001f, p.cost_mult) : 1.0f;
                if (cm < min_cost_mult) {
                    min_cost_mult = cm;
                }
            }
        }
        if (!std::isfinite(min_cost_mult)) {
            min_cost_mult = 1.0f;
        }

        std::priority_queue<Node, std::vector<Node>, NodeGreater> open;
        const u32 s_uid = static_cast<u32>(start_id);
        const u32 g_uid = static_cast<u32>(goal_id);
        const Vec3 goal_center = polys_[g_uid].center;

        g_score[s_uid] = 0.0f;
        open.push(Node{Vec3::dist(polys_[s_uid].center, goal_center) * min_cost_mult, 0.0f, s_uid});

        bool found = false;
        while (!open.empty()) {
            const Node cur = open.top();
            open.pop();

            if (closed[cur.id] != 0u) {
                continue;
            }
            if (cur.id == g_uid) {
                found = true;
                break;
            }
            closed[cur.id] = 1u;

            const NavPoly& poly_cur = polys_[cur.id];
            for (const i32 nb_i32 : poly_cur.neighbors) {
                if (nb_i32 < 0) {
                    continue;
                }
                const u32 nb_id = static_cast<u32>(nb_i32);
                if (closed[nb_id] != 0u) {
                    continue;
                }
                const NavPoly& poly_nb = polys_[nb_id];
                if ((poly_nb.area_flags & area_mask) == 0u) {
                    continue;
                }

                const f32 step_cost =
                    Vec3::dist(poly_cur.center, poly_nb.center) * std::max(0.001f, poly_nb.cost_mult);
                const f32 tentative_g = g_score[cur.id] + step_cost;
                if (tentative_g < g_score[nb_id]) {
                    came_from[nb_id] = static_cast<i32>(cur.id);
                    g_score[nb_id] = tentative_g;
                    const f32 h = Vec3::dist(poly_nb.center, goal_center) * min_cost_mult;
                    open.push(Node{tentative_g + h, tentative_g, nb_id});
                }
            }
        }

        if (!found) {
            return false;
        }

        u32 trace = g_uid;
        for (;;) {
            out_poly_ids.push_back(trace);
            if (trace == s_uid) {
                break;
            }
            trace = static_cast<u32>(came_from[trace]);
        }
        std::reverse(out_poly_ids.begin(), out_poly_ids.end());
        return true;
    }

    bool find_path(Vec3 start,
                   Vec3 goal,
                   std::vector<Vec3>& out_waypoints,
                   u16 area_mask = 0xFFFFu) const {
        out_waypoints.clear();
        std::vector<u32> corridor;
        if (!find_poly_corridor(start, goal, corridor, area_mask)) {
            return false;
        }
        if (corridor.size() == 1u) {
            out_waypoints.push_back(start);
            if (!detail::points_close_xz(start, goal) || std::fabs(start.y - goal.y) > 1e-4f) {
                out_waypoints.push_back(goal);
            }
            return true;
        }

        std::vector<detail::Portal> portals;
        portals.reserve(corridor.size() + 1u);
        portals.push_back(detail::Portal{start, start});

        for (usize i = 0; i + 1u < corridor.size(); ++i) {
            const NavPoly& pa = polys_[corridor[i]];
            const u32 nb_id = corridor[i + 1u];
            const NavPoly& pb = polys_[nb_id];
            const usize na = pa.verts.size();

            bool found_edge = false;
            for (usize ea = 0; ea < na; ++ea) {
                if (pa.neighbors[ea] == static_cast<i32>(nb_id)) {
                    const Vec3 v0 = pa.verts[ea];
                    const Vec3 v1 = pa.verts[(ea + 1u) % na];
                    // Orient portal edge so tri_area_2_xz(pa.center, left, right) >= 0.
                    if (detail::tri_area_2_xz(pa.center, v0, v1) >= 0.0f) {
                        portals.push_back(detail::Portal{v0, v1});
                    } else {
                        portals.push_back(detail::Portal{v1, v0});
                    }
                    found_edge = true;
                    break;
                }
            }
            if (!found_edge) {
                const Vec3 mid = Vec3::lerp(pa.center, pb.center, 0.5f);
                portals.push_back(detail::Portal{mid, mid});
            }
        }

        portals.push_back(detail::Portal{goal, goal});
        detail::funnel_string_pull(portals, out_waypoints);
        return !out_waypoints.empty();
    }

private:
    std::vector<NavPoly> polys_;
};

// ============================================================================
// Reciprocal Velocity Obstacles (RVO) Crowd Avoidance
// ============================================================================

struct CrowdAgent {
    u32 id = 0u;
    Vec3 pos{};
    Vec3 vel{};
    Vec3 pref_vel{};
    f32 radius = 0.5f;
    f32 max_speed = 5.0f;
};

namespace detail {

inline Vec3 clamp_xz_speed(Vec3 v, f32 max_speed) noexcept {
    const f32 len_sq = v.length_xz_sq();
    if (len_sq > max_speed * max_speed && len_sq > 1e-12f) {
        const f32 scale = max_speed / std::sqrt(len_sq);
        v.x *= scale;
        v.z *= scale;
    }
    return v;
}

inline f32 time_to_collision_xz(Vec3 rel_pos, Vec3 rel_vel, f32 combined_radius, f32 time_horizon) noexcept {
    const f32 c = rel_pos.x * rel_pos.x + rel_pos.z * rel_pos.z - combined_radius * combined_radius;
    if (c <= 0.0f) {
        return 0.0f;
    }
    const f32 a = rel_vel.x * rel_vel.x + rel_vel.z * rel_vel.z;
    if (a <= 1e-8f) {
        return time_horizon + 1.0f;
    }
    const f32 b = rel_pos.x * rel_vel.x + rel_pos.z * rel_vel.z;
    if (b <= 0.0f) {
        return time_horizon + 1.0f;
    }
    const f32 disc = b * b - a * c;
    if (disc < 0.0f) {
        return time_horizon + 1.0f;
    }
    const f32 t = (b - std::sqrt(disc)) / a;
    if (t < 0.0f) {
        return time_horizon + 1.0f;
    }
    return t;
}

}  // namespace detail

inline void step_rvo_crowd(std::vector<CrowdAgent>& agents,
                           f32 dt,
                           f32 neighbor_dist = 4.0f,
                           f32 time_horizon = 1.5f) {
    if (agents.empty() || !std::isfinite(dt) || dt <= 0.0f) {
        return;
    }

    constexpr f32 kTwoPi = 6.28318530717958647692f;
    constexpr usize kAngleSamples = 24u;
    constexpr usize kSpeedRings = 4u;

    const usize n = agents.size();
    const f32 neighbor_dist_sq = neighbor_dist * neighbor_dist;
    const f32 horizon = std::max(0.1f, time_horizon);

    std::vector<Vec3> next_vels(n);
    std::vector<usize> neighbors;
    neighbors.reserve(n);

    for (usize i = 0; i < n; ++i) {
        const CrowdAgent& self = agents[i];
        const f32 max_spd = std::max(0.0f, self.max_speed);
        const Vec3 pref = detail::clamp_xz_speed(self.pref_vel, max_spd);

        neighbors.clear();
        for (usize j = 0; j < n; ++j) {
            if (j == i) {
                continue;
            }
            const f32 dx = agents[j].pos.x - self.pos.x;
            const f32 dz = agents[j].pos.z - self.pos.z;
            if (dx * dx + dz * dz <= neighbor_dist_sq) {
                neighbors.push_back(j);
            }
        }

        if (neighbors.empty() || max_spd <= 1e-6f) {
            next_vels[i] = pref;
            continue;
        }

        auto evaluate_candidate = [&](Vec3 cand) noexcept -> f32 {
            const f32 dvx = cand.x - pref.x;
            const f32 dvz = cand.z - pref.z;
            const f32 pref_cost = std::sqrt(dvx * dvx + dvz * dvz);

            f32 min_ttc = horizon + 1.0f;
            f32 overlap_penalty = 0.0f;
            f32 side_bias = 0.0f;

            for (const usize j : neighbors) {
                const CrowdAgent& other = agents[j];
                const Vec3 rel_pos = other.pos - self.pos;
                const f32 combined_r = self.radius + other.radius + 0.05f;
                const f32 d2 = rel_pos.length_xz_sq();

                // Reciprocal velocity obstacle apex: blend of self and neighbor velocity.
                const Vec3 rvo_apex = (self.vel + other.vel) * 0.5f;
                const Vec3 rel_vel = (cand - rvo_apex) * 2.0f;

                if (d2 < combined_r * combined_r) {
                    const f32 d = std::sqrt(std::max(d2, 1e-8f));
                    const f32 sep_nx = -rel_pos.x / d;
                    const f32 sep_nz = -rel_pos.z / d;
                    const f32 toward = -(cand.x * sep_nx + cand.z * sep_nz);
                    overlap_penalty += (combined_r - d) * 16.0f + std::max(0.0f, toward) * 4.0f;
                    min_ttc = 0.0f;
                    continue;
                }

                const f32 ttc = detail::time_to_collision_xz(rel_pos, rel_vel, combined_r, horizon);
                if (ttc < min_ttc) {
                    min_ttc = ttc;
                }

                // Deterministic right-hand passing rule breaks exact head-on deadlocks.
                const f32 cross_xz = rel_pos.x * rel_vel.z - rel_pos.z * rel_vel.x;
                if (ttc <= horizon) {
                    side_bias += (cross_xz >= 0.0f) ? 0.04f : -0.04f;
                }
            }

            const f32 agg_weight = 2.5f * std::max(1.0f, max_spd);
            const f32 col_cost = (min_ttc <= horizon) ? (agg_weight / (min_ttc + 0.08f)) : 0.0f;
            return pref_cost + col_cost + overlap_penalty + side_bias;
        };

        Vec3 best_vel = pref;
        f32 best_cost = evaluate_candidate(pref);

        auto try_candidate = [&](Vec3 cand) noexcept {
            cand = detail::clamp_xz_speed(cand, max_spd);
            cand.y = pref.y;
            const f32 cost = evaluate_candidate(cand);
            if (cost < best_cost) {
                best_cost = cost;
                best_vel = cand;
            }
        };

        try_candidate(Vec3{0.0f, pref.y, 0.0f});

        // Right-hand deflection of preferred velocity for crisp two-agent swaps.
        const f32 pref_len = pref.length_xz();
        if (pref_len > 1e-4f) {
            const f32 perp_x = -pref.z / pref_len;
            const f32 perp_z = pref.x / pref_len;
            try_candidate(Vec3{pref.x + perp_x * max_spd * 0.5f, pref.y, pref.z + perp_z * max_spd * 0.5f});
            try_candidate(Vec3{pref.x - perp_x * max_spd * 0.5f, pref.y, pref.z - perp_z * max_spd * 0.5f});
        }

        for (usize ring = 1u; ring <= kSpeedRings; ++ring) {
            const f32 spd = max_spd * (static_cast<f32>(ring) / static_cast<f32>(kSpeedRings));
            for (usize a = 0u; a < kAngleSamples; ++a) {
                const f32 angle = (static_cast<f32>(a) / static_cast<f32>(kAngleSamples)) * kTwoPi;
                try_candidate(Vec3{std::cos(angle) * spd, pref.y, std::sin(angle) * spd});
            }
        }

        next_vels[i] = best_vel;
    }

    for (usize i = 0; i < n; ++i) {
        agents[i].vel = next_vels[i];
        agents[i].pos += next_vels[i] * dt;
    }

    // Deterministic positional depenetration safeguard.
    for (usize i = 0; i < n; ++i) {
        for (usize j = i + 1u; j < n; ++j) {
            const f32 dx = agents[j].pos.x - agents[i].pos.x;
            const f32 dz = agents[j].pos.z - agents[i].pos.z;
            const f32 min_d = agents[i].radius + agents[j].radius;
            const f32 d2 = dx * dx + dz * dz;
            if (d2 < min_d * min_d) {
                const f32 d = std::sqrt(d2);
                f32 nx = 1.0f;
                f32 nz = 0.0f;
                if (d > 1e-6f) {
                    nx = dx / d;
                    nz = dz / d;
                }
                const f32 push = (min_d - d) * 0.5f;
                agents[i].pos.x -= nx * push;
                agents[i].pos.z -= nz * push;
                agents[j].pos.x += nx * push;
                agents[j].pos.z += nz * push;
            }
        }
    }
}

}  // namespace geai::nav3d
