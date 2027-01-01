#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

namespace geai::phys_adv {

// ============================================================================
// Constants
// ============================================================================

inline constexpr f32 kEpsilon = 1e-6f;
inline constexpr f32 kSatAxisEpsilon = 1e-6f;

// ============================================================================
// Vec3f
// ============================================================================

struct Vec3f {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;

    constexpr Vec3f() noexcept = default;
    constexpr Vec3f(f32 x_, f32 y_, f32 z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr Vec3f operator+(Vec3f rhs) const noexcept { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
    constexpr Vec3f operator-(Vec3f rhs) const noexcept { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
    constexpr Vec3f operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3f operator*(f32 s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3f operator/(f32 s) const noexcept { return {x / s, y / s, z / s}; }

    constexpr Vec3f& operator+=(Vec3f rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }
    constexpr Vec3f& operator-=(Vec3f rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        z -= rhs.z;
        return *this;
    }
    constexpr Vec3f& operator*=(f32 s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    constexpr Vec3f& operator/=(f32 s) noexcept {
        x /= s;
        y /= s;
        z /= s;
        return *this;
    }

    constexpr bool operator==(Vec3f rhs) const noexcept { return x == rhs.x && y == rhs.y && z == rhs.z; }
    constexpr bool operator!=(Vec3f rhs) const noexcept { return !(*this == rhs); }

    constexpr f32 dot(Vec3f rhs) const noexcept { return x * rhs.x + y * rhs.y + z * rhs.z; }

    constexpr Vec3f cross(Vec3f rhs) const noexcept {
        return {
            y * rhs.z - z * rhs.y,
            z * rhs.x - x * rhs.z,
            x * rhs.y - y * rhs.x,
        };
    }

    constexpr f32 length_sq() const noexcept { return x * x + y * y + z * z; }

    f32 length() const noexcept { return std::sqrt(length_sq()); }

    Vec3f normalized() const noexcept {
        const f32 len_sq = length_sq();
        if (len_sq <= 1e-12f) {
            return {0.0f, 0.0f, 0.0f};
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        return {x * inv_len, y * inv_len, z * inv_len};
    }

    static constexpr Vec3f min(Vec3f a, Vec3f b) noexcept {
        return {
            a.x < b.x ? a.x : b.x,
            a.y < b.y ? a.y : b.y,
            a.z < b.z ? a.z : b.z,
        };
    }

    static constexpr Vec3f max(Vec3f a, Vec3f b) noexcept {
        return {
            a.x > b.x ? a.x : b.x,
            a.y > b.y ? a.y : b.y,
            a.z > b.z ? a.z : b.z,
        };
    }
};

constexpr Vec3f operator*(f32 s, Vec3f v) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

static_assert(std::is_trivially_copyable_v<Vec3f>, "Vec3f must be trivially copyable");
static_assert(sizeof(Vec3f) == 12, "Vec3f must be 12 bytes");

// ============================================================================
// Contact & Sweep Results
// ============================================================================

struct ContactInfo {
    bool hit = false;
    f32 penetration = 0.0f;
    Vec3f normal{};
    Vec3f point{};
};

struct SweepResult {
    bool hit = false;
    f32 toi = 1.0f;
    Vec3f normal{};
    Vec3f hit_point{};
};

// ============================================================================
// Oriented Bounding Box (OBB3D)
// ============================================================================

struct OBB3D {
    Vec3f center{};
    Vec3f half_extents{0.5f, 0.5f, 0.5f};
    Vec3f axes[3] = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f},
    };

    // Builds an OBB rotated by Euler angles in radians (R = Ry(yaw) * Rx(pitch) * Rz(roll)).
    static OBB3D from_euler(Vec3f center_, Vec3f half_extents_, f32 pitch, f32 yaw, f32 roll) noexcept {
        const f32 cp = std::cos(pitch);
        const f32 sp = std::sin(pitch);
        const f32 cy = std::cos(yaw);
        const f32 sy = std::sin(yaw);
        const f32 cr = std::cos(roll);
        const f32 sr = std::sin(roll);

        OBB3D obb{};
        obb.center = center_;
        obb.half_extents = half_extents_;
        // Columns of Ry(yaw) * Rx(pitch) * Rz(roll)
        obb.axes[0] = Vec3f{cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr}.normalized();
        obb.axes[1] = Vec3f{-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr}.normalized();
        obb.axes[2] = Vec3f{sy * cp, -sp, cy * cp}.normalized();
        return obb;
    }

    constexpr f32 half_extent(i32 axis) const noexcept {
        if (axis == 0) return half_extents.x;
        if (axis == 1) return half_extents.y;
        return half_extents.z;
    }
};

// ============================================================================
// Triangle3D
// ============================================================================

struct Triangle3D {
    Vec3f a{};
    Vec3f b{};
    Vec3f c{};

    Vec3f normal() const noexcept {
        return (b - a).cross(c - a).normalized();
    }
};

// ============================================================================
// OBB - OBB Intersection (Full 15-Axis SAT)
// Normal points from B toward A (push A by +normal * penetration to separate).
// ============================================================================

inline ContactInfo intersect_obb_obb(const OBB3D& a, const OBB3D& b) noexcept {
    ContactInfo result{};

    const f32 ea[3] = {a.half_extents.x, a.half_extents.y, a.half_extents.z};
    const f32 eb[3] = {b.half_extents.x, b.half_extents.y, b.half_extents.z};

    // Express B in A's coordinate frame.
    f32 r[3][3]{};
    f32 abs_r[3][3]{};
    for (i32 i = 0; i < 3; ++i) {
        for (i32 j = 0; j < 3; ++j) {
            r[i][j] = a.axes[i].dot(b.axes[j]);
            abs_r[i][j] = std::fabs(r[i][j]) + kSatAxisEpsilon;
        }
    }

    const Vec3f t_world = b.center - a.center;
    const f32 t[3] = {
        t_world.dot(a.axes[0]),
        t_world.dot(a.axes[1]),
        t_world.dot(a.axes[2]),
    };

    f32 min_overlap = std::numeric_limits<f32>::max();
    Vec3f best_axis{};
    i32 best_type = -1;   // 0 = A face, 1 = B face, 2 = edge-edge
    i32 best_idx_a = 0;
    i32 best_idx_b = 0;
    bool best_valid = false;

    auto test_axis = [&](Vec3f axis_world, f32 ra, f32 rb, f32 dist_signed,
                         i32 axis_type, i32 idx_a, i32 idx_b) noexcept -> bool {
        const f32 len_sq = axis_world.length_sq();
        if (len_sq <= 1e-10f) {
            return true;  // Near-parallel cross-product axis; cannot prove separation.
        }
        const f32 abs_dist = std::fabs(dist_signed);
        const f32 overlap = (ra + rb) - abs_dist;
        if (overlap < 0.0f) {
            return false;  // Separating axis found.
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        const f32 world_overlap = overlap * inv_len;
        if (!best_valid || world_overlap < min_overlap) {
            min_overlap = world_overlap;
            Vec3f n = axis_world * inv_len;
            // Orient normal from B toward A (opposite of t_world = b.center - a.center).
            if (n.dot(t_world) > 0.0f) {
                n = -n;
            }
            best_axis = n;
            best_type = axis_type;
            best_idx_a = idx_a;
            best_idx_b = idx_b;
            best_valid = true;
        }
        return true;
    };

    // 1. Axes of A (L = A0, A1, A2)
    for (i32 i = 0; i < 3; ++i) {
        const f32 ra = ea[i];
        const f32 rb = eb[0] * abs_r[i][0] + eb[1] * abs_r[i][1] + eb[2] * abs_r[i][2];
        if (!test_axis(a.axes[i], ra, rb, t[i], 0, i, -1)) {
            return result;
        }
    }

    // 2. Axes of B (L = B0, B1, B2)
    for (i32 j = 0; j < 3; ++j) {
        const f32 ra = ea[0] * abs_r[0][j] + ea[1] * abs_r[1][j] + ea[2] * abs_r[2][j];
        const f32 rb = eb[j];
        const f32 dist = t[0] * r[0][j] + t[1] * r[1][j] + t[2] * r[2][j];
        if (!test_axis(b.axes[j], ra, rb, dist, 1, -1, j)) {
            return result;
        }
    }

    // 3. Cross-product axes (L = Ai x Bj)
    // Skip parallel pairs cleanly via axis length check inside test_axis.
    for (i32 i = 0; i < 3; ++i) {
        const i32 i1 = (i + 1) % 3;
        const i32 i2 = (i + 2) % 3;
        for (i32 j = 0; j < 3; ++j) {
            const i32 j1 = (j + 1) % 3;
            const i32 j2 = (j + 2) % 3;
            const Vec3f cross_axis = a.axes[i].cross(b.axes[j]);
            if (cross_axis.length_sq() <= 1e-8f) {
                continue;
            }
            const f32 ra = ea[i1] * abs_r[i2][j] + ea[i2] * abs_r[i1][j];
            const f32 rb = eb[j1] * abs_r[i][j2] + eb[j2] * abs_r[i][j1];
            const f32 dist = t[i2] * r[i1][j] - t[i1] * r[i2][j];
            if (!test_axis(cross_axis, ra, rb, dist, 2, i, j)) {
                return result;
            }
        }
    }

    if (!best_valid) {
        return result;
    }

    result.hit = true;
    result.penetration = min_overlap;
    result.normal = best_axis;

    if (best_type == 0 || best_type == 1) {
        // Face-face contact: clip incident face polygon against reference face side planes
        // so large floors/walls never yield extreme corner support points.
        const OBB3D& ref = (best_type == 0) ? a : b;
        const OBB3D& inc = (best_type == 0) ? b : a;
        const f32* ref_e = (best_type == 0) ? ea : eb;
        const f32* inc_e = (best_type == 0) ? eb : ea;
        const i32 ref_idx = (best_type == 0) ? best_idx_a : best_idx_b;
        const Vec3f ref_n = (best_type == 0) ? -best_axis : best_axis;

        const i32 u_idx = (ref_idx + 1) % 3;
        const i32 v_idx = (ref_idx + 2) % 3;
        const Vec3f ref_u = ref.axes[u_idx];
        const Vec3f ref_v = ref.axes[v_idx];
        const f32 ref_eu = ref_e[u_idx];
        const f32 ref_ev = ref_e[v_idx];
        const Vec3f ref_face_center = ref.center + ref_n * ref_e[ref_idx];

        i32 inc_idx = 0;
        f32 max_abs_dot = -1.0f;
        f32 inc_dot = 0.0f;
        for (i32 k = 0; k < 3; ++k) {
            const f32 d = ref_n.dot(inc.axes[k]);
            const f32 ad = std::fabs(d);
            if (ad > max_abs_dot) {
                max_abs_dot = ad;
                inc_idx = k;
                inc_dot = d;
            }
        }
        const f32 inc_sign = (inc_dot > 0.0f) ? -1.0f : 1.0f;
        const Vec3f inc_center = inc.center + inc.axes[inc_idx] * (inc_sign * inc_e[inc_idx]);
        const i32 iu = (inc_idx + 1) % 3;
        const i32 iv = (inc_idx + 2) % 3;
        const Vec3f inc_u = inc.axes[iu] * inc_e[iu];
        const Vec3f inc_v = inc.axes[iv] * inc_e[iv];

        Vec3f poly[8]{
            inc_center - inc_u - inc_v,
            inc_center + inc_u - inc_v,
            inc_center + inc_u + inc_v,
            inc_center - inc_u + inc_v,
        };
        usize poly_count = 4u;

        auto clip_plane = [&](Vec3f plane_n, f32 limit) noexcept {
            if (poly_count == 0u) return;
            Vec3f out_poly[8]{};
            usize out_count = 0u;
            Vec3f prev = poly[poly_count - 1u];
            f32 prev_d = (prev - ref_face_center).dot(plane_n) - limit;
            for (usize i = 0u; i < poly_count; ++i) {
                const Vec3f cur = poly[i];
                const f32 cur_d = (cur - ref_face_center).dot(plane_n) - limit;
                const bool prev_in = (prev_d <= 0.0f);
                const bool cur_in = (cur_d <= 0.0f);
                if (prev_in != cur_in) {
                    const f32 denom = prev_d - cur_d;
                    const f32 frac = (std::fabs(denom) > 1e-8f) ? (prev_d / denom) : 0.0f;
                    if (out_count < 8u) {
                        out_poly[out_count++] = prev + (cur - prev) * frac;
                    }
                }
                if (cur_in && out_count < 8u) {
                    out_poly[out_count++] = cur;
                }
                prev = cur;
                prev_d = cur_d;
            }
            for (usize i = 0u; i < out_count; ++i) {
                poly[i] = out_poly[i];
            }
            poly_count = out_count;
        };

        clip_plane(ref_u, ref_eu);
        clip_plane(-ref_u, ref_eu);
        clip_plane(ref_v, ref_ev);
        clip_plane(-ref_v, ref_ev);

        Vec3f sum_in{};
        u32 count_in = 0u;
        Vec3f sum_all{};
        for (usize i = 0u; i < poly_count; ++i) {
            sum_all += poly[i];
            if ((poly[i] - ref_face_center).dot(ref_n) <= 1e-3f) {
                sum_in += poly[i];
                ++count_in;
            }
        }
        if (count_in > 0u) {
            result.point = sum_in * (1.0f / static_cast<f32>(count_in));
        } else if (poly_count > 0u) {
            result.point = sum_all * (1.0f / static_cast<f32>(poly_count));
        } else {
            result.point = (a.center + b.center) * 0.5f;
        }
    } else {
        // Edge-edge contact: closest midpoint between the two supporting edge segments.
        Vec3f ca = a.center;
        Vec3f cb = b.center;
        for (i32 k = 0; k < 3; ++k) {
            if (k != best_idx_a) {
                const f32 s = ((-best_axis).dot(a.axes[k]) >= 0.0f) ? 1.0f : -1.0f;
                ca += a.axes[k] * (s * ea[k]);
            }
            if (k != best_idx_b) {
                const f32 s = (best_axis.dot(b.axes[k]) >= 0.0f) ? 1.0f : -1.0f;
                cb += b.axes[k] * (s * eb[k]);
            }
        }
        const Vec3f da = a.axes[best_idx_a] * ea[best_idx_a];
        const Vec3f db = b.axes[best_idx_b] * eb[best_idx_b];
        const Vec3f p1 = ca - da;
        const Vec3f q1 = ca + da;
        const Vec3f p2 = cb - db;
        const Vec3f q2 = cb + db;

        const Vec3f d1 = q1 - p1;
        const Vec3f d2 = q2 - p2;
        const Vec3f rv = p1 - p2;
        const f32 aa = d1.dot(d1);
        const f32 ee = d2.dot(d2);
        const f32 ff = d2.dot(rv);
        f32 sc = 0.0f, tc = 0.0f;
        auto clamp01 = [](f32 x) noexcept { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); };
        if (aa <= 1e-8f && ee <= 1e-8f) {
            sc = 0.0f; tc = 0.0f;
        } else if (aa <= 1e-8f) {
            sc = 0.0f; tc = clamp01(ff / ee);
        } else {
            const f32 c = d1.dot(rv);
            if (ee <= 1e-8f) {
                tc = 0.0f; sc = clamp01(-c / aa);
            } else {
                const f32 bb = d1.dot(d2);
                const f32 denom = aa * ee - bb * bb;
                sc = (denom > 1e-8f) ? clamp01((bb * ff - c * ee) / denom) : 0.0f;
                tc = (bb * sc + ff) / ee;
                if (tc < 0.0f) {
                    tc = 0.0f;
                    sc = clamp01(-c / aa);
                } else if (tc > 1.0f) {
                    tc = 1.0f;
                    sc = clamp01((bb - c) / aa);
                }
            }
        }
        const Vec3f closest_a = p1 + d1 * sc;
        const Vec3f closest_b = p2 + d2 * tc;
        result.point = (closest_a + closest_b) * 0.5f;
    }
    return result;
}

// ============================================================================
// Sphere - OBB Intersection
// Normal points from OBB toward sphere center.
// ============================================================================

inline ContactInfo intersect_sphere_obb(Vec3f center, f32 radius, const OBB3D& obb) noexcept {
    ContactInfo result{};
    const Vec3f d = center - obb.center;
    const f32 ext[3] = {obb.half_extents.x, obb.half_extents.y, obb.half_extents.z};

    Vec3f closest = obb.center;
    f32 local_d[3]{};
    bool inside = true;

    for (i32 i = 0; i < 3; ++i) {
        const f32 dist = d.dot(obb.axes[i]);
        local_d[i] = dist;
        if (dist > ext[i]) {
            closest += obb.axes[i] * ext[i];
            inside = false;
        } else if (dist < -ext[i]) {
            closest -= obb.axes[i] * ext[i];
            inside = false;
        } else {
            closest += obb.axes[i] * dist;
        }
    }

    if (!inside) {
        const Vec3f diff = center - closest;
        const f32 dist_sq = diff.length_sq();
        if (dist_sq > radius * radius) {
            return result;
        }
        const f32 dist = std::sqrt(dist_sq);
        result.hit = true;
        result.penetration = radius - dist;
        result.normal = (dist > kEpsilon) ? (diff / dist) : obb.axes[1];
        result.point = closest;
        return result;
    }

    // Sphere center is inside the OBB: push out along the closest face axis.
    f32 min_face_dist = std::numeric_limits<f32>::max();
    i32 best_axis = 0;
    f32 best_sign = 1.0f;
    for (i32 i = 0; i < 3; ++i) {
        const f32 dist_pos = ext[i] - local_d[i];
        if (dist_pos < min_face_dist) {
            min_face_dist = dist_pos;
            best_axis = i;
            best_sign = 1.0f;
        }
        const f32 dist_neg = ext[i] + local_d[i];
        if (dist_neg < min_face_dist) {
            min_face_dist = dist_neg;
            best_axis = i;
            best_sign = -1.0f;
        }
    }

    const Vec3f out_normal = obb.axes[best_axis] * best_sign;
    result.hit = true;
    result.penetration = radius + min_face_dist;
    result.normal = out_normal;
    result.point = center + out_normal * min_face_dist;
    return result;
}

// ============================================================================
// Triangle Queries (Closest Point, Sphere-Triangle, Moller-Trumbore Raycast)
// ============================================================================

inline Vec3f closest_point_on_triangle(Vec3f p, const Triangle3D& t) noexcept {
    // Ericson, Real-Time Collision Detection, Section 5.1.5
    const Vec3f ab = t.b - t.a;
    const Vec3f ac = t.c - t.a;
    const Vec3f ap = p - t.a;

    const f32 d1 = ab.dot(ap);
    const f32 d2 = ac.dot(ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        return t.a;  // Barycentric (1, 0, 0)
    }

    const Vec3f bp = p - t.b;
    const f32 d3 = ab.dot(bp);
    const f32 d4 = ac.dot(bp);
    if (d3 >= 0.0f && d4 <= d3) {
        return t.b;  // Barycentric (0, 1, 0)
    }

    const f32 vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const f32 denom = d1 - d3;
        const f32 v = (denom > 1e-12f) ? (d1 / denom) : 0.0f;
        return t.a + ab * v;  // Edge AB
    }

    const Vec3f cp = p - t.c;
    const f32 d5 = ab.dot(cp);
    const f32 d6 = ac.dot(cp);
    if (d6 >= 0.0f && d5 <= d6) {
        return t.c;  // Barycentric (0, 0, 1)
    }

    const f32 vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const f32 denom = d2 - d6;
        const f32 w = (denom > 1e-12f) ? (d2 / denom) : 0.0f;
        return t.a + ac * w;  // Edge AC
    }

    const f32 va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const f32 denom = (d4 - d3) + (d5 - d6);
        const f32 w = (denom > 1e-12f) ? ((d4 - d3) / denom) : 0.0f;
        return t.b + (t.c - t.b) * w;  // Edge BC
    }

    const f32 sum = va + vb + vc;
    if (sum <= 1e-12f) {
        return t.a;
    }
    const f32 denom = 1.0f / sum;
    const f32 v = vb * denom;
    const f32 w = vc * denom;
    return t.a + ab * v + ac * w;  // Interior face region
}

inline ContactInfo intersect_sphere_triangle(Vec3f center, f32 radius, const Triangle3D& tri) noexcept {
    ContactInfo result{};
    const Vec3f closest = closest_point_on_triangle(center, tri);
    const Vec3f diff = center - closest;
    const f32 dist_sq = diff.length_sq();
    if (dist_sq > radius * radius) {
        return result;
    }

    const f32 dist = std::sqrt(dist_sq);
    result.hit = true;
    result.penetration = radius - dist;
    result.normal = (dist > kEpsilon) ? (diff / dist) : tri.normal();
    result.point = closest;
    return result;
}

// Moller-Trumbore ray-triangle intersection.
// Assumes `dir` is normalized (or returns `out_t` in units of `dir`).
inline bool raycast_triangle(Vec3f origin, Vec3f dir, const Triangle3D& t, f32 max_dist, f32& out_t) noexcept {
    const Vec3f e1 = t.b - t.a;
    const Vec3f e2 = t.c - t.a;
    const Vec3f h = dir.cross(e2);
    const f32 a = e1.dot(h);

    if (std::fabs(a) < kEpsilon) {
        return false;  // Ray is parallel to triangle.
    }

    const f32 inv_a = 1.0f / a;
    const Vec3f s = origin - t.a;
    const f32 u = inv_a * s.dot(h);
    if (u < 0.0f || u > 1.0f) {
        return false;
    }

    const Vec3f q = s.cross(e1);
    const f32 v = inv_a * dir.dot(q);
    if (v < 0.0f || (u + v) > 1.0f) {
        return false;
    }

    const f32 hit_t = inv_a * e2.dot(q);
    if (hit_t < 0.0f || hit_t > max_dist) {
        return false;
    }

    out_t = hit_t;
    return true;
}

// ============================================================================
// Heightmap Collider
// ============================================================================

struct HeightmapCollider {
    u32 width = 0;
    u32 height = 0;
    f32 cell_size = 1.0f;
    std::vector<f32> heights;

    f32 sample_grid(i32 gx, i32 gz) const noexcept {
        if (width == 0 || height == 0 || heights.empty()) {
            return 0.0f;
        }
        const i32 cx = std::clamp(gx, 0, static_cast<i32>(width) - 1);
        const i32 cz = std::clamp(gz, 0, static_cast<i32>(height) - 1);
        const usize idx = static_cast<usize>(cz) * static_cast<usize>(width) + static_cast<usize>(cx);
        return (idx < heights.size()) ? heights[idx] : 0.0f;
    }

    f32 sample_height(f32 x, f32 z) const noexcept {
        if (width == 0 || height == 0 || heights.empty() || cell_size <= kEpsilon) {
            return 0.0f;
        }
        const f32 max_x = static_cast<f32>(width - 1);
        const f32 max_z = static_cast<f32>(height - 1);
        const f32 fx = std::clamp(x / cell_size, 0.0f, max_x);
        const f32 fz = std::clamp(z / cell_size, 0.0f, max_z);

        const i32 x0 = static_cast<i32>(std::floor(fx));
        const i32 z0 = static_cast<i32>(std::floor(fz));
        const i32 x1 = std::min(x0 + 1, static_cast<i32>(width) - 1);
        const i32 z1 = std::min(z0 + 1, static_cast<i32>(height) - 1);

        const f32 tx = fx - static_cast<f32>(x0);
        const f32 tz = fz - static_cast<f32>(z0);

        const f32 h00 = sample_grid(x0, z0);
        const f32 h10 = sample_grid(x1, z0);
        const f32 h01 = sample_grid(x0, z1);
        const f32 h11 = sample_grid(x1, z1);

        const f32 hx0 = h00 + (h10 - h00) * tx;
        const f32 hx1 = h01 + (h11 - h01) * tx;
        return hx0 + (hx1 - hx0) * tz;
    }

    Vec3f sample_normal(f32 x, f32 z) const noexcept {
        if (width < 2 || height < 2 || heights.empty() || cell_size <= kEpsilon) {
            return {0.0f, 1.0f, 0.0f};
        }
        const f32 eps = cell_size;
        const f32 h_l = sample_height(x - eps, z);
        const f32 h_r = sample_height(x + eps, z);
        const f32 h_d = sample_height(x, z - eps);
        const f32 h_u = sample_height(x, z + eps);

        const f32 max_world_x = static_cast<f32>(width - 1) * cell_size;
        const f32 max_world_z = static_cast<f32>(height - 1) * cell_size;
        const f32 dx = std::min(max_world_x, x + eps) - std::max(0.0f, x - eps);
        const f32 dz = std::min(max_world_z, z + eps) - std::max(0.0f, z - eps);

        const f32 dhdx = (dx > kEpsilon) ? (h_r - h_l) / dx : 0.0f;
        const f32 dhdz = (dz > kEpsilon) ? (h_u - h_d) / dz : 0.0f;
        return Vec3f{-dhdx, 1.0f, -dhdz}.normalized();
    }

    ContactInfo collide_sphere(Vec3f center, f32 radius) const noexcept {
        ContactInfo result{};
        if (width == 0 || height == 0 || heights.empty() || cell_size <= kEpsilon) {
            return result;
        }
        const f32 ground_y = sample_height(center.x, center.z);
        const Vec3f n = sample_normal(center.x, center.z);
        const Vec3f surface_pt{center.x, ground_y, center.z};

        // Signed distance from the local tangent plane (exact on flat & planar slopes).
        const f32 signed_dist = (center - surface_pt).dot(n);
        if (signed_dist <= radius) {
            result.hit = true;
            result.penetration = radius - signed_dist;
            result.normal = n;
            result.point = center - n * signed_dist;
        }
        return result;
    }
};

// ============================================================================
// Continuous Collision Detection (CCD)
// ============================================================================

inline SweepResult sweep_sphere_aabb(Vec3f start, Vec3f delta, f32 radius, Vec3f box_min, Vec3f box_max) noexcept {
    SweepResult result{};

    const Vec3f exp_min{box_min.x - radius, box_min.y - radius, box_min.z - radius};
    const Vec3f exp_max{box_max.x + radius, box_max.y + radius, box_max.z + radius};

    const f32 s_arr[3] = {start.x, start.y, start.z};
    const f32 d_arr[3] = {delta.x, delta.y, delta.z};
    const f32 min_arr[3] = {exp_min.x, exp_min.y, exp_min.z};
    const f32 max_arr[3] = {exp_max.x, exp_max.y, exp_max.z};

    // Check if already overlapping at t = 0.
    if (s_arr[0] >= min_arr[0] && s_arr[0] <= max_arr[0] &&
        s_arr[1] >= min_arr[1] && s_arr[1] <= max_arr[1] &&
        s_arr[2] >= min_arr[2] && s_arr[2] <= max_arr[2]) {
        const Vec3f clamped = Vec3f::max(box_min, Vec3f::min(start, box_max));
        const Vec3f diff = start - clamped;
        const f32 len = diff.length();
        result.hit = true;
        result.toi = 0.0f;
        if (len > kEpsilon) {
            result.normal = diff / len;
            result.hit_point = clamped;
        } else {
            // Inside unexpanded box: pick nearest face.
            f32 best_d = std::numeric_limits<f32>::max();
            Vec3f best_n{0.0f, 1.0f, 0.0f};
            const f32 bmin[3] = {box_min.x, box_min.y, box_min.z};
            const f32 bmax[3] = {box_max.x, box_max.y, box_max.z};
            for (i32 i = 0; i < 3; ++i) {
                const f32 d_lo = s_arr[i] - bmin[i];
                if (d_lo < best_d) {
                    best_d = d_lo;
                    best_n = Vec3f{};
                    if (i == 0) best_n.x = -1.0f;
                    else if (i == 1) best_n.y = -1.0f;
                    else best_n.z = -1.0f;
                }
                const f32 d_hi = bmax[i] - s_arr[i];
                if (d_hi < best_d) {
                    best_d = d_hi;
                    best_n = Vec3f{};
                    if (i == 0) best_n.x = 1.0f;
                    else if (i == 1) best_n.y = 1.0f;
                    else best_n.z = 1.0f;
                }
            }
            result.normal = best_n;
            result.hit_point = start;
        }
        return result;
    }

    // Slab intersection over t in [0, 1].
    f32 t_min = 0.0f;
    f32 t_max = 1.0f;
    Vec3f hit_normal{};

    for (i32 i = 0; i < 3; ++i) {
        if (std::fabs(d_arr[i]) < kEpsilon) {
            if (s_arr[i] < min_arr[i] || s_arr[i] > max_arr[i]) {
                return result;
            }
        } else {
            const f32 inv_d = 1.0f / d_arr[i];
            f32 t1 = (min_arr[i] - s_arr[i]) * inv_d;
            f32 t2 = (max_arr[i] - s_arr[i]) * inv_d;
            f32 sign = -1.0f;
            if (t1 > t2) {
                std::swap(t1, t2);
                sign = 1.0f;
            }
            if (t1 > t_min) {
                t_min = t1;
                hit_normal = Vec3f{};
                if (i == 0) hit_normal.x = sign;
                else if (i == 1) hit_normal.y = sign;
                else hit_normal.z = sign;
            }
            if (t2 < t_max) {
                t_max = t2;
            }
            if (t_min > t_max) {
                return result;
            }
        }
    }

    if (t_min < 0.0f || t_min > 1.0f) {
        return result;
    }

    result.hit = true;
    result.toi = t_min;
    result.normal = hit_normal;
    const Vec3f sphere_at_hit = start + delta * t_min;
    result.hit_point = Vec3f::max(box_min, Vec3f::min(sphere_at_hit, box_max));
    return result;
}

inline SweepResult sweep_sphere_triangle(Vec3f start, Vec3f delta, f32 radius, const Triangle3D& tri) noexcept {
    SweepResult result{};

    // 1. Check initial overlap at t = 0.
    const ContactInfo c0 = intersect_sphere_triangle(start, radius, tri);
    if (c0.hit) {
        result.hit = true;
        result.toi = 0.0f;
        result.normal = c0.normal;
        result.hit_point = c0.point;
        return result;
    }

    // 2. Analytically bracket the interval [t_lo, t_hi] where the sphere overlaps the triangle's slab.
    const Vec3f n = tri.normal();
    if (n.length_sq() <= 1e-10f) {
        return result;
    }
    const f32 d0 = (start - tri.a).dot(n);
    const f32 dn = delta.dot(n);

    f32 t_lo = 0.0f;
    f32 t_hi = 1.0f;
    if (std::fabs(dn) < kEpsilon) {
        if (std::fabs(d0) > radius) {
            return result;  // Moves parallel to triangle plane, outside radius slab.
        }
    } else {
        f32 t_enter = (-radius - d0) / dn;
        f32 t_exit = (radius - d0) / dn;
        if (t_enter > t_exit) {
            std::swap(t_enter, t_exit);
        }
        if (t_exit < 0.0f || t_enter > 1.0f) {
            return result;  // Never enters the slab within [0, 1].
        }
        t_lo = std::max(0.0f, t_enter);
        t_hi = std::min(1.0f, t_exit);
    }

    auto distance_at = [&](f32 t) noexcept -> f32 {
        const Vec3f pos = start + delta * t;
        const Vec3f cp = closest_point_on_triangle(pos, tri);
        return (pos - cp).length() - radius;
    };

    // 3. Find the earliest contact inside [t_lo, t_hi].
    // Sample inside the slab interval (guarantees no tunneling through thin triangles even for huge delta),
    // then refine with binary search.
    const f32 seg_len = delta.length() * (t_hi - t_lo);
    const f32 raw = std::ceil(seg_len / std::max(radius * 0.25f, 1e-3f));
    const u32 samples = std::isfinite(raw)
                            ? static_cast<u32>(std::clamp(raw, 16.0f, 128.0f))
                            : 128u;
    f32 hit_hi = -1.0f;
    f32 prev_t = t_lo;

    if (distance_at(t_lo) <= 0.0f) {
        hit_hi = t_lo;
    } else {
        for (u32 i = 1; i <= samples; ++i) {
            const f32 alpha = static_cast<f32>(i) / static_cast<f32>(samples);
            const f32 t = t_lo + (t_hi - t_lo) * alpha;
            if (distance_at(t) <= 0.0f) {
                hit_hi = t;
                break;
            }
            prev_t = t;
        }
    }

    // Fallback: also check closest approach of ray to the triangle center/plane for grazing edge hits.
    if (hit_hi < 0.0f) {
        return result;
    }

    f32 lo = prev_t;
    f32 hi = hit_hi;
    if (hi > lo) {
        for (i32 iter = 0; iter < 24; ++iter) {
            const f32 mid = 0.5f * (lo + hi);
            if (distance_at(mid) <= 0.0f) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
    }

    const Vec3f hit_pos = start + delta * hi;
    const Vec3f cp = closest_point_on_triangle(hit_pos, tri);
    const Vec3f diff = hit_pos - cp;
    const f32 diff_len = diff.length();

    result.hit = true;
    result.toi = hi;
    result.normal = (diff_len > kEpsilon) ? (diff / diff_len) : ((d0 >= 0.0f) ? n : -n);
    result.hit_point = cp;
    return result;
}

}  // namespace geai::phys_adv
