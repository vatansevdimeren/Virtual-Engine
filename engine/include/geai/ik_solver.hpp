#pragma once

#include "geai/skeleton.hpp"
#include "geai/types.hpp"

#include <cmath>

namespace geai::ik {

using Vec3 = skel::Vec3;
using Quat = skel::Quat;

// ============================================================================
// Internal Deterministic Math Helpers
// ============================================================================

namespace detail {

inline constexpr f32 kEpsilon = 1e-6f;

inline f32 clamp_f32(f32 value, f32 lo, f32 hi) noexcept {
    if (!std::isfinite(value)) {
        return lo;
    }
    if (value < lo) {
        return lo;
    }
    if (value > hi) {
        return hi;
    }
    return value;
}

inline Vec3 fallback_orthogonal(Vec3 unit_dir) noexcept {
    const Vec3 ref = (std::fabs(unit_dir.x) < 0.9f) ? Vec3{1.0f, 0.0f, 0.0f}
                                                    : Vec3{0.0f, 1.0f, 0.0f};
    return skel::vec3_normalize(skel::vec3_cross(unit_dir, ref), {0.0f, 0.0f, 1.0f});
}

inline Quat quat_from_two_unit_vectors(Vec3 from, Vec3 to) noexcept {
    if (!skel::vec3_is_finite(from) || !skel::vec3_is_finite(to)) {
        return Quat::identity();
    }
    const f32 d = clamp_f32(skel::vec3_dot(from, to), -1.0f, 1.0f);
    if (d >= 1.0f - kEpsilon) {
        return Quat::identity();
    }
    if (d <= -1.0f + kEpsilon) {
        const Vec3 axis = fallback_orthogonal(from);
        return Quat{axis.x, axis.y, axis.z, 0.0f}.normalize();
    }
    const Vec3 c = skel::vec3_cross(from, to);
    return Quat{c.x, c.y, c.z, 1.0f + d}.normalize();
}

// Converts an orthonormal right-handed basis (rows: right, up, forward) matching
// geai::skel::Quat::to_mat4() row-vector DirectX layout into a unit quaternion.
inline Quat quat_from_basis(Vec3 right, Vec3 up, Vec3 forward) noexcept {
    const f32 m00 = right.x;
    const f32 m01 = right.y;
    const f32 m02 = right.z;

    const f32 m10 = up.x;
    const f32 m11 = up.y;
    const f32 m12 = up.z;

    const f32 m20 = forward.x;
    const f32 m21 = forward.y;
    const f32 m22 = forward.z;

    const f32 tr = m00 + m11 + m22;
    Quat q = Quat::identity();
    if (tr > 0.0f) {
        const f32 s = std::sqrt(tr + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m12 - m21) / s;
        q.y = (m20 - m02) / s;
        q.z = (m01 - m10) / s;
    } else if (m00 > m11 && m00 > m22) {
        const f32 s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m12 - m21) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m20 + m02) / s;
    } else if (m11 > m22) {
        const f32 s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m20 - m02) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const f32 s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m01 - m10) / s;
        q.x = (m20 + m02) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return q.normalize();
}

}  // namespace detail

// ============================================================================
// Analytic 2-Bone IK Solver (Law of Cosines + Pole Plane Alignment)
// ============================================================================

struct TwoBoneIkResult {
    Vec3 mid_pos{0.0f, 0.0f, 0.0f};
    Vec3 end_pos{0.0f, 0.0f, 0.0f};
    Quat root_rot = Quat::identity();
    Quat mid_rot = Quat::identity();
    bool reachable = false;
};

inline TwoBoneIkResult solve_two_bone_ik(Vec3 root,
                                         Vec3 mid,
                                         Vec3 end,
                                         Vec3 target,
                                         Vec3 pole_hint) noexcept {
    TwoBoneIkResult out{};
    out.mid_pos = mid;
    out.end_pos = end;

    if (!skel::vec3_is_finite(root) || !skel::vec3_is_finite(mid) ||
        !skel::vec3_is_finite(end) || !skel::vec3_is_finite(target) ||
        !skel::vec3_is_finite(pole_hint)) {
        return out;
    }

    const Vec3 orig_u = skel::vec3_sub(mid, root);
    const Vec3 orig_l = skel::vec3_sub(end, mid);
    const f32 len_a = skel::vec3_length(orig_u);
    const f32 len_b = skel::vec3_length(orig_l);

    if (len_a <= detail::kEpsilon || len_b <= detail::kEpsilon) {
        return out;
    }

    const Vec3 orig_u_dir = skel::vec3_scale(orig_u, 1.0f / len_a);
    const Vec3 orig_l_dir = skel::vec3_scale(orig_l, 1.0f / len_b);

    const Vec3 to_target = skel::vec3_sub(target, root);
    const f32 dist_raw = skel::vec3_length(to_target);
    const Vec3 dir = (dist_raw > detail::kEpsilon)
                         ? skel::vec3_scale(to_target, 1.0f / dist_raw)
                         : skel::vec3_normalize(skel::vec3_sub(end, root), orig_u_dir);

    const f32 max_reach = len_a + len_b;
    const f32 min_reach = std::fabs(len_a - len_b);

    out.reachable = (dist_raw <= max_reach + 1e-5f) && (dist_raw >= min_reach - 1e-5f);

    const f32 safe_min = (min_reach > detail::kEpsilon) ? min_reach : detail::kEpsilon;
    const f32 dist = detail::clamp_f32(dist_raw, safe_min, max_reach);

    // Project pole_hint onto the plane perpendicular to the root->target axis.
    Vec3 pole_perp = skel::vec3_sub(pole_hint, skel::vec3_scale(dir, skel::vec3_dot(pole_hint, dir)));
    if (skel::vec3_length_sq(pole_perp) <= 1e-10f) {
        // Fall back to the initial bend plane if pole_hint is degenerate or parallel to dir.
        pole_perp = skel::vec3_sub(orig_u, skel::vec3_scale(dir, skel::vec3_dot(orig_u, dir)));
    }
    const Vec3 pole_n = (skel::vec3_length_sq(pole_perp) > 1e-10f)
                            ? skel::vec3_normalize(pole_perp)
                            : detail::fallback_orthogonal(dir);

    // Exact law of cosines for angle at root between dir and upper bone.
    const f32 cos_alpha = detail::clamp_f32(
        (len_a * len_a + dist * dist - len_b * len_b) / (2.0f * len_a * dist),
        -1.0f,
        1.0f);
    const f32 sin_alpha_sq = 1.0f - cos_alpha * cos_alpha;
    const f32 sin_alpha = std::sqrt((sin_alpha_sq > 0.0f) ? sin_alpha_sq : 0.0f);

    out.mid_pos = skel::vec3_add(
        root,
        skel::vec3_add(skel::vec3_scale(dir, len_a * cos_alpha),
                       skel::vec3_scale(pole_n, len_a * sin_alpha)));
    out.end_pos = skel::vec3_add(root, skel::vec3_scale(dir, dist));

    const Vec3 new_u_dir = skel::vec3_normalize(skel::vec3_sub(out.mid_pos, root), orig_u_dir);
    const Vec3 new_l_dir = skel::vec3_normalize(skel::vec3_sub(out.end_pos, out.mid_pos), orig_l_dir);

    out.root_rot = detail::quat_from_two_unit_vectors(orig_u_dir, new_u_dir);
    const Quat mid_world_rot = detail::quat_from_two_unit_vectors(orig_l_dir, new_l_dir);
    out.mid_rot = Quat::multiply(out.root_rot.conjugate(), mid_world_rot).normalize();
    return out;
}

// ============================================================================
// FABRIK Multi-Joint Chain Solver (Fixed Capacity, Zero Heap Allocations)
// ============================================================================

struct FabrikChain {
    static constexpr u32 kMaxJoints = 32u;

    Vec3 joints[kMaxJoints]{};
    f32 lengths[kMaxJoints]{};
    u32 count = 0u;
    f32 total_length = 0.0f;

    bool init(const Vec3* positions, u32 joint_count) noexcept {
        count = 0u;
        total_length = 0.0f;
        if (positions == nullptr || joint_count < 2u || joint_count > kMaxJoints) {
            return false;
        }
        for (u32 i = 0u; i < joint_count; ++i) {
            if (!skel::vec3_is_finite(positions[i])) {
                return false;
            }
            joints[i] = positions[i];
        }
        f32 sum = 0.0f;
        for (u32 i = 0u; i + 1u < joint_count; ++i) {
            const f32 seg_len = skel::vec3_length(skel::vec3_sub(joints[i + 1u], joints[i]));
            if (!std::isfinite(seg_len) || seg_len <= detail::kEpsilon) {
                return false;
            }
            lengths[i] = seg_len;
            sum += seg_len;
        }
        lengths[joint_count - 1u] = 0.0f;
        count = joint_count;
        total_length = sum;
        return true;
    }

    Vec3 end_effector() const noexcept {
        if (count == 0u) {
            return {0.0f, 0.0f, 0.0f};
        }
        return joints[count - 1u];
    }

    bool solve(Vec3 target, u32 max_iters = 16u, f32 tolerance = 1e-3f) noexcept {
        if (count < 2u || !skel::vec3_is_finite(target)) {
            return false;
        }
        const f32 tol = (std::isfinite(tolerance) && tolerance > 0.0f) ? tolerance : 1e-3f;
        const Vec3 root = joints[0u];
        const Vec3 to_target = skel::vec3_sub(target, root);
        const f32 dist_to_target = skel::vec3_length(to_target);

        // Unreachable: extend straight toward target while preserving exact segment lengths.
        if (dist_to_target >= total_length - detail::kEpsilon) {
            const Vec3 dir = (dist_to_target > detail::kEpsilon)
                                 ? skel::vec3_scale(to_target, 1.0f / dist_to_target)
                                 : Vec3{0.0f, 1.0f, 0.0f};
            for (u32 i = 0u; i + 1u < count; ++i) {
                joints[i + 1u] = skel::vec3_add(joints[i], skel::vec3_scale(dir, lengths[i]));
            }
            return dist_to_target <= total_length + tol;
        }

        // Reachable: iterative forward-and-backward reaching passes.
        for (u32 iter = 0u; iter < max_iters; ++iter) {
            const f32 err = skel::vec3_length(skel::vec3_sub(joints[count - 1u], target));
            if (err <= tol) {
                return true;
            }

            // Forward pass: pin end effector to target and pull chain back toward root.
            joints[count - 1u] = target;
            for (u32 i = count - 1u; i > 0u; --i) {
                const Vec3 cur = joints[i - 1u];
                const Vec3 nxt = joints[i];
                const Vec3 dir = skel::vec3_normalize(skel::vec3_sub(cur, nxt), {0.0f, -1.0f, 0.0f});
                joints[i - 1u] = skel::vec3_add(nxt, skel::vec3_scale(dir, lengths[i - 1u]));
            }

            // Backward pass: re-anchor root and push chain out toward target.
            joints[0u] = root;
            for (u32 i = 0u; i + 1u < count; ++i) {
                const Vec3 cur = joints[i];
                const Vec3 nxt = joints[i + 1u];
                const Vec3 dir = skel::vec3_normalize(skel::vec3_sub(nxt, cur), {0.0f, 1.0f, 0.0f});
                joints[i + 1u] = skel::vec3_add(cur, skel::vec3_scale(dir, lengths[i]));
            }
        }

        return skel::vec3_length(skel::vec3_sub(joints[count - 1u], target)) <= tol;
    }
};

// ============================================================================
// Look-At Rotation Solver (Orients +Z Forward Toward Target)
// ============================================================================

inline Quat solve_look_at_rotation(Vec3 origin,
                                   Vec3 target,
                                   Vec3 up = {0.0f, 1.0f, 0.0f}) noexcept {
    if (!skel::vec3_is_finite(origin) || !skel::vec3_is_finite(target) ||
        !skel::vec3_is_finite(up)) {
        return Quat::identity();
    }

    const Vec3 delta = skel::vec3_sub(target, origin);
    if (skel::vec3_length_sq(delta) <= 1e-12f) {
        return Quat::identity();
    }

    const Vec3 forward = skel::vec3_normalize(delta, {0.0f, 0.0f, 1.0f});
    Vec3 up_n = skel::vec3_normalize(up, {0.0f, 1.0f, 0.0f});

    // Guard against gimbal singularity when forward is collinear with up.
    if (std::fabs(skel::vec3_dot(forward, up_n)) > 0.999f) {
        up_n = (std::fabs(forward.z) < 0.9f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{1.0f, 0.0f, 0.0f};
    }

    const Vec3 right = skel::vec3_normalize(skel::vec3_cross(up_n, forward), {1.0f, 0.0f, 0.0f});
    const Vec3 ortho_up = skel::vec3_normalize(skel::vec3_cross(forward, right), {0.0f, 1.0f, 0.0f});
    return detail::quat_from_basis(right, ortho_up, forward);
}

}  // namespace geai::ik
