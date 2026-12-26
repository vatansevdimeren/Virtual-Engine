#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace geai::motion {

// ============================================================================
// Common 3D Vector & Angle Helpers
// ============================================================================

struct Vec3 {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
};

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr f32 kTwoPi = 6.28318530717958647692f;

[[nodiscard]] inline f32 dist_sq(Vec3 a, Vec3 b) noexcept {
    const f32 dx = a.x - b.x;
    const f32 dy = a.y - b.y;
    const f32 dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

[[nodiscard]] inline f32 wrap_angle_pi(f32 angle) noexcept {
    if (!std::isfinite(angle)) {
        return 0.0f;
    }
    const f32 wrapped = std::remainder(angle, kTwoPi);
    if (wrapped == -kPi) {
        return kPi;
    }
    return wrapped;
}

// ============================================================================
// 1. 2D Blend Space (Inverse-Distance Normalized Weights)
// ============================================================================

struct BlendSample2D {
    f32 param_x = 0.0f;
    f32 param_y = 0.0f;
    u32 clip_id = 0u;
};

struct BlendWeight {
    u32 clip_id = 0u;
    f32 weight = 0.0f;
};

[[nodiscard]] inline std::vector<BlendWeight> evaluate_blend_space_2d(
    const std::vector<BlendSample2D>& samples,
    f32 x,
    f32 y) {
    std::vector<BlendWeight> weights;
    if (samples.empty()) {
        return weights;
    }

    weights.resize(samples.size());
    constexpr f64 kCoincidentEpsSq = 1e-12;

    // Exact coincident sample check (deterministic first match wins).
    for (usize i = 0; i < samples.size(); ++i) {
        const f64 dx = static_cast<f64>(samples[i].param_x) - static_cast<f64>(x);
        const f64 dy = static_cast<f64>(samples[i].param_y) - static_cast<f64>(y);
        const f64 d2 = dx * dx + dy * dy;
        weights[i].clip_id = samples[i].clip_id;
        weights[i].weight = 0.0f;
        if (d2 <= kCoincidentEpsSq) {
            for (usize j = i + 1; j < samples.size(); ++j) {
                weights[j].clip_id = samples[j].clip_id;
                weights[j].weight = 0.0f;
            }
            weights[i].weight = 1.0f;
            return weights;
        }
    }

    // Inverse-distance squared weighting normalized to sum to 1.0f.
    std::vector<f64> raw(samples.size(), 0.0);
    f64 total = 0.0;
    for (usize i = 0; i < samples.size(); ++i) {
        const f64 dx = static_cast<f64>(samples[i].param_x) - static_cast<f64>(x);
        const f64 dy = static_cast<f64>(samples[i].param_y) - static_cast<f64>(y);
        const f64 d2 = dx * dx + dy * dy;
        const f64 w = 1.0 / d2;
        raw[i] = w;
        total += w;
    }

    if (total <= 0.0 || !std::isfinite(total)) {
        const f32 uniform = 1.0f / static_cast<f32>(samples.size());
        for (usize i = 0; i < samples.size(); ++i) {
            weights[i].weight = uniform;
        }
        return weights;
    }

    const f64 inv_total = 1.0 / total;
    for (usize i = 0; i < samples.size(); ++i) {
        weights[i].weight = static_cast<f32>(raw[i] * inv_total);
    }
    return weights;
}

class BlendSpace2D {
public:
    std::vector<BlendSample2D> samples;

    void add_sample(f32 param_x, f32 param_y, u32 clip_id) {
        samples.push_back(BlendSample2D{param_x, param_y, clip_id});
    }

    [[nodiscard]] std::vector<BlendWeight> evaluate(f32 x, f32 y) const {
        return evaluate_blend_space_2d(samples, x, y);
    }
};

// ============================================================================
// 2. Root Motion Extraction
// ============================================================================

struct RootMotionDelta {
    Vec3 delta_pos{};
    f32 delta_yaw = 0.0f;
};

[[nodiscard]] inline RootMotionDelta extract_root_motion(
    Vec3 prev_root,
    f32 prev_yaw,
    Vec3 cur_root,
    f32 cur_yaw) noexcept {
    RootMotionDelta out{};
    out.delta_pos.x = cur_root.x - prev_root.x;
    out.delta_pos.y = cur_root.y - prev_root.y;
    out.delta_pos.z = cur_root.z - prev_root.z;
    out.delta_yaw = wrap_angle_pi(cur_yaw - prev_yaw);
    return out;
}

// ============================================================================
// 3. Motion Matching Database & Query
// ============================================================================

struct MotionFeature {
    u32 clip_id = 0u;
    u32 frame = 0u;
    Vec3 left_foot{};
    Vec3 right_foot{};
    Vec3 vel{};
    Vec3 future_dir{};
    f32 speed = 0.0f;
};

struct MotionMatchResult {
    bool found = false;
    u32 clip_id = 0u;
    u32 frame = 0u;
    f32 cost = 0.0f;
};

[[nodiscard]] inline MotionMatchResult query_motion_matching(
    const std::vector<MotionFeature>& db,
    const MotionFeature& query,
    f32 foot_weight = 1.0f,
    f32 vel_weight = 1.5f,
    f32 dir_weight = 2.0f) noexcept {
    MotionMatchResult best{};
    if (db.empty()) {
        return best;
    }

    f32 best_cost = std::numeric_limits<f32>::infinity();
    for (usize i = 0; i < db.size(); ++i) {
        const MotionFeature& cand = db[i];
        const f32 foot_cost =
            dist_sq(cand.left_foot, query.left_foot) +
            dist_sq(cand.right_foot, query.right_foot);
        const f32 speed_diff = cand.speed - query.speed;
        const f32 vel_cost = dist_sq(cand.vel, query.vel) + speed_diff * speed_diff;
        const f32 dir_cost = dist_sq(cand.future_dir, query.future_dir);
        const f32 cost =
            foot_weight * foot_cost +
            vel_weight * vel_cost +
            dir_weight * dir_cost;

        if (cost < best_cost) {
            best_cost = cost;
            best.found = true;
            best.clip_id = cand.clip_id;
            best.frame = cand.frame;
            best.cost = cost;
        }
    }

    return best;
}

class MotionDatabase {
public:
    std::vector<MotionFeature> features;

    void add_feature(const MotionFeature& feature) {
        features.push_back(feature);
    }

    void clear() noexcept {
        features.clear();
    }

    [[nodiscard]] MotionMatchResult query(
        const MotionFeature& q,
        f32 foot_weight = 1.0f,
        f32 vel_weight = 1.5f,
        f32 dir_weight = 2.0f) const noexcept {
        return query_motion_matching(features, q, foot_weight, vel_weight, dir_weight);
    }
};

// ============================================================================
// 4. Morph Targets / Facial Blendshapes & Audio Lip-Sync
// ============================================================================

struct MorphDelta {
    u32 vertex_idx = 0u;
    Vec3 delta_pos{};
};

struct MorphTarget {
    std::string name;
    std::vector<MorphDelta> deltas;
};

inline void apply_morph_targets(
    const std::vector<Vec3>& base_verts,
    const std::vector<MorphTarget>& targets,
    const std::vector<f32>& weights,
    std::vector<Vec3>& out_verts) {
    out_verts = base_verts;
    const usize count = (targets.size() < weights.size()) ? targets.size() : weights.size();
    const usize vert_count = out_verts.size();

    for (usize t = 0; t < count; ++t) {
        const f32 raw_w = weights[t];
        if (!std::isfinite(raw_w)) {
            continue;
        }
        const f32 w = std::clamp(raw_w, 0.0f, 1.0f);
        if (w <= 0.0f) {
            continue;
        }
        for (const MorphDelta& d : targets[t].deltas) {
            if (static_cast<usize>(d.vertex_idx) < vert_count) {
                Vec3& v = out_verts[d.vertex_idx];
                v.x += d.delta_pos.x * w;
                v.y += d.delta_pos.y * w;
                v.z += d.delta_pos.z * w;
            }
        }
    }
}

struct MorphTargetMesh {
    std::vector<Vec3> base_verts;
    std::vector<MorphTarget> targets;

    void evaluate(const std::vector<f32>& weights, std::vector<Vec3>& out_verts) const {
        apply_morph_targets(base_verts, targets, weights, out_verts);
    }
};

[[nodiscard]] inline f32 audio_rms_to_jaw_weight(f32 rms_amplitude) noexcept {
    if (!std::isfinite(rms_amplitude) || rms_amplitude <= 0.0f) {
        return 0.0f;
    }
    constexpr f32 kNoiseFloor = 0.01f;
    constexpr f32 kFullOpenRms = 0.35f;
    const f32 t = std::clamp((rms_amplitude - kNoiseFloor) / (kFullOpenRms - kNoiseFloor), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// ============================================================================
// 5. Active Ragdoll Joint Limits & PD Motor
// ============================================================================

struct ActiveRagdollJoint {
    f32 angle = 0.0f;
    f32 ang_vel = 0.0f;
    f32 min_angle = -1.2f;
    f32 max_angle = 1.2f;
    f32 stiffness = 40.0f;
    f32 damping = 8.0f;
};

inline void step_active_ragdoll_joint(
    ActiveRagdollJoint& j,
    f32 target_angle,
    f32 motor_strength,
    f32 dt) noexcept {
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    if (j.min_angle > j.max_angle) {
        std::swap(j.min_angle, j.max_angle);
    }

    if (!std::isfinite(j.angle)) {
        j.angle = 0.0f;
    }
    if (!std::isfinite(j.ang_vel)) {
        j.ang_vel = 0.0f;
    }

    const f32 safe_target = std::isfinite(target_angle) ? target_angle : j.angle;
    const f32 strength = std::isfinite(motor_strength) ? std::max(0.0f, motor_strength) : 0.0f;
    const f32 clamped_target = std::clamp(safe_target, j.min_angle, j.max_angle);
    const f32 error = clamped_target - j.angle;
    const f32 torque = strength * (j.stiffness * error - j.damping * j.ang_vel);

    // Semi-implicit Euler integration for stability.
    j.ang_vel += torque * dt;
    j.angle += j.ang_vel * dt;

    // Hard angular limits with damped reflection.
    constexpr f32 kRestitution = 0.25f;
    if (j.angle < j.min_angle) {
        j.angle = j.min_angle;
        if (j.ang_vel < 0.0f) {
            j.ang_vel = -j.ang_vel * kRestitution;
        }
    } else if (j.angle > j.max_angle) {
        j.angle = j.max_angle;
        if (j.ang_vel > 0.0f) {
            j.ang_vel = -j.ang_vel * kRestitution;
        }
    }
}

}  // namespace geai::motion
