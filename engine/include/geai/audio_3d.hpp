#pragma once

#include "geai/types.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

namespace geai::audio3d {

// ============================================================================
// 3D Spatial Audio Primitives & Solver (Tasks 75-80)
// Left-handed coordinate system: +X right, +Y up, +Z forward.
// ============================================================================

struct Vec3 {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
};

static_assert(std::is_trivially_copyable_v<Vec3>, "Vec3 must be trivially copyable");

enum class RolloffModel : u8 {
    InverseDistance,
    Linear,
    Exponential,
};

struct Listener3D {
    Vec3 pos{};
    Vec3 vel{};
    Vec3 forward{0.0f, 0.0f, 1.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    f32 speed_of_sound = 343.0f;
    f32 doppler_factor = 1.0f;
};

struct Emitter3D {
    Vec3 pos{};
    Vec3 vel{};
    f32 min_dist = 1.0f;
    f32 max_dist = 50.0f;
    f32 rolloff = 1.0f;
    f32 base_gain = 1.0f;
    f32 occlusion = 0.0f;  // 0.0 = open line of sight, 1.0 = fully occluded
    RolloffModel model = RolloffModel::InverseDistance;
};

struct SpatialMixParams {
    f32 gain = 0.0f;
    f32 left_gain = 0.0f;
    f32 right_gain = 0.0f;
    f32 pan = 0.0f;
    f32 pitch = 1.0f;
    f32 lpf_cutoff_hz = 20000.0f;
    bool audible = false;
};

namespace detail {

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr f32 kOpenLpfHz = 20000.0f;
inline constexpr f32 kOccludedLpfHz = 900.0f;
inline constexpr f32 kMinDopplerPitch = 0.5f;
inline constexpr f32 kMaxDopplerPitch = 2.0f;
inline constexpr f32 kAudibleThreshold = 1e-4f;
inline constexpr f32 kEpsilon = 1e-6f;
inline constexpr f32 kEpsilonSq = 1e-12f;

[[nodiscard]] constexpr Vec3 sub(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

[[nodiscard]] constexpr f32 dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

[[nodiscard]] constexpr f32 length_sq(Vec3 v) noexcept {
    return dot(v, v);
}

[[nodiscard]] inline f32 clamp_finite(f32 v, f32 lo, f32 hi, f32 fallback) noexcept {
    if (!std::isfinite(v)) {
        return fallback;
    }
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

[[nodiscard]] inline Vec3 normalize_or(Vec3 v, Vec3 fallback) noexcept {
    const f32 len_sq = length_sq(v);
    if (!std::isfinite(len_sq) || len_sq <= kEpsilonSq) {
        return fallback;
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    return {v.x * inv_len, v.y * inv_len, v.z * inv_len};
}

[[nodiscard]] inline f32 compute_attenuation(f32 dist, const Emitter3D& emitter) noexcept {
    const f32 min_d = (std::isfinite(emitter.min_dist) && emitter.min_dist > 1e-4f)
                          ? emitter.min_dist
                          : 1e-4f;
    const f32 max_d = (std::isfinite(emitter.max_dist) && emitter.max_dist > min_d)
                          ? emitter.max_dist
                          : min_d;
    const f32 rolloff = (std::isfinite(emitter.rolloff) && emitter.rolloff >= 0.0f)
                            ? emitter.rolloff
                            : 0.0f;

    const f32 d = clamp_finite(dist, min_d, max_d, max_d);
    f32 atten = 1.0f;

    switch (emitter.model) {
        case RolloffModel::InverseDistance: {
            const f32 denom = min_d + rolloff * (d - min_d);
            atten = (denom > kEpsilon) ? (min_d / denom) : 1.0f;
            break;
        }
        case RolloffModel::Linear: {
            const f32 span = max_d - min_d;
            if (span <= kEpsilon) {
                atten = (dist <= min_d) ? 1.0f : 0.0f;
            } else {
                atten = 1.0f - rolloff * ((d - min_d) / span);
            }
            break;
        }
        case RolloffModel::Exponential: {
            atten = std::pow(d / min_d, -rolloff);
            break;
        }
    }

    return clamp_finite(atten, 0.0f, 1.0f, 0.0f);
}

[[nodiscard]] inline f32 compute_doppler_pitch(const Listener3D& listener,
                                               const Emitter3D& emitter,
                                               Vec3 dir_to_emitter,
                                               bool has_dir) noexcept {
    if (!has_dir) {
        return 1.0f;
    }

    const f32 c = listener.speed_of_sound;
    const f32 factor = clamp_finite(listener.doppler_factor, 0.0f, 10.0f, 0.0f);
    if (!std::isfinite(c) || c <= 1e-3f || factor <= 0.0f) {
        return 1.0f;
    }

    // Clamp projected speeds below speed of sound to keep Doppler physically bounded.
    const f32 max_speed = 0.5f * c;
    const f32 v_listener = clamp_finite(dot(listener.vel, dir_to_emitter) * factor,
                                        -max_speed, max_speed, 0.0f);
    const f32 v_emitter = clamp_finite(dot(emitter.vel, dir_to_emitter) * factor,
                                       -max_speed, max_speed, 0.0f);

    const f32 denom = c + v_emitter;
    if (denom <= kEpsilon) {
        return kMaxDopplerPitch;
    }

    const f32 raw_pitch = (c + v_listener) / denom;
    return clamp_finite(raw_pitch, kMinDopplerPitch, kMaxDopplerPitch, 1.0f);
}

}  // namespace detail

[[nodiscard]] inline SpatialMixParams solve_spatial_3d(const Listener3D& listener,
                                                       const Emitter3D& emitter) noexcept {
    SpatialMixParams out{};

    const Vec3 forward = detail::normalize_or(listener.forward, {0.0f, 0.0f, 1.0f});
    const Vec3 up = detail::normalize_or(listener.up, {0.0f, 1.0f, 0.0f});
    // Left-handed basis: right = cross(up, forward).
    const Vec3 right = detail::normalize_or(detail::cross(up, forward), {1.0f, 0.0f, 0.0f});

    const Vec3 delta = detail::sub(emitter.pos, listener.pos);
    if (!std::isfinite(delta.x) || !std::isfinite(delta.y) || !std::isfinite(delta.z)) {
        return out;
    }
    const f32 dist_sq = detail::length_sq(delta);
    f32 dist = 0.0f;
    bool has_dir = false;
    if (!std::isfinite(dist_sq)) {
        dist = std::numeric_limits<f32>::infinity();
        has_dir = false;
    } else if (dist_sq > 0.0f) {
        dist = std::sqrt(dist_sq);
        has_dir = dist > detail::kEpsilon;
    }
    const Vec3 dir = has_dir ? Vec3{delta.x / dist, delta.y / dist, delta.z / dist}
                             : Vec3{0.0f, 0.0f, 0.0f};

    // Distance attenuation.
    const f32 atten = detail::compute_attenuation(dist, emitter);

    // Occlusion attenuation & low-pass cutoff (20 kHz open -> 900 Hz occluded).
    const f32 occ = detail::clamp_finite(emitter.occlusion, 0.0f, 1.0f, 0.0f);
    const f32 occ_gain = 1.0f - 0.85f * occ;
    out.lpf_cutoff_hz = detail::kOpenLpfHz * std::pow(detail::kOccludedLpfHz / detail::kOpenLpfHz, occ);

    const f32 base_gain = (std::isfinite(emitter.base_gain) && emitter.base_gain > 0.0f)
                              ? emitter.base_gain
                              : 0.0f;
    out.gain = detail::clamp_finite(base_gain * atten * occ_gain, 0.0f, 1.0f, 0.0f);
    out.audible = out.gain > detail::kAudibleThreshold;

    // Constant-power stereo panning from listener right-vector azimuth.
    out.pan = has_dir ? detail::clamp_finite(detail::dot(dir, right), -1.0f, 1.0f, 0.0f) : 0.0f;
    const f32 angle = (out.pan + 1.0f) * 0.25f * detail::kPi;
    out.left_gain = out.gain * std::cos(angle);
    out.right_gain = out.gain * std::sin(angle);

    // Physically bounded Doppler pitch shift.
    out.pitch = detail::compute_doppler_pitch(listener, emitter, dir, has_dir);

    return out;
}

}  // namespace geai::audio3d
