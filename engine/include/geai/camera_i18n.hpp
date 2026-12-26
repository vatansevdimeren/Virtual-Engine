#pragma once

#include "geai/json.hpp"
#include "geai/procgen.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace geai::cam {

// ============================================================================
// Camera Math Primitives & Deterministic Spring Helpers
// ============================================================================

using Vec2f = geai::Vec2;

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

    constexpr f32 dot(Vec3f rhs) const noexcept { return x * rhs.x + y * rhs.y + z * rhs.z; }
    constexpr f32 length_sq() const noexcept { return x * x + y * y + z * z; }
    f32 length() const noexcept { return std::sqrt(length_sq()); }

    bool is_finite() const noexcept {
        return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
    }
};

constexpr Vec3f operator*(f32 s, Vec3f v) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

static_assert(std::is_trivially_copyable_v<Vec3f>, "Vec3f must be trivially copyable");
static_assert(sizeof(Vec3f) == 12, "Vec3f must be 12 bytes");

namespace detail {

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr f32 kTwoPi = 6.28318530717958647692f;

inline f32 sanitize_f32(f32 v, f32 fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

inline Vec2f sanitize_vec2(Vec2f v, Vec2f fallback = {}) noexcept {
    return {sanitize_f32(v.x, fallback.x), sanitize_f32(v.y, fallback.y)};
}

inline Vec3f sanitize_vec3(Vec3f v, Vec3f fallback = {}) noexcept {
    return {sanitize_f32(v.x, fallback.x), sanitize_f32(v.y, fallback.y), sanitize_f32(v.z, fallback.z)};
}

inline constexpr f32 clamp_f32(f32 v, f32 lo, f32 hi) noexcept {
    if (lo > hi) {
        return (lo + hi) * 0.5f;
    }
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline f32 wrap_angle_rad(f32 angle) noexcept {
    f32 a = sanitize_f32(angle, 0.0f);
    a = std::fmod(a + kPi, kTwoPi);
    if (a < 0.0f) {
        a += kTwoPi;
    }
    return a - kPi;
}

// Sub-stepped semi-implicit Euler spring-damper for deterministic, unconditional stability.
inline void step_spring_1d(f32& value,
                           f32& velocity,
                           f32 target,
                           f32 stiffness,
                           f32 damping,
                           f32 dt) noexcept {
    const f32 safe_dt = clamp_f32(sanitize_f32(dt, 0.0f), 0.0f, 0.25f);
    if (safe_dt <= 0.0f) {
        return;
    }
    const f32 k = std::max(0.0f, sanitize_f32(stiffness, 0.0f));
    const f32 c = std::max(0.0f, sanitize_f32(damping, 0.0f));
    const f32 goal = sanitize_f32(target, value);

    constexpr f32 kMaxSubStep = 1.0f / 240.0f;
    u32 steps = static_cast<u32>(std::ceil(safe_dt / kMaxSubStep));
    if (steps < 1u) {
        steps = 1u;
    } else if (steps > 64u) {
        steps = 64u;
    }
    const f32 h = safe_dt / static_cast<f32>(steps);

    for (u32 i = 0; i < steps; ++i) {
        const f32 accel = k * (goal - value) - c * velocity;
        velocity += accel * h;
        value += velocity * h;
    }

    if (!std::isfinite(value) || !std::isfinite(velocity)) {
        value = goal;
        velocity = 0.0f;
    }
}

inline void step_spring_angle_1d(f32& angle,
                                 f32& velocity,
                                 f32 target_angle,
                                 f32 stiffness,
                                 f32 damping,
                                 f32 dt) noexcept {
    const f32 delta = wrap_angle_rad(target_angle - angle);
    const f32 unwrapped_target = angle + delta;
    step_spring_1d(angle, velocity, unwrapped_target, stiffness, damping, dt);
    angle = wrap_angle_rad(angle);
}

}  // namespace detail

// ============================================================================
// Cinemachine-Style 2D Camera Rig
// ============================================================================

struct FrameResult2D {
    Vec2f center{};
    f32 zoom = 1.0f;
};

struct CameraRig2D {
    // Current smoothed camera state (before shake).
    Vec2f position{};
    Vec2f velocity{};
    f32 zoom = 1.0f;
    f32 zoom_velocity = 0.0f;

    // Spring-damper tuning (critically damped default: c = 2 * sqrt(k)).
    f32 stiffness = 36.0f;
    f32 damping = 12.0f;
    f32 zoom_stiffness = 25.0f;
    f32 zoom_damping = 10.0f;

    // Velocity look-ahead.
    f32 look_ahead_time = 0.25f;
    f32 look_ahead_max_dist = 4.0f;
    f32 look_ahead_smoothing = 8.0f;
    Vec2f look_ahead_offset{};

    // Deadzone half-extents around current camera position.
    f32 deadzone_x = 0.0f;
    f32 deadzone_y = 0.0f;

    // Trauma-based smooth procedural shake (quadratic trauma^2).
    f32 trauma = 0.0f;
    f32 trauma_decay = 1.5f;
    f32 shake_freq = 18.0f;
    f32 max_shake_x = 0.75f;
    f32 max_shake_y = 0.75f;
    f32 max_shake_roll_rad = 0.08f;
    u64 shake_seed = 0xC4A32D01ULL;
    f32 shake_time = 0.0f;

    // Computed shake outputs for the current frame.
    f32 offset_x = 0.0f;
    f32 offset_y = 0.0f;
    f32 roll_rad = 0.0f;

    // World bounds clamping.
    bool has_bounds = false;
    AABB world_bounds{};
    f32 viewport_half_w = 0.0f;
    f32 viewport_half_h = 0.0f;

    // Target-group framing parameters (visible world size at zoom == 1.0f).
    f32 base_view_width = 16.0f;
    f32 base_view_height = 9.0f;
    f32 min_zoom = 0.25f;
    f32 max_zoom = 2.0f;

    void snap_to(Vec2f target) noexcept {
        position = detail::sanitize_vec2(target, position);
        velocity = {};
        look_ahead_offset = {};
        clamp_to_bounds();
    }

    void set_bounds(Vec2f min_pt, Vec2f max_pt) noexcept {
        const Vec2f a = detail::sanitize_vec2(min_pt);
        const Vec2f b = detail::sanitize_vec2(max_pt);
        world_bounds = AABB{Vec2f::min(a, b), Vec2f::max(a, b)};
        has_bounds = true;
        clamp_to_bounds();
    }

    void clear_bounds() noexcept {
        has_bounds = false;
    }

    void add_trauma(f32 amount) noexcept {
        const f32 a = detail::sanitize_f32(amount, 0.0f);
        if (a <= 0.0f) {
            return;
        }
        trauma = detail::clamp_f32(trauma + a, 0.0f, 1.0f);
    }

    Vec2f effective_position() const noexcept {
        return {position.x + offset_x, position.y + offset_y};
    }

    void update(Vec2f target_pos, f32 dt) noexcept {
        update(target_pos, Vec2f{0.0f, 0.0f}, dt);
    }

    void update(Vec2f target_pos, Vec2f target_vel, f32 dt) noexcept {
        const f32 safe_dt = detail::clamp_f32(detail::sanitize_f32(dt, 0.0f), 0.0f, 0.25f);
        const Vec2f safe_target = detail::sanitize_vec2(target_pos, position);
        const Vec2f safe_vel = detail::sanitize_vec2(target_vel, {});

        // 1. Velocity look-ahead with magnitude clamp and exponential smoothing.
        Vec2f desired_look = safe_vel * std::max(0.0f, detail::sanitize_f32(look_ahead_time, 0.0f));
        const f32 max_dist = std::max(0.0f, detail::sanitize_f32(look_ahead_max_dist, 0.0f));
        const f32 look_len_sq = desired_look.length_sq();
        if (max_dist <= 0.0f) {
            desired_look = {};
        } else if (look_len_sq > max_dist * max_dist) {
            desired_look *= (max_dist / std::sqrt(look_len_sq));
        }

        if (safe_dt > 0.0f) {
            const f32 smooth = std::max(0.0f, detail::sanitize_f32(look_ahead_smoothing, 0.0f));
            const f32 alpha = (smooth > 0.0f) ? (1.0f - std::exp(-smooth * safe_dt)) : 1.0f;
            look_ahead_offset += (desired_look - look_ahead_offset) * alpha;
        }

        const Vec2f desired = safe_target + look_ahead_offset;

        // 2. Deadzone evaluation around current camera position.
        const f32 dz_x = std::max(0.0f, detail::sanitize_f32(deadzone_x, 0.0f));
        const f32 dz_y = std::max(0.0f, detail::sanitize_f32(deadzone_y, 0.0f));

        Vec2f goal = position;
        const f32 dx = desired.x - position.x;
        if (dx > dz_x) {
            goal.x = desired.x - dz_x;
        } else if (dx < -dz_x) {
            goal.x = desired.x + dz_x;
        } else {
            // Inside horizontal deadzone: keep position anchored cleanly.
            goal.x = position.x;
        }

        const f32 dy = desired.y - position.y;
        if (dy > dz_y) {
            goal.y = desired.y - dz_y;
        } else if (dy < -dz_y) {
            goal.y = desired.y + dz_y;
        } else {
            goal.y = position.y;
        }

        // 3. Spring-damper follow.
        detail::step_spring_1d(position.x, velocity.x, goal.x, stiffness, damping, safe_dt);
        detail::step_spring_1d(position.y, velocity.y, goal.y, stiffness, damping, safe_dt);

        // 4. World bounds clamping.
        clamp_to_bounds();

        // 5. Trauma decay & smooth quadratic shake.
        update_shake(safe_dt);
    }

    // Computes center & zoom to keep multiple actors cleanly inside the view with padding.
    FrameResult2D frame_target_group(const Vec2f* pts, usize count, f32 padding = 1.0f) const noexcept {
        FrameResult2D result{position, zoom};
        if (!pts || count == 0u) {
            return result;
        }

        f32 min_x = std::numeric_limits<f32>::infinity();
        f32 max_x = -std::numeric_limits<f32>::infinity();
        f32 min_y = std::numeric_limits<f32>::infinity();
        f32 max_y = -std::numeric_limits<f32>::infinity();
        usize valid_count = 0u;

        for (usize i = 0; i < count; ++i) {
            if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y)) {
                continue;
            }
            if (pts[i].x < min_x) min_x = pts[i].x;
            if (pts[i].x > max_x) max_x = pts[i].x;
            if (pts[i].y < min_y) min_y = pts[i].y;
            if (pts[i].y > max_y) max_y = pts[i].y;
            ++valid_count;
        }

        if (valid_count == 0u) {
            return result;
        }

        result.center = {(min_x + max_x) * 0.5f, (min_y + max_y) * 0.5f};

        const f32 pad = std::max(0.0f, detail::sanitize_f32(padding, 0.0f));
        const f32 req_w = (max_x - min_x) + 2.0f * pad;
        const f32 req_h = (max_y - min_y) + 2.0f * pad;

        const f32 safe_min_z = std::max(1e-3f, detail::sanitize_f32(min_zoom, 0.25f));
        const f32 safe_max_z = std::max(safe_min_z, detail::sanitize_f32(max_zoom, 2.0f));
        const f32 view_w = std::max(1e-3f, detail::sanitize_f32(base_view_width, 16.0f));
        const f32 view_h = std::max(1e-3f, detail::sanitize_f32(base_view_height, 9.0f));

        const f32 zx = (req_w > 1e-5f) ? (view_w / req_w) : safe_max_z;
        const f32 zy = (req_h > 1e-5f) ? (view_h / req_h) : safe_max_z;
        result.zoom = detail::clamp_f32(std::min(zx, zy), safe_min_z, safe_max_z);
        return result;
    }

    // Convenience helper: frames a target group and advances both position & zoom springs.
    FrameResult2D update_target_group(const Vec2f* pts, usize count, f32 padding, f32 dt) noexcept {
        const FrameResult2D framed = frame_target_group(pts, count, padding);
        const f32 safe_dt = detail::clamp_f32(detail::sanitize_f32(dt, 0.0f), 0.0f, 0.25f);
        detail::step_spring_1d(zoom, zoom_velocity, framed.zoom, zoom_stiffness, zoom_damping, safe_dt);
        const f32 safe_min_z = std::max(1e-3f, detail::sanitize_f32(min_zoom, 0.25f));
        const f32 safe_max_z = std::max(safe_min_z, detail::sanitize_f32(max_zoom, 2.0f));
        zoom = detail::clamp_f32(zoom, safe_min_z, safe_max_z);
        update(framed.center, Vec2f{0.0f, 0.0f}, safe_dt);
        return framed;
    }

private:
    void clamp_to_bounds() noexcept {
        if (!has_bounds) {
            return;
        }
        const f32 half_w = std::max(0.0f, detail::sanitize_f32(viewport_half_w, 0.0f));
        const f32 half_h = std::max(0.0f, detail::sanitize_f32(viewport_half_h, 0.0f));

        const f32 lo_x = world_bounds.min.x + half_w;
        const f32 hi_x = world_bounds.max.x - half_w;
        const f32 clamped_x = detail::clamp_f32(position.x, lo_x, hi_x);
        if (clamped_x != position.x) {
            position.x = clamped_x;
            velocity.x = 0.0f;
        }

        const f32 lo_y = world_bounds.min.y + half_h;
        const f32 hi_y = world_bounds.max.y - half_h;
        const f32 clamped_y = detail::clamp_f32(position.y, lo_y, hi_y);
        if (clamped_y != position.y) {
            position.y = clamped_y;
            velocity.y = 0.0f;
        }
    }

    void update_shake(f32 dt) noexcept {
        shake_time += dt;
        const f32 decay = std::max(0.0f, detail::sanitize_f32(trauma_decay, 0.0f));
        trauma = detail::clamp_f32(trauma - decay * dt, 0.0f, 1.0f);

        if (trauma <= 0.0f) {
            offset_x = 0.0f;
            offset_y = 0.0f;
            roll_rad = 0.0f;
            return;
        }

        const f32 shake = trauma * trauma;
        const f32 t = shake_time * std::max(0.0f, detail::sanitize_f32(shake_freq, 18.0f));
        const f32 nx = procgen::gradient_noise_2d(t, 0.37f, shake_seed);
        const f32 ny = procgen::gradient_noise_2d(t, 13.73f, splitmix64(shake_seed + 1ULL));
        const f32 nr = procgen::gradient_noise_2d(t, 29.19f, splitmix64(shake_seed + 2ULL));

        offset_x = nx * max_shake_x * shake;
        offset_y = ny * max_shake_y * shake;
        roll_rad = nr * max_shake_roll_rad * shake;
    }
};

// ============================================================================
// Cinemachine-Style 3D Orbit / Follow Camera Rig
// ============================================================================

struct CameraPose3D {
    Vec3f pos{};
    Vec3f look_at{};
    f32 roll_rad = 0.0f;
};

struct CameraRig3D {
    // Current smoothed orbit/follow state.
    Vec3f target{};
    Vec3f target_velocity{};
    f32 yaw = 0.0f;
    f32 yaw_velocity = 0.0f;
    f32 pitch = 0.35f;
    f32 pitch_velocity = 0.0f;
    f32 distance = 8.0f;
    f32 distance_velocity = 0.0f;

    // Spring-damper tuning.
    f32 follow_stiffness = 36.0f;
    f32 follow_damping = 12.0f;
    f32 orbit_stiffness = 49.0f;
    f32 orbit_damping = 14.0f;

    // Orbit limits.
    f32 min_pitch = -1.45f;
    f32 max_pitch = 1.45f;
    f32 min_distance = 0.5f;
    f32 max_distance = 200.0f;

    // Trauma-based smooth shake (quadratic trauma^2).
    f32 trauma = 0.0f;
    f32 trauma_decay = 1.5f;
    f32 shake_freq = 18.0f;
    f32 max_shake_pos = 0.35f;
    f32 max_shake_roll_rad = 0.05f;
    u64 shake_seed = 0xC4A33D01ULL;
    f32 shake_time = 0.0f;

    // Computed outputs.
    Vec3f pos{0.0f, 0.0f, 8.0f};
    Vec3f look_at{};
    f32 roll_rad = 0.0f;

    void add_trauma(f32 amount) noexcept {
        const f32 a = detail::sanitize_f32(amount, 0.0f);
        if (a <= 0.0f) {
            return;
        }
        trauma = detail::clamp_f32(trauma + a, 0.0f, 1.0f);
    }

    void snap_to(Vec3f desired_target,
                 f32 desired_yaw,
                 f32 desired_pitch,
                 f32 desired_distance) noexcept {
        target = detail::sanitize_vec3(desired_target, target);
        target_velocity = {};
        yaw = detail::wrap_angle_rad(desired_yaw);
        yaw_velocity = 0.0f;
        pitch = detail::clamp_f32(detail::sanitize_f32(desired_pitch, pitch), min_pitch, max_pitch);
        pitch_velocity = 0.0f;
        distance = detail::clamp_f32(detail::sanitize_f32(desired_distance, distance), min_distance, max_distance);
        distance_velocity = 0.0f;
        compute_pose(0.0f);
    }

    CameraPose3D update(Vec3f desired_target,
                        f32 desired_yaw,
                        f32 desired_pitch,
                        f32 desired_distance,
                        f32 dt) noexcept {
        const f32 safe_dt = detail::clamp_f32(detail::sanitize_f32(dt, 0.0f), 0.0f, 0.25f);
        const Vec3f safe_target = detail::sanitize_vec3(desired_target, target);
        const f32 safe_yaw = detail::wrap_angle_rad(desired_yaw);
        const f32 safe_pitch = detail::clamp_f32(detail::sanitize_f32(desired_pitch, pitch), min_pitch, max_pitch);
        const f32 safe_dist = detail::clamp_f32(detail::sanitize_f32(desired_distance, distance), min_distance, max_distance);

        detail::step_spring_1d(target.x, target_velocity.x, safe_target.x, follow_stiffness, follow_damping, safe_dt);
        detail::step_spring_1d(target.y, target_velocity.y, safe_target.y, follow_stiffness, follow_damping, safe_dt);
        detail::step_spring_1d(target.z, target_velocity.z, safe_target.z, follow_stiffness, follow_damping, safe_dt);

        detail::step_spring_angle_1d(yaw, yaw_velocity, safe_yaw, orbit_stiffness, orbit_damping, safe_dt);
        detail::step_spring_1d(pitch, pitch_velocity, safe_pitch, orbit_stiffness, orbit_damping, safe_dt);
        detail::step_spring_1d(distance, distance_velocity, safe_dist, orbit_stiffness, orbit_damping, safe_dt);

        pitch = detail::clamp_f32(pitch, min_pitch, max_pitch);
        distance = detail::clamp_f32(distance, min_distance, max_distance);

        compute_pose(safe_dt);
        return pose();
    }

    CameraPose3D pose() const noexcept {
        return {pos, look_at, roll_rad};
    }

private:
    void compute_pose(f32 dt) noexcept {
        shake_time += dt;
        const f32 decay = std::max(0.0f, detail::sanitize_f32(trauma_decay, 0.0f));
        trauma = detail::clamp_f32(trauma - decay * dt, 0.0f, 1.0f);

        Vec3f shake_offset{};
        roll_rad = 0.0f;
        if (trauma > 0.0f) {
            const f32 shake = trauma * trauma;
            const f32 t = shake_time * std::max(0.0f, detail::sanitize_f32(shake_freq, 18.0f));
            const f32 nx = procgen::gradient_noise_2d(t, 1.13f, shake_seed);
            const f32 ny = procgen::gradient_noise_2d(t, 11.47f, splitmix64(shake_seed + 1ULL));
            const f32 nz = procgen::gradient_noise_2d(t, 23.81f, splitmix64(shake_seed + 2ULL));
            const f32 nr = procgen::gradient_noise_2d(t, 37.29f, splitmix64(shake_seed + 3ULL));

            shake_offset = Vec3f{nx, ny, nz} * (max_shake_pos * shake);
            roll_rad = nr * max_shake_roll_rad * shake;
        }

        const f32 cp = std::cos(pitch);
        const f32 sp = std::sin(pitch);
        const f32 cy = std::cos(yaw);
        const f32 sy = std::sin(yaw);

        const Vec3f orbit_offset{
            distance * cp * sy,
            distance * sp,
            distance * cp * cy,
        };

        pos = target + orbit_offset + shake_offset;
        look_at = target + shake_offset * 0.25f;
    }
};

}  // namespace geai::cam

// ============================================================================
// Localization / i18n Table (Flat JSON + Safe {var} Placeholder Formatting)
// ============================================================================

namespace geai::i18n {

namespace detail {

struct TransparentStringHash {
    using is_transparent = void;

    usize operator()(std::string_view sv) const noexcept {
        return static_cast<usize>(fnv1a_64(sv.data(), sv.size()));
    }
    usize operator()(const std::string& s) const noexcept {
        return (*this)(std::string_view{s});
    }
};

struct TransparentStringEqual {
    using is_transparent = void;

    bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

}  // namespace detail

class LocaleTable {
public:
    LocaleTable() = default;

    void clear() noexcept {
        entries_.clear();
    }

    usize size() const noexcept {
        return entries_.size();
    }

    void set_fallback(const LocaleTable* fallback) noexcept {
        fallback_ = (fallback == this) ? nullptr : fallback;
    }

    const LocaleTable* fallback() const noexcept {
        return fallback_;
    }

    void set(std::string key, std::string value) {
        entries_[std::move(key)] = std::move(value);
    }

    bool has(std::string_view key) const noexcept {
        return entries_.find(key) != entries_.end();
    }

    // Loads a flat JSON object of {"key": "value"} string entries.
    // On failure, leaves the table unchanged and optionally writes an error description.
    bool load_json(std::string_view json_text, std::string* out_error = nullptr) {
        json::Value doc;
        json::ParseError err;
        if (!json::parse(json_text, doc, err)) {
            if (out_error) {
                *out_error = err.message;
            }
            return false;
        }
        if (!doc.is_object()) {
            if (out_error) {
                *out_error = "Locale JSON root must be an object";
            }
            return false;
        }

        MapType next;
        next.reserve(doc.size());
        const auto& keys = doc.keys();
        const auto& items = doc.items();
        for (usize i = 0; i < items.size(); ++i) {
            if (!items[i].is_string()) {
                if (out_error) {
                    *out_error = "Locale entry '" + keys[i] + "' must be a string";
                }
                return false;
            }
            next.emplace(keys[i], items[i].as_string());
        }

        entries_ = std::move(next);
        return true;
    }

    // Translates key using this table, then fallback chain, or returns key itself if missing.
    std::string_view tr(std::string_view key) const noexcept {
        const LocaleTable* cur = this;
        for (u32 depth = 0; cur != nullptr && depth < 16u; ++depth) {
            const auto it = cur->entries_.find(key);
            if (it != cur->entries_.end()) {
                return it->second;
            }
            cur = cur->fallback_;
            if (cur == this) {
                break;
            }
        }
        return key;
    }

    // Formats tr(key) by replacing {var} placeholders from args without re-scanning replacements.
    // Escaped braces "{{" and "}}" emit literal '{' and '}'. Unknown placeholders stay intact.
    std::string format(std::string_view key,
                       std::span<const std::pair<std::string_view, std::string_view>> args) const {
        const std::string_view tmpl = tr(key);
        std::string out;
        out.reserve(tmpl.size() + 32u);

        usize i = 0u;
        const usize n = tmpl.size();
        while (i < n) {
            const char ch = tmpl[i];
            if (ch == '{') {
                if (i + 1u < n && tmpl[i + 1u] == '{') {
                    out.push_back('{');
                    i += 2u;
                    continue;
                }
                usize close = i + 1u;
                bool found_close = false;
                while (close < n) {
                    if (tmpl[close] == '}') {
                        found_close = true;
                        break;
                    }
                    if (tmpl[close] == '{') {
                        break;
                    }
                    ++close;
                }
                if (found_close) {
                    const std::string_view var_name = tmpl.substr(i + 1u, close - (i + 1u));
                    bool matched = false;
                    for (const auto& kv : args) {
                        if (kv.first == var_name) {
                            out.append(kv.second);
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        out.append(tmpl.substr(i, close - i + 1u));
                    }
                    i = close + 1u;
                    continue;
                }
                out.push_back('{');
                ++i;
            } else if (ch == '}' && i + 1u < n && tmpl[i + 1u] == '}') {
                out.push_back('}');
                i += 2u;
            } else {
                out.push_back(ch);
                ++i;
            }
        }
        return out;
    }

private:
    using MapType = std::unordered_map<std::string,
                                       std::string,
                                       detail::TransparentStringHash,
                                       detail::TransparentStringEqual>;
    MapType entries_{};
    const LocaleTable* fallback_ = nullptr;
};

}  // namespace geai::i18n

// ============================================================================
// Chrome-Trace / Perfetto Fixed-Capacity Ring Frame Profiler
// ============================================================================

namespace geai::prof {

struct TraceEvent {
    const char* name = nullptr;
    u64 start_us = 0;
    u64 dur_us = 0;
    u32 tid = 0;
};

static_assert(std::is_trivially_copyable_v<TraceEvent>, "TraceEvent must be trivially copyable");

template <usize Capacity = 1024u>
class BasicFrameProfiler {
    static_assert(Capacity > 0u, "BasicFrameProfiler Capacity must be > 0");

public:
    static constexpr usize kCapacity = Capacity;

    constexpr BasicFrameProfiler() noexcept = default;

    void record(const char* name, u64 start_us, u64 dur_us, u32 tid = 0u) noexcept {
        events_[write_index_] = TraceEvent{name ? name : "", start_us, dur_us, tid};
        write_index_ = (write_index_ + 1u) % Capacity;
        if (count_ < Capacity) {
            ++count_;
        }
        ++total_recorded_;
    }

    void clear() noexcept {
        write_index_ = 0u;
        count_ = 0u;
        total_recorded_ = 0u;
        events_[0] = TraceEvent{};
    }

    usize count() const noexcept { return count_; }
    constexpr usize capacity() const noexcept { return Capacity; }
    u64 total_recorded() const noexcept { return total_recorded_; }

    // Chronological access: index 0 is the oldest retained event in the ring.
    const TraceEvent& at(usize logical_index) const noexcept {
        if (count_ == 0u) {
            return events_[0];
        }
        const usize start = (count_ == Capacity) ? write_index_ : 0u;
        const usize idx = (start + (logical_index % count_)) % Capacity;
        return events_[idx];
    }

    // Exports {"traceEvents":[...]} compatible with chrome://tracing and Perfetto.
    std::string export_chrome_trace_json(u32 pid = 1u) const {
        std::string out;
        out.reserve(32u + count_ * 96u);
        out.append("{\"traceEvents\":[");

        const usize start = (count_ == Capacity) ? write_index_ : 0u;
        for (usize i = 0; i < count_; ++i) {
            if (i > 0u) {
                out.push_back(',');
            }
            const TraceEvent& ev = events_[(start + i) % Capacity];
            out.append("{\"name\":");
            json::append_quoted(out, ev.name ? ev.name : "");
            out.append(",\"ph\":\"X\",\"ts\":");
            out.append(std::to_string(ev.start_us));
            out.append(",\"dur\":");
            out.append(std::to_string(ev.dur_us));
            out.append(",\"pid\":");
            out.append(std::to_string(pid));
            out.append(",\"tid\":");
            out.append(std::to_string(ev.tid));
            out.push_back('}');
        }

        out.append("]}");
        return out;
    }

private:
    std::array<TraceEvent, Capacity> events_{};
    usize write_index_ = 0u;
    usize count_ = 0u;
    u64 total_recorded_ = 0u;
};

using FrameProfiler = BasicFrameProfiler<1024u>;

}  // namespace geai::prof
