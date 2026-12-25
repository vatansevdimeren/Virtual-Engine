#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>

namespace geai::vehicle {

// ============================================================================
// Constants & Wheel Layout
// ============================================================================

inline constexpr usize kWheelCount = 4u;
inline constexpr usize kGearCount = 6u;

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr f32 kTwoPi = 6.28318530717958647692f;
inline constexpr f32 kGravity = 9.81f;
inline constexpr f32 kIdleRpm = 900.0f;
inline constexpr f32 kWheelRadius = 0.34f;
inline constexpr f32 kFinalDrive = 3.50f;
inline constexpr f32 kRollingResistance = 0.015f;
inline constexpr f32 kNitroBurnRate = 25.0f;
inline constexpr f32 kMaxSubstepDt = 1.0f / 60.0f;

enum WheelIndex : usize {
    kWheelFL = 0u,  // Front-Left
    kWheelFR = 1u,  // Front-Right
    kWheelRL = 2u,  // Rear-Left
    kWheelRR = 3u,  // Rear-Right
};

// ============================================================================
// Helpers
// ============================================================================

namespace detail {

inline f32 finite_or(f32 value, f32 fallback) noexcept {
    return std::isfinite(value) ? value : fallback;
}

inline f32 wrap_angle(f32 rad) noexcept {
    if (!std::isfinite(rad)) {
        return 0.0f;
    }
    f32 a = std::fmod(rad + kPi, kTwoPi);
    if (a < 0.0f) {
        a += kTwoPi;
    }
    return a - kPi;
}

}  // namespace detail

// ============================================================================
// Configuration & Input
// ============================================================================

struct VehicleConfig {
    f32 mass = 1350.0f;
    f32 wheelbase = 2.65f;
    f32 track_width = 1.65f;
    f32 max_engine_force = 9500.0f;
    f32 brake_force = 14000.0f;
    f32 max_steer_rad = 0.55f;
    f32 drag_coeff = 0.35f;
    f32 downforce_coeff = 0.25f;
    f32 lateral_grip = 12.0f;
    f32 drift_grip = 2.8f;
    f32 suspension_rest = 0.45f;
    f32 suspension_stiffness = 28000.0f;
    f32 suspension_damping = 3800.0f;
    f32 gear_ratios[kGearCount] = {3.40f, 2.25f, 1.60f, 1.22f, 0.96f, 0.78f};
    f32 redline_rpm = 7500.0f;
    f32 nitro_force = 7500.0f;
    f32 nitro_capacity = 100.0f;
};

struct VehicleInput {
    f32 throttle = 0.0f;    // [-1..1]
    f32 steer = 0.0f;       // [-1..1] (-1 = left, +1 = right)
    f32 brake = 0.0f;       // [0..1]
    bool handbrake = false;
    bool nitro = false;
};

// ============================================================================
// 4-Wheel Vehicle Body & Deterministic Dynamics
// ============================================================================

struct VehicleBody {
    VehicleConfig config{};

    // Primary kinematic & powertrain state
    gpu::Vec3 pos{0.0f, 0.35f, 0.0f};
    gpu::Vec3 vel{0.0f, 0.0f, 0.0f};
    f32 yaw = 0.0f;
    f32 yaw_rate = 0.0f;
    f32 speed_mps = 0.0f;
    f32 rpm = kIdleRpm;
    i32 gear = 1;
    f32 slip_angle_rad = 0.0f;
    f32 nitro_remaining = 100.0f;
    f32 wheel_compression[kWheelCount] = {0.0f, 0.0f, 0.0f, 0.0f};  // Normalized [0..1]
    u32 wheels_grounded = 0u;

    // Derived attitude & internal state
    f32 pitch = 0.0f;
    f32 roll = 0.0f;
    bool nitro_active = false;
    f32 prev_wheel_compression[kWheelCount] = {0.0f, 0.0f, 0.0f, 0.0f};
    f32 shift_cooldown = 0.0f;

    VehicleBody() noexcept = default;

    explicit VehicleBody(const VehicleConfig& cfg) noexcept
        : config(cfg),
          nitro_remaining(std::max(0.0f, detail::finite_or(cfg.nitro_capacity, 0.0f))) {}

    void reset(const gpu::Vec3& start_pos = {0.0f, 0.35f, 0.0f}, f32 start_yaw = 0.0f) noexcept {
        pos = {
            detail::finite_or(start_pos.x, 0.0f),
            detail::finite_or(start_pos.y, 0.35f),
            detail::finite_or(start_pos.z, 0.0f),
        };
        vel = {0.0f, 0.0f, 0.0f};
        yaw = detail::wrap_angle(start_yaw);
        yaw_rate = 0.0f;
        speed_mps = 0.0f;
        rpm = kIdleRpm;
        gear = 1;
        slip_angle_rad = 0.0f;
        nitro_remaining = std::max(0.0f, detail::finite_or(config.nitro_capacity, 0.0f));
        wheels_grounded = 0u;
        pitch = 0.0f;
        roll = 0.0f;
        nitro_active = false;
        shift_cooldown = 0.0f;
        for (usize i = 0u; i < kWheelCount; ++i) {
            wheel_compression[i] = 0.0f;
            prev_wheel_compression[i] = 0.0f;
        }
    }

    gpu::Vec3 forward() const noexcept {
        return {std::sin(yaw), 0.0f, std::cos(yaw)};
    }

    gpu::Vec3 right() const noexcept {
        return {std::cos(yaw), 0.0f, -std::sin(yaw)};
    }

    gpu::Vec3 wheel_world_pos(usize wheel_index) const noexcept {
        const f32 half_track = 0.5f * std::max(0.5f, detail::finite_or(config.track_width, 1.65f));
        const f32 half_base = 0.5f * std::max(0.5f, detail::finite_or(config.wheelbase, 2.65f));
        const f32 lx = (wheel_index == kWheelFR || wheel_index == kWheelRR) ? half_track : -half_track;
        const f32 lz = (wheel_index == kWheelFL || wheel_index == kWheelFR) ? half_base : -half_base;
        const gpu::Vec3 fwd = forward();
        const gpu::Vec3 rgt = right();
        return {
            pos.x + rgt.x * lx + fwd.x * lz,
            pos.y,
            pos.z + rgt.z * lx + fwd.z * lz,
        };
    }

    template <typename HeightQueryFn>
    void step(const VehicleInput& in, f32 dt, HeightQueryFn&& terrain_height_fn) {
        if (!std::isfinite(dt) || dt <= 0.0f) {
            return;
        }

        const f32 clamped_dt = std::min(dt, 0.25f);
        u32 substeps = 1u;
        if (clamped_dt > kMaxSubstepDt) {
            substeps = static_cast<u32>(std::ceil(clamped_dt / kMaxSubstepDt));
            substeps = std::clamp(substeps, 1u, 16u);
        }
        const f32 sub_dt = clamped_dt / static_cast<f32>(substeps);

        for (u32 s = 0u; s < substeps; ++s) {
            step_substep(in, sub_dt, terrain_height_fn);
        }
    }

    void step(const VehicleInput& in, f32 dt) {
        step(in, dt, [](f32, f32) noexcept { return 0.0f; });
    }

private:
    template <typename HeightQueryFn>
    void step_substep(const VehicleInput& in, f32 dt, HeightQueryFn& terrain_height_fn) {
        // 1. Sanitize configuration and inputs
        const f32 mass = std::max(100.0f, detail::finite_or(config.mass, 1350.0f));
        const f32 wheelbase = std::max(0.5f, detail::finite_or(config.wheelbase, 2.65f));
        const f32 track_width = std::max(0.5f, detail::finite_or(config.track_width, 1.65f));
        const f32 max_engine = std::max(0.0f, detail::finite_or(config.max_engine_force, 9500.0f));
        const f32 brake_force = std::max(0.0f, detail::finite_or(config.brake_force, 14000.0f));
        const f32 max_steer = std::clamp(detail::finite_or(config.max_steer_rad, 0.55f), 0.05f, 1.2f);
        const f32 drag_coeff = std::max(0.0f, detail::finite_or(config.drag_coeff, 0.35f));
        const f32 downforce_coeff = std::max(0.0f, detail::finite_or(config.downforce_coeff, 0.25f));
        const f32 lateral_grip = std::max(0.1f, detail::finite_or(config.lateral_grip, 12.0f));
        const f32 drift_grip = std::max(0.1f, detail::finite_or(config.drift_grip, 2.8f));
        const f32 susp_rest = std::max(0.05f, detail::finite_or(config.suspension_rest, 0.45f));
        const f32 susp_k = std::max(0.0f, detail::finite_or(config.suspension_stiffness, 28000.0f));
        const f32 susp_c = std::max(0.0f, detail::finite_or(config.suspension_damping, 3800.0f));
        const f32 redline = std::max(2500.0f, detail::finite_or(config.redline_rpm, 7500.0f));
        const f32 nitro_force = std::max(0.0f, detail::finite_or(config.nitro_force, 7500.0f));
        const f32 nitro_cap = std::max(0.0f, detail::finite_or(config.nitro_capacity, 100.0f));

        const f32 throttle = std::clamp(detail::finite_or(in.throttle, 0.0f), -1.0f, 1.0f);
        const f32 steer = std::clamp(detail::finite_or(in.steer, 0.0f), -1.0f, 1.0f);
        const f32 brake = std::clamp(detail::finite_or(in.brake, 0.0f), 0.0f, 1.0f);

        nitro_remaining = std::clamp(detail::finite_or(nitro_remaining, 0.0f), 0.0f, nitro_cap);
        gear = std::clamp(gear, 1, static_cast<i32>(kGearCount));
        shift_cooldown = std::max(0.0f, shift_cooldown - dt);

        // 2. Local horizontal basis
        gpu::Vec3 fwd = forward();
        gpu::Vec3 rgt = right();

        f32 v_fwd = vel.x * fwd.x + vel.z * fwd.z;
        f32 v_lat = vel.x * rgt.x + vel.z * rgt.z;

        // 3. 4-Wheel Suspension Query & Vertical Dynamics
        const f32 half_track = 0.5f * track_width;
        const f32 half_base = 0.5f * wheelbase;
        const f32 wheel_lx[kWheelCount] = {-half_track, half_track, -half_track, half_track};
        const f32 wheel_lz[kWheelCount] = {half_base, half_base, -half_base, -half_base};

        f32 total_susp_force = 0.0f;
        f32 max_ground_y = -1e9f;
        u32 grounded = 0u;

        for (usize i = 0u; i < kWheelCount; ++i) {
            const f32 wx = pos.x + rgt.x * wheel_lx[i] + fwd.x * wheel_lz[i];
            const f32 wz = pos.z + rgt.z * wheel_lx[i] + fwd.z * wheel_lz[i];
            const f32 ground_y = detail::finite_or(static_cast<f32>(terrain_height_fn(wx, wz)), 0.0f);

            const f32 dist = pos.y - ground_y;
            if (dist < susp_rest) {
                ++grounded;
                if (ground_y > max_ground_y) {
                    max_ground_y = ground_y;
                }
                const f32 comp_m = std::clamp(susp_rest - dist, 0.0f, susp_rest);
                const f32 comp_norm = comp_m / susp_rest;
                const f32 prev_comp_m = prev_wheel_compression[i] * susp_rest;
                const f32 comp_vel_m = (comp_m - prev_comp_m) / dt;

                const f32 wheel_force = std::max(0.0f, susp_k * comp_m + susp_c * comp_vel_m);
                total_susp_force += wheel_force;

                wheel_compression[i] = comp_norm;
                prev_wheel_compression[i] = comp_norm;
            } else {
                wheel_compression[i] = 0.0f;
                prev_wheel_compression[i] = 0.0f;
            }
        }

        wheels_grounded = grounded;

        // Aerodynamic downforce & vertical integration
        const f32 downforce = downforce_coeff * v_fwd * v_fwd;
        const f32 ay = (total_susp_force - mass * kGravity - downforce) / mass;
        vel.y += ay * dt;
        pos.y += vel.y * dt;

        // Bump-stop floor protection so chassis never tunnels below terrain
        if (grounded > 0u) {
            const f32 min_chassis_y = max_ground_y + 0.05f * susp_rest;
            if (pos.y < min_chassis_y) {
                pos.y = min_chassis_y;
                if (vel.y < 0.0f) {
                    vel.y = 0.0f;
                }
            }
        }

        // Derived chassis pitch & roll from wheel compression differentials
        const f32 front_avg = 0.5f * (wheel_compression[kWheelFL] + wheel_compression[kWheelFR]);
        const f32 rear_avg = 0.5f * (wheel_compression[kWheelRL] + wheel_compression[kWheelRR]);
        const f32 left_avg = 0.5f * (wheel_compression[kWheelFL] + wheel_compression[kWheelRL]);
        const f32 right_avg = 0.5f * (wheel_compression[kWheelFR] + wheel_compression[kWheelRR]);
        pitch = std::atan2((front_avg - rear_avg) * susp_rest, wheelbase);
        roll = std::atan2((right_avg - left_avg) * susp_rest, track_width);

        // 4. Traction & Downforce Grip Scaling
        const f32 grip_scale = static_cast<f32>(grounded) * 0.25f;
        const f32 downforce_load = std::clamp(1.0f + downforce / (mass * kGravity), 1.0f, 2.5f);

        // 5. Gearbox, Engine RPM & Longitudinal Forces
        const f32 gear1_ratio = std::max(0.1f, detail::finite_or(config.gear_ratios[0], 3.40f));
        const f32 current_ratio = std::max(
            0.1f, detail::finite_or(config.gear_ratios[static_cast<usize>(gear - 1)], 1.0f));

        const f32 wheel_rpm = (std::abs(v_fwd) / (kTwoPi * kWheelRadius)) * 60.0f;
        const f32 target_rpm = std::clamp(
            kIdleRpm + wheel_rpm * current_ratio * kFinalDrive, kIdleRpm, redline);

        // Smooth RPM response
        const f32 rpm_blend = 1.0f - std::exp(-18.0f * dt);
        rpm = std::clamp(rpm + (target_rpm - rpm) * rpm_blend, kIdleRpm, redline);

        // Automatic gearbox shifting with hysteresis
        if (std::abs(v_fwd) < 0.8f) {
            gear = 1;
        } else if (shift_cooldown <= 0.0f) {
            if (gear < static_cast<i32>(kGearCount) && rpm >= redline * 0.88f && throttle > 0.1f && v_fwd > 1.0f) {
                ++gear;
                shift_cooldown = 0.15f;
                const f32 next_ratio = std::max(
                    0.1f, detail::finite_or(config.gear_ratios[static_cast<usize>(gear - 1)], 1.0f));
                rpm = std::clamp(kIdleRpm + wheel_rpm * next_ratio * kFinalDrive, kIdleRpm, redline);
            } else if (gear > 1 && rpm <= redline * 0.38f) {
                --gear;
                shift_cooldown = 0.15f;
                const f32 prev_ratio = std::max(
                    0.1f, detail::finite_or(config.gear_ratios[static_cast<usize>(gear - 1)], 1.0f));
                rpm = std::clamp(kIdleRpm + wheel_rpm * prev_ratio * kFinalDrive, kIdleRpm, redline);
            }
        }

        const f32 active_ratio = std::max(
            0.1f, detail::finite_or(config.gear_ratios[static_cast<usize>(gear - 1)], 1.0f));
        const f32 torque_factor = std::clamp(0.45f + 0.55f * (active_ratio / gear1_ratio), 0.35f, 1.25f);

        // Rev limiter taper in top gear
        f32 rev_limiter = 1.0f;
        if (gear == static_cast<i32>(kGearCount) && rpm > redline * 0.96f) {
            rev_limiter = std::clamp((redline - rpm) / (redline * 0.04f), 0.0f, 1.0f);
        }

        // Engine thrust (negative throttle acts as reverse when stopped/moving backward, or brake when moving forward)
        f32 f_engine = 0.0f;
        f32 extra_brake = 0.0f;
        if (throttle < 0.0f && v_fwd > 0.5f) {
            extra_brake = -throttle * 0.65f;
        } else {
            const f32 rev_scale = (throttle < 0.0f) ? 0.55f : 1.0f;
            f_engine = throttle * max_engine * torque_factor * rev_limiter * rev_scale * grip_scale;
        }

        // Nitro boost & fuel depletion
        f32 f_nitro = 0.0f;
        nitro_active = in.nitro && nitro_remaining > 0.0f;
        if (nitro_active) {
            const f32 requested_burn = kNitroBurnRate * dt;
            const f32 actual_burn = std::min(nitro_remaining, requested_burn);
            const f32 burn_frac = (requested_burn > 1e-8f) ? (actual_burn / requested_burn) : 0.0f;
            nitro_remaining = std::max(0.0f, nitro_remaining - actual_burn);
            f_nitro = nitro_force * burn_frac;
        }

        // Aerodynamic drag
        const f32 f_drag = drag_coeff * v_fwd * std::abs(v_fwd);

        // Apply drive + nitro - drag
        v_fwd += ((f_engine + f_nitro - f_drag) / mass) * dt;

        // Braking + handbrake + rolling resistance (strictly opposes motion, stops cleanly at 0)
        const f32 total_brake = std::clamp(brake + extra_brake + (in.handbrake ? 0.30f : 0.0f), 0.0f, 1.0f);
        const f32 f_brake = total_brake * brake_force * grip_scale;
        const f32 f_roll = kRollingResistance * mass * kGravity * grip_scale;
        const f32 decel = ((f_brake + f_roll) / mass) * dt;

        if (std::abs(v_fwd) <= decel && std::abs(throttle) < 0.05f && !nitro_active) {
            v_fwd = 0.0f;
        } else if (v_fwd > 0.0f) {
            v_fwd = std::max(0.0f, v_fwd - decel);
        } else if (v_fwd < 0.0f) {
            v_fwd = std::min(0.0f, v_fwd + decel);
        }

        // 6. Bicycle / Ackermann Steering & Handbrake Drift Dynamics
        const f32 speed_steer_scale = 1.0f / (1.0f + 0.0004f * v_fwd * v_fwd);
        const f32 steer_angle = steer * max_steer * speed_steer_scale;

        if (grounded > 0u) {
            const f32 drift_yaw_boost = in.handbrake ? 1.45f : 1.0f;
            const f32 target_yaw_rate = (v_fwd / wheelbase) * std::tan(steer_angle) * drift_yaw_boost * grip_scale;
            const f32 yaw_response = in.handbrake ? 8.5f : 14.0f;
            const f32 yaw_blend = 1.0f - std::exp(-yaw_response * dt);
            yaw_rate += (target_yaw_rate - yaw_rate) * yaw_blend;
        } else {
            yaw_rate *= std::exp(-1.5f * dt);
        }

        // Reconstruct world velocity before rotating chassis, then project into rotated frame
        // so turning naturally generates lateral inertia (centrifugal slip).
        const f32 world_vx = fwd.x * v_fwd + rgt.x * v_lat;
        const f32 world_vz = fwd.z * v_fwd + rgt.z * v_lat;

        yaw = detail::wrap_angle(yaw + yaw_rate * dt);
        fwd = forward();
        rgt = right();

        f32 v_fwd_new = world_vx * fwd.x + world_vz * fwd.z;
        f32 v_lat_new = world_vx * rgt.x + world_vz * rgt.z;

        // Lateral tire grip (drastically reduced during handbrake drift)
        const f32 active_lat_grip = (in.handbrake ? drift_grip : lateral_grip) * grip_scale * downforce_load;
        v_lat_new *= std::exp(-active_lat_grip * dt);
        if (std::abs(v_lat_new) < 1e-4f && std::abs(steer) < 1e-3f) {
            v_lat_new = 0.0f;
        }

        // 7. Reconstruct World Velocity & Integrate Position
        vel.x = fwd.x * v_fwd_new + rgt.x * v_lat_new;
        vel.z = fwd.z * v_fwd_new + rgt.z * v_lat_new;

        pos.x += vel.x * dt;
        pos.z += vel.z * dt;

        // 8. Telemetry
        speed_mps = std::sqrt(vel.x * vel.x + vel.z * vel.z);
        if (speed_mps > 0.25f) {
            slip_angle_rad = std::atan2(v_lat_new, std::max(0.25f, std::abs(v_fwd_new)));
        } else {
            slip_angle_rad = 0.0f;
        }
    }
};

}  // namespace geai::vehicle
