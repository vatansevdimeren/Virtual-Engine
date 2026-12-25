#include "geai/vehicle.hpp"
#include "test_support.hpp"

#include <cmath>

namespace {

using namespace geai;
using namespace geai::vehicle;

bool is_state_finite(const VehicleBody& car) noexcept {
    if (!std::isfinite(car.pos.x) || !std::isfinite(car.pos.y) || !std::isfinite(car.pos.z)) {
        return false;
    }
    if (!std::isfinite(car.vel.x) || !std::isfinite(car.vel.y) || !std::isfinite(car.vel.z)) {
        return false;
    }
    if (!std::isfinite(car.yaw) || !std::isfinite(car.yaw_rate) || !std::isfinite(car.speed_mps)) {
        return false;
    }
    if (!std::isfinite(car.rpm) || !std::isfinite(car.slip_angle_rad) || !std::isfinite(car.nitro_remaining)) {
        return false;
    }
    if (!std::isfinite(car.pitch) || !std::isfinite(car.roll)) {
        return false;
    }
    for (usize i = 0u; i < kWheelCount; ++i) {
        if (!std::isfinite(car.wheel_compression[i]) ||
            car.wheel_compression[i] < 0.0f ||
            car.wheel_compression[i] > 1.0f) {
            return false;
        }
    }
    return true;
}

f32 flat_ground(f32, f32) noexcept {
    return 0.0f;
}

f32 uneven_terrain(f32 x, f32 z) noexcept {
    return 0.25f * std::sin(x * 0.6f) + 0.18f * std::cos(z * 0.25f) + 0.04f * x;
}

void test_throttle_and_upshifts() {
    VehicleBody car{};
    const f32 dt = 1.0f / 60.0f;

    VehicleInput accel{};
    accel.throttle = 1.0f;

    i32 max_gear_reached = 1;
    for (int i = 0; i < 600; ++i) {
        car.step(accel, dt, flat_ground);
        CHECK(is_state_finite(car));
        if (car.gear > max_gear_reached) {
            max_gear_reached = car.gear;
        }
    }

    CHECK(car.wheels_grounded == 4u);
    CHECK(car.speed_mps > 35.0f);
    CHECK(car.pos.z > 100.0f);
    CHECK(max_gear_reached >= 3);
    CHECK(car.gear >= 3 && car.gear <= 6);
    CHECK(car.rpm >= kIdleRpm && car.rpm <= car.config.redline_rpm);
}

void test_braking_to_stop() {
    VehicleBody car{};
    const f32 dt = 1.0f / 60.0f;

    VehicleInput accel{};
    accel.throttle = 1.0f;
    for (int i = 0; i < 180; ++i) {
        car.step(accel, dt, flat_ground);
    }
    const f32 cruise_speed = car.speed_mps;
    CHECK(cruise_speed > 15.0f);

    VehicleInput brake{};
    brake.brake = 1.0f;
    for (int i = 0; i < 240; ++i) {
        car.step(brake, dt, flat_ground);
        CHECK(is_state_finite(car));
    }

    CHECK(car.speed_mps < 0.05f);
    CHECK(car.gear == 1);
}

void test_steering_yaw_change() {
    VehicleBody car_right{};
    VehicleBody car_left{};
    const f32 dt = 1.0f / 60.0f;

    VehicleInput turn_right{};
    turn_right.throttle = 0.7f;
    turn_right.steer = 0.8f;

    VehicleInput turn_left{};
    turn_left.throttle = 0.7f;
    turn_left.steer = -0.8f;

    for (int i = 0; i < 120; ++i) {
        car_right.step(turn_right, dt, flat_ground);
        car_left.step(turn_left, dt, flat_ground);
        CHECK(is_state_finite(car_right));
        CHECK(is_state_finite(car_left));
    }

    CHECK(car_right.yaw > 0.3f);
    CHECK(car_right.pos.x > 1.0f);
    CHECK(car_left.yaw < -0.3f);
    CHECK(car_left.pos.x < -1.0f);
    CHECK(std::abs(car_right.yaw + car_left.yaw) < 1e-4f);
}

void test_handbrake_drift_slip() {
    VehicleBody normal_car{};
    VehicleBody drift_car{};
    const f32 dt = 1.0f / 60.0f;

    // Accelerate both cars identically to cruising speed
    VehicleInput accel{};
    accel.throttle = 1.0f;
    for (int i = 0; i < 180; ++i) {
        normal_car.step(accel, dt, flat_ground);
        drift_car.step(accel, dt, flat_ground);
    }

    // Enter a hard corner: one normally, one with handbrake engaged
    VehicleInput normal_turn{};
    normal_turn.throttle = 0.6f;
    normal_turn.steer = 1.0f;

    VehicleInput drift_turn{};
    drift_turn.throttle = 0.6f;
    drift_turn.steer = 1.0f;
    drift_turn.handbrake = true;

    f32 max_normal_slip = 0.0f;
    f32 max_drift_slip = 0.0f;

    for (int i = 0; i < 60; ++i) {
        normal_car.step(normal_turn, dt, flat_ground);
        drift_car.step(drift_turn, dt, flat_ground);
        CHECK(is_state_finite(normal_car));
        CHECK(is_state_finite(drift_car));
        max_normal_slip = std::max(max_normal_slip, std::abs(normal_car.slip_angle_rad));
        max_drift_slip = std::max(max_drift_slip, std::abs(drift_car.slip_angle_rad));
    }

    CHECK(max_drift_slip > max_normal_slip * 1.5f);
    CHECK(max_drift_slip > 0.15f);
}

void test_nitro_boost_and_depletion() {
    VehicleBody base_car{};
    VehicleBody nitro_car{};
    const f32 dt = 1.0f / 60.0f;

    VehicleInput base_in{};
    base_in.throttle = 1.0f;

    VehicleInput nitro_in{};
    nitro_in.throttle = 1.0f;
    nitro_in.nitro = true;

    const f32 initial_nitro = nitro_car.nitro_remaining;
    CHECK(initial_nitro == nitro_car.config.nitro_capacity);

    for (int i = 0; i < 120; ++i) {
        base_car.step(base_in, dt, flat_ground);
        nitro_car.step(nitro_in, dt, flat_ground);
        CHECK(is_state_finite(nitro_car));
    }

    CHECK(nitro_car.speed_mps > base_car.speed_mps + 4.0f);
    CHECK(nitro_car.nitro_remaining < initial_nitro);
    CHECK(nitro_car.nitro_remaining > 0.0f);

    // Continue holding nitro until fully depleted
    for (int i = 0; i < 240; ++i) {
        nitro_car.step(nitro_in, dt, flat_ground);
        CHECK(is_state_finite(nitro_car));
    }

    CHECK(nitro_car.nitro_remaining == 0.0f);
    CHECK(!nitro_car.nitro_active);
}

void test_uneven_terrain_suspension_and_determinism() {
    // 1. Sloped terrain: right side higher than left side -> right wheels compress more
    VehicleBody slope_car{};
    const f32 dt = 1.0f / 60.0f;
    auto right_slope = [](f32 x, f32) noexcept -> f32 {
        return 0.12f * x;
    };

    VehicleInput idle{};
    for (int i = 0; i < 90; ++i) {
        slope_car.step(idle, dt, right_slope);
        CHECK(is_state_finite(slope_car));
    }
    CHECK(slope_car.wheels_grounded >= 2u);
    CHECK(slope_car.wheel_compression[kWheelFR] > slope_car.wheel_compression[kWheelFL]);
    CHECK(slope_car.wheel_compression[kWheelRR] > slope_car.wheel_compression[kWheelRL]);

    // 2. Airborne check: high above ground -> 0 wheels grounded, 0 compression
    VehicleBody air_car{};
    air_car.reset({0.0f, 5.0f, 0.0f}, 0.0f);
    air_car.step(idle, dt, flat_ground);
    CHECK(air_car.wheels_grounded == 0u);
    for (usize i = 0u; i < kWheelCount; ++i) {
        CHECK(air_car.wheel_compression[i] == 0.0f);
    }

    // 3. Driving over bumpy uneven terrain + exact bit-level determinism
    VehicleBody run_a{};
    VehicleBody run_b{};
    for (int i = 0; i < 300; ++i) {
        VehicleInput in{};
        in.throttle = 0.85f;
        in.steer = (i % 120 < 60) ? 0.35f : -0.25f;
        in.handbrake = (i >= 140 && i < 170);
        in.nitro = (i >= 60 && i < 110);

        run_a.step(in, dt, uneven_terrain);
        run_b.step(in, dt, uneven_terrain);
        CHECK(is_state_finite(run_a));
    }

    CHECK(run_a.pos.x == run_b.pos.x);
    CHECK(run_a.pos.y == run_b.pos.y);
    CHECK(run_a.pos.z == run_b.pos.z);
    CHECK(run_a.vel.x == run_b.vel.x);
    CHECK(run_a.vel.y == run_b.vel.y);
    CHECK(run_a.vel.z == run_b.vel.z);
    CHECK(run_a.yaw == run_b.yaw);
    CHECK(run_a.yaw_rate == run_b.yaw_rate);
    CHECK(run_a.speed_mps == run_b.speed_mps);
    CHECK(run_a.rpm == run_b.rpm);
    CHECK(run_a.gear == run_b.gear);
    CHECK(run_a.slip_angle_rad == run_b.slip_angle_rad);
    CHECK(run_a.nitro_remaining == run_b.nitro_remaining);
    CHECK(run_a.wheels_grounded == run_b.wheels_grounded);
    for (usize i = 0u; i < kWheelCount; ++i) {
        CHECK(run_a.wheel_compression[i] == run_b.wheel_compression[i]);
    }
    CHECK(run_a.speed_mps > 5.0f);
}

void test_bad_inputs_sanitized() {
    VehicleBody car{};
    const f32 nan_val = std::numeric_limits<f32>::quiet_NaN();
    VehicleInput bad{};
    bad.throttle = nan_val;
    bad.steer = nan_val;
    bad.brake = nan_val;
    car.step(bad, 1.0f / 60.0f, flat_ground);
    car.step(bad, nan_val, flat_ground);
    car.step(bad, -1.0f, flat_ground);
    CHECK(is_state_finite(car));
}

}  // namespace

int main() {
    test_throttle_and_upshifts();
    test_braking_to_stop();
    test_steering_yaw_change();
    test_handbrake_drift_slip();
    test_nitro_boost_and_depletion();
    test_uneven_terrain_suspension_and_determinism();
    test_bad_inputs_sanitized();
    return ::test::finish("test_vehicle");
}
