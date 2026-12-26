#include "test_support.hpp"

#include "geai/audio_3d.hpp"

#include <cmath>
#include <limits>

using namespace geai;
using namespace geai::audio3d;

namespace {

bool approx_eq(f32 a, f32 b, f32 eps = 1e-3f) {
    return std::fabs(a - b) <= eps;
}

bool is_finite_params(const SpatialMixParams& p) {
    return std::isfinite(p.gain) && std::isfinite(p.left_gain) &&
           std::isfinite(p.right_gain) && std::isfinite(p.pan) &&
           std::isfinite(p.pitch) && std::isfinite(p.lpf_cutoff_hz);
}

void test_inverse_distance_rolloff() {
    Listener3D listener{};
    Emitter3D emitter{};
    emitter.model = RolloffModel::InverseDistance;
    emitter.min_dist = 2.0f;
    emitter.max_dist = 20.0f;
    emitter.rolloff = 1.0f;
    emitter.base_gain = 1.0f;

    emitter.pos = {0.0f, 0.0f, 1.0f};
    const auto near_p = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(near_p));
    CHECK(approx_eq(near_p.gain, 1.0f));
    CHECK(near_p.audible);

    emitter.pos = {0.0f, 0.0f, 4.0f};
    const auto mid_p = solve_spatial_3d(listener, emitter);
    // min_d / (min_d + 1 * (4 - 2)) = 2 / 4 = 0.5
    CHECK(approx_eq(mid_p.gain, 0.5f));
    CHECK(mid_p.gain < near_p.gain);

    emitter.pos = {0.0f, 0.0f, 20.0f};
    const auto far_p = solve_spatial_3d(listener, emitter);
    // 2 / (2 + 18) = 0.1
    CHECK(approx_eq(far_p.gain, 0.1f));
    CHECK(far_p.gain < mid_p.gain);

    emitter.pos = {0.0f, 0.0f, 100.0f};
    const auto clamped_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(clamped_p.gain, far_p.gain));
}

void test_linear_rolloff() {
    Listener3D listener{};
    Emitter3D emitter{};
    emitter.model = RolloffModel::Linear;
    emitter.min_dist = 2.0f;
    emitter.max_dist = 12.0f;
    emitter.rolloff = 1.0f;

    emitter.pos = {0.0f, 0.0f, 2.0f};
    const auto near_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(near_p.gain, 1.0f));

    emitter.pos = {0.0f, 0.0f, 7.0f};
    const auto mid_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(mid_p.gain, 0.5f));

    emitter.pos = {0.0f, 0.0f, 12.0f};
    const auto far_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(far_p.gain, 0.0f));
    CHECK(!far_p.audible);

    emitter.pos = {0.0f, 0.0f, 50.0f};
    const auto beyond_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(beyond_p.gain, 0.0f));
    CHECK(!beyond_p.audible);
}

void test_exponential_rolloff() {
    Listener3D listener{};
    Emitter3D emitter{};
    emitter.model = RolloffModel::Exponential;
    emitter.min_dist = 2.0f;
    emitter.max_dist = 50.0f;
    emitter.rolloff = 2.0f;

    emitter.pos = {0.0f, 0.0f, 1.0f};
    const auto near_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(near_p.gain, 1.0f));

    emitter.pos = {0.0f, 0.0f, 4.0f};
    const auto mid_p = solve_spatial_3d(listener, emitter);
    // (4 / 2)^(-2) = 0.25
    CHECK(approx_eq(mid_p.gain, 0.25f));

    emitter.pos = {0.0f, 0.0f, 8.0f};
    const auto far_p = solve_spatial_3d(listener, emitter);
    // (8 / 2)^(-2) = 0.0625
    CHECK(approx_eq(far_p.gain, 0.0625f));
    CHECK(far_p.gain < mid_p.gain);
}

void test_constant_power_panning() {
    Listener3D listener{};
    listener.forward = {0.0f, 0.0f, 1.0f};
    listener.up = {0.0f, 1.0f, 0.0f};

    Emitter3D emitter{};
    emitter.min_dist = 10.0f;
    emitter.max_dist = 50.0f;
    emitter.base_gain = 1.0f;

    // Hard right (+X in LH coordinates where right = cross(up, forward)).
    emitter.pos = {5.0f, 0.0f, 0.0f};
    const auto right_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(right_p.pan, 1.0f));
    CHECK(approx_eq(right_p.left_gain, 0.0f));
    CHECK(approx_eq(right_p.right_gain, 1.0f));

    // Hard left (-X).
    emitter.pos = {-5.0f, 0.0f, 0.0f};
    const auto left_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(left_p.pan, -1.0f));
    CHECK(approx_eq(left_p.left_gain, 1.0f));
    CHECK(approx_eq(left_p.right_gain, 0.0f));

    // Center front (+Z).
    emitter.pos = {0.0f, 0.0f, 5.0f};
    const auto center_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(center_p.pan, 0.0f));
    const f32 expected_c = std::sqrt(0.5f);
    CHECK(approx_eq(center_p.left_gain, expected_c));
    CHECK(approx_eq(center_p.right_gain, expected_c));
    CHECK(approx_eq(center_p.left_gain * center_p.left_gain +
                        center_p.right_gain * center_p.right_gain,
                    center_p.gain * center_p.gain));

    // Diagonal azimuth: check constant-power invariant.
    emitter.pos = {3.0f, 0.0f, 4.0f};
    const auto diag_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(diag_p.pan, 0.6f));
    CHECK(diag_p.right_gain > diag_p.left_gain);
    CHECK(approx_eq(diag_p.left_gain * diag_p.left_gain +
                        diag_p.right_gain * diag_p.right_gain,
                    diag_p.gain * diag_p.gain));

    // Rotated listener facing +X: right is -Z.
    listener.forward = {1.0f, 0.0f, 0.0f};
    emitter.pos = {0.0f, 0.0f, -5.0f};
    const auto rot_right_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(rot_right_p.pan, 1.0f));
}

void test_doppler_pitch_shift() {
    Listener3D listener{};
    listener.speed_of_sound = 343.0f;
    listener.doppler_factor = 1.0f;

    Emitter3D emitter{};
    emitter.pos = {0.0f, 0.0f, 10.0f};

    // Stationary.
    const auto stat_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(stat_p.pitch, 1.0f));

    // Approaching emitter (moving -Z toward listener at origin).
    emitter.vel = {0.0f, 0.0f, -50.0f};
    const auto approach_p = solve_spatial_3d(listener, emitter);
    CHECK(approach_p.pitch > 1.0f);
    CHECK(approx_eq(approach_p.pitch, 343.0f / (343.0f - 50.0f)));

    // Receding emitter (moving +Z away from listener).
    emitter.vel = {0.0f, 0.0f, 50.0f};
    const auto recede_p = solve_spatial_3d(listener, emitter);
    CHECK(recede_p.pitch < 1.0f);
    CHECK(approx_eq(recede_p.pitch, 343.0f / (343.0f + 50.0f)));

    // Listener approaching stationary emitter.
    emitter.vel = {0.0f, 0.0f, 0.0f};
    listener.vel = {0.0f, 0.0f, 50.0f};
    const auto listener_approach_p = solve_spatial_3d(listener, emitter);
    CHECK(listener_approach_p.pitch > 1.0f);
    CHECK(approx_eq(listener_approach_p.pitch, (343.0f + 50.0f) / 343.0f));

    // Equal velocity along line of sight cancels Doppler.
    emitter.vel = {0.0f, 0.0f, 50.0f};
    const auto matched_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(matched_p.pitch, 1.0f));

    // Extreme supersonic velocities stay clamped to [0.5, 2.0].
    listener.vel = {0.0f, 0.0f, 5000.0f};
    emitter.vel = {0.0f, 0.0f, -5000.0f};
    const auto extreme_high = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(extreme_high));
    CHECK(approx_eq(extreme_high.pitch, 2.0f));

    listener.vel = {0.0f, 0.0f, -5000.0f};
    emitter.vel = {0.0f, 0.0f, 5000.0f};
    const auto extreme_low = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(extreme_low));
    CHECK(approx_eq(extreme_low.pitch, 0.5f));

    // Zero doppler factor disables pitch shift.
    listener.doppler_factor = 0.0f;
    const auto disabled_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(disabled_p.pitch, 1.0f));
}

void test_occlusion_lpf_and_gain() {
    Listener3D listener{};
    Emitter3D emitter{};
    emitter.pos = {0.0f, 0.0f, 1.0f};
    emitter.min_dist = 2.0f;
    emitter.base_gain = 1.0f;

    emitter.occlusion = 0.0f;
    const auto open_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(open_p.lpf_cutoff_hz, 20000.0f, 1.0f));
    CHECK(approx_eq(open_p.gain, 1.0f));

    emitter.occlusion = 0.5f;
    const auto half_p = solve_spatial_3d(listener, emitter);
    CHECK(half_p.lpf_cutoff_hz < open_p.lpf_cutoff_hz);
    CHECK(half_p.lpf_cutoff_hz > 900.0f);
    CHECK(half_p.gain < open_p.gain);

    emitter.occlusion = 1.0f;
    const auto full_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(full_p.lpf_cutoff_hz, 900.0f, 1.0f));
    CHECK(full_p.gain < half_p.gain);
    CHECK(full_p.gain > 0.0f);

    // Out-of-range occlusion is clamped.
    emitter.occlusion = 5.0f;
    const auto over_p = solve_spatial_3d(listener, emitter);
    CHECK(approx_eq(over_p.lpf_cutoff_hz, 900.0f, 1.0f));
    CHECK(approx_eq(over_p.gain, full_p.gain));
}

void test_zero_distance_and_degenerate_safety() {
    Listener3D listener{};
    listener.pos = {3.0f, 4.0f, 5.0f};
    listener.vel = {10.0f, 0.0f, 0.0f};

    Emitter3D emitter{};
    emitter.pos = listener.pos;
    emitter.vel = {-10.0f, 0.0f, 0.0f};
    emitter.base_gain = 0.8f;

    const auto same_p = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(same_p));
    CHECK(approx_eq(same_p.pan, 0.0f));
    CHECK(approx_eq(same_p.pitch, 1.0f));
    CHECK(approx_eq(same_p.gain, 0.8f));
    CHECK(same_p.audible);

    // Degenerate basis & speed of sound.
    listener.forward = {0.0f, 0.0f, 0.0f};
    listener.up = {0.0f, 0.0f, 0.0f};
    listener.speed_of_sound = 0.0f;
    emitter.pos = {3.0f, 4.0f, 10.0f};
    const auto degen_p = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(degen_p));
    CHECK(approx_eq(degen_p.pitch, 1.0f));

    // Zero base gain.
    emitter.base_gain = 0.0f;
    const auto silent_p = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(silent_p));
    CHECK(approx_eq(silent_p.gain, 0.0f));
    CHECK(!silent_p.audible);
}

void test_nan_and_huge_distance_overflow() {
    const f32 qnan = std::numeric_limits<f32>::quiet_NaN();

    Listener3D listener{};
    Emitter3D emitter{};
    emitter.model = RolloffModel::Linear;
    emitter.min_dist = 1.0f;
    emitter.max_dist = 20.0f;
    emitter.rolloff = 1.0f;
    emitter.base_gain = 1.0f;

    // NaN emitter position returns silent default.
    emitter.pos = {qnan, 0.0f, 5.0f};
    const auto nan_p = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(nan_p));
    CHECK(approx_eq(nan_p.gain, 0.0f));
    CHECK(!nan_p.audible);
    CHECK(approx_eq(nan_p.left_gain, 0.0f));
    CHECK(approx_eq(nan_p.right_gain, 0.0f));

    // Huge finite distance overflowing dist_sq must clamp to max_dist (silent for Linear),
    // never min_dist (full volume).
    emitter.pos = {1e30f, 0.0f, 0.0f};
    const auto overflow_linear = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(overflow_linear));
    CHECK(approx_eq(overflow_linear.gain, 0.0f));
    CHECK(!overflow_linear.audible);
    CHECK(approx_eq(overflow_linear.pan, 0.0f));
    CHECK(approx_eq(overflow_linear.pitch, 1.0f));

    // InverseDistance at overflowing dist_sq clamps to max_dist (1 / 20 = 0.05), not 1.0.
    emitter.model = RolloffModel::InverseDistance;
    const auto overflow_inv = solve_spatial_3d(listener, emitter);
    CHECK(is_finite_params(overflow_inv));
    CHECK(approx_eq(overflow_inv.gain, 0.05f));
    CHECK(approx_eq(overflow_inv.pan, 0.0f));
    CHECK(approx_eq(overflow_inv.pitch, 1.0f));
}

}  // namespace

int main() {
    test_inverse_distance_rolloff();
    test_linear_rolloff();
    test_exponential_rolloff();
    test_constant_power_panning();
    test_doppler_pitch_shift();
    test_occlusion_lpf_and_gain();
    test_zero_distance_and_degenerate_safety();
    test_nan_and_huge_distance_overflow();
    return ::test::finish("test_audio_3d");
}
