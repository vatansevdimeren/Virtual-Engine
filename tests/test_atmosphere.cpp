#include "test_support.hpp"

#include "geai/atmosphere.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace {

using namespace geai;
using namespace geai::atmo;

f32 vec3_len(gpu::Vec3 v) noexcept {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

bool snapshot_all_finite(const AtmosphereSnapshot& s) noexcept {
    return std::isfinite(s.hour_of_day) &&
           std::isfinite(s.sun_dir.x) && std::isfinite(s.sun_dir.y) && std::isfinite(s.sun_dir.z) &&
           std::isfinite(s.sun_elevation_rad) &&
           std::isfinite(s.sun_r) && std::isfinite(s.sun_g) && std::isfinite(s.sun_b) &&
           std::isfinite(s.sun_intensity) &&
           std::isfinite(s.zenith_r) && std::isfinite(s.zenith_g) && std::isfinite(s.zenith_b) &&
           std::isfinite(s.horizon_r) && std::isfinite(s.horizon_g) && std::isfinite(s.horizon_b) &&
           std::isfinite(s.ambient_intensity) &&
           std::isfinite(s.fog.start) && std::isfinite(s.fog.end) &&
           std::isfinite(s.fog.r) && std::isfinite(s.fog.g) && std::isfinite(s.fog.b) &&
           std::isfinite(s.wind_vel.x) && std::isfinite(s.wind_vel.y) && std::isfinite(s.wind_vel.z) &&
           std::isfinite(s.precipitation_intensity) &&
           std::isfinite(s.lightning_flash);
}

void test_noon_vs_midnight() {
    AtmosphereController ctrl;
    ctrl.set_day_length_seconds(0.0f);  // Freeze time for static comparison.
    ctrl.set_weather(WeatherType::Clear, 0.0f);

    PCG32 rng(1001u);

    ctrl.set_time_of_day(12.0f);
    const AtmosphereSnapshot noon = ctrl.update(1.0f / 60.0f, rng);

    ctrl.set_time_of_day(0.0f);
    const AtmosphereSnapshot midnight = ctrl.update(1.0f / 60.0f, rng);

    CHECK(snapshot_all_finite(noon));
    CHECK(snapshot_all_finite(midnight));

    // Normalized sun directions.
    CHECK(std::fabs(vec3_len(noon.sun_dir) - 1.0f) < 1e-4f);
    CHECK(std::fabs(vec3_len(midnight.sun_dir) - 1.0f) < 1e-4f);

    // Elevation & vertical direction: high above horizon at noon, deep below at midnight.
    CHECK(noon.sun_dir.y > 0.9f);
    CHECK(noon.sun_elevation_rad > 1.0f);
    CHECK(midnight.sun_dir.y < -0.9f);
    CHECK(midnight.sun_elevation_rad < -1.0f);

    // Brightness: noon far brighter than midnight.
    CHECK(noon.sun_intensity > 0.9f);
    CHECK(midnight.sun_intensity < 0.01f);
    CHECK(noon.ambient_intensity > midnight.ambient_intensity * 2.0f);

    const f32 noon_sky_lum = noon.zenith_r + noon.zenith_g + noon.zenith_b;
    const f32 night_sky_lum = midnight.zenith_r + midnight.zenith_g + midnight.zenith_b;
    CHECK(noon_sky_lum > night_sky_lum * 5.0f);
}

void test_dawn_dusk_warm_horizon() {
    AtmosphereController ctrl;
    ctrl.set_day_length_seconds(0.0f);
    ctrl.set_weather(WeatherType::Clear, 0.0f);
    PCG32 rng(2002u);

    ctrl.set_time_of_day(12.0f);
    const AtmosphereSnapshot noon = ctrl.update(1.0f / 60.0f, rng);

    ctrl.set_time_of_day(6.0f);
    const AtmosphereSnapshot dawn = ctrl.update(1.0f / 60.0f, rng);

    ctrl.set_time_of_day(18.0f);
    const AtmosphereSnapshot dusk = ctrl.update(1.0f / 60.0f, rng);

    // Dawn rises East (+X), dusk sets West (-X), both near horizon.
    CHECK(dawn.sun_dir.x > 0.95f);
    CHECK(std::fabs(dawn.sun_elevation_rad) < 0.05f);
    CHECK(dusk.sun_dir.x < -0.95f);
    CHECK(std::fabs(dusk.sun_elevation_rad) < 0.05f);

    // Warm horizon shift at dawn and dusk: red dominates blue, unlike cool blue noon horizon.
    CHECK(dawn.horizon_r > dawn.horizon_b * 2.0f);
    CHECK(dusk.horizon_r > dusk.horizon_b * 2.0f);
    CHECK(noon.horizon_b > noon.horizon_r);
    CHECK(dawn.horizon_r > noon.horizon_r);
    CHECK(dusk.horizon_r > noon.horizon_r);
}

void test_clear_to_storm_blend_and_lightning_determinism() {
    AtmosphereController a;
    AtmosphereController b;

    a.set_time_of_day(12.0f);
    a.set_day_length_seconds(600.0f);
    a.set_weather(WeatherType::Clear, 0.0f);

    b.set_time_of_day(12.0f);
    b.set_day_length_seconds(600.0f);
    b.set_weather(WeatherType::Clear, 0.0f);

    PCG32 rng_a(424242u);
    PCG32 rng_b(424242u);

    const AtmosphereSnapshot clear_snap = a.update(1.0f / 60.0f, rng_a);
    (void)b.update(1.0f / 60.0f, rng_b);

    CHECK(clear_snap.precipitation_intensity < 0.001f);
    CHECK(clear_snap.lightning_flash == 0.0f);
    CHECK(clear_snap.fog.enabled);

    // Start 4-second smooth transition from Clear -> Storm.
    a.set_weather(WeatherType::Storm, 4.0f);
    b.set_weather(WeatherType::Storm, 4.0f);

    const f32 dt = 1.0f / 60.0f;
    f32 prev_fog_end = clear_snap.fog.end;
    f32 prev_precip = clear_snap.precipitation_intensity;

    AtmosphereSnapshot mid_snap{};
    for (int step = 1; step <= 240; ++step) {
        const AtmosphereSnapshot sa = a.update(dt, rng_a);
        const AtmosphereSnapshot sb = b.update(dt, rng_b);

        // Bit-identical determinism across independent instances.
        CHECK(std::memcmp(&sa, &sb, sizeof(AtmosphereSnapshot)) == 0);
        CHECK(snapshot_all_finite(sa));

        // Fog tightens monotonically and precipitation rises monotonically during transition.
        CHECK(sa.fog.end <= prev_fog_end + 1e-5f);
        CHECK(sa.precipitation_intensity >= prev_precip - 1e-5f);
        prev_fog_end = sa.fog.end;
        prev_precip = sa.precipitation_intensity;

        if (step == 120) {
            mid_snap = sa;
        }
    }

    const AtmosphereSnapshot storm_snap = a.snapshot();
    CHECK(a.current_weather() == WeatherType::Storm);
    CHECK(a.weather_blend() == 1.0f);

    // Mid-transition values strictly between Clear and Storm.
    CHECK(mid_snap.fog.end < clear_snap.fog.end);
    CHECK(mid_snap.fog.end > storm_snap.fog.end);
    CHECK(mid_snap.precipitation_intensity > 0.2f);
    CHECK(mid_snap.precipitation_intensity < 0.8f);

    // Storm has tighter fog, heavy precipitation, dimmed sun, and stronger wind than Clear.
    CHECK(storm_snap.fog.start < clear_snap.fog.start * 0.5f);
    CHECK(storm_snap.fog.end < clear_snap.fog.end * 0.3f);
    CHECK(storm_snap.precipitation_intensity > 0.99f);
    CHECK(storm_snap.sun_intensity < clear_snap.sun_intensity * 0.3f);

    // Continue simulating in Storm for 20 seconds and verify deterministic lightning triggers & decays.
    int flash_ticks = 0;
    f32 peak_flash = 0.0f;
    bool saw_decay = false;
    f32 prev_flash = storm_snap.lightning_flash;
    for (int step = 0; step < 1200; ++step) {
        const AtmosphereSnapshot sa = a.update(dt, rng_a);
        const AtmosphereSnapshot sb = b.update(dt, rng_b);
        CHECK(std::memcmp(&sa, &sb, sizeof(AtmosphereSnapshot)) == 0);
        CHECK(sa.lightning_flash >= 0.0f && sa.lightning_flash <= 1.0f);
        if (sa.lightning_flash > 0.5f) {
            ++flash_ticks;
        }
        if (sa.lightning_flash > peak_flash) {
            peak_flash = sa.lightning_flash;
        }
        if (prev_flash > 0.5f && sa.lightning_flash < prev_flash) {
            saw_decay = true;
        }
        prev_flash = sa.lightning_flash;
    }

    CHECK(flash_ticks > 0);
    CHECK(peak_flash >= 0.75f);
    CHECK(saw_decay);
}

void test_24h_wraparound_and_edge_cases() {
    AtmosphereController ctrl;
    PCG32 rng(7777u);

    // Negative and >24h setters wrap cleanly into [0, 24).
    ctrl.set_time_of_day(-3.0f);
    CHECK(std::fabs(ctrl.hour_of_day() - 21.0f) < 1e-4f);

    ctrl.set_time_of_day(27.5f);
    CHECK(std::fabs(ctrl.hour_of_day() - 3.5f) < 1e-4f);

    ctrl.set_time_of_day(std::numeric_limits<f32>::quiet_NaN());
    CHECK(ctrl.hour_of_day() == 0.0f);

    // Full 24h cycle wraparound via update().
    ctrl.set_day_length_seconds(24.0f);  // 1 second == 1 in-game hour.
    ctrl.set_time_of_day(23.5f);

    const AtmosphereSnapshot s1 = ctrl.update(1.0f, rng);  // +1h -> 0.5h
    CHECK(s1.hour_of_day >= 0.0f && s1.hour_of_day < 24.0f);
    CHECK(std::fabs(s1.hour_of_day - 0.5f) < 1e-4f);

    // Advance exactly 24 seconds (full day) in 1-second steps.
    for (int i = 0; i < 24; ++i) {
        const AtmosphereSnapshot s = ctrl.update(1.0f, rng);
        CHECK(s.hour_of_day >= 0.0f && s.hour_of_day < 24.0f);
        CHECK(snapshot_all_finite(s));
    }
    CHECK(std::fabs(ctrl.hour_of_day() - 0.5f) < 1e-3f);

    // Negative and NaN dt are safely clamped to 0.
    const f32 before_h = ctrl.hour_of_day();
    const AtmosphereSnapshot s_neg = ctrl.update(-5.0f, rng);
    const AtmosphereSnapshot s_nan = ctrl.update(std::numeric_limits<f32>::quiet_NaN(), rng);
    CHECK(snapshot_all_finite(s_neg));
    CHECK(snapshot_all_finite(s_nan));
    CHECK(std::fabs(ctrl.hour_of_day() - before_h) < 1e-5f);
}

void test_all_weather_presets() {
    AtmosphereController ctrl;
    ctrl.set_time_of_day(12.0f);
    ctrl.set_day_length_seconds(0.0f);
    PCG32 rng(9001u);

    const WeatherType all_types[kWeatherTypeCount] = {
        WeatherType::Clear,
        WeatherType::Overcast,
        WeatherType::Rain,
        WeatherType::Storm,
        WeatherType::Snow,
        WeatherType::Fog,
        WeatherType::Sandstorm,
    };

    for (u32 i = 0; i < kWeatherTypeCount; ++i) {
        ctrl.set_weather(all_types[i], 0.0f);
        const AtmosphereSnapshot s = ctrl.update(1.0f / 60.0f, rng);
        CHECK(snapshot_all_finite(s));
        CHECK(s.fog.start < s.fog.end);
        CHECK(s.precipitation_intensity >= 0.0f && s.precipitation_intensity <= 1.0f);
        CHECK(s.lightning_flash >= 0.0f && s.lightning_flash <= 1.0f);
    }

    // Spot-check distinct characteristics of Fog and Sandstorm.
    ctrl.set_weather(WeatherType::Fog, 0.0f);
    const AtmosphereSnapshot fog = ctrl.update(1.0f / 60.0f, rng);
    CHECK(fog.fog.end < 30.0f);

    ctrl.set_weather(WeatherType::Sandstorm, 0.0f);
    const AtmosphereSnapshot sand = ctrl.update(1.0f / 60.0f, rng);
    CHECK(sand.fog.r > sand.fog.b * 1.5f);
    CHECK(vec3_len(sand.wind_vel) > 10.0f);
}

}  // namespace

int main() {
    test_noon_vs_midnight();
    test_dawn_dusk_warm_horizon();
    test_clear_to_storm_blend_and_lightning_determinism();
    test_24h_wraparound_and_edge_cases();
    test_all_weather_presets();
    return ::test::finish("test_atmosphere");
}
