#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <type_traits>

namespace geai::atmo {

// ============================================================================
// Constants & Weather Enumeration
// ============================================================================

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr f32 kTwoPi = 6.28318530717958647692f;
inline constexpr f32 kHalfPi = 1.57079632679489661923f;

enum class WeatherType : u8 {
    Clear = 0,
    Overcast = 1,
    Rain = 2,
    Storm = 3,
    Snow = 4,
    Fog = 5,
    Sandstorm = 6,
};

inline constexpr u32 kWeatherTypeCount = 7u;

// ============================================================================
// Weather Preset Descriptor
// ============================================================================

struct WeatherPreset {
    f32 sun_dimming = 1.0f;
    f32 ambient_scale = 1.0f;
    f32 sky_tint_r = 1.0f;
    f32 sky_tint_g = 1.0f;
    f32 sky_tint_b = 1.0f;
    f32 sky_tint_weight = 0.0f;
    f32 fog_start = 60.0f;
    f32 fog_end = 220.0f;
    f32 fog_tint_r = 0.65f;
    f32 fog_tint_g = 0.74f;
    f32 fog_tint_b = 0.85f;
    f32 fog_tint_weight = 0.15f;
    f32 wind_speed = 2.0f;
    f32 wind_gust_amp = 0.8f;
    f32 precipitation = 0.0f;
    f32 lightning_rate = 0.0f;
    bool fog_enabled = true;
};

static_assert(std::is_trivially_copyable_v<WeatherPreset>,
              "WeatherPreset must be trivially copyable");

constexpr WeatherPreset weather_preset(WeatherType type) noexcept {
    switch (type) {
        case WeatherType::Clear:
            return WeatherPreset{
                1.00f,  // sun_dimming
                1.00f,  // ambient_scale
                0.70f, 0.82f, 0.96f, 0.00f,  // sky_tint + weight
                60.0f, 220.0f,               // fog_start, fog_end
                0.65f, 0.76f, 0.92f, 0.10f,  // fog_tint + weight
                2.0f, 0.8f,                  // wind_speed, wind_gust_amp
                0.00f,                       // precipitation
                0.00f,                       // lightning_rate
                true,                        // fog_enabled
            };
        case WeatherType::Overcast:
            return WeatherPreset{
                0.42f,
                0.85f,
                0.56f, 0.60f, 0.65f, 0.65f,
                28.0f, 110.0f,
                0.55f, 0.59f, 0.64f, 0.55f,
                4.5f, 1.8f,
                0.00f,
                0.00f,
                true,
            };
        case WeatherType::Rain:
            return WeatherPreset{
                0.28f,
                0.72f,
                0.40f, 0.45f, 0.52f, 0.78f,
                16.0f, 68.0f,
                0.42f, 0.47f, 0.54f, 0.68f,
                8.5f, 3.8f,
                0.65f,
                0.00f,
                true,
            };
        case WeatherType::Storm:
            return WeatherPreset{
                0.15f,
                0.55f,
                0.24f, 0.28f, 0.35f, 0.88f,
                8.0f, 38.0f,
                0.24f, 0.28f, 0.34f, 0.80f,
                18.0f, 9.5f,
                1.00f,
                0.45f,
                true,
            };
        case WeatherType::Snow:
            return WeatherPreset{
                0.45f,
                0.92f,
                0.76f, 0.81f, 0.88f, 0.72f,
                14.0f, 58.0f,
                0.78f, 0.83f, 0.90f, 0.72f,
                5.5f, 2.5f,
                0.55f,
                0.00f,
                true,
            };
        case WeatherType::Fog:
            return WeatherPreset{
                0.35f,
                0.80f,
                0.68f, 0.72f, 0.75f, 0.82f,
                4.0f, 22.0f,
                0.70f, 0.74f, 0.78f, 0.88f,
                1.5f, 0.5f,
                0.00f,
                0.00f,
                true,
            };
        case WeatherType::Sandstorm:
            return WeatherPreset{
                0.30f,
                0.75f,
                0.78f, 0.56f, 0.30f, 0.86f,
                6.0f, 28.0f,
                0.80f, 0.58f, 0.32f, 0.88f,
                22.0f, 11.0f,
                0.75f,
                0.00f,
                true,
            };
    }
    return weather_preset(WeatherType::Clear);
}

// ============================================================================
// Atmosphere Snapshot (Trivially Copyable, Snapshot/Rollback Safe)
// ============================================================================

struct AtmosphereSnapshot {
    f32 hour_of_day = 12.0f;
    gpu::Vec3 sun_dir{0.0f, 1.0f, 0.0f};
    f32 sun_elevation_rad = kHalfPi;

    f32 sun_r = 1.0f;
    f32 sun_g = 0.97f;
    f32 sun_b = 0.92f;
    f32 sun_intensity = 1.0f;

    f32 zenith_r = 0.12f;
    f32 zenith_g = 0.36f;
    f32 zenith_b = 0.82f;

    f32 horizon_r = 0.58f;
    f32 horizon_g = 0.76f;
    f32 horizon_b = 0.95f;

    f32 ambient_intensity = 0.40f;
    gpu::Fog3D fog{};

    gpu::Vec3 wind_vel{};
    f32 precipitation_intensity = 0.0f;
    f32 lightning_flash = 0.0f;
};

static_assert(std::is_trivially_copyable_v<AtmosphereSnapshot>,
              "AtmosphereSnapshot must be trivially copyable");

// ============================================================================
// Internal Math Helpers
// ============================================================================

namespace detail {

constexpr f32 clamp_f32(f32 v, f32 lo, f32 hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

constexpr f32 lerp_f32(f32 a, f32 b, f32 t) noexcept {
    return a + (b - a) * t;
}

constexpr f32 smoothstep_f32(f32 edge0, f32 edge1, f32 x) noexcept {
    if (edge1 <= edge0) {
        return (x >= edge1) ? 1.0f : 0.0f;
    }
    const f32 t = clamp_f32((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline f32 wrap_hours(f32 hours) noexcept {
    if (!std::isfinite(hours)) {
        return 0.0f;
    }
    f32 wrapped = std::fmod(hours, 24.0f);
    if (wrapped < 0.0f) {
        wrapped += 24.0f;
    }
    if (wrapped >= 24.0f || wrapped < 0.0f) {
        wrapped = 0.0f;
    }
    return wrapped;
}

constexpr WeatherPreset lerp_preset(const WeatherPreset& a,
                                    const WeatherPreset& b,
                                    f32 t) noexcept {
    return WeatherPreset{
        lerp_f32(a.sun_dimming, b.sun_dimming, t),
        lerp_f32(a.ambient_scale, b.ambient_scale, t),
        lerp_f32(a.sky_tint_r, b.sky_tint_r, t),
        lerp_f32(a.sky_tint_g, b.sky_tint_g, t),
        lerp_f32(a.sky_tint_b, b.sky_tint_b, t),
        lerp_f32(a.sky_tint_weight, b.sky_tint_weight, t),
        lerp_f32(a.fog_start, b.fog_start, t),
        lerp_f32(a.fog_end, b.fog_end, t),
        lerp_f32(a.fog_tint_r, b.fog_tint_r, t),
        lerp_f32(a.fog_tint_g, b.fog_tint_g, t),
        lerp_f32(a.fog_tint_b, b.fog_tint_b, t),
        lerp_f32(a.fog_tint_weight, b.fog_tint_weight, t),
        lerp_f32(a.wind_speed, b.wind_speed, t),
        lerp_f32(a.wind_gust_amp, b.wind_gust_amp, t),
        lerp_f32(a.precipitation, b.precipitation, t),
        lerp_f32(a.lightning_rate, b.lightning_rate, t),
        a.fog_enabled || b.fog_enabled,
    };
}

}  // namespace detail

// ============================================================================
// AtmosphereController (Deterministic, Zero Heap, Trivially Copyable)
// ============================================================================

class AtmosphereController {
public:
    AtmosphereController() noexcept {
        from_preset_ = weather_preset(WeatherType::Clear);
        blended_preset_ = from_preset_;
        recompute_snapshot();
    }

    void set_time_of_day(f32 hours) noexcept {
        hour_of_day_ = detail::wrap_hours(hours);
        recompute_snapshot();
    }

    void set_day_length_seconds(f32 sec) noexcept {
        if (!std::isfinite(sec) || sec <= 0.0f) {
            day_length_sec_ = 0.0f;
            return;
        }
        day_length_sec_ = sec;
    }

    void set_weather(WeatherType target, f32 blend_sec = 0.0f) noexcept {
        if (!std::isfinite(blend_sec) || blend_sec <= 0.0f) {
            current_weather_ = target;
            target_weather_ = target;
            from_preset_ = weather_preset(target);
            blended_preset_ = from_preset_;
            blend_duration_ = 0.0f;
            blend_elapsed_ = 0.0f;
            blend_t_ = 1.0f;
            recompute_snapshot();
            return;
        }
        from_preset_ = blended_preset_;
        target_weather_ = target;
        blend_duration_ = blend_sec;
        blend_elapsed_ = 0.0f;
        blend_t_ = 0.0f;
        recompute_snapshot();
    }

    void set_wind_direction(f32 angle_rad) noexcept {
        if (!std::isfinite(angle_rad)) {
            return;
        }
        wind_base_angle_ = angle_rad;
        recompute_snapshot();
    }

    AtmosphereSnapshot update(f32 dt, PCG32& rng) noexcept {
        if (!std::isfinite(dt) || dt < 0.0f) {
            dt = 0.0f;
        }

        // 1. Advance time of day with clean [0..24) wraparound.
        if (day_length_sec_ > 0.0f && dt > 0.0f) {
            const f32 delta_hours = (dt / day_length_sec_) * 24.0f;
            hour_of_day_ = detail::wrap_hours(hour_of_day_ + delta_hours);
        }

        // 2. Advance smooth weather transition.
        if (blend_duration_ > 0.0f) {
            blend_elapsed_ += dt;
            const f32 raw_t = detail::clamp_f32(blend_elapsed_ / blend_duration_, 0.0f, 1.0f);
            if (raw_t >= 1.0f - 1e-6f) {
                const WeatherPreset dst = weather_preset(target_weather_);
                current_weather_ = target_weather_;
                from_preset_ = dst;
                blended_preset_ = dst;
                blend_duration_ = 0.0f;
                blend_elapsed_ = 0.0f;
                blend_t_ = 1.0f;
            } else {
                blend_t_ = raw_t;
                const f32 smooth_t = raw_t * raw_t * (3.0f - 2.0f * raw_t);
                const WeatherPreset dst = weather_preset(target_weather_);
                blended_preset_ = detail::lerp_preset(from_preset_, dst, smooth_t);
            }
        }

        // 3. Deterministic wind gust modulation.
        wind_gust_timer_ -= dt;
        if (wind_gust_timer_ <= 0.0f) {
            wind_gust_target_ = rng.range_f32(-1.0f, 1.0f);
            wind_angle_jitter_target_ = rng.range_f32(-0.35f, 0.35f);
            wind_gust_timer_ = rng.range_f32(1.2f, 3.6f);
        }
        const f32 gust_alpha = (dt > 0.0f) ? (1.0f - std::exp(-dt * 2.5f)) : 0.0f;
        wind_gust_current_ = detail::lerp_f32(wind_gust_current_, wind_gust_target_, gust_alpha);
        wind_angle_jitter_ = detail::lerp_f32(wind_angle_jitter_, wind_angle_jitter_target_, gust_alpha);

        // 4. Deterministic storm lightning flashes.
        if (dt > 0.0f) {
            lightning_flash_ = detail::clamp_f32(lightning_flash_ - dt * 4.5f, 0.0f, 1.0f);
            lightning_cooldown_ = (lightning_cooldown_ > dt) ? (lightning_cooldown_ - dt) : 0.0f;

            if (blended_preset_.lightning_rate > 0.01f && lightning_cooldown_ <= 0.0f) {
                const f32 trigger_prob =
                    1.0f - std::exp(-blended_preset_.lightning_rate * dt);
                if (rng.next_f32() < trigger_prob) {
                    lightning_flash_ = rng.range_f32(0.75f, 1.0f);
                    lightning_cooldown_ = rng.range_f32(0.75f, 2.25f);
                }
            }
        }

        recompute_snapshot();
        return snapshot_;
    }

    f32 hour_of_day() const noexcept { return hour_of_day_; }
    f32 day_length_seconds() const noexcept { return day_length_sec_; }
    WeatherType current_weather() const noexcept { return current_weather_; }
    WeatherType target_weather() const noexcept { return target_weather_; }
    f32 weather_blend() const noexcept { return blend_t_; }
    const AtmosphereSnapshot& snapshot() const noexcept { return snapshot_; }

private:
    void recompute_snapshot() noexcept {
        AtmosphereSnapshot s{};
        s.hour_of_day = hour_of_day_;

        // Solar arc:
        //   0h (midnight) -> angle = -pi/2 (below horizon)
        //   6h (dawn)     -> angle = 0     (rising East, +X)
        //  12h (noon)     -> angle = +pi/2 (high overhead)
        //  18h (dusk)     -> angle = +pi   (setting West, -X)
        constexpr f32 kAxialTiltRad = 0.24f;  // ~13.75 deg tilt for non-degenerate 3D shadows
        const f32 solar_angle = (hour_of_day_ / 24.0f) * kTwoPi - kHalfPi;
        const f32 cos_a = std::cos(solar_angle);
        const f32 sin_a = std::sin(solar_angle);
        const f32 raw_x = cos_a;
        const f32 raw_y = sin_a * std::cos(kAxialTiltRad);
        const f32 raw_z = sin_a * std::sin(kAxialTiltRad);

        const f32 len = std::sqrt(raw_x * raw_x + raw_y * raw_y + raw_z * raw_z);
        if (len > 1e-6f) {
            const f32 inv = 1.0f / len;
            s.sun_dir = gpu::Vec3{raw_x * inv, raw_y * inv, raw_z * inv};
        } else {
            s.sun_dir = gpu::Vec3{0.0f, 1.0f, 0.0f};
        }

        const f32 sin_elev = detail::clamp_f32(s.sun_dir.y, -1.0f, 1.0f);
        s.sun_elevation_rad = std::asin(sin_elev);

        // Daylight and dawn/dusk twilight factors.
        const f32 day_factor = detail::smoothstep_f32(-0.12f, 0.35f, sin_elev);
        const f32 twilight_in = detail::smoothstep_f32(-0.18f, 0.02f, sin_elev);
        const f32 twilight_out = 1.0f - detail::smoothstep_f32(0.02f, 0.35f, sin_elev);
        const f32 twilight_factor = detail::clamp_f32(twilight_in * twilight_out, 0.0f, 1.0f);

        // Base sky palette: Night -> Day, then warm Dawn/Dusk twilight shift.
        const f32 base_zr = detail::lerp_f32(0.02f, 0.12f, day_factor);
        const f32 base_zg = detail::lerp_f32(0.03f, 0.36f, day_factor);
        const f32 base_zb = detail::lerp_f32(0.08f, 0.82f, day_factor);

        const f32 base_hr = detail::lerp_f32(0.05f, 0.58f, day_factor);
        const f32 base_hg = detail::lerp_f32(0.07f, 0.76f, day_factor);
        const f32 base_hb = detail::lerp_f32(0.14f, 0.95f, day_factor);

        f32 zr = detail::lerp_f32(base_zr, 0.14f, twilight_factor * 0.75f);
        f32 zg = detail::lerp_f32(base_zg, 0.22f, twilight_factor * 0.75f);
        f32 zb = detail::lerp_f32(base_zb, 0.45f, twilight_factor * 0.75f);

        f32 hr = detail::lerp_f32(base_hr, 0.95f, twilight_factor);
        f32 hg = detail::lerp_f32(base_hg, 0.46f, twilight_factor);
        f32 hb = detail::lerp_f32(base_hb, 0.18f, twilight_factor);

        // Apply weather sky tint (scaled by diurnal brightness so night stays dark).
        const f32 diurnal_lum = 0.14f + 0.86f * day_factor;
        const f32 w_sky = blended_preset_.sky_tint_weight;
        zr = detail::lerp_f32(zr, blended_preset_.sky_tint_r * diurnal_lum, w_sky);
        zg = detail::lerp_f32(zg, blended_preset_.sky_tint_g * diurnal_lum, w_sky);
        zb = detail::lerp_f32(zb, blended_preset_.sky_tint_b * diurnal_lum, w_sky);

        hr = detail::lerp_f32(hr, blended_preset_.sky_tint_r * diurnal_lum, w_sky);
        hg = detail::lerp_f32(hg, blended_preset_.sky_tint_g * diurnal_lum, w_sky);
        hb = detail::lerp_f32(hb, blended_preset_.sky_tint_b * diurnal_lum, w_sky);

        // Sun color and intensity.
        const f32 sun_vis = detail::smoothstep_f32(-0.06f, 0.25f, sin_elev);
        s.sun_r = detail::lerp_f32(1.00f, 1.00f, 1.0f - twilight_factor);
        s.sun_g = detail::lerp_f32(0.97f, 0.50f, twilight_factor);
        s.sun_b = detail::lerp_f32(0.92f, 0.20f, twilight_factor);
        s.sun_intensity = sun_vis * blended_preset_.sun_dimming;

        // Ambient intensity.
        f32 ambient = detail::lerp_f32(0.08f, 0.40f, day_factor) * blended_preset_.ambient_scale;

        // Lightning flash illumination.
        s.lightning_flash = detail::clamp_f32(lightning_flash_, 0.0f, 1.0f);
        if (s.lightning_flash > 0.0f) {
            const f32 flash_sky = s.lightning_flash * 0.55f;
            zr = detail::clamp_f32(zr + flash_sky * 0.88f, 0.0f, 1.0f);
            zg = detail::clamp_f32(zg + flash_sky * 0.93f, 0.0f, 1.0f);
            zb = detail::clamp_f32(zb + flash_sky * 1.00f, 0.0f, 1.0f);

            hr = detail::clamp_f32(hr + flash_sky * 0.88f, 0.0f, 1.0f);
            hg = detail::clamp_f32(hg + flash_sky * 0.93f, 0.0f, 1.0f);
            hb = detail::clamp_f32(hb + flash_sky * 1.00f, 0.0f, 1.0f);

            ambient += s.lightning_flash * 0.60f;
        }

        s.zenith_r = detail::clamp_f32(zr, 0.0f, 1.0f);
        s.zenith_g = detail::clamp_f32(zg, 0.0f, 1.0f);
        s.zenith_b = detail::clamp_f32(zb, 0.0f, 1.0f);

        s.horizon_r = detail::clamp_f32(hr, 0.0f, 1.0f);
        s.horizon_g = detail::clamp_f32(hg, 0.0f, 1.0f);
        s.horizon_b = detail::clamp_f32(hb, 0.0f, 1.0f);

        s.ambient_intensity = detail::clamp_f32(ambient, 0.0f, 2.0f);

        // Fog3D blended from horizon color and weather fog tint.
        s.fog.enabled = blended_preset_.fog_enabled;
        s.fog.start = blended_preset_.fog_start;
        s.fog.end = blended_preset_.fog_end;
        const f32 w_fog = blended_preset_.fog_tint_weight;
        s.fog.r = detail::clamp_f32(
            detail::lerp_f32(s.horizon_r, blended_preset_.fog_tint_r * diurnal_lum, w_fog),
            0.0f,
            1.0f);
        s.fog.g = detail::clamp_f32(
            detail::lerp_f32(s.horizon_g, blended_preset_.fog_tint_g * diurnal_lum, w_fog),
            0.0f,
            1.0f);
        s.fog.b = detail::clamp_f32(
            detail::lerp_f32(s.horizon_b, blended_preset_.fog_tint_b * diurnal_lum, w_fog),
            0.0f,
            1.0f);

        // Wind velocity with gusts.
        const f32 wind_speed =
            (blended_preset_.wind_speed + wind_gust_current_ * blended_preset_.wind_gust_amp > 0.0f)
                ? (blended_preset_.wind_speed + wind_gust_current_ * blended_preset_.wind_gust_amp)
                : 0.0f;
        const f32 wind_angle = wind_base_angle_ + wind_angle_jitter_;
        s.wind_vel = gpu::Vec3{
            std::cos(wind_angle) * wind_speed,
            wind_gust_current_ * 0.15f * blended_preset_.wind_gust_amp,
            std::sin(wind_angle) * wind_speed,
        };

        s.precipitation_intensity = detail::clamp_f32(blended_preset_.precipitation, 0.0f, 1.0f);
        snapshot_ = s;
    }

    f32 hour_of_day_ = 12.0f;
    f32 day_length_sec_ = 600.0f;

    WeatherType current_weather_ = WeatherType::Clear;
    WeatherType target_weather_ = WeatherType::Clear;
    WeatherPreset from_preset_{};
    WeatherPreset blended_preset_{};
    f32 blend_duration_ = 0.0f;
    f32 blend_elapsed_ = 0.0f;
    f32 blend_t_ = 1.0f;

    f32 wind_base_angle_ = 0.35f;
    f32 wind_angle_jitter_ = 0.0f;
    f32 wind_angle_jitter_target_ = 0.0f;
    f32 wind_gust_current_ = 0.0f;
    f32 wind_gust_target_ = 0.0f;
    f32 wind_gust_timer_ = 0.0f;

    f32 lightning_flash_ = 0.0f;
    f32 lightning_cooldown_ = 0.0f;

    AtmosphereSnapshot snapshot_{};
};

static_assert(std::is_trivially_copyable_v<AtmosphereController>,
              "AtmosphereController must be trivially copyable");

}  // namespace geai::atmo
