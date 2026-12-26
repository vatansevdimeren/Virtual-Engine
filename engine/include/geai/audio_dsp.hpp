#pragma once

#include "geai/audio.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace geai::audio::dsp {

namespace detail {

inline constexpr f64 kPi = 3.14159265358979323846;
inline constexpr f64 kTwoPi = 6.28318530717958647692;
inline constexpr f32 kDenormalFloor = 1e-24f;

GEAI_FORCE_INLINE f32 sanitize(f32 x) noexcept {
    if (!std::isfinite(x)) {
        return 0.0f;
    }
    if (x > -kDenormalFloor && x < kDenormalFloor) {
        return 0.0f;
    }
    return x;
}

GEAI_FORCE_INLINE f32 clamp_finite(f32 value, f32 lo, f32 hi) noexcept {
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

GEAI_FORCE_INLINE f32 valid_sample_rate(f32 sample_rate) noexcept {
    if (!std::isfinite(sample_rate) || sample_rate < 1000.0f) {
        return static_cast<f32>(kSampleRate);
    }
    return sample_rate;
}

}  // namespace detail

// ============================================================================
// Biquad Filter (Transposed Direct Form II, Stereo-Capable)
// ============================================================================

enum class FilterType : u8 {
    LowPass = 0,
    HighPass = 1,
    BandPass = 2,
};

class BiquadFilter {
public:
    BiquadFilter() noexcept = default;

    BiquadFilter(FilterType type, f32 cutoff_hz, f32 q = 0.70710678f,
                 f32 sample_rate = static_cast<f32>(kSampleRate)) noexcept {
        configure(type, cutoff_hz, q, sample_rate);
    }

    void configure(FilterType type, f32 cutoff_hz, f32 q = 0.70710678f,
                   f32 sample_rate = static_cast<f32>(kSampleRate)) noexcept {
        const f64 sr = static_cast<f64>(detail::valid_sample_rate(sample_rate));
        const f64 max_cutoff = sr * 0.45;
        const f64 fc = static_cast<f64>(
            detail::clamp_finite(cutoff_hz, 10.0f, static_cast<f32>(max_cutoff)));
        const f64 q_val = static_cast<f64>(detail::clamp_finite(q, 0.05f, 30.0f));

        const f64 w0 = detail::kTwoPi * (fc / sr);
        const f64 cos_w0 = std::cos(w0);
        const f64 sin_w0 = std::sin(w0);
        const f64 alpha = sin_w0 / (2.0 * q_val);

        f64 b0 = 1.0;
        f64 b1 = 0.0;
        f64 b2 = 0.0;
        f64 a0 = 1.0;
        f64 a1 = 0.0;
        f64 a2 = 0.0;

        switch (type) {
            case FilterType::LowPass: {
                const f64 one_minus_cos = 1.0 - cos_w0;
                b0 = one_minus_cos * 0.5;
                b1 = one_minus_cos;
                b2 = one_minus_cos * 0.5;
                a0 = 1.0 + alpha;
                a1 = -2.0 * cos_w0;
                a2 = 1.0 - alpha;
                break;
            }
            case FilterType::HighPass: {
                const f64 one_plus_cos = 1.0 + cos_w0;
                b0 = one_plus_cos * 0.5;
                b1 = -one_plus_cos;
                b2 = one_plus_cos * 0.5;
                a0 = 1.0 + alpha;
                a1 = -2.0 * cos_w0;
                a2 = 1.0 - alpha;
                break;
            }
            case FilterType::BandPass: {
                b0 = alpha;
                b1 = 0.0;
                b2 = -alpha;
                a0 = 1.0 + alpha;
                a1 = -2.0 * cos_w0;
                a2 = 1.0 - alpha;
                break;
            }
        }

        const f64 inv_a0 = (std::fabs(a0) > 1e-12) ? (1.0 / a0) : 1.0;
        b0_ = static_cast<f32>(b0 * inv_a0);
        b1_ = static_cast<f32>(b1 * inv_a0);
        b2_ = static_cast<f32>(b2 * inv_a0);
        a1_ = static_cast<f32>(a1 * inv_a0);
        a2_ = static_cast<f32>(a2 * inv_a0);
    }

    f32 process_sample(f32 x) noexcept {
        return process_channel(x, 0u);
    }

    void process_stereo(f32* interleaved, usize frames) noexcept {
        if (interleaved == nullptr || frames == 0u) {
            return;
        }
        for (usize i = 0u; i < frames; ++i) {
            const usize idx = i * 2u;
            interleaved[idx] = process_channel(interleaved[idx], 0u);
            interleaved[idx + 1u] = process_channel(interleaved[idx + 1u], 1u);
        }
    }

    void reset() noexcept {
        z1_ = {0.0f, 0.0f};
        z2_ = {0.0f, 0.0f};
    }

private:
    GEAI_FORCE_INLINE f32 process_channel(f32 raw_x, usize ch) noexcept {
        const f32 x = detail::sanitize(raw_x);
        const f32 y = detail::sanitize(b0_ * x + z1_[ch]);
        z1_[ch] = detail::sanitize(b1_ * x - a1_ * y + z2_[ch]);
        z2_[ch] = detail::sanitize(b2_ * x - a2_ * y);
        return y;
    }

    f32 b0_ = 1.0f;
    f32 b1_ = 0.0f;
    f32 b2_ = 0.0f;
    f32 a1_ = 0.0f;
    f32 a2_ = 0.0f;
    std::array<f32, 2u> z1_{0.0f, 0.0f};
    std::array<f32, 2u> z2_{0.0f, 0.0f};
};

// ============================================================================
// Stereo Schroeder Reverb (4 Parallel Damped Combs + 2 Series All-Pass)
// ============================================================================

class SchroederReverb {
public:
    f32 wet = 0.35f;        // [0..1]
    f32 room_size = 0.75f;  // [0..1]
    f32 damping = 0.35f;    // [0..1]

    SchroederReverb() noexcept = default;

    SchroederReverb(f32 wet_, f32 room_size_, f32 damping_) noexcept
        : wet(wet_), room_size(room_size_), damping(damping_) {}

    void set_wet(f32 value) noexcept { wet = detail::clamp_finite(value, 0.0f, 1.0f); }
    void set_room_size(f32 value) noexcept { room_size = detail::clamp_finite(value, 0.0f, 1.0f); }
    void set_damping(f32 value) noexcept { damping = detail::clamp_finite(value, 0.0f, 1.0f); }

    void reset() noexcept {
        comb_l0_.reset();
        comb_l1_.reset();
        comb_l2_.reset();
        comb_l3_.reset();
        comb_r0_.reset();
        comb_r1_.reset();
        comb_r2_.reset();
        comb_r3_.reset();
        ap_l0_.reset();
        ap_l1_.reset();
        ap_r0_.reset();
        ap_r1_.reset();
    }

    void process_stereo(f32* interleaved, usize frames) noexcept {
        if (interleaved == nullptr || frames == 0u) {
            return;
        }

        const f32 w = detail::clamp_finite(wet, 0.0f, 1.0f);
        const f32 dry = 1.0f - w;
        const f32 rs = detail::clamp_finite(room_size, 0.0f, 1.0f);
        const f32 feedback = 0.28f + 0.68f * rs;
        const f32 damp = detail::clamp_finite(damping, 0.0f, 1.0f) * 0.85f;
        const f32 damp_inv = 1.0f - damp;

        for (usize i = 0u; i < frames; ++i) {
            const usize idx = i * 2u;
            const f32 in_l = detail::sanitize(interleaved[idx]);
            const f32 in_r = detail::sanitize(interleaved[idx + 1u]);

            // Slight cross-feed so mono/panned impulses bloom naturally across stereo space.
            const f32 feed_l = (in_l * 0.75f + in_r * 0.25f) * 0.25f;
            const f32 feed_r = (in_r * 0.75f + in_l * 0.25f) * 0.25f;

            f32 acc_l = 0.0f;
            acc_l += comb_l0_.process(feed_l, feedback, damp, damp_inv);
            acc_l += comb_l1_.process(feed_l, feedback, damp, damp_inv);
            acc_l += comb_l2_.process(feed_l, feedback, damp, damp_inv);
            acc_l += comb_l3_.process(feed_l, feedback, damp, damp_inv);

            f32 acc_r = 0.0f;
            acc_r += comb_r0_.process(feed_r, feedback, damp, damp_inv);
            acc_r += comb_r1_.process(feed_r, feedback, damp, damp_inv);
            acc_r += comb_r2_.process(feed_r, feedback, damp, damp_inv);
            acc_r += comb_r3_.process(feed_r, feedback, damp, damp_inv);

            acc_l = ap_l1_.process(ap_l0_.process(acc_l));
            acc_r = ap_r1_.process(ap_r0_.process(acc_r));

            interleaved[idx] = detail::sanitize(in_l * dry + acc_l * w);
            interleaved[idx + 1u] = detail::sanitize(in_r * dry + acc_r * w);
        }
    }

private:
    template <usize DelaySamples>
    struct CombFilter {
        std::array<f32, DelaySamples> buffer{};
        usize index = 0u;
        f32 filter_store = 0.0f;

        void reset() noexcept {
            buffer.fill(0.0f);
            index = 0u;
            filter_store = 0.0f;
        }

        GEAI_FORCE_INLINE f32 process(f32 input, f32 feedback, f32 damp, f32 damp_inv) noexcept {
            const f32 out = buffer[index];
            filter_store = detail::sanitize(out * damp_inv + filter_store * damp);
            buffer[index] = detail::sanitize(input + filter_store * feedback);
            ++index;
            if (index >= DelaySamples) {
                index = 0u;
            }
            return out;
        }
    };

    template <usize DelaySamples>
    struct AllPassFilter {
        static constexpr f32 kFeedback = 0.5f;
        std::array<f32, DelaySamples> buffer{};
        usize index = 0u;

        void reset() noexcept {
            buffer.fill(0.0f);
            index = 0u;
        }

        GEAI_FORCE_INLINE f32 process(f32 input) noexcept {
            const f32 buf_out = buffer[index];
            const f32 y = detail::sanitize(-input + buf_out);
            buffer[index] = detail::sanitize(input + buf_out * kFeedback);
            ++index;
            if (index >= DelaySamples) {
                index = 0u;
            }
            return y;
        }
    };

    // Mutually prime / Freeverb-inspired delay lengths (samples at 44.1 kHz) with +23 stereo spread.
    static constexpr usize kStereoSpread = 23u;

    CombFilter<1116u> comb_l0_{};
    CombFilter<1188u> comb_l1_{};
    CombFilter<1277u> comb_l2_{};
    CombFilter<1356u> comb_l3_{};

    CombFilter<1116u + kStereoSpread> comb_r0_{};
    CombFilter<1188u + kStereoSpread> comb_r1_{};
    CombFilter<1277u + kStereoSpread> comb_r2_{};
    CombFilter<1356u + kStereoSpread> comb_r3_{};

    AllPassFilter<556u> ap_l0_{};
    AllPassFilter<441u> ap_l1_{};

    AllPassFilter<556u + kStereoSpread> ap_r0_{};
    AllPassFilter<441u + kStereoSpread> ap_r1_{};
};

// ============================================================================
// Stereo Ping-Pong Delay
// ============================================================================

class PingPongDelay {
public:
    static constexpr usize kDefaultMaxDelaySamples = static_cast<usize>(kSampleRate) * 2u;

    f32 delay_ms = 250.0f;
    f32 feedback = 0.45f;
    f32 wet = 0.35f;

    explicit PingPongDelay(f32 delay_ms_ = 250.0f, f32 feedback_ = 0.45f, f32 wet_ = 0.35f,
                           f32 sample_rate_ = static_cast<f32>(kSampleRate),
                           usize max_delay_samples = kDefaultMaxDelaySamples)
        : delay_ms(delay_ms_),
          feedback(feedback_),
          wet(wet_),
          sample_rate_(detail::valid_sample_rate(sample_rate_)),
          buffer_l_(max_delay_samples < 2u ? 2u : max_delay_samples, 0.0f),
          buffer_r_(max_delay_samples < 2u ? 2u : max_delay_samples, 0.0f) {}

    void set_delay_ms(f32 ms) noexcept { delay_ms = ms; }
    void set_feedback(f32 fb) noexcept { feedback = detail::clamp_finite(fb, 0.0f, 0.98f); }
    void set_wet(f32 w) noexcept { wet = detail::clamp_finite(w, 0.0f, 1.0f); }
    void set_sample_rate(f32 sr) noexcept { sample_rate_ = detail::valid_sample_rate(sr); }

    usize delay_samples() const noexcept {
        const usize max_delay = buffer_l_.size() - 1u;
        const f32 clamped_ms = detail::clamp_finite(delay_ms, 0.1f, 60000.0f);
        const f64 raw = std::round(static_cast<f64>(clamped_ms) * 0.001 *
                                   static_cast<f64>(sample_rate_));
        if (!std::isfinite(raw) || raw < 1.0) {
            return 1u;
        }
        if (raw >= static_cast<f64>(max_delay)) {
            return max_delay;
        }
        return static_cast<usize>(raw);
    }

    void reset() noexcept {
        std::fill(buffer_l_.begin(), buffer_l_.end(), 0.0f);
        std::fill(buffer_r_.begin(), buffer_r_.end(), 0.0f);
        write_index_ = 0u;
    }

    void process_stereo(f32* interleaved, usize frames) noexcept {
        if (interleaved == nullptr || frames == 0u || buffer_l_.size() < 2u) {
            return;
        }

        const usize buf_size = buffer_l_.size();
        const usize delay = delay_samples();
        const f32 fb = detail::clamp_finite(feedback, 0.0f, 0.98f);
        const f32 w = detail::clamp_finite(wet, 0.0f, 1.0f);
        const f32 dry = 1.0f - w;

        for (usize i = 0u; i < frames; ++i) {
            const usize idx = i * 2u;
            const f32 in_l = detail::sanitize(interleaved[idx]);
            const f32 in_r = detail::sanitize(interleaved[idx + 1u]);

            const usize read_index = (write_index_ + buf_size - delay) % buf_size;
            const f32 delayed_l = buffer_l_[read_index];
            const f32 delayed_r = buffer_r_[read_index];

            // Cross-channel feedback creates stereo ping-pong bouncing.
            buffer_l_[write_index_] = detail::sanitize(in_l + delayed_r * fb);
            buffer_r_[write_index_] = detail::sanitize(in_r + delayed_l * fb);

            ++write_index_;
            if (write_index_ >= buf_size) {
                write_index_ = 0u;
            }

            interleaved[idx] = detail::sanitize(in_l * dry + delayed_l * w);
            interleaved[idx + 1u] = detail::sanitize(in_r * dry + delayed_r * w);
        }
    }

private:
    f32 sample_rate_ = static_cast<f32>(kSampleRate);
    std::vector<f32> buffer_l_;
    std::vector<f32> buffer_r_;
    usize write_index_ = 0u;
};

// ============================================================================
// Dynamic Soft-Clip Limiter / Compressor
// ============================================================================

class SoftLimiter {
public:
    f32 threshold = 0.80f;   // Linear amplitude where compression engages
    f32 ceiling = 0.98f;     // Maximum output amplitude ceiling
    f32 attack_ms = 2.0f;    // Envelope attack time in milliseconds
    f32 release_ms = 80.0f;  // Envelope release time in milliseconds
    f32 ratio = 8.0f;        // Compression ratio (>= 1.0)
    f32 makeup_gain = 1.0f;  // Post-compression gain multiplier

    SoftLimiter() noexcept = default;

    SoftLimiter(f32 threshold_, f32 ceiling_, f32 attack_ms_ = 2.0f, f32 release_ms_ = 80.0f,
                f32 ratio_ = 8.0f) noexcept
        : threshold(threshold_),
          ceiling(ceiling_),
          attack_ms(attack_ms_),
          release_ms(release_ms_),
          ratio(ratio_) {}

    void reset() noexcept {
        envelope_ = 0.0f;
        current_gain_ = 1.0f;
    }

    f32 current_gain() const noexcept { return current_gain_; }

    f32 process_sample(f32 x, f32 sample_rate = static_cast<f32>(kSampleRate)) noexcept {
        const f32 sr = detail::valid_sample_rate(sample_rate);
        const f32 s = detail::sanitize(x);
        const f32 gain = update_envelope_and_gain(std::fabs(s), sr);
        const f32 mk = detail::clamp_finite(makeup_gain, 0.0f, 16.0f);
        return soft_clip(s * gain * mk);
    }

    void process_stereo(f32* interleaved, usize frames,
                        f32 sample_rate = static_cast<f32>(kSampleRate)) noexcept {
        if (interleaved == nullptr || frames == 0u) {
            return;
        }
        const f32 sr = detail::valid_sample_rate(sample_rate);
        const f32 mk = detail::clamp_finite(makeup_gain, 0.0f, 16.0f);

        for (usize i = 0u; i < frames; ++i) {
            const usize idx = i * 2u;
            const f32 l = detail::sanitize(interleaved[idx]);
            const f32 r = detail::sanitize(interleaved[idx + 1u]);
            const f32 peak = std::max(std::fabs(l), std::fabs(r));
            const f32 gain = update_envelope_and_gain(peak, sr) * mk;

            interleaved[idx] = soft_clip(l * gain);
            interleaved[idx + 1u] = soft_clip(r * gain);
        }
    }

private:
    f32 update_envelope_and_gain(f32 peak, f32 sample_rate) noexcept {
        const f32 atk_s = detail::clamp_finite(attack_ms, 0.05f, 1000.0f) * 0.001f;
        const f32 rel_s = detail::clamp_finite(release_ms, 1.0f, 5000.0f) * 0.001f;
        const f32 atk_coeff = std::exp(-1.0f / (atk_s * sample_rate));
        const f32 rel_coeff = std::exp(-1.0f / (rel_s * sample_rate));

        if (peak > envelope_) {
            envelope_ = atk_coeff * envelope_ + (1.0f - atk_coeff) * peak;
        } else {
            envelope_ = rel_coeff * envelope_ + (1.0f - rel_coeff) * peak;
        }
        envelope_ = detail::sanitize(envelope_);

        const f32 thresh = detail::clamp_finite(threshold, 0.05f, 1.0f);
        const f32 rat = detail::clamp_finite(ratio, 1.0f, 100.0f);

        f32 gain = 1.0f;
        if (envelope_ > thresh) {
            const f32 over = envelope_ / thresh;
            const f32 compressed = thresh * std::pow(over, 1.0f / rat);
            gain = compressed / envelope_;
        }
        current_gain_ = detail::clamp_finite(gain, 0.0f, 1.0f);
        return current_gain_;
    }

    f32 soft_clip(f32 x) const noexcept {
        const f32 s = detail::sanitize(x);
        const f32 ceil_val = detail::clamp_finite(ceiling, 0.1f, 1.0f);
        const f32 knee = ceil_val * 0.85f;
        const f32 abs_s = std::fabs(s);
        if (abs_s <= knee) {
            return s;
        }
        const f32 headroom = ceil_val - knee;
        const f32 shaped = knee + headroom * std::tanh((abs_s - knee) / headroom);
        return (s >= 0.0f) ? shaped : -shaped;
    }

    f32 envelope_ = 0.0f;
    f32 current_gain_ = 1.0f;
};

// ============================================================================
// ADSR Envelope + 2-Operator FM Synthesizer
// ============================================================================

struct AdsrParams {
    f32 attack_s = 0.01f;
    f32 decay_s = 0.10f;
    f32 sustain = 0.60f;
    f32 release_s = 0.15f;
};

struct FmPatch {
    f32 carrier_hz = 220.0f;
    f32 mod_ratio = 2.0f;
    f32 mod_index = 2.5f;
    AdsrParams adsr{};
    f32 pitch_end_hz = 0.0f;  // If > 0, sweeps carrier_hz -> pitch_end_hz over duration
    f32 gain = 0.8f;
    f32 mod_feedback = 0.0f;  // Optional modulator self-feedback [0..1]

    static constexpr FmPatch laser() noexcept {
        return FmPatch{
            1200.0f,
            1.5f,
            3.2f,
            AdsrParams{0.003f, 0.08f, 0.35f, 0.09f},
            140.0f,
            0.85f,
            0.15f,
        };
    }

    static constexpr FmPatch impact() noexcept {
        return FmPatch{
            140.0f,
            1.41421356f,
            6.0f,
            AdsrParams{0.002f, 0.14f, 0.15f, 0.22f},
            38.0f,
            0.90f,
            0.35f,
        };
    }

    static constexpr FmPatch synth_lead() noexcept {
        return FmPatch{
            440.0f,
            2.0f,
            2.2f,
            AdsrParams{0.015f, 0.12f, 0.65f, 0.18f},
            0.0f,
            0.80f,
            0.10f,
        };
    }
};

class FmSynthVoice {
public:
    static f32 evaluate_adsr(const AdsrParams& adsr, f32 time_s, f32 note_off_s) noexcept {
        if (!std::isfinite(time_s) || time_s < 0.0f) {
            return 0.0f;
        }
        const f32 atk = detail::clamp_finite(adsr.attack_s, 0.0f, 30.0f);
        const f32 dec = detail::clamp_finite(adsr.decay_s, 0.0f, 30.0f);
        const f32 sus = detail::clamp_finite(adsr.sustain, 0.0f, 1.0f);
        const f32 rel = detail::clamp_finite(adsr.release_s, 0.0f, 30.0f);
        const f32 off_t = detail::clamp_finite(note_off_s, 0.0f, 600.0f);

        auto pre_release_level = [atk, dec, sus](f32 t) noexcept -> f32 {
            if (atk > 0.0f && t < atk) {
                return t / atk;
            }
            const f32 after_atk = t - atk;
            if (dec > 0.0f && after_atk < dec) {
                const f32 frac = after_atk / dec;
                return 1.0f + (sus - 1.0f) * frac;
            }
            return sus;
        };

        if (time_s < off_t) {
            return detail::clamp_finite(pre_release_level(time_s), 0.0f, 1.0f);
        }

        if (rel <= 0.0f) {
            return 0.0f;
        }

        const f32 rel_elapsed = time_s - off_t;
        if (rel_elapsed >= rel) {
            return 0.0f;
        }

        const f32 start_level = pre_release_level(off_t);
        const f32 env = start_level * (1.0f - (rel_elapsed / rel));
        return detail::clamp_finite(env, 0.0f, 1.0f);
    }

    void render_mono(const FmPatch& patch, f32 duration_s, std::vector<f32>& out,
                     f32 sample_rate = static_cast<f32>(kSampleRate)) const {
        out.clear();
        if (!std::isfinite(duration_s) || duration_s <= 0.0f) {
            return;
        }

        const f32 sr = detail::valid_sample_rate(sample_rate);
        const f64 sr_d = static_cast<f64>(sr);
        const f64 clamped_dur = static_cast<f64>(detail::clamp_finite(duration_s, 0.0f, 60.0f));
        const usize total_samples = static_cast<usize>(std::ceil(clamped_dur * sr_d));
        if (total_samples == 0u) {
            return;
        }

        out.resize(total_samples, 0.0f);

        const f32 base_carrier = detail::clamp_finite(patch.carrier_hz, 1.0f, sr * 0.45f);
        const f32 end_carrier = (std::isfinite(patch.pitch_end_hz) && patch.pitch_end_hz > 0.0f)
                                    ? detail::clamp_finite(patch.pitch_end_hz, 1.0f, sr * 0.45f)
                                    : base_carrier;
        const f32 mod_ratio = detail::clamp_finite(patch.mod_ratio, 0.0f, 64.0f);
        const f32 mod_index = detail::clamp_finite(patch.mod_index, 0.0f, 64.0f);
        const f32 gain = detail::clamp_finite(patch.gain, 0.0f, 2.0f);
        const f32 mod_fb = detail::clamp_finite(patch.mod_feedback, 0.0f, 1.0f);

        const f32 rel = detail::clamp_finite(patch.adsr.release_s, 0.0f, 30.0f);
        const f32 dur_f = static_cast<f32>(clamped_dur);
        const f32 note_off_s = (dur_f > rel) ? (dur_f - rel) : (dur_f * 0.5f);

        const bool has_sweep = (end_carrier != base_carrier);
        const f64 log_ratio = has_sweep
                                  ? std::log(static_cast<f64>(end_carrier) /
                                             static_cast<f64>(base_carrier))
                                  : 0.0;

        f64 carrier_phase = 0.0;
        f64 mod_phase = 0.0;
        f64 prev_mod = 0.0;

        for (usize i = 0u; i < total_samples; ++i) {
            const f64 t = static_cast<f64>(i) / sr_d;
            const f32 env = evaluate_adsr(patch.adsr, static_cast<f32>(t), note_off_s);

            f64 inst_carrier = static_cast<f64>(base_carrier);
            if (has_sweep) {
                const f64 u = (clamped_dur > 0.0) ? std::min(1.0, t / clamped_dur) : 1.0;
                inst_carrier = static_cast<f64>(base_carrier) * std::exp(log_ratio * u);
            }
            const f64 inst_mod = inst_carrier * static_cast<f64>(mod_ratio);

            const f64 mod_signal = std::sin(mod_phase + static_cast<f64>(mod_fb) * prev_mod);
            prev_mod = mod_signal;

            // Scale modulation depth gently with envelope so attacks are bright and tails clean.
            const f64 dyn_index = static_cast<f64>(mod_index) * (0.25 + 0.75 * static_cast<f64>(env));
            const f64 sample = std::sin(carrier_phase + dyn_index * mod_signal) *
                               static_cast<f64>(env) * static_cast<f64>(gain);

            out[i] = detail::sanitize(static_cast<f32>(sample));

            carrier_phase += detail::kTwoPi * (inst_carrier / sr_d);
            if (carrier_phase >= detail::kTwoPi) {
                carrier_phase = std::fmod(carrier_phase, detail::kTwoPi);
            }
            mod_phase += detail::kTwoPi * (inst_mod / sr_d);
            if (mod_phase >= detail::kTwoPi) {
                mod_phase = std::fmod(mod_phase, detail::kTwoPi);
            }
        }
    }
};

}  // namespace geai::audio::dsp
