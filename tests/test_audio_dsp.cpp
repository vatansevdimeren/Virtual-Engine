#include "test_support.hpp"

#include "geai/audio_dsp.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace geai;
using namespace geai::audio::dsp;

f32 compute_rms(const std::vector<f32>& samples, usize start, usize end) {
    if (start >= end || end > samples.size()) {
        return 0.0f;
    }
    f64 sum_sq = 0.0;
    for (usize i = start; i < end; ++i) {
        const f64 v = static_cast<f64>(samples[i]);
        sum_sq += v * v;
    }
    return static_cast<f32>(std::sqrt(sum_sq / static_cast<f64>(end - start)));
}

f32 compute_stereo_rms(const std::vector<f32>& interleaved, usize start_frame, usize end_frame) {
    const usize total_frames = interleaved.size() / 2u;
    if (start_frame >= end_frame || end_frame > total_frames) {
        return 0.0f;
    }
    f64 sum_sq = 0.0;
    for (usize f = start_frame; f < end_frame; ++f) {
        const f64 l = static_cast<f64>(interleaved[f * 2u]);
        const f64 r = static_cast<f64>(interleaved[f * 2u + 1u]);
        sum_sq += 0.5 * (l * l + r * r);
    }
    return static_cast<f32>(std::sqrt(sum_sq / static_cast<f64>(end_frame - start_frame)));
}

bool all_finite(const std::vector<f32>& buf) {
    for (f32 s : buf) {
        if (!std::isfinite(s)) {
            return false;
        }
    }
    return true;
}

f32 measure_biquad_sine_rms(BiquadFilter& filter, f32 freq_hz, usize total_samples) {
    filter.reset();
    constexpr f64 kTwoPi = 6.28318530717958647692;
    const f64 sr = static_cast<f64>(geai::audio::kSampleRate);
    std::vector<f32> out(total_samples, 0.0f);
    for (usize i = 0u; i < total_samples; ++i) {
        const f32 x = static_cast<f32>(std::sin(kTwoPi * static_cast<f64>(freq_hz) *
                                                static_cast<f64>(i) / sr));
        out[i] = filter.process_sample(x);
    }
    CHECK(all_finite(out));
    // Measure steady-state second half to ignore initial transient.
    return compute_rms(out, total_samples / 2u, total_samples);
}

void test_biquad_filter() {
    const f32 sr = static_cast<f32>(geai::audio::kSampleRate);
    constexpr usize kSamples = 4096u;

    BiquadFilter lp;
    lp.configure(FilterType::LowPass, 500.0f, 0.70710678f, sr);
    const f32 lp_low = measure_biquad_sine_rms(lp, 100.0f, kSamples);
    const f32 lp_high = measure_biquad_sine_rms(lp, 8000.0f, kSamples);
    CHECK(lp_low > 0.60f);
    CHECK(lp_high < lp_low * 0.05f);

    BiquadFilter hp;
    hp.configure(FilterType::HighPass, 2000.0f, 0.70710678f, sr);
    const f32 hp_low = measure_biquad_sine_rms(hp, 100.0f, kSamples);
    const f32 hp_high = measure_biquad_sine_rms(hp, 6000.0f, kSamples);
    CHECK(hp_high > 0.60f);
    CHECK(hp_low < hp_high * 0.05f);

    BiquadFilter bp;
    bp.configure(FilterType::BandPass, 1000.0f, 2.0f, sr);
    const f32 bp_center = measure_biquad_sine_rms(bp, 1000.0f, kSamples);
    const f32 bp_low = measure_biquad_sine_rms(bp, 100.0f, kSamples);
    const f32 bp_high = measure_biquad_sine_rms(bp, 10000.0f, kSamples);
    CHECK(bp_center > 0.50f);
    CHECK(bp_low < bp_center * 0.20f);
    CHECK(bp_high < bp_center * 0.20f);

    // Stereo independence: L has 100 Hz, R has silence -> R must stay silent.
    lp.reset();
    std::vector<f32> stereo(512u * 2u, 0.0f);
    for (usize i = 0u; i < 512u; ++i) {
        stereo[i * 2u] = static_cast<f32>(std::sin(0.05 * static_cast<f64>(i)));
        stereo[i * 2u + 1u] = 0.0f;
    }
    lp.process_stereo(stereo.data(), 512u);
    CHECK(all_finite(stereo));
    f32 max_r = 0.0f;
    for (usize i = 0u; i < 512u; ++i) {
        max_r = std::max(max_r, std::fabs(stereo[i * 2u + 1u]));
    }
    CHECK(max_r == 0.0f);

    // NaN/Inf resilience.
    const f32 nan_out = lp.process_sample(std::numeric_limits<f32>::quiet_NaN());
    const f32 inf_out = lp.process_sample(std::numeric_limits<f32>::infinity());
    CHECK(std::isfinite(nan_out));
    CHECK(std::isfinite(inf_out));
}

void test_schroeder_reverb() {
    SchroederReverb reverb(0.5f, 0.78f, 0.35f);
    constexpr usize kFrames = 44100u;
    std::vector<f32> stereo(kFrames * 2u, 0.0f);
    stereo[0] = 1.0f;
    stereo[1] = 1.0f;

    reverb.process_stereo(stereo.data(), kFrames);
    CHECK(all_finite(stereo));

    const f32 early_rms = compute_stereo_rms(stereo, 1500u, 15000u);
    const f32 late_rms = compute_stereo_rms(stereo, 28000u, 44100u);
    CHECK(early_rms > 0.005f);
    CHECK(late_rms > 0.0f);
    CHECK(late_rms < early_rms);

    // Stereo decorrelation: L and R tails should differ due to stereo spread.
    f32 max_lr_diff = 0.0f;
    for (usize f = 1500u; f < 10000u; ++f) {
        const f32 diff = std::fabs(stereo[f * 2u] - stereo[f * 2u + 1u]);
        if (diff > max_lr_diff) {
            max_lr_diff = diff;
        }
    }
    CHECK(max_lr_diff > 0.001f);

    // Reset clears internal delay lines to silence.
    reverb.reset();
    std::vector<f32> silent(2048u * 2u, 0.0f);
    reverb.process_stereo(silent.data(), 2048u);
    CHECK(compute_stereo_rms(silent, 0u, 2048u) == 0.0f);
}

void test_ping_pong_delay() {
    const f32 sr = static_cast<f32>(geai::audio::kSampleRate);
    PingPongDelay delay(50.0f, 0.5f, 0.5f, sr);
    const usize d = delay.delay_samples();
    CHECK(d == 2205u);

    const usize total_frames = d * 4u + 128u;
    std::vector<f32> stereo(total_frames * 2u, 0.0f);
    stereo[0] = 1.0f;  // Left impulse only
    stereo[1] = 0.0f;

    delay.process_stereo(stereo.data(), total_frames);
    CHECK(all_finite(stereo));

    // Dry impulse at frame 0.
    CHECK(std::fabs(stereo[0] - 0.5f) < 1e-5f);
    CHECK(std::fabs(stereo[1] - 0.0f) < 1e-5f);

    // First echo at offset D on Left.
    CHECK(std::fabs(stereo[d * 2u] - 0.5f) < 1e-5f);
    CHECK(std::fabs(stereo[d * 2u + 1u] - 0.0f) < 1e-5f);

    // Second echo at offset 2*D ping-ponged to Right (attenuated by feedback 0.5).
    CHECK(std::fabs(stereo[(2u * d) * 2u] - 0.0f) < 1e-5f);
    CHECK(std::fabs(stereo[(2u * d) * 2u + 1u] - 0.25f) < 1e-5f);

    // Third echo at offset 3*D back on Left (attenuated by feedback^2 = 0.25).
    CHECK(std::fabs(stereo[(3u * d) * 2u] - 0.125f) < 1e-5f);
    CHECK(std::fabs(stereo[(3u * d) * 2u + 1u] - 0.0f) < 1e-5f);

    // Reset clears buffer.
    delay.reset();
    std::vector<f32> zeros(d * 2u * 2u, 0.0f);
    delay.process_stereo(zeros.data(), d * 2u);
    CHECK(compute_stereo_rms(zeros, 0u, d * 2u) == 0.0f);
}

void test_soft_limiter() {
    SoftLimiter limiter(0.75f, 0.95f, 1.0f, 50.0f, 10.0f);

    // Quiet signal below threshold passes through linearly.
    const f32 quiet_out = limiter.process_sample(0.25f);
    CHECK(std::fabs(quiet_out - 0.25f) < 1e-5f);

    // Loud stereo burst is compressed and strictly bounded by ceiling.
    constexpr usize kFrames = 1024u;
    std::vector<f32> stereo(kFrames * 2u, 0.0f);
    for (usize i = 0u; i < kFrames; ++i) {
        const f32 s = (i % 2u == 0u) ? 5.0f : -6.0f;
        stereo[i * 2u] = s;
        stereo[i * 2u + 1u] = s * 0.5f;
    }
    limiter.process_stereo(stereo.data(), kFrames);
    CHECK(all_finite(stereo));
    CHECK(limiter.current_gain() < 0.8f);

    for (f32 v : stereo) {
        CHECK(std::fabs(v) <= limiter.ceiling + 1e-5f);
    }

    limiter.reset();
    CHECK(limiter.current_gain() == 1.0f);
}

void test_fm_synth_voice() {
    FmSynthVoice synth;

    // Test aggregate-initialized custom FmPatch.
    const FmPatch custom_patch{
        330.0f,
        2.0f,
        3.0f,
        AdsrParams{0.01f, 0.08f, 0.6f, 0.12f},
    };
    std::vector<f32> pcm_a;
    std::vector<f32> pcm_b;
    synth.render_mono(custom_patch, 0.5f, pcm_a);
    synth.render_mono(custom_patch, 0.5f, pcm_b);

    CHECK(pcm_a.size() == static_cast<usize>(geai::audio::kSampleRate / 2u));
    CHECK(all_finite(pcm_a));
    CHECK(pcm_a == pcm_b);  // Strict determinism

    const f32 rms = compute_rms(pcm_a, 0u, pcm_a.size());
    f32 peak = 0.0f;
    for (f32 s : pcm_a) {
        peak = std::max(peak, std::fabs(s));
    }
    CHECK(rms > 0.10f);
    CHECK(peak > 0.25f);
    CHECK(peak <= 1.0f);

    // Test built-in laser & impact patches.
    std::vector<f32> laser_pcm;
    synth.render_mono(FmPatch::laser(), 0.25f, laser_pcm);
    CHECK(!laser_pcm.empty());
    CHECK(all_finite(laser_pcm));
    CHECK(compute_rms(laser_pcm, 0u, laser_pcm.size()) > 0.05f);

    std::vector<f32> impact_pcm;
    synth.render_mono(FmPatch::impact(), 0.35f, impact_pcm);
    CHECK(!impact_pcm.empty());
    CHECK(all_finite(impact_pcm));
    CHECK(compute_rms(impact_pcm, 0u, impact_pcm.size()) > 0.05f);

    // Edge cases: zero/negative/NaN duration yields empty output safely.
    std::vector<f32> empty_pcm;
    synth.render_mono(custom_patch, 0.0f, empty_pcm);
    CHECK(empty_pcm.empty());
    synth.render_mono(custom_patch, -1.0f, empty_pcm);
    CHECK(empty_pcm.empty());
    synth.render_mono(custom_patch, std::numeric_limits<f32>::quiet_NaN(), empty_pcm);
    CHECK(empty_pcm.empty());

    // Regression: duration_s exceeding 60s clamp must still trigger release within clamped buffer.
    const FmPatch long_patch{
        220.0f,
        1.0f,
        1.5f,
        AdsrParams{0.01f, 0.05f, 0.8f, 1.0f},
    };
    std::vector<f32> clamped_pcm;
    constexpr f32 kLowSr = 8000.0f;
    synth.render_mono(long_patch, 120.0f, clamped_pcm, kLowSr);
    CHECK(clamped_pcm.size() == static_cast<usize>(60u * 8000u));
    CHECK(all_finite(clamped_pcm));
    const f32 sustain_rms = compute_rms(clamped_pcm, 200000u, 208000u);
    const f32 tail_rms = compute_rms(clamped_pcm, clamped_pcm.size() - 800u, clamped_pcm.size());
    CHECK(sustain_rms > 0.15f);
    CHECK(tail_rms < sustain_rms * 0.15f);
}

void test_ping_pong_delay_clamping() {
    PingPongDelay small_delay(100.0f, 0.5f, 0.5f, 44100.0f, 256u);
    CHECK(small_delay.delay_samples() == 255u);

    small_delay.set_delay_ms(60000.0f);
    CHECK(small_delay.delay_samples() == 255u);

    small_delay.set_delay_ms(std::numeric_limits<f32>::infinity());
    CHECK(small_delay.delay_samples() >= 1u && small_delay.delay_samples() <= 255u);

    small_delay.set_delay_ms(std::numeric_limits<f32>::quiet_NaN());
    CHECK(small_delay.delay_samples() >= 1u && small_delay.delay_samples() <= 255u);

    small_delay.set_delay_ms(-50.0f);
    CHECK(small_delay.delay_samples() >= 1u && small_delay.delay_samples() <= 255u);
}

}  // namespace

int main() {
    test_biquad_filter();
    test_schroeder_reverb();
    test_ping_pong_delay();
    test_ping_pong_delay_clamping();
    test_soft_limiter();
    test_fm_synth_voice();
    return ::test::finish("test_audio_dsp");
}
