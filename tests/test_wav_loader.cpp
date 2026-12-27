#include "test_support.hpp"

#include "geai/wav_loader.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace geai;
using namespace geai::audio::wav;

void append_u16_le(std::vector<u8>& buf, u16 v) {
    buf.push_back(static_cast<u8>(v & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
}

void append_u32_le(std::vector<u8>& buf, u32 v) {
    buf.push_back(static_cast<u8>(v & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

void append_fourcc(std::vector<u8>& buf, const char (&tag)[5]) {
    buf.push_back(static_cast<u8>(tag[0]));
    buf.push_back(static_cast<u8>(tag[1]));
    buf.push_back(static_cast<u8>(tag[2]));
    buf.push_back(static_cast<u8>(tag[3]));
}

void append_f32_le(std::vector<u8>& buf, f32 v) {
    u32 u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    append_u32_le(buf, u);
}

std::vector<u8> build_wav(u16 audio_format,
                          u16 channels,
                          u32 sample_rate,
                          u16 bits_per_sample,
                          const std::vector<u8>& pcm_data,
                          bool include_odd_junk = false) {
    const u16 block_align = static_cast<u16>(channels * (bits_per_sample / 8u));
    const u32 byte_rate = sample_rate * static_cast<u32>(block_align);

    std::vector<u8> out;
    append_fourcc(out, "RIFF");
    append_u32_le(out, 0u);  // placeholder
    append_fourcc(out, "WAVE");

    if (include_odd_junk) {
        append_fourcc(out, "JUNK");
        append_u32_le(out, 3u);
        out.push_back('a');
        out.push_back('b');
        out.push_back('c');
        out.push_back(0u);  // pad byte
    }

    append_fourcc(out, "fmt ");
    append_u32_le(out, 16u);
    append_u16_le(out, audio_format);
    append_u16_le(out, channels);
    append_u32_le(out, sample_rate);
    append_u32_le(out, byte_rate);
    append_u16_le(out, block_align);
    append_u16_le(out, bits_per_sample);

    append_fourcc(out, "data");
    append_u32_le(out, static_cast<u32>(pcm_data.size()));
    out.insert(out.end(), pcm_data.begin(), pcm_data.end());
    if ((pcm_data.size() & 1u) != 0u) {
        out.push_back(0u);
    }

    const u32 riff_size = static_cast<u32>(out.size() - 8u);
    out[4] = static_cast<u8>(riff_size & 0xFFu);
    out[5] = static_cast<u8>((riff_size >> 8u) & 0xFFu);
    out[6] = static_cast<u8>((riff_size >> 16u) & 0xFFu);
    out[7] = static_cast<u8>((riff_size >> 24u) & 0xFFu);
    return out;
}

void test_round_trip_and_mixer() {
    constexpr usize kFrames = 4410u;  // 0.1 s at 44100 Hz
    constexpr f64 kTwoPi = 6.28318530717958647692;
    constexpr f64 kFreq = 440.0;

    std::vector<i16> stereo(kFrames * 2u, 0);
    for (usize i = 0u; i < kFrames; ++i) {
        const f64 phase = kTwoPi * kFreq * static_cast<f64>(i) / static_cast<f64>(audio::kSampleRate);
        const f64 l = 0.5 * std::sin(phase);
        const f64 r = 0.5 * std::cos(phase);
        stereo[i * 2u] = static_cast<i16>(std::lround(l * 32767.0));
        stereo[i * 2u + 1u] = static_cast<i16>(std::lround(r * 32767.0));
    }

    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "geai_test_wav_loader_440hz.wav";
    const std::string tmp_str = tmp_path.string();
    CHECK(audio::write_wav(tmp_str.c_str(), stereo));

    AudioClip clip;
    std::string error;
    CHECK(load_wav_file(tmp_str, clip, error));
    CHECK(error.empty());
    CHECK(clip.sample_rate == audio::kSampleRate);
    CHECK(clip.channels == 2u);
    CHECK(clip.frame_count() == kFrames);

    f32 max_err = 0.0f;
    for (usize i = 0u; i < stereo.size(); ++i) {
        const f32 expected = static_cast<f32>(stereo[i]) / 32768.0f;
        const f32 err = std::fabs(clip.stereo_pcm[i] - expected);
        if (err > max_err) {
            max_err = err;
        }
    }
    CHECK(max_err < 1e-5f);

    // Play through SampleMixer::render and verify output accuracy.
    SampleMixer mixer;
    const u32 clip_id = mixer.add_clip(clip);
    CHECK(mixer.clip_count() == 1u);
    CHECK(mixer.play(clip_id, 1.0f, 0.0f, 1.0f, false));
    CHECK(mixer.active_voices() == 1u);

    std::vector<i16> mixed(kFrames * 2u, 0);
    mixer.render(mixed);
    CHECK(mixer.active_voices() == 0u);

    // Soft clipping via tanh(x) has small difference near 0.5 (tanh(0.5) ~= 0.462).
    f64 energy_orig = 0.0;
    f64 energy_mixed = 0.0;
    for (usize i = 0u; i < mixed.size(); ++i) {
        const f64 a = static_cast<f64>(stereo[i]) / 32768.0;
        const f64 b = static_cast<f64>(mixed[i]) / 32768.0;
        energy_orig += a * a;
        energy_mixed += b * b;
        // Same sign for non-tiny samples.
        if (std::fabs(a) > 0.02) {
            CHECK((a > 0.0) == (b > 0.0));
        }
    }
    CHECK(energy_mixed > 0.5 * energy_orig);
    CHECK(energy_mixed < energy_orig);

    // Pan left/right isolation.
    std::vector<i16> pan_out(256u * 2u, 0);
    CHECK(mixer.play(clip_id, 1.0f, -1.0f, 1.0f, false));
    mixer.render(pan_out);
    i32 max_r = 0;
    i32 max_l = 0;
    for (usize i = 0u; i < 256u; ++i) {
        max_l = std::max(max_l, static_cast<i32>(std::abs(pan_out[i * 2u])));
        max_r = std::max(max_r, static_cast<i32>(std::abs(pan_out[i * 2u + 1u])));
    }
    CHECK(max_l > 1000);
    CHECK(max_r == 0);

    // Voice limit (16) and soft clipping under heavy overdrive.
    mixer.stop_all();
    for (usize v = 0u; v < SampleMixer::kMaxVoices + 4u; ++v) {
        CHECK(mixer.play(clip_id, 1.0f, 0.0f, 1.0f + 0.01f * static_cast<f32>(v), true));
    }
    CHECK(mixer.active_voices() == static_cast<u32>(SampleMixer::kMaxVoices));

    std::vector<i16> loud_out(512u * 2u, 0);
    mixer.render(loud_out);
    i32 peak = 0;
    for (i16 s : loud_out) {
        peak = std::max(peak, static_cast<i32>(std::abs(static_cast<i32>(s))));
    }
    CHECK(peak > 20000);
    CHECK(peak <= 32767);

    // Invalid play arguments are safely rejected.
    CHECK(!mixer.play(99u, 1.0f, 0.0f, 1.0f, false));
    CHECK(!mixer.play(clip_id, -1.0f, 0.0f, 1.0f, false));
    CHECK(!mixer.play(clip_id, 1.0f, 0.0f, 0.0f, false));
    CHECK(!mixer.play(clip_id, std::numeric_limits<f32>::quiet_NaN(), 0.0f, 1.0f, false));

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

void test_formats_and_resampling() {
    // 8-bit unsigned PCM mono with odd JUNK chunk.
    std::vector<u8> pcm8 = {0u, 128u, 255u};
    const std::vector<u8> wav8 = build_wav(1u, 1u, audio::kSampleRate, 8u, pcm8, true);
    AudioClip clip8;
    std::string err;
    CHECK(load_wav_memory(wav8, clip8, err));
    CHECK(clip8.channels == 1u);
    CHECK(clip8.frame_count() == 3u);
    CHECK(std::fabs(clip8.stereo_pcm[0] - (-1.0f)) < 1e-4f);
    CHECK(std::fabs(clip8.stereo_pcm[1] - (-1.0f)) < 1e-4f);
    CHECK(std::fabs(clip8.stereo_pcm[2] - 0.0f) < 1e-4f);
    CHECK(clip8.stereo_pcm[4] > 0.98f);

    // IEEE 32-bit float stereo at half sample rate (22050 Hz -> 44100 Hz) with NaN/Inf.
    std::vector<u8> pcm_f32;
    append_f32_le(pcm_f32, 0.0f);
    append_f32_le(pcm_f32, 0.25f);
    append_f32_le(pcm_f32, 1.0f);
    append_f32_le(pcm_f32, std::numeric_limits<f32>::quiet_NaN());
    append_f32_le(pcm_f32, 5.0f);
    append_f32_le(pcm_f32, std::numeric_limits<f32>::infinity());
    const std::vector<u8> wav_f32 = build_wav(3u, 2u, 22050u, 32u, pcm_f32, false);
    AudioClip clip_f32;
    CHECK(load_wav_memory(wav_f32, clip_f32, err));
    CHECK(clip_f32.sample_rate == 22050u);
    CHECK(clip_f32.frame_count() == 6u);
    for (f32 s : clip_f32.stereo_pcm) {
        CHECK(std::isfinite(s));
        CHECK(s >= -1.0f && s <= 1.0f);
    }
    // Check linear interpolation midpoint on left channel between 0.0 and 1.0.
    CHECK(std::fabs(clip_f32.stereo_pcm[2] - 0.5f) < 1e-3f);
}

void test_malformed_rejection() {
    AudioClip clip;
    std::string err;

    // Empty / truncated header
    CHECK(!load_wav_memory({}, clip, err));
    CHECK(!err.empty());

    const std::vector<u8> tiny = {'R', 'I', 'F', 'F', 4, 0, 0, 0};
    CHECK(!load_wav_memory(tiny, clip, err));

    // Wrong signature
    std::vector<u8> bad_sig = {'X', 'I', 'F', 'F', 4, 0, 0, 0, 'W', 'A', 'V', 'E'};
    CHECK(!load_wav_memory(bad_sig, clip, err));

    // Truncated RIFF length
    std::vector<u8> bad_len = {'R', 'I', 'F', 'F', 200, 0, 0, 0, 'W', 'A', 'V', 'E'};
    CHECK(!load_wav_memory(bad_len, clip, err));

    // Unsupported format (e.g., audio_format == 7 mu-law)
    std::vector<u8> pcm = {0, 0, 0, 0};
    const std::vector<u8> bad_fmt = build_wav(7u, 1u, 44100u, 16u, pcm);
    CHECK(!load_wav_memory(bad_fmt, clip, err));

    // Unsupported channel count (3 channels)
    const std::vector<u8> bad_ch = build_wav(1u, 3u, 44100u, 16u, pcm);
    CHECK(!load_wav_memory(bad_ch, clip, err));

    // Empty data chunk
    const std::vector<u8> empty_data = build_wav(1u, 1u, 44100u, 16u, {});
    CHECK(!load_wav_memory(empty_data, clip, err));

    // Truncated data payload (block_align mismatch)
    std::vector<u8> odd_pcm = {0u, 1u, 2u};
    const std::vector<u8> unaligned = build_wav(1u, 1u, 44100u, 16u, odd_pcm);
    CHECK(!load_wav_memory(unaligned, clip, err));

    // Missing file
    CHECK(!load_wav_file("nonexistent_geai_test_file_12345.wav", clip, err));
}

void test_voice_handles_params_and_buses() {
    // Constant +0.5 stereo clip (64 frames) so amplitude and panning are exact and deterministic.
    AudioClip const_clip;
    const_clip.sample_rate = audio::kSampleRate;
    const_clip.channels = 2u;
    const_clip.stereo_pcm.assign(64u * 2u, 0.5f);

    SampleMixer mixer;
    const u32 clip_id = mixer.add_clip(const_clip);

    // Invalid play_voice calls return 0.
    CHECK(mixer.play_voice(99u) == 0u);
    CHECK(mixer.play_voice(clip_id, std::numeric_limits<f32>::quiet_NaN()) == 0u);
    CHECK(mixer.play_voice(clip_id, -0.5f) == 0u);
    CHECK(mixer.play_voice(clip_id, 1.0f, 0.0f, 0.0f) == 0u);
    CHECK(!mixer.is_voice_playing(0u));
    CHECK(!mixer.stop_voice(0u));

    // 1. Looping voice plays continuously across multiple clip lengths until stop_voice silences it.
    const u32 loop_handle = mixer.play_voice(clip_id, 0.8f, 0.0f, 1.0f, true, 0u);
    CHECK(loop_handle != 0u);
    CHECK(mixer.is_voice_playing(loop_handle));

    std::vector<i16> buf(256u * 2u, 0);  // 4x the clip length
    mixer.render(buf);
    CHECK(mixer.is_voice_playing(loop_handle));
    CHECK(buf[0] > 5000);
    CHECK(buf[buf.size() - 2u] > 5000);
    CHECK(buf[buf.size() - 1u] > 5000);

    // 2. set_voice_params dynamically updates volume & pan (and optional pitch) of a live voice.
    CHECK(!mixer.set_voice_params(loop_handle, 0.5f, 0.0f, std::numeric_limits<f32>::quiet_NaN()));
    CHECK(!mixer.set_voice_params(loop_handle, 0.5f, 0.0f, std::numeric_limits<f32>::infinity()));
    CHECK(!mixer.set_voice_params(loop_handle, 0.5f, 0.0f, -std::numeric_limits<f32>::infinity()));
    CHECK(mixer.set_voice_params(loop_handle, 0.5f, -1.0f, 2.0f));
    std::fill(buf.begin(), buf.end(), static_cast<i16>(0));
    mixer.render(buf);
    CHECK(mixer.is_voice_playing(loop_handle));
    i32 max_l = 0;
    i32 max_r = 0;
    for (usize i = 0u; i < 256u; ++i) {
        max_l = std::max(max_l, static_cast<i32>(std::abs(static_cast<i32>(buf[i * 2u]))));
        max_r = std::max(max_r, static_cast<i32>(std::abs(static_cast<i32>(buf[i * 2u + 1u]))));
    }
    CHECK(max_l > 5000);
    CHECK(max_r == 0);

    // Pan hard right and reduce volume.
    CHECK(mixer.set_voice_params(loop_handle, 0.25f, 1.0f));
    std::fill(buf.begin(), buf.end(), static_cast<i16>(0));
    mixer.render(buf);
    i32 max_l_right = 0;
    i32 max_r_right = 0;
    for (usize i = 0u; i < 256u; ++i) {
        max_l_right = std::max(max_l_right, static_cast<i32>(std::abs(static_cast<i32>(buf[i * 2u]))));
        max_r_right = std::max(max_r_right, static_cast<i32>(std::abs(static_cast<i32>(buf[i * 2u + 1u]))));
    }
    CHECK(max_l_right == 0);
    CHECK(max_r_right > 2000);
    CHECK(max_r_right < max_l);

    // Stop the looping voice and confirm silence + inactive status.
    CHECK(mixer.stop_voice(loop_handle));
    CHECK(!mixer.is_voice_playing(loop_handle));
    CHECK(!mixer.stop_voice(loop_handle));
    CHECK(!mixer.set_voice_params(loop_handle, 1.0f, 0.0f));

    std::fill(buf.begin(), buf.end(), static_cast<i16>(0));
    mixer.render(buf);
    for (i16 s : buf) {
        CHECK(s == 0);
    }

    // 3. Audio buses: muting Music bus (1u) silences Music voices while SFX bus (0u) stays audible.
    CHECK(mixer.bus_volume(0u) == 1.0f);
    CHECK(mixer.bus_volume(1u) == 1.0f);
    CHECK(mixer.bus_volume(2u) == 1.0f);
    CHECK(mixer.bus_volume(3u) == 1.0f);
    mixer.set_bus_volume(1u, 5.0f);
    CHECK(mixer.bus_volume(1u) == 2.0f);
    mixer.set_bus_volume(1u, -2.0f);
    CHECK(mixer.bus_volume(1u) == 0.0f);
    mixer.set_bus_volume(1u, std::numeric_limits<f32>::quiet_NaN());
    CHECK(mixer.bus_volume(1u) == 0.0f);

    const u32 music_handle = mixer.play_voice(clip_id, 1.0f, 0.0f, 1.0f, true, 1u);
    CHECK(music_handle > loop_handle);
    CHECK(mixer.is_voice_playing(music_handle));

    // Only Music voice active while Music bus is muted -> silent output.
    std::fill(buf.begin(), buf.end(), static_cast<i16>(0));
    mixer.render(buf);
    for (i16 s : buf) {
        CHECK(s == 0);
    }

    // Start an SFX bus (0u) voice while Music bus (1u) remains muted -> SFX is audible.
    const u32 sfx_handle = mixer.play_voice(clip_id, 0.8f, 0.0f, 1.0f, true, 0u);
    CHECK(sfx_handle > music_handle);
    CHECK(mixer.is_voice_playing(sfx_handle));

    std::fill(buf.begin(), buf.end(), static_cast<i16>(0));
    mixer.render(buf);
    i32 peak_sfx = 0;
    for (i16 s : buf) {
        peak_sfx = std::max(peak_sfx, static_cast<i32>(std::abs(static_cast<i32>(s))));
    }
    CHECK(peak_sfx > 5000);

    // Unmute Music bus and confirm combined amplitude increases.
    mixer.set_bus_volume(1u, 1.0f);
    CHECK(mixer.bus_volume(1u) == 1.0f);
    std::fill(buf.begin(), buf.end(), static_cast<i16>(0));
    mixer.render(buf);
    i32 peak_both = 0;
    for (i16 s : buf) {
        peak_both = std::max(peak_both, static_cast<i32>(std::abs(static_cast<i32>(s))));
    }
    CHECK(peak_both > peak_sfx);
}

}  // namespace

int main() {
    test_round_trip_and_mixer();
    test_formats_and_resampling();
    test_malformed_rejection();
    test_voice_handles_params_and_buses();
    return ::test::finish("test_wav_loader");
}
