#pragma once

#include "geai/audio.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace geai::audio::wav {

inline constexpr usize kMaxWavBytes = 64u * 1024u * 1024u;  // 64 MiB hard cap
inline constexpr u32 kMaxSampleRate = 384000u;
inline constexpr usize kMaxResampledFrames = 32u * 1024u * 1024u;
inline constexpr u32 kAudioBusCount = 4u;  // 0=SFX, 1=Music, 2=UI, 3=Voice

struct AudioClip {
    u32 sample_rate = kSampleRate;      // Source sample rate in Hz
    u32 channels = 0u;                  // Source channel count (1 or 2)
    std::vector<f32> stereo_pcm;        // Interleaved L/R normalized [-1, 1] at geai::audio::kSampleRate

    usize frame_count() const noexcept { return stereo_pcm.size() / 2u; }
    bool empty() const noexcept { return stereo_pcm.size() < 2u; }
    f32 duration_seconds() const noexcept {
        return static_cast<f32>(frame_count()) / static_cast<f32>(kSampleRate);
    }
};

namespace detail {

inline u16 read_u16_le(const u8* p) noexcept {
    return static_cast<u16>(static_cast<u16>(p[0]) | (static_cast<u16>(p[1]) << 8u));
}

inline i16 read_i16_le(const u8* p) noexcept {
    const u16 u = read_u16_le(p);
    i16 v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline u32 read_u32_le(const u8* p) noexcept {
    return static_cast<u32>(p[0]) |
           (static_cast<u32>(p[1]) << 8u) |
           (static_cast<u32>(p[2]) << 16u) |
           (static_cast<u32>(p[3]) << 24u);
}

inline f32 read_f32_le(const u8* p) noexcept {
    const u32 u = read_u32_le(p);
    f32 v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline bool fourcc_equals(const u8* p, const char (&tag)[5]) noexcept {
    return p[0] == static_cast<u8>(tag[0]) &&
           p[1] == static_cast<u8>(tag[1]) &&
           p[2] == static_cast<u8>(tag[2]) &&
           p[3] == static_cast<u8>(tag[3]);
}

inline f32 sanitize_sample(f32 s) noexcept {
    if (!std::isfinite(s)) {
        return 0.0f;
    }
    return std::clamp(s, -1.0f, 1.0f);
}

inline f32 soft_clip(f32 x) noexcept {
    if (!std::isfinite(x)) {
        return 0.0f;
    }
    return std::tanh(x);
}

inline i16 f32_to_i16(f32 x) noexcept {
    const f32 clamped = std::clamp(soft_clip(x), -1.0f, 1.0f);
    return static_cast<i16>(std::lround(clamped * 32767.0f));
}

inline bool resample_stereo_linear(const std::vector<f32>& src,
                                   u32 src_rate,
                                   u32 dst_rate,
                                   std::vector<f32>& dst,
                                   std::string& out_error) {
    const usize src_frames = src.size() / 2u;
    if (src_frames == 0u) {
        dst.clear();
        return true;
    }
    if (src_rate == dst_rate) {
        dst = src;
        return true;
    }

    const f64 ratio = static_cast<f64>(src_rate) / static_cast<f64>(dst_rate);
    const f64 raw_dst_frames = static_cast<f64>(src_frames) *
                               (static_cast<f64>(dst_rate) / static_cast<f64>(src_rate));
    if (!std::isfinite(raw_dst_frames) || raw_dst_frames <= 0.0 ||
        raw_dst_frames > static_cast<f64>(kMaxResampledFrames)) {
        out_error = "Resampled WAV frame count exceeds safety limit";
        return false;
    }

    const usize dst_frames = std::max<usize>(1u, static_cast<usize>(std::llround(raw_dst_frames)));
    if (dst_frames > kMaxResampledFrames) {
        out_error = "Resampled WAV frame count exceeds safety limit";
        return false;
    }

    dst.resize(dst_frames * 2u);
    for (usize i = 0u; i < dst_frames; ++i) {
        const f64 src_pos = static_cast<f64>(i) * ratio;
        const usize idx0 = std::min<usize>(static_cast<usize>(src_pos), src_frames - 1u);
        const usize idx1 = std::min<usize>(idx0 + 1u, src_frames - 1u);
        const f32 frac = static_cast<f32>(std::clamp(src_pos - static_cast<f64>(idx0), 0.0, 1.0));

        const f32 l0 = src[idx0 * 2u];
        const f32 r0 = src[idx0 * 2u + 1u];
        const f32 l1 = src[idx1 * 2u];
        const f32 r1 = src[idx1 * 2u + 1u];

        dst[i * 2u] = sanitize_sample(l0 + (l1 - l0) * frac);
        dst[i * 2u + 1u] = sanitize_sample(r0 + (r1 - r0) * frac);
    }
    return true;
}

}  // namespace detail

// Parses a RIFF/WAVE file from memory into an interleaved stereo f32 clip resampled to kSampleRate.
// Supports PCM 8-bit unsigned, PCM 16-bit signed, and IEEE 32-bit float (mono or stereo).
inline bool load_wav_memory(std::span<const u8> bytes, AudioClip& out, std::string& out_error) {
    out = AudioClip{};
    out_error.clear();

    if (bytes.size() > kMaxWavBytes) {
        out_error = "WAV data exceeds maximum allowed size (64 MiB)";
        return false;
    }
    if (bytes.size() < 12u) {
        out_error = "WAV data is truncated (missing RIFF/WAVE header)";
        return false;
    }
    if (!detail::fourcc_equals(bytes.data(), "RIFF")) {
        out_error = "Invalid WAV signature (expected RIFF)";
        return false;
    }
    const u32 riff_size = detail::read_u32_le(bytes.data() + 4u);
    if (!detail::fourcc_equals(bytes.data() + 8u, "WAVE")) {
        out_error = "Invalid WAV format tag (expected WAVE)";
        return false;
    }
    if (riff_size < 4u) {
        out_error = "Invalid RIFF chunk size";
        return false;
    }
    if (static_cast<u64>(riff_size) + 8u > static_cast<u64>(bytes.size())) {
        out_error = "WAV data is truncated (RIFF size exceeds buffer length)";
        return false;
    }

    const usize end_offset = static_cast<usize>(riff_size) + 8u;

    bool has_fmt = false;
    bool has_data = false;

    u16 audio_format = 0u;
    u16 channels = 0u;
    u32 sample_rate = 0u;
    u32 byte_rate = 0u;
    u16 block_align = 0u;
    u16 bits_per_sample = 0u;

    usize data_offset = 0u;
    usize data_size = 0u;

    usize offset = 12u;
    while (offset < end_offset) {
        if (end_offset - offset < 8u) {
            out_error = "WAV data is truncated (incomplete chunk header)";
            return false;
        }
        const u8* chunk_hdr = bytes.data() + offset;
        const u32 chunk_size = detail::read_u32_le(chunk_hdr + 4u);
        const usize payload_offset = offset + 8u;

        if (static_cast<u64>(chunk_size) > static_cast<u64>(end_offset - payload_offset)) {
            out_error = "WAV data is truncated (chunk payload exceeds RIFF boundary)";
            return false;
        }

        if (detail::fourcc_equals(chunk_hdr, "fmt ")) {
            if (has_fmt) {
                out_error = "Duplicate fmt chunk in WAV";
                return false;
            }
            if (chunk_size < 16u) {
                out_error = "Invalid fmt chunk size (expected at least 16 bytes)";
                return false;
            }
            const u8* fmt = bytes.data() + payload_offset;
            audio_format = detail::read_u16_le(fmt + 0u);
            channels = detail::read_u16_le(fmt + 2u);
            sample_rate = detail::read_u32_le(fmt + 4u);
            byte_rate = detail::read_u32_le(fmt + 8u);
            block_align = detail::read_u16_le(fmt + 12u);
            bits_per_sample = detail::read_u16_le(fmt + 14u);

            if (channels != 1u && channels != 2u) {
                out_error = "Unsupported WAV channel count (only mono and stereo are supported)";
                return false;
            }
            if (sample_rate == 0u || sample_rate > kMaxSampleRate) {
                out_error = "Unsupported WAV sample rate";
                return false;
            }

            const bool is_pcm_8 = (audio_format == 1u && bits_per_sample == 8u);
            const bool is_pcm_16 = (audio_format == 1u && bits_per_sample == 16u);
            const bool is_f32 = (audio_format == 3u && bits_per_sample == 32u);
            if (!is_pcm_8 && !is_pcm_16 && !is_f32) {
                out_error = "Unsupported WAV audio format or bit depth";
                return false;
            }

            const u32 expected_block_align =
                static_cast<u32>(channels) * static_cast<u32>(bits_per_sample / 8u);
            if (block_align != expected_block_align) {
                out_error = "Invalid WAV block_align in fmt chunk";
                return false;
            }
            const u64 expected_byte_rate =
                static_cast<u64>(sample_rate) * static_cast<u64>(block_align);
            if (static_cast<u64>(byte_rate) != expected_byte_rate) {
                out_error = "Invalid WAV byte_rate in fmt chunk";
                return false;
            }

            has_fmt = true;
        } else if (detail::fourcc_equals(chunk_hdr, "data")) {
            if (has_data) {
                out_error = "Duplicate data chunk in WAV";
                return false;
            }
            data_offset = payload_offset;
            data_size = static_cast<usize>(chunk_size);
            has_data = true;
        }

        offset = payload_offset + static_cast<usize>(chunk_size);
        if ((chunk_size & 1u) != 0u) {
            if (offset < end_offset) {
                ++offset;
            }
        }
    }

    if (!has_fmt) {
        out_error = "Missing fmt chunk in WAV";
        return false;
    }
    if (!has_data) {
        out_error = "Missing data chunk in WAV";
        return false;
    }
    if (data_size == 0u) {
        out_error = "WAV data chunk is empty";
        return false;
    }
    if ((data_size % block_align) != 0u) {
        out_error = "WAV data size is not aligned to block_align";
        return false;
    }

    const usize frame_count = data_size / static_cast<usize>(block_align);
    if (frame_count > kMaxResampledFrames) {
        out_error = "WAV frame count exceeds safety limit";
        return false;
    }

    std::vector<f32> decoded_stereo(frame_count * 2u);
    const u8* src = bytes.data() + data_offset;
    const usize bytes_per_sample = static_cast<usize>(bits_per_sample / 8u);

    auto decode_one = [audio_format, bits_per_sample](const u8* p) noexcept -> f32 {
        if (audio_format == 1u && bits_per_sample == 8u) {
            return detail::sanitize_sample((static_cast<f32>(*p) - 128.0f) / 128.0f);
        }
        if (audio_format == 1u && bits_per_sample == 16u) {
            return detail::sanitize_sample(static_cast<f32>(detail::read_i16_le(p)) / 32768.0f);
        }
        return detail::sanitize_sample(detail::read_f32_le(p));
    };

    for (usize i = 0u; i < frame_count; ++i) {
        const u8* frame_ptr = src + i * static_cast<usize>(block_align);
        const f32 left = decode_one(frame_ptr);
        const f32 right = (channels == 2u) ? decode_one(frame_ptr + bytes_per_sample) : left;
        decoded_stereo[i * 2u] = left;
        decoded_stereo[i * 2u + 1u] = right;
    }

    std::vector<f32> final_stereo;
    if (!detail::resample_stereo_linear(decoded_stereo, sample_rate, kSampleRate, final_stereo, out_error)) {
        return false;
    }

    out.sample_rate = sample_rate;
    out.channels = channels;
    out.stereo_pcm = std::move(final_stereo);
    return true;
}

// Loads a RIFF/WAVE file from disk (UTF-8 path) into an interleaved stereo f32 clip.
inline bool load_wav_file(const std::string& path, AudioClip& out, std::string& out_error) {
    out = AudioClip{};
    out_error.clear();

    if (path.empty()) {
        out_error = "WAV file path is empty";
        return false;
    }

    const std::filesystem::path fs_path(
        std::u8string_view(reinterpret_cast<const char8_t*>(path.data()), path.size()));

    std::error_code ec;
    const bool exists = std::filesystem::exists(fs_path, ec);
    if (ec || !exists) {
        out_error = "WAV file does not exist";
        return false;
    }
    const bool is_file = std::filesystem::is_regular_file(fs_path, ec);
    if (ec || !is_file) {
        out_error = "WAV path is not a regular file";
        return false;
    }
    const auto file_size = std::filesystem::file_size(fs_path, ec);
    if (ec) {
        out_error = "Failed to query WAV file size";
        return false;
    }
    if (file_size > static_cast<std::uintmax_t>(kMaxWavBytes)) {
        out_error = "WAV file exceeds maximum allowed size (64 MiB)";
        return false;
    }
    if (file_size < 12u) {
        out_error = "WAV file is truncated";
        return false;
    }

    std::ifstream file(fs_path, std::ios::binary);
    if (!file) {
        out_error = "Failed to open WAV file";
        return false;
    }

    std::vector<u8> bytes(static_cast<usize>(file_size));
    if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        out_error = "Failed to read WAV file";
        return false;
    }

    return load_wav_memory(bytes, out, out_error);
}

// Lightweight sample mixer with up to 16 concurrent voices, linear pitch interpolation, and soft clipping.
class SampleMixer {
public:
    static constexpr usize kMaxVoices = 16u;

    struct Voice {
        u32 handle = 0u;
        u32 clip_id = 0u;
        u32 bus_id = 0u;
        f64 position = 0.0;
        f32 gain_left = 0.0f;
        f32 gain_right = 0.0f;
        f32 pitch = 1.0f;
        u64 age = 0u;
        bool loop = false;
        bool active = false;
    };

    u32 add_clip(AudioClip clip) {
        const u32 id = static_cast<u32>(clips_.size());
        clips_.push_back(std::move(clip));
        return id;
    }

    void clear_clips() noexcept {
        stop_all();
        clips_.clear();
    }

    usize clip_count() const noexcept { return clips_.size(); }

    u32 play_voice(u32 clip_id,
                   f32 volume = 1.0f,
                   f32 pan = 0.0f,
                   f32 pitch = 1.0f,
                   bool loop = false,
                   u32 bus_id = 0u) noexcept {
        if (clip_id >= clips_.size() || clips_[clip_id].empty()) {
            return 0u;
        }
        if (!std::isfinite(volume) || !std::isfinite(pan) || !std::isfinite(pitch)) {
            return 0u;
        }
        if (volume < 0.0f || pitch <= 0.0f) {
            return 0u;
        }

        const f32 clamped_pan = std::clamp(pan, -1.0f, 1.0f);
        const f32 clamped_pitch = std::clamp(pitch, 0.0625f, 16.0f);
        const f32 left_gain = volume * std::clamp(1.0f - clamped_pan, 0.0f, 1.0f);
        const f32 right_gain = volume * std::clamp(1.0f + clamped_pan, 0.0f, 1.0f);

        usize slot = kMaxVoices;
        u64 oldest_age = static_cast<u64>(-1);
        usize oldest_slot = 0u;
        for (usize i = 0u; i < kMaxVoices; ++i) {
            if (!voices_[i].active) {
                slot = i;
                break;
            }
            if (voices_[i].age < oldest_age) {
                oldest_age = voices_[i].age;
                oldest_slot = i;
            }
        }
        if (slot == kMaxVoices) {
            slot = oldest_slot;
        }

        u32 assigned_handle = 0u;
        for (usize attempt = 0u; attempt <= kMaxVoices; ++attempt) {
            if (next_handle_ == 0u) {
                next_handle_ = 1u;
            }
            const u32 candidate = next_handle_;
            ++next_handle_;
            if (next_handle_ == 0u) {
                next_handle_ = 1u;
            }
            if (!is_voice_playing(candidate)) {
                assigned_handle = candidate;
                break;
            }
        }

        Voice& v = voices_[slot];
        v.handle = assigned_handle;
        v.clip_id = clip_id;
        v.bus_id = (bus_id < kAudioBusCount) ? bus_id : 0u;
        v.position = 0.0;
        v.gain_left = left_gain;
        v.gain_right = right_gain;
        v.pitch = clamped_pitch;
        v.age = next_age_++;
        v.loop = loop;
        v.active = true;
        return assigned_handle;
    }

    bool play(u32 clip_id,
              f32 gain = 1.0f,
              f32 pan = 0.0f,
              f32 pitch = 1.0f,
              bool loop = false) noexcept {
        return play_voice(clip_id, gain, pan, pitch, loop, 0u) != 0u;
    }

    bool stop_voice(u32 voice_handle) noexcept {
        if (voice_handle == 0u) {
            return false;
        }
        for (Voice& v : voices_) {
            if (v.active && v.handle == voice_handle) {
                v = Voice{};
                return true;
            }
        }
        return false;
    }

    bool set_voice_params(u32 voice_handle,
                          f32 volume,
                          f32 pan,
                          f32 pitch = -1.0f) noexcept {
        if (!std::isfinite(pitch)) {
            return false;
        }
        if (voice_handle == 0u) {
            return false;
        }
        if (!std::isfinite(volume) || !std::isfinite(pan) || volume < 0.0f) {
            return false;
        }
        for (Voice& v : voices_) {
            if (v.active && v.handle == voice_handle) {
                const f32 clamped_pan = std::clamp(pan, -1.0f, 1.0f);
                v.gain_left = volume * std::clamp(1.0f - clamped_pan, 0.0f, 1.0f);
                v.gain_right = volume * std::clamp(1.0f + clamped_pan, 0.0f, 1.0f);
                if (pitch > 0.0f && std::isfinite(pitch)) {
                    v.pitch = std::clamp(pitch, 0.0625f, 16.0f);
                }
                return true;
            }
        }
        return false;
    }

    bool is_voice_playing(u32 voice_handle) const noexcept {
        if (voice_handle == 0u) {
            return false;
        }
        for (const Voice& v : voices_) {
            if (v.active && v.handle == voice_handle) {
                return true;
            }
        }
        return false;
    }

    void set_bus_volume(u32 bus_id, f32 volume) noexcept {
        if (bus_id >= kAudioBusCount || !std::isfinite(volume)) {
            return;
        }
        bus_volumes_[bus_id] = std::clamp(volume, 0.0f, 2.0f);
    }

    f32 bus_volume(u32 bus_id) const noexcept {
        if (bus_id >= kAudioBusCount) {
            return 0.0f;
        }
        return bus_volumes_[bus_id];
    }

    void stop_all() noexcept {
        for (Voice& v : voices_) {
            v = Voice{};
        }
    }

    u32 active_voices() const noexcept {
        u32 count = 0u;
        for (const Voice& v : voices_) {
            if (v.active) {
                ++count;
            }
        }
        return count;
    }

    void render(std::span<i16> stereo_out) noexcept {
        const usize frames = stereo_out.size() / 2u;
        for (usize i = 0u; i < frames; ++i) {
            f32 sum_l = 0.0f;
            f32 sum_r = 0.0f;

            for (Voice& v : voices_) {
                if (!v.active) {
                    continue;
                }
                if (v.clip_id >= clips_.size()) {
                    v.active = false;
                    continue;
                }
                const AudioClip& clip = clips_[v.clip_id];
                const usize clip_frames = clip.frame_count();
                if (clip_frames == 0u) {
                    v.active = false;
                    continue;
                }

                const f64 clip_len = static_cast<f64>(clip_frames);
                if (v.position >= clip_len) {
                    if (v.loop) {
                        v.position = std::fmod(v.position, clip_len);
                    } else {
                        v.active = false;
                        continue;
                    }
                }

                const usize idx0 = std::min<usize>(static_cast<usize>(v.position), clip_frames - 1u);
                const f32 frac = static_cast<f32>(std::clamp(v.position - static_cast<f64>(idx0), 0.0, 1.0));

                const f32 s0_l = clip.stereo_pcm[idx0 * 2u];
                const f32 s0_r = clip.stereo_pcm[idx0 * 2u + 1u];
                f32 s1_l = 0.0f;
                f32 s1_r = 0.0f;

                if (idx0 + 1u < clip_frames) {
                    s1_l = clip.stereo_pcm[(idx0 + 1u) * 2u];
                    s1_r = clip.stereo_pcm[(idx0 + 1u) * 2u + 1u];
                } else if (v.loop) {
                    s1_l = clip.stereo_pcm[0u];
                    s1_r = clip.stereo_pcm[1u];
                }

                const f32 sample_l = s0_l + (s1_l - s0_l) * frac;
                const f32 sample_r = s0_r + (s1_r - s0_r) * frac;
                const f32 bus_gain = bus_volumes_[v.bus_id < kAudioBusCount ? v.bus_id : 0u];
                sum_l += sample_l * v.gain_left * bus_gain;
                sum_r += sample_r * v.gain_right * bus_gain;

                v.position += static_cast<f64>(v.pitch);
                if (v.position >= clip_len) {
                    if (v.loop) {
                        v.position = std::fmod(v.position, clip_len);
                    } else {
                        v.active = false;
                    }
                }
            }

            stereo_out[i * 2u] = detail::f32_to_i16(sum_l);
            stereo_out[i * 2u + 1u] = detail::f32_to_i16(sum_r);
        }
        if ((stereo_out.size() & 1u) != 0u) {
            stereo_out.back() = 0;
        }
    }

private:
    std::vector<AudioClip> clips_;
    std::array<Voice, kMaxVoices> voices_{};
    u64 next_age_ = 1u;
    u32 next_handle_ = 1u;
    std::array<f32, kAudioBusCount> bus_volumes_{1.0f, 1.0f, 1.0f, 1.0f};
};

}  // namespace geai::audio::wav
