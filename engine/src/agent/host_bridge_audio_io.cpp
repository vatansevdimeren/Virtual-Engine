// ============================================================================
// File Purpose & Data-Flow Overview: host_bridge_audio_io.cpp
// ============================================================================
// Implements non-rendering host bridge callbacks stored in `FrameCaptureBuffer`:
//   - Logging and structured error query (`cb_get_last_error`).
//   - Procedural SFX, dynamic music, WAV clips, 3D spatial voices with Doppler
//     and occlusion, audio buses, material foley, and 3D reverb zones. All live
//     audio state is synchronized via `audio_mutex` with the WASAPI audio thread
//     (`mix_wav_clips_into_pcm`).
//   - Window control requests, sandboxed atomic save/load, entity metadata
//     telemetry, immediate-mode UI widgets, and declarative InputMap queries.
// ============================================================================

#include "agent/host_bridge.hpp"
#include "agent/agent_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

// ============================================================================
// Internal Save-Slot & Input-Token Helpers
// ============================================================================

namespace {

constexpr usize kMaxSaveSlotNameLen = 64u;
constexpr usize kMaxSaveBytes = 16u * 1024u * 1024u;  // 16 MiB cap

bool is_valid_save_slot_name(const char* slot_name) noexcept {
    if (slot_name == nullptr || slot_name[0] == '\0') {
        return false;
    }
    usize len = 0u;
    for (const char* p = slot_name; *p != '\0'; ++p) {
        const char c = *p;
        const bool ok = (c >= 'a' && c <= 'z') ||
                        (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') ||
                        c == '_' || c == '-';
        if (!ok) {
            return false;
        }
        ++len;
        if (len > kMaxSaveSlotNameLen) {
            return false;
        }
    }
    if (len == 0u) {
        return false;
    }
    if (is_windows_reserved_name(std::string_view(slot_name, len))) {
        return false;
    }
    return true;
}

bool is_input_key_token_down(const FrameCaptureBuffer& buf, std::string_view k) noexcept {
    if (k.empty()) {
        return false;
    }
    if (k.size() == 1u) {
        const unsigned char c = static_cast<unsigned char>(k[0]);
        if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
            return buf.input_state.keys[c] != 0u;
        }
        return false;
    }
    if (k == "Left")   return buf.input_state.keys[0x25] != 0u;
    if (k == "Up")     return buf.input_state.keys[0x26] != 0u;
    if (k == "Right")  return buf.input_state.keys[0x27] != 0u;
    if (k == "Down")   return buf.input_state.keys[0x28] != 0u;
    if (k == "Space")  return buf.input_state.keys[0x20] != 0u;
    if (k == "Shift")  return buf.input_state.keys[0x10] != 0u || buf.input_state.keys[0xA0] != 0u || buf.input_state.keys[0xA1] != 0u;
    if (k == "Ctrl")   return buf.input_state.keys[0x11] != 0u || buf.input_state.keys[0xA2] != 0u || buf.input_state.keys[0xA3] != 0u;
    if (k == "Alt")    return buf.input_state.keys[0x12] != 0u || buf.input_state.keys[0xA4] != 0u || buf.input_state.keys[0xA5] != 0u;
    if (k == "Enter")  return buf.input_state.keys[0x0D] != 0u;
    if (k == "Escape") return buf.input_state.keys[0x1B] != 0u;
    if (k == "Tab")    return buf.input_state.keys[0x09] != 0u;
    if (k == "LMB")    return (buf.ui_mouse_buttons & GEAI_MOUSE_LMB) != 0u || buf.input_state.keys[0x01] != 0u;
    if (k == "RMB")    return (buf.ui_mouse_buttons & GEAI_MOUSE_RMB) != 0u || buf.input_state.keys[0x02] != 0u;
    if (k == "GamepadA")     return (buf.input_state.gamepad_buttons & 0x1000u) != 0u;
    if (k == "GamepadB")     return (buf.input_state.gamepad_buttons & 0x2000u) != 0u;
    if (k == "GamepadX")     return (buf.input_state.gamepad_buttons & 0x4000u) != 0u;
    if (k == "GamepadY")     return (buf.input_state.gamepad_buttons & 0x8000u) != 0u;
    if (k == "GamepadUp")    return (buf.input_state.gamepad_buttons & 0x0001u) != 0u || buf.input_state.gamepad_ly > 0.35f;
    if (k == "GamepadDown")  return (buf.input_state.gamepad_buttons & 0x0002u) != 0u || buf.input_state.gamepad_ly < -0.35f;
    if (k == "GamepadLeft")  return (buf.input_state.gamepad_buttons & 0x0004u) != 0u || buf.input_state.gamepad_lx < -0.35f;
    if (k == "GamepadRight") return (buf.input_state.gamepad_buttons & 0x0008u) != 0u || buf.input_state.gamepad_lx > 0.35f;
    if (k == "GamepadLT")    return buf.input_state.gamepad_lt > 0.25f;
    if (k == "GamepadRT")    return buf.input_state.gamepad_rt > 0.25f;
    return false;
}

// Selects the closest 3D reverb zone containing the listener and smoothly
// ramps its wet mix near the zone boundary to avoid abrupt audio pops.
void apply_reverb_zone_for_listener(FrameCaptureBuffer& frame_buffer,
                                    f32 listener_x,
                                    f32 listener_y,
                                    f32 listener_z) noexcept {
    if (frame_buffer.reverb_zones_3d.empty()) {
        return;
    }
    const ReverbZone3D* closest_zone = nullptr;
    f32 closest_zone_dist_sq = 0.0f;
    for (const auto& zone : frame_buffer.reverb_zones_3d) {
        const f32 dx = listener_x - zone.cx;
        const f32 dy = listener_y - zone.cy;
        const f32 dz = listener_z - zone.cz;
        const f32 dist_sq = dx * dx + dy * dy + dz * dz;
        if (dist_sq <= zone.radius * zone.radius &&
            (closest_zone == nullptr || dist_sq < closest_zone_dist_sq)) {
            closest_zone = &zone;
            closest_zone_dist_sq = dist_sq;
        }
    }
    if (closest_zone != nullptr) {
        const f32 dist = std::sqrt(closest_zone_dist_sq);
        const f32 fade = std::clamp((1.0f - dist / std::max(closest_zone->radius, 1e-4f)) * 3.0f, 0.0f, 1.0f);
        const f32 effective_wet = std::clamp(closest_zone->wet_mix * fade, 0.0f, 1.0f);
        // Protect live reverb DSP state read concurrently by the WASAPI audio thread.
        std::scoped_lock lock(frame_buffer.audio_mutex);
        frame_buffer.live_reverb.set_room_size(std::clamp(closest_zone->room_size, 0.0f, 1.0f));
        frame_buffer.live_reverb.set_damping(std::clamp(closest_zone->damping, 0.0f, 1.0f));
        frame_buffer.live_reverb.set_wet(effective_wet);
        frame_buffer.live_reverb_enabled = (effective_wet > 0.005f);
    }
}

void sync_host_wav_reset_if_needed(FrameCaptureBuffer& buf) noexcept {
    if (buf.wav_mixer.clip_count() == 0u && !buf.host_wav_clips.empty()) {
        buf.host_wav_clips.clear();
        buf.host_wav_voices.fill(HostWavVoice{});
        buf.host_bus_volumes.fill(1.0f);
        buf.host_wav_next_age = 1u;
        buf.host_wav_next_handle = 1u;
    }
}

u32 host_wav_play_voice_mirror(FrameCaptureBuffer& buf,
                               u32 clip_index,
                               f32 volume,
                               f32 pan,
                               f32 pitch,
                               bool loop,
                               u32 bus_id,
                               u32 handle_hint) noexcept {
    if (clip_index >= buf.host_wav_clips.size() || buf.host_wav_clips[clip_index].empty()) {
        return 0u;
    }
    const f32 clamped_pan = std::clamp(pan, -1.0f, 1.0f);
    const f32 clamped_pitch = std::clamp(pitch, 0.0625f, 16.0f);
    const f32 left_gain = volume * std::clamp(1.0f - clamped_pan, 0.0f, 1.0f);
    const f32 right_gain = volume * std::clamp(1.0f + clamped_pan, 0.0f, 1.0f);

    usize slot = buf.host_wav_voices.size();
    u64 oldest_age = static_cast<u64>(-1);
    usize oldest_slot = 0u;
    for (usize i = 0u; i < buf.host_wav_voices.size(); ++i) {
        if (!buf.host_wav_voices[i].active) {
            slot = i;
            break;
        }
        if (buf.host_wav_voices[i].age < oldest_age) {
            oldest_age = buf.host_wav_voices[i].age;
            oldest_slot = i;
        }
    }
    if (slot == buf.host_wav_voices.size()) {
        slot = oldest_slot;
    }
    const u32 assigned_handle = (handle_hint != 0u) ? handle_hint : buf.host_wav_next_handle++;
    if (buf.host_wav_next_handle == 0u) {
        buf.host_wav_next_handle = 1u;
    }
    HostWavVoice& v = buf.host_wav_voices[slot];
    v.handle = assigned_handle;
    v.clip_id = clip_index;
    v.bus_id = (bus_id < kMaxAudioBuses) ? bus_id : 0u;
    v.position = 0.0;
    v.gain_left = left_gain;
    v.gain_right = right_gain;
    v.pitch = clamped_pitch;
    v.age = buf.host_wav_next_age++;
    v.loop = loop;
    v.active = true;
    return assigned_handle;
}

void host_wav_stop_voice_mirror(FrameCaptureBuffer& buf, u32 voice_handle) noexcept {
    if (voice_handle == 0u) {
        return;
    }
    for (HostWavVoice& v : buf.host_wav_voices) {
        if (v.active && v.handle == voice_handle) {
            v = HostWavVoice{};
            return;
        }
    }
}

void host_wav_set_voice_params_mirror(FrameCaptureBuffer& buf,
                                      u32 voice_handle,
                                      f32 volume,
                                      f32 pan,
                                      f32 pitch) noexcept {
    if (voice_handle == 0u || !std::isfinite(volume) || !std::isfinite(pan) || volume < 0.0f) {
        return;
    }
    for (HostWavVoice& v : buf.host_wav_voices) {
        if (v.active && v.handle == voice_handle) {
            const f32 clamped_pan = std::clamp(pan, -1.0f, 1.0f);
            v.gain_left = volume * std::clamp(1.0f - clamped_pan, 0.0f, 1.0f);
            v.gain_right = volume * std::clamp(1.0f + clamped_pan, 0.0f, 1.0f);
            if (pitch > 0.0f && std::isfinite(pitch)) {
                v.pitch = std::clamp(pitch, 0.0625f, 16.0f);
            }
            return;
        }
    }
}

void mix_host_wav_voices_per_bus(FrameCaptureBuffer& capture,
                                 f32 bus_bufs[kMaxAudioBuses][1024],
                                 usize frames) noexcept {
    for (usize i = 0u; i < frames; ++i) {
        for (HostWavVoice& v : capture.host_wav_voices) {
            if (!v.active) {
                continue;
            }
            if (v.clip_id >= capture.host_wav_clips.size()) {
                v.active = false;
                continue;
            }
            const auto& clip = capture.host_wav_clips[v.clip_id];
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
            const u32 bus = (v.bus_id < kMaxAudioBuses) ? v.bus_id : 0u;
            const f32 bus_gain = capture.host_bus_volumes[bus];
            bus_bufs[bus][i * 2u] += sample_l * v.gain_left * bus_gain;
            bus_bufs[bus][i * 2u + 1u] += sample_r * v.gain_right * bus_gain;

            v.position += static_cast<f64>(v.pitch);
            if (v.position >= clip_len) {
                if (v.loop) {
                    v.position = std::fmod(v.position, clip_len);
                } else {
                    v.active = false;
                }
            }
        }
    }
}

// Computes the relative-velocity Doppler pitch shift multiplier clamped to [0.5, 2.0].
f32 compute_doppler_pitch_multiplier(const geai::audio3d::Listener3D& listener,
                                     f32 x, f32 y, f32 z,
                                     f32 vx, f32 vy, f32 vz) noexcept {
    const f32 dx = x - listener.pos.x;
    const f32 dy = y - listener.pos.y;
    const f32 dz = z - listener.pos.z;
    const f32 dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dist <= 1e-4f) {
        return 1.0f;
    }
    const f32 inv_dist = 1.0f / dist;
    const f32 ux = dx * inv_dist;
    const f32 uy = dy * inv_dist;
    const f32 uz = dz * inv_dist;
    const f32 rel_vx = vx - listener.vel.x;
    const f32 rel_vy = vy - listener.vel.y;
    const f32 rel_vz = vz - listener.vel.z;
    const f32 radial_vel = rel_vx * ux + rel_vy * uy + rel_vz * uz;
    constexpr f32 kSpeedOfSound = 343.0f;
    return std::clamp(kSpeedOfSound / std::max(kSpeedOfSound + radial_vel, 1.0f), 0.5f, 2.0f);
}

}  // namespace

// ============================================================================
// Logging & Structured Diagnostics
// ============================================================================

void cb_log_msg(void* /*user*/, const char* msg) {
    if (msg) {
        std::cerr << "[module] " << msg << '\n';
    }
}

const char* cb_get_last_error(void* user) {
    if (!user) {
        return "";
    }
    const auto* buf = static_cast<const FrameCaptureBuffer*>(user);
    return !buf->last_error.empty() ? buf->last_error.c_str() : "";
}

// ============================================================================
// Procedural SFX, Music, WAV Clips, Voices, Buses & 3D Reverb
// ============================================================================

void cb_emit_sfx(void* user, GeaiSfxId sfx, float volume, float pitch) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (sfx == GEAI_SFX_NONE) {
        return;
    }
    if (!finite_f32(pitch)) {
        record_anomaly(buf, "emit_sfx", "non-finite pitch");
        set_host_error(buf, "emit_sfx: non-finite pitch");
        return;
    }
    // geai::audio::Mixer::play has no pitch parameter (owned outside this branch).
    const f32 clamped_pitch = std::clamp(pitch, 0.25f, 4.0f);
    (void)clamped_pitch;
    ++buf->sfx_events;
    std::scoped_lock lock(buf->audio_mutex);
    if (buf->mixer) {
        const u32 idx = static_cast<u32>(sfx);
        if (idx >= 1u && idx <= 8u) {
            const f32 vol = finite_f32(volume) ? std::clamp(volume, 0.0f, 1.0f) : 0.7f;
            buf->mixer->play(idx, vol, 0.0f);
        }
    }
}

void cb_emit_sfx_spatial(void* user, GeaiSfxId sfx, float world_x, float world_y, float volume, float pitch) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (sfx == GEAI_SFX_NONE) {
        return;
    }
    if (!finite_f32(world_x) || !finite_f32(world_y) || !finite_f32(volume) || !finite_f32(pitch)) {
        record_anomaly(buf, "emit_sfx_spatial", "non-finite argument");
        set_host_error(buf, "emit_sfx_spatial: non-finite argument");
        return;
    }
    // geai::audio::Mixer::play_panned has no pitch parameter (owned outside this branch).
    const f32 clamped_pitch = std::clamp(pitch, 0.25f, 4.0f);
    (void)clamped_pitch;
    ++buf->sfx_events;
    std::scoped_lock lock(buf->audio_mutex);
    if (buf->mixer) {
        const u32 idx = static_cast<u32>(sfx);
        if (idx >= 1u && idx <= 8u) {
            const f32 base_vol = std::clamp(volume, 0.0f, 1.0f);
            const geai::audio::SpatialParams sp = geai::audio::compute_spatial_2d(
                buf->camera.center_x, buf->camera.center_y, world_x, world_y, 26.0f, base_vol);
            if (sp.gain > 0.0f) {
                buf->mixer->play_panned(idx, sp.gain, sp.pan);
            }
        }
    }
}

void cb_set_music_state(void* user, uint32_t track_id, float intensity) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(intensity)) {
        record_anomaly(buf, "set_music_state", "non-finite intensity");
        return;
    }
    buf->music_track_id = track_id;
    buf->music_intensity = std::clamp(intensity, 0.0f, 1.0f);
    {
        std::scoped_lock lock(buf->audio_mutex);
        if (buf->mixer) {
            const auto builtin = geai::audio::builtin_music();
            if (track_id == geai::audio::Mixer::kNoMusic || buf->music_intensity <= 0.0f || builtin.empty()) {
                buf->mixer->set_music(geai::audio::Mixer::kNoMusic);
            } else {
                const u32 resolved = track_id % static_cast<u32>(builtin.size());
                buf->mixer->set_music(resolved);
            }
        }
    }
}

uint32_t cb_load_wav_clip(void* user, const char* path_utf8) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!path_utf8 || path_utf8[0] == '\0') {
        set_host_error(buf, "load_wav_clip: empty path");
        return 0u;
    }
    std::filesystem::path disk_path;
    std::string path_err;
    if (!resolve_sandboxed_asset_path(*buf, path_utf8, disk_path, path_err)) {
        set_host_error(buf, "load_wav_clip: " + path_err);
        return 0u;
    }
    {
        std::scoped_lock lock(buf->audio_mutex);
        if (buf->wav_mixer.clip_count() >= 128u) {
            set_host_error(buf, "load_wav_clip: clip slot limit (128) reached");
            return 0u;
        }
    }
    geai::audio::wav::AudioClip clip{};
    std::string err;
    std::vector<u8> pak_bytes;
    const bool in_pak = try_read_mounted_pak(*buf, path_utf8, pak_bytes);
    const bool ok = in_pak
        ? geai::audio::wav::load_wav_memory(std::span<const u8>(pak_bytes.data(), pak_bytes.size()), clip, err)
        : geai::audio::wav::load_wav_file(disk_path.string(), clip, err);
    if (!ok) {
        set_host_error(buf, std::string("load_wav_clip failed: ") + path_utf8 + (err.empty() ? "" : (": " + err)));
        return 0u;
    }
    std::scoped_lock lock(buf->audio_mutex);
    sync_host_wav_reset_if_needed(*buf);
    if (buf->wav_mixer.clip_count() >= 128u) {
        set_host_error(buf, "load_wav_clip: clip slot limit (128) reached");
        return 0u;
    }
    clear_host_error(buf);
    buf->host_wav_clips.push_back(clip);
    return buf->wav_mixer.add_clip(std::move(clip)) + 1u;  // 1-based handle
}

void cb_play_wav_clip(void* user, uint32_t clip_id, float volume, float pan) {
    if (!user || clip_id == 0u || !finite_f32(volume) || !finite_f32(pan)) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    const f32 v = std::clamp(volume, 0.0f, 2.0f);
    const f32 p = std::clamp(pan, -1.0f, 1.0f);
    const u32 handle = buf->wav_mixer.play_voice(clip_id - 1u, v, p, 1.0f, false, 0u);
    if (handle != 0u) {
        (void)host_wav_play_voice_mirror(*buf, clip_id - 1u, v, p, 1.0f, false, 0u, handle);
        ++buf->sfx_events;
    }
}

void mix_wav_clips_into_pcm(FrameCaptureBuffer& capture, std::span<i16> stereo_pcm) noexcept {
    if (stereo_pcm.empty()) {
        return;
    }
    std::scoped_lock lock(capture.audio_mutex);
    sync_host_wav_reset_if_needed(capture);
    const bool any_non_master_lp =
        capture.bus_lowpass_enabled[1u] ||
        capture.bus_lowpass_enabled[2u] ||
        capture.bus_lowpass_enabled[3u];
    const bool has_wav = (capture.wav_mixer.active_voices() > 0u);
    const bool has_master_lowpass = capture.bus_lowpass_enabled[0u];
    if (!has_wav && !capture.live_reverb_enabled && !has_master_lowpass) {
        return;
    }
    const f32 vol = std::clamp(capture.master_volume.load(std::memory_order_relaxed), 0.0f, 1.0f);
    i16 chunk[1024]{};
    usize offset = 0u;
    while (offset < stereo_pcm.size()) {
        const usize n = std::min<usize>(stereo_pcm.size() - offset, 1024u);
        const usize aligned = n & ~usize{1u};
        if (aligned == 0u) {
            break;
        }
        const usize frames = aligned / 2u;
        if (has_wav) {
            if (!any_non_master_lp) {
                std::span<i16> chunk_span(chunk, aligned);
                capture.wav_mixer.render(chunk_span);
                if (vol > 0.0f) {
                    for (usize i = 0u; i < aligned; ++i) {
                        const i32 scaled = static_cast<i32>(std::lround(static_cast<f32>(chunk[i]) * vol));
                        const i32 mixed = static_cast<i32>(stereo_pcm[offset + i]) + scaled;
                        stereo_pcm[offset + i] = static_cast<i16>(std::clamp(mixed, -32768, 32767));
                    }
                }
            } else {
                // Keep wav_mixer voice clocks in sync while mixing per-bus for DSP filtering.
                std::span<i16> discard_span(chunk, aligned);
                capture.wav_mixer.render(discard_span);

                f32 bus_bufs[kMaxAudioBuses][1024]{};
                mix_host_wav_voices_per_bus(capture, bus_bufs, frames);

                for (u32 bus_id = 1u; bus_id < kMaxAudioBuses; ++bus_id) {
                    if (capture.bus_lowpass_enabled[bus_id]) {
                        capture.bus_lowpass[bus_id].process_stereo(bus_bufs[bus_id], frames);
                    }
                }
                if (vol > 0.0f) {
                    for (usize i = 0u; i < aligned; ++i) {
                        const f32 summed = bus_bufs[0u][i] + bus_bufs[1u][i] +
                                           bus_bufs[2u][i] + bus_bufs[3u][i];
                        const f32 soft = std::isfinite(summed) ? std::tanh(summed) : 0.0f;
                        const i32 scaled = static_cast<i32>(std::lround(soft * 32767.0f * vol));
                        const i32 mixed = static_cast<i32>(stereo_pcm[offset + i]) + scaled;
                        stereo_pcm[offset + i] = static_cast<i16>(std::clamp(mixed, -32768, 32767));
                    }
                }
            }
        }
        if (capture.live_reverb_enabled || has_master_lowpass) {
            f32 fbuf[1024]{};
            for (usize i = 0u; i < aligned; ++i) {
                fbuf[i] = static_cast<f32>(stereo_pcm[offset + i]) / 32768.0f;
            }
            if (capture.live_reverb_enabled) {
                capture.live_reverb.process_stereo(fbuf, frames);
            }
            if (has_master_lowpass) {
                capture.bus_lowpass[0u].process_stereo(fbuf, frames);
            }
            for (usize i = 0u; i < aligned; ++i) {
                stereo_pcm[offset + i] = static_cast<i16>(std::clamp(fbuf[i] * 32767.0f, -32768.0f, 32767.0f));
            }
        }
        offset += aligned;
    }
}

void cb_set_audio_listener_3d(void* user, const GeaiAudioListener3D* listener) {
    if (!user || !listener) return;
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(listener->px) || !finite_f32(listener->py) || !finite_f32(listener->pz) ||
        !finite_f32(listener->vx) || !finite_f32(listener->vy) || !finite_f32(listener->vz) ||
        !finite_f32(listener->fx) || !finite_f32(listener->fy) || !finite_f32(listener->fz) ||
        !finite_f32(listener->ux) || !finite_f32(listener->uy) || !finite_f32(listener->uz)) {
        record_anomaly(frame_buffer, "set_audio_listener_3d", "non-finite 3D audio listener parameters");
        return;
    }
    frame_buffer->audio_listener_3d.pos = {listener->px, listener->py, listener->pz};
    frame_buffer->audio_listener_3d.vel = {listener->vx, listener->vy, listener->vz};
    frame_buffer->audio_listener_3d.forward = {listener->fx, listener->fy, listener->fz};
    frame_buffer->audio_listener_3d.up = {listener->ux, listener->uy, listener->uz};

    // Blend/apply closest containing 3D reverb zone (ABI v5.3)
    apply_reverb_zone_for_listener(*frame_buffer, listener->px, listener->py, listener->pz);
}

void cb_play_wav_clip_ex(void* user, uint32_t clip_id, float volume, float pan, float pitch, uint32_t loop) {
    if (!user || clip_id == 0u || !finite_f32(volume) || !finite_f32(pan) || !finite_f32(pitch)) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    const f32 v = std::clamp(volume, 0.0f, 2.0f);
    const f32 p = std::clamp(pan, -1.0f, 1.0f);
    const f32 pt = std::clamp(pitch, 0.25f, 4.0f);
    const u32 handle = buf->wav_mixer.play_voice(clip_id - 1u, v, p, pt, loop != 0u, 0u);
    if (handle != 0u) {
        (void)host_wav_play_voice_mirror(*buf, clip_id - 1u, v, p, pt, loop != 0u, 0u, handle);
        ++buf->sfx_events;
    }
}

void cb_play_wav_clip_3d(void* user, uint32_t clip_id, float x, float y, float z, float min_dist, float max_dist, float volume, uint32_t loop) {
    if (!user || clip_id == 0u) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(min_dist) || !finite_f32(max_dist) || !finite_f32(volume)) {
        record_anomaly(buf, "play_wav_clip_3d", "non-finite 3D audio clip parameters");
        return;
    }
    geai::audio3d::Emitter3D em{};
    em.pos = {x, y, z};
    em.min_dist = std::max(min_dist, 0.1f);
    em.max_dist = std::max(max_dist, em.min_dist + 0.5f);
    em.base_gain = std::clamp(volume, 0.0f, 2.0f);
    const auto mix = geai::audio3d::solve_spatial_3d(buf->audio_listener_3d, em);
    if (mix.audible) {
        std::scoped_lock lock(buf->audio_mutex);
        const u32 handle = buf->wav_mixer.play_voice(clip_id - 1u, mix.gain, mix.pan, mix.pitch, loop != 0u, 0u);
        if (handle != 0u) {
            (void)host_wav_play_voice_mirror(*buf, clip_id - 1u, mix.gain, mix.pan, mix.pitch, loop != 0u, 0u, handle);
            ++buf->sfx_events;
        }
    }
}

void cb_set_audio_reverb(void* user, float room_size, float damping, float wet_mix) {
    if (!user || !finite_f32(room_size) || !finite_f32(damping) || !finite_f32(wet_mix)) return;
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    const f32 w = std::clamp(wet_mix, 0.0f, 1.0f);
    std::scoped_lock lock(buf->audio_mutex);
    buf->live_reverb.set_room_size(std::clamp(room_size, 0.0f, 1.0f));
    buf->live_reverb.set_damping(std::clamp(damping, 0.0f, 1.0f));
    buf->live_reverb.set_wet(w);
    buf->live_reverb_enabled = (w > 0.005f);
}

uint32_t cb_play_wav_voice(void* user,
                           uint32_t clip_id,
                           float volume,
                           float pan,
                           float pitch,
                           uint32_t loop,
                           uint32_t bus_id) {
    if (!user || clip_id == 0u || !finite_f32(volume) || !finite_f32(pan) || !finite_f32(pitch)) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    const f32 v = std::clamp(volume, 0.0f, 2.0f);
    const f32 p = std::clamp(pan, -1.0f, 1.0f);
    const f32 pt = std::clamp(pitch, 0.25f, 4.0f);
    const u32 voice = buf->wav_mixer.play_voice(clip_id - 1u, v, p, pt, loop != 0u, bus_id);
    if (voice != 0u) {
        (void)host_wav_play_voice_mirror(*buf, clip_id - 1u, v, p, pt, loop != 0u, bus_id, voice);
        ++buf->sfx_events;
    }
    return voice;
}

void cb_stop_wav_voice(void* user, uint32_t voice_id) {
    if (!user || voice_id == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    host_wav_stop_voice_mirror(*buf, voice_id);
    (void)buf->wav_mixer.stop_voice(voice_id);
}

void cb_update_wav_voice_3d(void* user,
                            uint32_t voice_id,
                            float x,
                            float y,
                            float z,
                            float min_dist,
                            float max_dist,
                            float volume) {
    if (!user || voice_id == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(min_dist) || !finite_f32(max_dist) || !finite_f32(volume)) {
        record_anomaly(buf, "update_wav_voice_3d", "non-finite 3D voice parameters");
        return;
    }
    geai::audio3d::Emitter3D em{};
    em.pos = {x, y, z};
    em.min_dist = std::max(min_dist, 0.1f);
    em.max_dist = std::max(max_dist, em.min_dist + 0.5f);
    em.base_gain = std::clamp(volume, 0.0f, 2.0f);
    const auto mix = geai::audio3d::solve_spatial_3d(buf->audio_listener_3d, em);
    const f32 eff_gain = mix.audible ? mix.gain : 0.0f;
    std::scoped_lock lock(buf->audio_mutex);
    host_wav_set_voice_params_mirror(*buf, voice_id, eff_gain, mix.pan, mix.pitch);
    (void)buf->wav_mixer.set_voice_params(voice_id, eff_gain, mix.pan, mix.pitch);
}

int cb_update_wav_voice_3d_ex(void* user,
                              uint32_t voice_id,
                              float x,
                              float y,
                              float z,
                              float vx,
                              float vy,
                              float vz,
                              float occlusion) {
    if (!user || voice_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(vx) || !finite_f32(vy) || !finite_f32(vz) ||
        !finite_f32(occlusion)) {
        record_anomaly(frame_buffer, "update_wav_voice_3d_ex", "non-finite 3D voice Doppler/occlusion parameters");
        return 0;
    }
    geai::audio3d::Emitter3D emitter{};
    emitter.pos = {x, y, z};
    emitter.min_dist = 1.0f;
    emitter.max_dist = 64.0f;
    emitter.base_gain = 1.0f;
    const auto mix = geai::audio3d::solve_spatial_3d(frame_buffer->audio_listener_3d, emitter);
    const f32 doppler_pitch = compute_doppler_pitch_multiplier(
        frame_buffer->audio_listener_3d, x, y, z, vx, vy, vz);

    const f32 occlusion_clamped = std::clamp(occlusion, 0.0f, 0.95f);
    const f32 occlusion_gain = 1.0f - occlusion_clamped * 0.85f;
    const f32 effective_gain = mix.audible ? (mix.gain * occlusion_gain) : 0.0f;

    // Guard live voice parameters shared with the WASAPI mixing thread.
    std::scoped_lock lock(frame_buffer->audio_mutex);
    host_wav_set_voice_params_mirror(*frame_buffer, voice_id, effective_gain, mix.pan, doppler_pitch);
    return frame_buffer->wav_mixer.set_voice_params(voice_id, effective_gain, mix.pan, doppler_pitch) ? 1 : 0;
}

void cb_emit_ui_rounded_rect(void* user, const GeaiUiRoundedRect* rect) {
    if (!user || !rect) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(rect->x) || !finite_f32(rect->y) ||
        !finite_f32(rect->w) || !finite_f32(rect->h) ||
        !finite_f32(rect->radius) ||
        !finite_f32(rect->r) || !finite_f32(rect->g) || !finite_f32(rect->b) || !finite_f32(rect->a) ||
        !finite_f32(rect->border_thickness) ||
        !finite_f32(rect->br) || !finite_f32(rect->bg) || !finite_f32(rect->bb) || !finite_f32(rect->ba) ||
        rect->w <= 0.0f || rect->h <= 0.0f) {
        record_anomaly(buf, "emit_ui_rounded_rect", "invalid or non-finite rounded rect parameters");
        return;
    }
    if (buf->ui_rounded_rects.size() >= kMaxFrameQuads) {
        record_anomaly(buf, "emit_ui_rounded_rect", "ui_rounded_rects capacity exceeded");
        return;
    }
    UiRoundedRectDraw out{};
    out.x = rect->x;
    out.y = rect->y;
    out.w = rect->w;
    out.h = rect->h;
    out.radius = std::max(rect->radius, 0.0f);
    out.r = rect->r;
    out.g = rect->g;
    out.b = rect->b;
    out.a = rect->a;
    out.border_thickness = std::max(rect->border_thickness, 0.0f);
    out.br = rect->br;
    out.bg = rect->bg;
    out.bb = rect->bb;
    out.ba = rect->ba;
    buf->ui_rounded_rects.push_back(out);
}

void cb_emit_ui_circle(void* user, float cx, float cy, float radius,
                       float r, float g, float b, float a, float fill_fraction) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(radius) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b) || !finite_f32(a) ||
        !finite_f32(fill_fraction) || radius <= 0.0f) {
        record_anomaly(buf, "emit_ui_circle", "invalid or non-finite circle parameters");
        return;
    }
    if (buf->ui_circles.size() >= kMaxFrameQuads) {
        record_anomaly(buf, "emit_ui_circle", "ui_circles capacity exceeded");
        return;
    }
    UiCircleDraw out{};
    out.cx = cx;
    out.cy = cy;
    out.radius = radius;
    out.r = r;
    out.g = g;
    out.b = b;
    out.a = a;
    out.fill_fraction = std::clamp(fill_fraction, 0.0f, 1.0f);
    buf->ui_circles.push_back(out);
}

void cb_set_audio_bus_volume(void* user, uint32_t bus_id, float volume) {
    if (!user || !finite_f32(volume)) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    std::scoped_lock lock(buf->audio_mutex);
    const f32 clamped_vol = std::clamp(volume, 0.0f, 2.0f);
    buf->wav_mixer.set_bus_volume(bus_id, clamped_vol);
    if (bus_id < kMaxAudioBuses) {
        buf->host_bus_volumes[bus_id] = clamped_vol;
    }
}

void cb_audio_set_bus_lowpass(void* user, uint32_t bus_id, float cutoff_hz, float resonance_q) {
    if (!user) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (bus_id >= kMaxAudioBuses) {
        record_anomaly(frame_buffer, "audio_set_bus_lowpass", "bus_id out of range [0..3]");
        return;
    }
    if (!finite_f32(cutoff_hz) || !finite_f32(resonance_q)) {
        record_anomaly(frame_buffer, "audio_set_bus_lowpass", "non-finite cutoff_hz or resonance_q");
        return;
    }
    std::scoped_lock lock(frame_buffer->audio_mutex);
    if (cutoff_hz <= 0.0f || cutoff_hz >= 19500.0f) {
        frame_buffer->bus_lowpass_enabled[bus_id] = false;
        frame_buffer->bus_lowpass[bus_id].reset();
    } else {
        const f32 q = (resonance_q > 0.0f) ? resonance_q : 0.70710678f;
        frame_buffer->bus_lowpass[bus_id].configure(geai::audio::dsp::FilterType::LowPass, cutoff_hz, q);
        frame_buffer->bus_lowpass_enabled[bus_id] = true;
    }
}

// ============================================================================
// Window Control Callbacks
// ============================================================================

void cb_set_cursor_locked(void* user, uint32_t locked) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->req_cursor_locked = (locked != 0u);
    buf->want_cursor_lock_change = true;
}

void cb_set_window_title(void* user, const char* title_utf8) {
    if (!user || !title_utf8) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    const std::string_view sv(title_utf8);
    const usize clamped_len = std::min<usize>(sv.size(), 256u);
    buf->req_window_title.assign(sv.data(), clamped_len);
    buf->want_title_change = true;
}

void cb_set_fullscreen(void* user, uint32_t fullscreen) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->req_fullscreen = (fullscreen != 0u);
    buf->want_fullscreen_change = true;
}

void cb_set_vsync(void* user, uint32_t vsync) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->req_vsync = (vsync != 0u);
}

void cb_request_quit(void* user) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->req_quit = true;
}

// ============================================================================
// Sandboxed Atomic Save / Load Callbacks
// ============================================================================

int cb_save_write(void* user, const char* slot_name, const void* data, size_t size) {
    if (!user) {
        return -1;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!is_valid_save_slot_name(slot_name)) {
        set_host_error(buf, "save_write: invalid slot name (path traversal or disallowed characters)");
        return -1;
    }
    if (size > kMaxSaveBytes || (size > 0u && data == nullptr)) {
        set_host_error(buf, "save_write: invalid payload size or null data");
        return -1;
    }
    const std::filesystem::path dir_path = buf->save_dir.empty()
                                               ? std::filesystem::path("saves")
                                               : std::filesystem::path(buf->save_dir);
    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    if (ec) {
        set_host_error(buf, "save_write: failed to create save directory: " + ec.message());
        return -1;
    }
    const std::string filename = std::string(slot_name) + ".sav";
    const std::filesystem::path dst_path = dir_path / filename;
    const std::filesystem::path tmp_path = dir_path / (filename + ".tmp");

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            set_host_error(buf, "save_write: failed to open temp save file");
            return -1;
        }
        if (size > 0u) {
            ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
            if (!ofs) {
                ofs.close();
                std::filesystem::remove(tmp_path, ec);
                set_host_error(buf, "save_write: failed writing payload to temp file");
                return -1;
            }
        }
        ofs.flush();
        if (!ofs) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            set_host_error(buf, "save_write: failed flushing temp file");
            return -1;
        }
    }

    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        set_host_error(buf, "save_write: failed atomic rename: " + ec.message());
        return -1;
    }
    clear_host_error(buf);
    return 0;
}

int cb_save_read(void* user, const char* slot_name, void* out_buf, size_t capacity, size_t* out_size) {
    if (out_size) {
        *out_size = 0u;
    }
    if (!user) {
        return -1;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!is_valid_save_slot_name(slot_name)) {
        set_host_error(buf, "save_read: invalid slot name (path traversal or disallowed characters)");
        return -1;
    }
    const std::filesystem::path dir_path = buf->save_dir.empty()
                                               ? std::filesystem::path("saves")
                                               : std::filesystem::path(buf->save_dir);
    const std::filesystem::path src_path = dir_path / (std::string(slot_name) + ".sav");
    std::error_code ec;
    if (!std::filesystem::exists(src_path, ec) || ec || !std::filesystem::is_regular_file(src_path, ec) || ec) {
        set_host_error(buf, "save_read: save slot not found");
        return -1;
    }
    const auto file_size_raw = std::filesystem::file_size(src_path, ec);
    if (ec || file_size_raw > static_cast<std::uintmax_t>(kMaxSaveBytes)) {
        set_host_error(buf, "save_read: invalid save file size");
        return -1;
    }
    const size_t file_size = static_cast<size_t>(file_size_raw);
    if (out_size) {
        *out_size = file_size;
    }
    if (file_size == 0u) {
        clear_host_error(buf);
        return 0;
    }
    if (out_buf == nullptr || capacity < file_size) {
        set_host_error(buf, "save_read: output buffer null or too small");
        return -1;
    }
    std::ifstream ifs(src_path, std::ios::binary);
    if (!ifs) {
        set_host_error(buf, "save_read: failed to open save file");
        return -1;
    }
    ifs.read(static_cast<char*>(out_buf), static_cast<std::streamsize>(file_size));
    if (static_cast<size_t>(ifs.gcount()) != file_size) {
        set_host_error(buf, "save_read: short read from save file");
        return -1;
    }
    clear_host_error(buf);
    return 0;
}

// ============================================================================
// Entity Metadata Telemetry
// ============================================================================

void cb_report_entity_meta(void* user, const GeaiEntityMeta* meta) {
    if (!user || !meta) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(meta->x) || !finite_f32(meta->y) || !finite_f32(meta->z) ||
        !finite_f32(meta->radius) || !finite_f32(meta->health)) {
        record_anomaly(buf, "report_entity_meta", "non-finite entity metadata");
        return;
    }
    if (buf->entities_meta.size() >= 512u) {
        record_anomaly(buf, "report_entity_meta", "entities_meta capacity exceeded");
        return;
    }
    CapturedEntityMeta out{};
    out.entity_id = meta->entity_id;
    if (meta->name) {
        const std::string_view sv(meta->name);
        out.name.assign(sv.data(), std::min<usize>(sv.size(), 64u));
    }
    if (meta->tag) {
        const std::string_view sv(meta->tag);
        out.tag.assign(sv.data(), std::min<usize>(sv.size(), 64u));
    }
    out.x = meta->x;
    out.y = meta->y;
    out.z = meta->z;
    out.radius = std::max(meta->radius, 0.05f);
    out.health = meta->health;
    out.flags = meta->flags;
    buf->entities_meta.push_back(std::move(out));
}

// ============================================================================
// Immediate-Mode UI Widgets (Button / Slider)
// ============================================================================

void cb_measure_text(void* user, const char* text_utf8, float scale, float* out_width, float* out_height) {
    if (out_width) *out_width = 0.0f;
    if (out_height) *out_height = 0.0f;
    if (!text_utf8 || text_utf8[0] == '\0') {
        return;
    }
    if (!finite_f32(scale) || scale <= 0.0f) {
        if (user) {
            record_anomaly(static_cast<FrameCaptureBuffer*>(user), "measure_text", "non-finite or non-positive scale");
        }
        return;
    }
    const f32 s = std::clamp(scale, 0.25f, 32.0f);
    f32 max_line_w = 0.0f;
    f32 cur_line_w = 0.0f;
    u32 line_count = 1u;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(text_utf8); *p != '\0'; ++p) {
        if (*p == '\n') {
            if (cur_line_w > max_line_w) {
                max_line_w = cur_line_w;
            }
            cur_line_w = 0.0f;
            ++line_count;
            continue;
        }
        if (*p == '\r') {
            continue;
        }
        if ((*p & 0xC0u) != 0x80u) {
            cur_line_w += 6.0f * s;
        }
    }
    if (cur_line_w > max_line_w) {
        max_line_w = cur_line_w;
    }
    if (out_width) *out_width = max_line_w;
    if (out_height) *out_height = static_cast<f32>(line_count) * 8.0f * s;
}

void cb_emit_text_ex(void* user, const GeaiTextStyle* style, const char* text_utf8) {
    if (!user || !style || !text_utf8 || text_utf8[0] == '\0') {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(style->x) || !finite_f32(style->y) || !finite_f32(style->scale) || style->scale <= 0.0f ||
        !finite_f32(style->r) || !finite_f32(style->g) || !finite_f32(style->b) || !finite_f32(style->a) ||
        !finite_f32(style->outline_thickness) ||
        !finite_f32(style->outline_r) || !finite_f32(style->outline_g) ||
        !finite_f32(style->outline_b) || !finite_f32(style->outline_a) ||
        !finite_f32(style->shadow_dx) || !finite_f32(style->shadow_dy) ||
        !finite_f32(style->shadow_r) || !finite_f32(style->shadow_g) ||
        !finite_f32(style->shadow_b) || !finite_f32(style->shadow_a)) {
        record_anomaly(buf, "emit_text_ex", "invalid or non-finite text style parameters");
        return;
    }

    f32 text_w = 0.0f;
    f32 text_h = 0.0f;
    cb_measure_text(user, text_utf8, style->scale, &text_w, &text_h);

    f32 base_x = style->x;
    if (style->align == static_cast<uint32_t>(GEAI_TEXT_ALIGN_CENTER)) {
        base_x = style->x - text_w * 0.5f;
    } else if (style->align == static_cast<uint32_t>(GEAI_TEXT_ALIGN_RIGHT)) {
        base_x = style->x - text_w;
    }

    auto push_styled_text = [&](f32 tx, f32 ty, f32 r, f32 g, f32 b, f32 a) {
        if (buf->texts.size() >= kMaxFrameTexts) {
            record_anomaly(buf, "emit_text_ex", "texts capacity exceeded");
            return;
        }
        geai::gpu::TextDraw td{};
        td.x = tx;
        td.y = ty;
        td.scale = style->scale;
        td.r = r;
        td.g = g;
        td.b = b;
        td.a = a;
        td.text = text_utf8;
        buf->texts.push_back(std::move(td));
    };

    if (style->shadow_dx != 0.0f || style->shadow_dy != 0.0f) {
        push_styled_text(base_x + style->shadow_dx, style->y + style->shadow_dy,
                         style->shadow_r, style->shadow_g, style->shadow_b, style->shadow_a);
    }

    if (style->outline_thickness > 0.0f) {
        const f32 ot = style->outline_thickness;
        static constexpr f32 kDirs[8][2] = {
            {-1.0f, -1.0f}, {0.0f, -1.0f}, {1.0f, -1.0f},
            {-1.0f,  0.0f},                {1.0f,  0.0f},
            {-1.0f,  1.0f}, {0.0f,  1.0f}, {1.0f,  1.0f},
        };
        for (const auto& d : kDirs) {
            push_styled_text(base_x + d[0] * ot, style->y + d[1] * ot,
                             style->outline_r, style->outline_g, style->outline_b, style->outline_a);
        }
    }

    push_styled_text(base_x, style->y, style->r, style->g, style->b, style->a);
}

int cb_ui_button(void* user, uint32_t id,
                 float x, float y, float w, float h,
                 const char* label, float r, float g, float b) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(w) || !finite_f32(h) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b) ||
        w <= 0.0f || h <= 0.0f) {
        record_anomaly(buf, "ui_button", "invalid or non-finite button parameters");
        return 0;
    }
    const u32 button_key = (id != 0u) ? id : 1u;

    const bool hovered = (buf->ui_mouse_x >= x && buf->ui_mouse_x <= x + w &&
                          buf->ui_mouse_y >= y && buf->ui_mouse_y <= y + h);
    const bool lmb_down = (buf->ui_mouse_buttons & GEAI_MOUSE_LMB) != 0u;
    const bool lmb_prev = (buf->ui_prev_mouse_buttons & GEAI_MOUSE_LMB) != 0u;
    if (!lmb_down || !lmb_prev) {
        buf->ui_active_button_id = 0u;
        buf->ui_active_slider_id = 0u;
    }
    bool clicked = false;
    if (hovered && lmb_down && !lmb_prev && buf->ui_active_button_id == 0u && buf->ui_active_slider_id == 0u) {
        buf->ui_active_button_id = button_key;
        clicked = true;
    }
    const bool active = hovered && lmb_down && (buf->ui_active_button_id == button_key);

    const f32 boost = active ? 1.35f : (hovered ? 1.18f : 1.0f);
    const f32 cr = std::clamp(r * boost, 0.0f, 1.0f);
    const f32 cg = std::clamp(g * boost, 0.0f, 1.0f);
    const f32 cb = std::clamp(b * boost, 0.0f, 1.0f);

    if (buf->ui_rects.size() + 2u <= kMaxFrameQuads) {
        buf->ui_rects.push_back(UiRectDraw{x, y, w, h, cr, cg, cb, 0.90f});
        const f32 br = std::clamp(cr + (hovered ? 0.25f : 0.12f), 0.0f, 1.0f);
        const f32 bg = std::clamp(cg + (hovered ? 0.25f : 0.12f), 0.0f, 1.0f);
        const f32 bb = std::clamp(cb + (hovered ? 0.25f : 0.12f), 0.0f, 1.0f);
        buf->ui_rects.push_back(UiRectDraw{x, y, w, std::min(1.5f, h), br, bg, bb, 0.95f});
    }
    if (label && label[0] != '\0' && buf->texts.size() < kMaxFrameTexts) {
        const f32 scale = 1.0f;
        const f32 text_w = static_cast<f32>(std::strlen(label)) * 6.0f * scale;
        const f32 tx = x + std::max(4.0f, (w - text_w) * 0.5f);
        const f32 ty = y + std::max(2.0f, (h - 8.0f * scale) * 0.5f);
        geai::gpu::TextDraw td{};
        td.x = tx;
        td.y = ty;
        td.scale = scale;
        td.r = 1.0f;
        td.g = 1.0f;
        td.b = 1.0f;
        td.a = 1.0f;
        td.text = label;
        buf->texts.push_back(std::move(td));
    }
    return clicked ? 1 : 0;
}

int cb_ui_slider(void* user, uint32_t id,
                 float x, float y, float w, float h,
                 const char* label, float* value_inout,
                 float min_val, float max_val) {
    if (!user || !value_inout) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(w) || !finite_f32(h) ||
        !finite_f32(min_val) || !finite_f32(max_val) || !finite_f32(*value_inout) ||
        w <= 0.0f || h <= 0.0f || max_val <= min_val) {
        record_anomaly(buf, "ui_slider", "invalid or non-finite slider parameters");
        return 0;
    }
    const u32 slider_key = (id != 0u) ? id : 1u;
    const bool hovered = (buf->ui_mouse_x >= x && buf->ui_mouse_x <= x + w &&
                          buf->ui_mouse_y >= y && buf->ui_mouse_y <= y + h);
    const bool lmb_down = (buf->ui_mouse_buttons & GEAI_MOUSE_LMB) != 0u;
    const bool lmb_prev = (buf->ui_prev_mouse_buttons & GEAI_MOUSE_LMB) != 0u;

    if (!lmb_down || !lmb_prev) {
        buf->ui_active_slider_id = 0u;
        buf->ui_active_button_id = 0u;
    }
    if (hovered && lmb_down && !lmb_prev && buf->ui_active_slider_id == 0u && buf->ui_active_button_id == 0u) {
        buf->ui_active_slider_id = slider_key;
    }
    const bool active = lmb_down && (buf->ui_active_slider_id == slider_key);

    f32 cur_val = std::clamp(*value_inout, min_val, max_val);
    bool changed = false;
    if (active) {
        const f32 t = std::clamp((buf->ui_mouse_x - x) / w, 0.0f, 1.0f);
        const f32 new_val = min_val + t * (max_val - min_val);
        if (std::fabs(new_val - cur_val) > 1e-6f) {
            changed = true;
        }
        cur_val = new_val;
        *value_inout = cur_val;
    }

    const f32 frac = std::clamp((cur_val - min_val) / (max_val - min_val), 0.0f, 1.0f);
    if (buf->ui_rects.size() + 3u <= kMaxFrameQuads) {
        buf->ui_rects.push_back(UiRectDraw{x, y, w, h, 0.14f, 0.16f, 0.22f, 0.88f});
        const f32 fill_w = std::max(1.0f, w * frac);
        const f32 fr = active ? 0.30f : (hovered ? 0.24f : 0.18f);
        const f32 fg = active ? 0.86f : (hovered ? 0.78f : 0.70f);
        const f32 fb = 0.96f;
        buf->ui_rects.push_back(UiRectDraw{x, y, fill_w, h, fr, fg, fb, 0.92f});
        const f32 knob_w = std::min(6.0f, w * 0.2f);
        const f32 knob_x = std::clamp(x + w * frac - knob_w * 0.5f, x, x + w - knob_w);
        buf->ui_rects.push_back(UiRectDraw{knob_x, y, knob_w, h, 0.95f, 0.97f, 1.0f, 0.98f});
    }
    if (label && label[0] != '\0' && buf->texts.size() < kMaxFrameTexts) {
        geai::gpu::TextDraw td{};
        td.x = x + 4.0f;
        td.y = y + std::max(2.0f, (h - 8.0f) * 0.5f);
        td.scale = 1.0f;
        td.r = 1.0f;
        td.g = 1.0f;
        td.b = 1.0f;
        td.a = 1.0f;
        td.text = label;
        buf->texts.push_back(std::move(td));
    }
    return changed ? 1 : 0;
}

// ============================================================================
// Declarative InputMap Runtime Callbacks
// ============================================================================

int host_load_input_map(FrameCaptureBuffer& capture, const std::string& json_path_utf8) {
    if (json_path_utf8.empty()) {
        set_host_error(&capture, "load_input_map: empty path");
        return -1;
    }
    std::string text;
    std::string io_err;
    if (!read_text_file(json_path_utf8, text, io_err)) {
        set_host_error(&capture, "load_input_map read failed: " + (io_err.empty() ? json_path_utf8 : io_err));
        return -1;
    }
    geai::input::InputMap parsed{};
    std::string parse_err;
    if (!geai::input::parse_input_map_json(text, parsed, parse_err)) {
        set_host_error(&capture, "load_input_map parse failed: " + (parse_err.empty() ? json_path_utf8 : parse_err));
        return -1;
    }
    capture.input_map = std::move(parsed);
    capture.has_input_map = true;
    clear_host_error(&capture);
    return 0;
}

int cb_load_input_map(void* user, const char* json_path_utf8) {
    if (!user) {
        return -1;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!json_path_utf8 || json_path_utf8[0] == '\0') {
        set_host_error(buf, "load_input_map: empty path");
        return -1;
    }
    std::filesystem::path disk_path;
    std::string path_err;
    if (!resolve_sandboxed_asset_path(*buf, json_path_utf8, disk_path, path_err)) {
        set_host_error(buf, "load_input_map: " + path_err);
        return -1;
    }
    std::vector<u8> pak_bytes;
    if (try_read_mounted_pak(*buf, json_path_utf8, pak_bytes)) {
        if (pak_bytes.empty()) {
            set_host_error(buf, std::string("load_input_map: empty archive entry: ") + json_path_utf8);
            return -1;
        }
        std::string text(reinterpret_cast<const char*>(pak_bytes.data()), pak_bytes.size());
        geai::input::InputMap parsed{};
        std::string parse_err;
        if (!geai::input::parse_input_map_json(text, parsed, parse_err)) {
            set_host_error(buf, "load_input_map parse failed: " + (parse_err.empty() ? std::string(json_path_utf8) : parse_err));
            return -1;
        }
        buf->input_map = std::move(parsed);
        buf->has_input_map = true;
        clear_host_error(buf);
        return 0;
    }
    return host_load_input_map(*buf, disk_path.string());
}

int cb_is_action_down(void* user, const char* action_name) {
    if (!user || !action_name || action_name[0] == '\0') {
        return 0;
    }
    const auto* buf = static_cast<const FrameCaptureBuffer*>(user);
    const std::string_view act(action_name);
    if (buf->has_input_map) {
        for (const auto& b : buf->input_map.bindings) {
            if (b.action != act) {
                continue;
            }
            for (const auto& k : b.keys) {
                if (is_input_key_token_down(*buf, k)) {
                    return 1;
                }
            }
            if (b.button_bit != 0u && (buf->ui_buttons_mask & b.button_bit) != 0u) {
                return 1;
            }
            if (b.mouse_bit != 0u && (buf->ui_mouse_buttons & b.mouse_bit) != 0u) {
                return 1;
            }
            return 0;
        }
        return 0;
    }
    u32 btn_bit = 0u;
    u32 mouse_bit = 0u;
    if (geai::input::resolve_standard_button(act, btn_bit, mouse_bit)) {
        if ((btn_bit != 0u && (buf->ui_buttons_mask & btn_bit) != 0u) ||
            (mouse_bit != 0u && (buf->ui_mouse_buttons & mouse_bit) != 0u)) {
            return 1;
        }
    }
    return 0;
}

// ============================================================================
// ABI v5.3 Procedural Material Foley SFX & 3D Reverb Zones
// ============================================================================

void cb_emit_sfx_material_3d(void* user,
                             uint32_t material_kind,
                             float x, float y, float z,
                             float intensity,
                             float pitch) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(intensity) || !finite_f32(pitch)) {
        record_anomaly(buf, "emit_sfx_material_3d", "non-finite material SFX parameters");
        set_host_error(buf, "emit_sfx_material_3d: non-finite material SFX parameters");
        return;
    }
    const f32 clamped_intensity = std::clamp(intensity, 0.0f, 2.0f);
    const f32 clamped_pitch = std::clamp(pitch, 0.25f, 4.0f);
    if (clamped_intensity <= 0.001f) {
        return;
    }

    // Deterministic mapping per material kind (distinct synth SFX slot + pitch multiplier)
    u32 sfx_slot = 1u;
    f32 mat_gain = 1.0f;
    f32 mat_pitch = 1.0f;
    switch (material_kind) {
        case static_cast<u32>(GEAI_MAT_SFX_WOOD):
            sfx_slot = 1u;
            mat_gain = 0.85f;
            mat_pitch = 0.90f;
            break;
        case static_cast<u32>(GEAI_MAT_SFX_GLASS):
            sfx_slot = 2u;
            mat_gain = 0.90f;
            mat_pitch = 1.45f;
            break;
        case static_cast<u32>(GEAI_MAT_SFX_METAL):
            sfx_slot = 3u;
            mat_gain = 0.95f;
            mat_pitch = 1.25f;
            break;
        case static_cast<u32>(GEAI_MAT_SFX_STONE):
            sfx_slot = 4u;
            mat_gain = 0.90f;
            mat_pitch = 0.72f;
            break;
        case static_cast<u32>(GEAI_MAT_SFX_BOUNCE):
            sfx_slot = 5u;
            mat_gain = 0.88f;
            mat_pitch = 1.12f;
            break;
        case static_cast<u32>(GEAI_MAT_SFX_SPLASH):
            sfx_slot = 6u;
            mat_gain = 0.82f;
            mat_pitch = 0.85f;
            break;
        default:
            sfx_slot = 1u + (material_kind % 8u);
            mat_gain = 0.75f;
            mat_pitch = 1.0f;
            break;
    }
    (void)(clamped_pitch * mat_pitch);

    geai::audio3d::Emitter3D em{};
    em.pos = {x, y, z};
    em.min_dist = 1.5f;
    em.max_dist = 48.0f;
    em.base_gain = std::clamp(clamped_intensity * mat_gain, 0.0f, 1.0f);
    const auto mix = geai::audio3d::solve_spatial_3d(buf->audio_listener_3d, em);

    ++buf->sfx_events;
    std::scoped_lock lock(buf->audio_mutex);
    if (buf->mixer && mix.audible && mix.gain > 0.001f) {
        buf->mixer->play_panned(sfx_slot, std::clamp(mix.gain, 0.0f, 1.0f), mix.pan);
    }
    clear_host_error(buf);
}

uint32_t cb_audio_3d_add_reverb_zone(void* user,
                                     float cx, float cy, float cz,
                                     float radius,
                                     float room_size,
                                     float damping,
                                     float wet_mix) {
    if (!user) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(radius) || radius <= 0.0f ||
        !finite_f32(room_size) || !finite_f32(damping) || !finite_f32(wet_mix)) {
        record_anomaly(buf, "audio_3d_add_reverb_zone", "invalid or non-finite reverb zone parameters");
        set_host_error(buf, "audio_3d_add_reverb_zone: invalid or non-finite reverb zone parameters");
        return 0u;
    }
    if (buf->reverb_zones_3d.size() >= 32u) {
        record_anomaly(buf, "audio_3d_add_reverb_zone", "reverb zone limit (32) reached");
        set_host_error(buf, "audio_3d_add_reverb_zone: reverb zone limit (32) reached");
        return 0u;
    }
    ReverbZone3D zone{};
    zone.cx = cx;
    zone.cy = cy;
    zone.cz = cz;
    zone.radius = radius;
    zone.room_size = std::clamp(room_size, 0.0f, 1.0f);
    zone.damping = std::clamp(damping, 0.0f, 1.0f);
    zone.wet_mix = std::clamp(wet_mix, 0.0f, 1.0f);
    buf->reverb_zones_3d.push_back(zone);
    clear_host_error(buf);
    return static_cast<uint32_t>(buf->reverb_zones_3d.size());  // 1-based zone id
}

void cb_audio_3d_clear_reverb_zones(void* user) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->reverb_zones_3d.clear();
    clear_host_error(buf);
}

}  // namespace geai::agent
