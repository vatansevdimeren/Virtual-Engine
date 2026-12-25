#include "geai/audio.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <utility>

namespace geai::audio {

namespace {

constexpr f32 kRate = static_cast<f32>(kSampleRate);
constexpr u32 kChunk = 256u;     // Frames mixed at a time
// Pitch and loudness are computed at multiples of this many samples from the start of a note, never
// from the start of a buffer. That is why the size of the buffers cannot be heard.
constexpr u32 kControl = 32u;

constexpr u32 kAttack = 64u;          // Sounds: 1.5 ms
constexpr u32 kRelease = 192u;
constexpr u32 kTrackAttack = 96u;     // Music
constexpr u32 kTrackRelease = 320u;
constexpr u32 kCutFrames = 256u;      // Fade of a sound that is cut off

constexpr f32 kNoisePitch = 16.0f;    // New random values per period of the note
constexpr f32 kMusicGain = 0.55f;     // Stays behind the sounds; includes the 0.707 of the center
constexpr f32 kLimit = 0.75f;         // Up to here the output is an exact copy of the mix
constexpr f32 kLimiterAttack = 0.06f;
constexpr f32 kLimiterRelease = 1.0f / (0.3f * kRate);
constexpr f32 kVolumeStep = 1.0f / (0.02f * kRate);

// ============================================================================
// Math: own functions, because those of the C library may differ in the last bit between computers
// ============================================================================

// sin(2 pi x) for x from 0 to 1; the error is below 0.000004.
f32 sine(f32 x) noexcept {
    f32 y = x < 0.5f ? 0.25f - x : x - 0.75f;     // cos(2 pi y), y from -0.25 to 0.25
    y = 0.25f - std::fabs(y);                     // sin(2 pi y), y from 0 to 0.25
    const f32 a = y * 6.28318530718f;
    const f32 b = a * a;
    const f32 s = a * (1.0f + b * (-1.0f / 6.0f + b * (1.0f / 120.0f + b * (-1.0f / 5040.0f + b / 362880.0f))));
    return x < 0.5f ? s : -s;
}

// 2^x, x from -1000 to 1000.
f64 power_of_two(f64 x) noexcept {
    const f64 whole = std::floor(x + 0.5);
    const f64 a = (x - whole) * 0.69314718055994531;
    const f64 m = 1.0 + a * (1.0 + a * (1.0 / 2.0 + a * (1.0 / 6.0 + a * (1.0 / 24.0 + a * (1.0 / 120.0 +
                  a * (1.0 / 720.0 + a / 5040.0))))));
    return m * std::bit_cast<f64>(static_cast<u64>(static_cast<i64>(whole) + 1023) << 52u);
}

// Periods per sample. Limited to what can be heard, whatever slides and vibrato add up to.
f32 periods_per_sample(f32 pitch) noexcept {
    const f32 p = std::clamp(pitch, 0.0f, 127.0f);
    return static_cast<f32>(440.0 / kSampleRate * power_of_two((static_cast<f64>(p) - 69.0) / 12.0));
}

f32 fraction(f32 x) noexcept {
    return x - std::floor(x);
}

// The same for x from 0 to 2, much faster.
f32 wrapped(f32 x) noexcept {
    return x >= 1.0f ? x - 1.0f : x;
}

// ============================================================================
// Waves
// ============================================================================

// Makes waves equally loud to the ear: rich ones are turned down.
f32 wave_gain(Wave wave, f32 pitch) noexcept {
    switch (wave) {
        case Wave::Square: return 0.50f;
        case Wave::Pulse: return 0.54f;
        case Wave::Saw: return 0.75f;
        case Wave::Triangle: return 1.0f;
        case Wave::Sine: return 0.88f;
        case Wave::Noise:
        default:
            // The ear is most sensitive to the hiss of high notes.
            return std::clamp(1.0f - (pitch - 48.0f) * 0.0125f, 0.4f, 1.0f);
    }
}

// Rounds off a jump by 2 at t = 0, spread over the two samples before and the two after it. This is
// the polyBLEP method with a cubic curve: it keeps what cannot be played at this sample rate from
// coming back as wrong, whistling tones. d is the distance in samples.
f32 rounded(f32 d) noexcept {
    if (d < 1.0f) {
        return 1.0f - d * (4.0f / 3.0f - d * d * (2.0f / 3.0f - d * 0.25f));
    }
    const f32 x = (2.0f - d) * (2.0f - d);
    return x * x * (1.0f / 12.0f);
}

f32 blep(f32 t, f32 dt, f32 per_dt) noexcept {
    f32 v = 0.0f;
    if (t < 2.0f * dt) {
        v -= rounded(t * per_dt);
    }
    if (1.0f - t < 2.0f * dt) {
        v += rounded((1.0f - t) * per_dt);
    }
    return v;
}

// The same for a corner, a change of the slope at t = 0 by 6 per sample; one sample on each side is
// enough here.
f32 blamp(f32 t, f32 dt, f32 per_dt) noexcept {
    const f32 distance = std::min(t, 1.0f - t);
    if (distance >= dt) {
        return 0.0f;
    }
    const f32 x = 1.0f - distance * per_dt;
    return x * x * x;
}

template <Wave W>
f32 wave_at(f32 t, f32 dt, f32 per_dt) noexcept {
    if constexpr (W == Wave::Square || W == Wave::Pulse) {
        constexpr f32 kWidth = W == Wave::Square ? 0.5f : 0.25f;
        const f32 fall = t < kWidth ? t - kWidth + 1.0f : t - kWidth;
        const f32 level = t < kWidth ? 2.0f - 2.0f * kWidth : -2.0f * kWidth;  // Zero on average
        return level + blep(t, dt, per_dt) - blep(fall, dt, per_dt);
    } else if constexpr (W == Wave::Saw) {
        return 2.0f * t - 1.0f - blep(t, dt, per_dt);
    } else if constexpr (W == Wave::Triangle) {
        const f32 u = wrapped(t + 0.75f);  // 0 at the peak
        const f32 corner = dt * (8.0f / 6.0f);
        return 4.0f * std::fabs(u - 0.5f) - 1.0f +
               corner * (blamp(wrapped(u + 0.5f), dt, per_dt) - blamp(u, dt, per_dt));
    } else {
        return sine(t);
    }
}

// Loudness of a stretch of samples: a straight line.
struct Ramp {
    f32 start = 0.0f;
    f32 slope = 0.0f;
    u32 offset = 0u;    // Samples since start

    f32 at(u32 i) const noexcept { return start + slope * static_cast<f32>(offset + i); }
};

template <Wave W, class Osc>
void add_tone(Osc& osc, f32 dt, const Ramp& ramp, f32 left, f32 right, f32* bus, u32 frames) noexcept {
    const f32 per_dt = 1.0f / dt;
    f64 phase = osc.phase;
    for (u32 i = 0; i < frames; ++i) {
        const f32 v = wave_at<W>(static_cast<f32>(phase), dt, per_dt) * ramp.at(i);
        bus[2u * i] += v * left;
        bus[2u * i + 1u] += v * right;
        phase += static_cast<f64>(dt);
        if (phase >= 1.0) {
            phase -= 1.0;
        }
    }
    osc.phase = phase;
}

f32 next_random(u32& state) noexcept {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return static_cast<f32>(static_cast<i32>(state)) * (1.0f / 2147483648.0f);
}

template <class Osc>
void start_noise(Osc& osc, u64 seed) noexcept {
    osc.noise = static_cast<u32>((seed * 0x9E3779B97F4A7C15ULL) >> 32u) | 1u;
    osc.noise_value = next_random(osc.noise);
}

// Holds each random value for 1 / rate samples; a change between two samples is shared by both.
template <class Osc>
void add_noise(Osc& osc, f32 rate, const Ramp& ramp, f32 left, f32 right, f32* bus, u32 frames) noexcept {
    const f64 step = std::min(static_cast<f64>(rate), 1.0);
    for (u32 i = 0; i < frames; ++i) {
        f32 v = osc.noise_value;
        osc.phase += step;
        if (osc.phase >= 1.0) {
            osc.phase -= 1.0;
            const f32 share = static_cast<f32>(osc.phase / step);
            osc.noise_value = next_random(osc.noise);
            v += (osc.noise_value - v) * share;
        }
        v *= ramp.at(i);
        bus[2u * i] += v * left;
        bus[2u * i + 1u] += v * right;
    }
}

template <class Osc>
void add_wave(Wave wave, Osc& osc, f32 pitch, const Ramp& ramp, f32 left, f32 right, f32* bus, u32 frames) noexcept {
    const f32 dt = periods_per_sample(pitch);
    switch (wave) {
        case Wave::Square: add_tone<Wave::Square>(osc, dt, ramp, left, right, bus, frames); break;
        case Wave::Pulse: add_tone<Wave::Pulse>(osc, dt, ramp, left, right, bus, frames); break;
        case Wave::Triangle: add_tone<Wave::Triangle>(osc, dt, ramp, left, right, bus, frames); break;
        case Wave::Saw: add_tone<Wave::Saw>(osc, dt, ramp, left, right, bus, frames); break;
        case Wave::Sine: add_tone<Wave::Sine>(osc, dt, ramp, left, right, bus, frames); break;
        case Wave::Noise:
        default: add_noise(osc, dt * kNoisePitch, ramp, left, right, bus, frames); break;
    }
}

// Straight lines from 0 up and down to 0 again, shorter if the note is short.
f32 gate(u64 position, u64 length, u32 attack, u32 release, bool rises, bool falls) noexcept {
    const u64 third = std::max<u64>(length / 3u, 1u);
    f32 level = 1.0f;
    if (rises) {
        level = std::min(level, static_cast<f32>(position) / static_cast<f32>(std::min<u64>(attack, third)));
    }
    if (falls) {
        level = std::min(level, static_cast<f32>(length - position) / static_cast<f32>(std::min<u64>(release, third)));
    }
    return level;
}

// ============================================================================
// Arguments
// ============================================================================

f32 limited(f32 value, f32 lowest, f32 highest, f32 otherwise) noexcept {
    return std::isfinite(value) ? std::clamp(value, lowest, highest) : otherwise;
}

Wave checked(Wave wave) noexcept {
    return wave <= Wave::Noise ? wave : Wave::Square;
}

void repair(std::vector<Note>& notes) {
    for (Note& note : notes) {
        note.pitch = limited(note.pitch, 0.0f, 127.0f, 60.0f);
        note.steps = std::clamp(note.steps, 1u, 4096u);
    }
}

std::vector<Sound> repaired(std::span<const Sound> sounds) {
    std::vector<Sound> out(sounds.begin(), sounds.end());
    for (Sound& s : out) {
        s.wave = checked(s.wave);
        s.volume = limited(s.volume, 0.0f, 1.0f, 0.5f);
        s.step_seconds = limited(s.step_seconds, 0.002f, 4.0f, 0.08f);
        s.slide = limited(s.slide, -127.0f, 127.0f, 0.0f);
        s.vibrato = limited(s.vibrato, 0.0f, 24.0f, 0.0f);
        s.fade = limited(s.fade, 0.0f, 1.0f, 1.0f);
        repair(s.notes);
    }
    return out;
}

std::vector<Music> repaired(std::span<const Music> music) {
    std::vector<Music> out(music.begin(), music.end());
    for (Music& m : out) {
        m.tempo = limited(m.tempo, 10.0f, 1000.0f, 120.0f);
        if (m.tracks.size() > kMaxTracks) {
            m.tracks.resize(kMaxTracks);
        }
        for (Track& t : m.tracks) {
            t.wave = checked(t.wave);
            t.volume = limited(t.volume, 0.0f, 1.0f, 0.3f);
            repair(t.notes);
        }
    }
    return out;
}

bool same(const Music& a, const Music& b) noexcept {
    const auto same_note = [](const Note& x, const Note& y) noexcept {
        return x.pitch == y.pitch && x.steps == y.steps && x.rest == y.rest;
    };
    const auto same_track = [&](const Track& x, const Track& y) noexcept {
        return x.wave == y.wave && x.volume == y.volume &&
               std::equal(x.notes.begin(), x.notes.end(), y.notes.begin(), y.notes.end(), same_note);
    };
    return a.name == b.name && a.tempo == b.tempo && a.loop == b.loop &&
           std::equal(a.tracks.begin(), a.tracks.end(), b.tracks.begin(), b.tracks.end(), same_track);
}

u64 count_steps(const std::vector<Note>& notes) noexcept {
    u64 steps = 0u;
    for (const Note& note : notes) {
        steps += note.steps;
    }
    return steps;
}

u32 to_samples(f64 seconds) noexcept {
    return static_cast<u32>(seconds * kSampleRate + 0.5);
}

// The next sample at which pitch and loudness are computed again.
u32 control_end(u32 position, u64 length) noexcept {
    return static_cast<u32>(std::min<u64>(position / kControl * kControl + kControl, length));
}

}  // namespace

// ============================================================================
// Sounds and tracks
// ============================================================================

void Mixer::render_voice(const Sound& sound, Voice& voice, f32* bus, u32 frames) noexcept {
    const u32 step = to_samples(sound.step_seconds);
    while (frames > 0u) {
        const Note& note = sound.notes[voice.note];
        const u64 length = static_cast<u64>(note.steps) * step;
        const u32 start = voice.position / kControl * kControl;
        const u32 end = control_end(voice.position, length);
        const u32 count = std::min(end - voice.position, frames);
        if (!note.rest) {
            // Notes are tied, except next to rests and between equal ones.
            const auto parted = [&](const Note& other) noexcept { return other.rest || other.pitch == note.pitch; };
            const bool rises = voice.note == 0u || parted(sound.notes[voice.note - 1u]);
            const bool falls = voice.note + 1u == sound.notes.size() || parted(sound.notes[voice.note + 1u]);
            const f32 per_length = 1.0f / static_cast<f32>(voice.length);
            const auto level = [&](u32 position) noexcept {
                const f32 rest = 1.0f - static_cast<f32>(voice.elapsed + position) * per_length;
                const f32 faded = 1.0f + (rest * rest - 1.0f) * sound.fade;
                return gate(position, length, kAttack, kRelease, rises, falls) * faded;
            };
            const f32 time = static_cast<f32>(voice.elapsed + start);
            f32 pitch = note.pitch + sound.slide * time * per_length;
            if (sound.vibrato > 0.0f) {
                pitch += sound.vibrato * sine(fraction(time * (6.0f / kRate)));
            }
            const f32 gain = sound.volume * wave_gain(sound.wave, pitch);
            const f32 from = level(start);
            const Ramp ramp{from, (level(end) - from) / static_cast<f32>(end - start), voice.position - start};
            add_wave(sound.wave, voice.osc, pitch, ramp, voice.left * gain, voice.right * gain, bus, count);
        }
        bus += 2u * count;
        frames -= count;
        voice.position += count;
        if (voice.position == length) {
            voice.elapsed += length;
            voice.position = 0u;
            if (++voice.note == sound.notes.size()) {
                voice = Voice{};
                return;
            }
        }
    }
}

// left: samples until the whole piece ends; a note that would go on longer ends there too.
void Mixer::render_track(const Track& track, TrackState& state, u32 step, u64 left, f32* bus, u32 frames) noexcept {
    if (track.notes.empty()) {
        return;
    }
    while (frames > 0u) {
        const Note& note = track.notes[state.note];
        const u64 length = std::min<u64>(static_cast<u64>(note.steps) * step, state.position + left);
        const u32 start = state.position / kControl * kControl;
        const u32 end = control_end(state.position, length);
        const u32 count = std::min(end - state.position, frames);
        if (!note.rest) {
            const bool noise = track.wave == Wave::Noise;
            const f32 time = static_cast<f32>(start) * (1.0f / kRate);
            f32 pitch = note.pitch;
            if (noise) {
                pitch += 12.0f * std::max(0.0f, 1.0f - time * (1.0f / 0.03f));  // The stick hits the drum
            } else if (time > 0.25f && note.pitch >= 60.0f) {
                // Long notes of a melody begin to sing.
                pitch += 0.15f * std::min(1.0f, (time - 0.25f) * 4.0f) * sine(fraction(time * 5.5f));
            }
            // Drums die away, high ones faster; the others are plucked and then held.
            const f32 half_life = noise ? std::clamp(0.045f - (note.pitch - 36.0f) * 0.0005f, 0.012f, 0.045f) : 0.12f;
            const f32 held = noise ? 0.0f : 0.6f;
            const auto level = [&](u32 position) noexcept {
                const f64 age = static_cast<f64>(position) / kSampleRate / static_cast<f64>(half_life);
                const f32 decay = static_cast<f32>(power_of_two(-std::min(age, 100.0)));
                return gate(position, length, kTrackAttack, kTrackRelease, true, true) * (held + (1.0f - held) * decay);
            };
            const f32 gain = track.volume * wave_gain(track.wave, note.pitch) * kMusicGain;
            const f32 from = level(start);
            const Ramp ramp{from, (level(end) - from) / static_cast<f32>(end - start), state.position - start};
            add_wave(track.wave, state.osc, pitch, ramp, gain, gain, bus, count);
        }
        bus += 2u * count;
        frames -= count;
        left -= count;
        state.position += count;
        if (state.position == length) {
            state.position = 0u;
            state.note = state.note + 1u == track.notes.size() ? 0u : state.note + 1u;
        }
    }
}

void Mixer::render_music(f32* bus, u32 frames) noexcept {
    while (frames > 0u && !music_done_) {
        const Music& music = music_[current_music_];
        const u32 count = static_cast<u32>(std::min<u64>(frames, music_left_));
        for (usize t = 0; t < music.tracks.size(); ++t) {
            render_track(music.tracks[t], tracks_[t], music_step_, music_left_, bus, count);
        }
        bus += 2u * count;
        frames -= count;
        music_left_ -= count;
        if (music_left_ == 0u) {
            music_done_ = !music.loop;
            music_left_ = music_length_;
            for (TrackState& track : tracks_) {
                track.note = 0u;  // All of them, so that they can never drift apart
                track.position = 0u;
            }
        }
    }
}

void Mixer::start_music(u32 index) noexcept {
    current_music_ = index;
    music_done_ = true;
    if (index == kNoMusic) {
        return;
    }
    const Music& music = music_[index];
    u64 steps = 0u;
    for (const Track& track : music.tracks) {
        steps = std::max(steps, count_steps(track.notes));
    }
    // A whole number of samples keeps the tracks together; the tempo is off by a few hundredths of a percent.
    music_step_ = to_samples(15.0 / static_cast<f64>(music.tempo));
    music_length_ = steps * music_step_;
    music_left_ = music_length_;
    music_done_ = steps == 0u;
    for (u32 t = 0; t < kMaxTracks; ++t) {
        tracks_[t] = TrackState{};
        start_noise(tracks_[t].osc, t + 1u);
    }
}

// ============================================================================
// Cutting off without a click
// ============================================================================

// Adds bus to what is still to come, fading out over fade frames; first is the place in the fade.
void Mixer::add_to_tail(const f32* bus, u32 first, u32 frames, u32 fade) noexcept {
    for (u32 i = 0; i < frames; ++i) {
        const f32 gain = 1.0f - static_cast<f32>(first + i) / static_cast<f32>(fade);
        const u32 at = (tail_at_ + first + i) % kTailFrames;
        tail_[2u * at] += bus[2u * i] * gain;
        tail_[2u * at + 1u] += bus[2u * i + 1u] * gain;
    }
    tail_left_ = std::max(tail_left_, first + frames);
}

void Mixer::cut_voice(Voice& voice) noexcept {
    static_assert(kCutFrames <= kTailFrames);
    // At its very start it was not heard yet, and in a pause nothing is heard at all.
    if (voice.sound != kNoMusic && voice.elapsed + voice.position > 0u && open_ > 0u) {
        f32 bus[kCutFrames * 2u] = {};
        render_voice(sounds_[voice.sound], voice, bus, kCutFrames);
        add_to_tail(bus, 0u, kCutFrames, kCutFrames);
    }
    voice = Voice{};
}

void Mixer::cut_music() noexcept {
    static_assert(kTailFrames % kChunk == 0u);
    if (!music_done_ && open_ > 0u) {
        for (u32 first = 0; first < kTailFrames; first += kChunk) {
            f32 bus[kChunk * 2u] = {};
            render_music(bus, kChunk);
            add_to_tail(bus, first, kChunk, kTailFrames);
        }
    }
    music_done_ = true;
    current_music_ = kNoMusic;
}

void Mixer::cut_everything() noexcept {
    for (Voice& voice : voices_) {
        cut_voice(voice);
    }
    if (open_ == 0u) {
        std::fill(std::begin(tail_), std::end(tail_), 0.0f);
        tail_left_ = 0u;
    }
}

void Mixer::render_tail(f32* bus, u32 frames) noexcept {
    const u32 count = std::min(frames, tail_left_);
    for (u32 i = 0; i < count; ++i) {
        f32* const from = tail_ + 2u * tail_at_;
        bus[2u * i] += from[0];
        bus[2u * i + 1u] += from[1];
        from[0] = 0.0f;
        from[1] = 0.0f;
        tail_at_ = (tail_at_ + 1u) % kTailFrames;
    }
    tail_left_ -= count;
}

bool Mixer::silent() const noexcept {
    return music_done_ && tail_left_ == 0u &&
           std::all_of(std::begin(voices_), std::end(voices_), [](const Voice& v) { return v.sound == kNoMusic; });
}

// ============================================================================
// Orders
// ============================================================================

Mixer::Mixer() = default;

void Mixer::load(std::span<const Sound> sounds, std::span<const Music> music) {
    // Memory is allocated before and freed after the lock: the device thread must not wait for it.
    std::vector<Sound> new_sounds = repaired(sounds);
    std::vector<Music> new_music = repaired(music);
    {
        const std::lock_guard lock(mutex_);
        cut_everything();
        u32 kept = kNoMusic;
        if (current_music_ != kNoMusic) {
            const auto found = std::find_if(new_music.begin(), new_music.end(),
                                            [&](const Music& m) { return same(m, music_[current_music_]); });
            if (found != new_music.end()) {
                kept = static_cast<u32>(found - new_music.begin());
            } else {
                cut_music();
            }
        }
        sounds_.swap(new_sounds);
        music_.swap(new_music);
        current_music_ = kept;
    }
}

void Mixer::play(u32 sound, f32 volume, f32 pan) noexcept {
    const std::lock_guard lock(mutex_);
    const f32 loudness = limited(volume, 0.0f, 1.0f, 0.0f);
    if (sound >= sounds_.size() || sounds_[sound].notes.empty() || loudness == 0.0f) {
        return;
    }
    Voice* voice = voices_;
    for (Voice& v : voices_) {
        if (v.sound == kNoMusic) {
            voice = &v;
            break;
        }
        if (v.age < voice->age) {
            voice = &v;
        }
    }
    cut_voice(*voice);
    voice->sound = sound;
    voice->length = count_steps(sounds_[sound].notes) * to_samples(sounds_[sound].step_seconds);
    voice->age = next_age_++;
    start_noise(voice->osc, voice->age);  // No two explosions are quite the same
    // Constant power: left^2 + right^2 does not depend on the direction.
    const f32 angle = (limited(pan, -1.0f, 1.0f, 0.0f) + 1.0f) * 0.125f;  // In turns, 0 to 1/4
    voice->left = loudness * sine(0.25f - angle);
    voice->right = loudness * sine(angle);
}

void Mixer::play_panned(u32 sound, f32 gain, f32 pan) noexcept {
    play(sound, gain, pan);
}

SpatialParams compute_spatial_2d(f32 listener_x, f32 listener_y,
                                 f32 source_x, f32 source_y,
                                 f32 max_distance,
                                 f32 base_gain) noexcept {
    SpatialParams out{};
    if (!std::isfinite(listener_x) || !std::isfinite(listener_y) ||
        !std::isfinite(source_x) || !std::isfinite(source_y) ||
        !std::isfinite(max_distance) || max_distance <= 0.0f) {
        return out;
    }
    const f32 base = limited(base_gain, 0.0f, 1.0f, 0.0f);
    if (base == 0.0f) {
        return out;
    }
    const f32 dx = source_x - listener_x;
    const f32 dy = source_y - listener_y;
    const f32 dist_sq = dx * dx + dy * dy;
    if (!std::isfinite(dist_sq)) {
        return out;
    }
    const f32 dist = std::sqrt(dist_sq);
    if (dist >= max_distance) {
        return out;
    }
    const f32 t = dist / max_distance;
    const f32 falloff = 1.0f - t;
    out.gain = base * falloff * falloff;
    out.pan = dist > 1.0e-5f ? std::clamp(dx / dist, -1.0f, 1.0f) : 0.0f;
    return out;
}

void Mixer::set_music(u32 music) noexcept {
    const std::lock_guard lock(mutex_);
    if (music == current_music_ || (music != kNoMusic && music >= music_.size())) {
        return;
    }
    cut_music();
    start_music(music);
}

void Mixer::set_paused(bool paused) noexcept {
    const std::lock_guard lock(mutex_);
    paused_ = paused;
}

void Mixer::set_volume(f32 volume) noexcept {
    const std::lock_guard lock(mutex_);
    target_volume_ = limited(volume, 0.0f, 1.0f, target_volume_);
    if (silent()) {
        volume_ = target_volume_;  // Nobody hears the jump
    }
}

void Mixer::stop_all() noexcept {
    const std::lock_guard lock(mutex_);
    cut_music();
    cut_everything();
}

u32 Mixer::active_voices() const noexcept {
    const std::lock_guard lock(mutex_);
    return static_cast<u32>(
        std::count_if(std::begin(voices_), std::end(voices_), [](const Voice& v) { return v.sound != kNoMusic; }));
}

u32 Mixer::current_music() const noexcept {
    const std::lock_guard lock(mutex_);
    return current_music_;
}

// ============================================================================
// Output
// ============================================================================

namespace {

// What the limiter was too slow for: bends the wave above kLimit, never reaching 1.
f32 bend(f32 x) noexcept {
    const f32 size = std::fabs(x);
    if (size <= kLimit) {
        return x;
    }
    constexpr f32 kRoom = 1.0f - kLimit;
    const f32 over = (size - kLimit) / kRoom;
    const f32 y = kLimit + kRoom * over / (1.0f + over);
    return x < 0.0f ? -y : y;
}

i16 to_i16(f32 x) noexcept {
    const f32 scaled = x * 32767.0f;
    return static_cast<i16>(static_cast<i32>(scaled < 0.0f ? scaled - 0.5f : scaled + 0.5f));
}

}  // namespace

void Mixer::finish(const f32* bus, u32 frames, i16* out) noexcept {
    for (u32 i = 0; i < frames; ++i) {
        volume_ += std::clamp(target_volume_ - volume_, -kVolumeStep, kVolumeStep);
        f32 gain = volume_;
        if (paused_) {
            --open_;  // render() asks for no more frames than are left
        } else if (open_ < kPauseFrames) {
            ++open_;
        }
        if (open_ < kPauseFrames) {
            gain *= static_cast<f32>(open_) / static_cast<f32>(kPauseFrames);
        }
        const f32 left = bus[2u * i] * gain;
        const f32 right = bus[2u * i + 1u] * gain;
        // Turns loud moments down at once and comes back slowly. Both sides together, so that
        // nothing moves to the other side.
        const f32 peak = std::max(std::fabs(left), std::fabs(right));
        const f32 wanted = peak > kLimit ? kLimit / peak : 1.0f;
        if (wanted < limit_) {
            limit_ += (wanted - limit_) * kLimiterAttack;
        } else {
            limit_ = std::min(wanted, limit_ + kLimiterRelease);
        }
        out[2u * i] = to_i16(bend(left * limit_));
        out[2u * i + 1u] = to_i16(bend(right * limit_));
    }
}

void Mixer::render(std::span<i16> stereo) noexcept {
    const std::lock_guard lock(mutex_);
    i16* out = stereo.data();
    usize frames = stereo.size() / 2u;
    while (frames > 0u && !(paused_ && open_ == 0u)) {
        u32 count = static_cast<u32>(std::min<usize>(frames, kChunk));
        if (paused_) {
            count = std::min(count, open_);  // Everything stops exactly where silence begins
        }
        f32 bus[kChunk * 2u] = {};
        for (Voice& voice : voices_) {
            if (voice.sound != kNoMusic) {
                render_voice(sounds_[voice.sound], voice, bus, count);
            }
        }
        render_music(bus, count);
        render_tail(bus, count);
        finish(bus, count, out);
        out += 2u * count;
        frames -= count;
    }
    std::fill(out, stereo.data() + stereo.size(), i16{0});
}

}  // namespace geai::audio
