#pragma once

#include "geai/types.hpp"

#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace geai::audio {

// ============================================================================
// Procedural sound: everything is synthesized from notes, there are no sample files
//
// The mixer knows nothing about sound cards: render() fills a buffer, which makes it testable and
// lets games be recorded without a device. platform::AudioOutput connects it to the speakers.
// ============================================================================

inline constexpr u32 kSampleRate = 44100u;
inline constexpr u32 kMaxNotes = 512u;       // Per sound or track
inline constexpr u32 kMaxTracks = 4u;
inline constexpr u32 kMaxVoices = 24u;       // Sounds that can be heard at the same time

enum class Wave : u8 { Square, Pulse, Triangle, Saw, Sine, Noise };

struct Note {
    f32 pitch = 60.0f;     // MIDI number (69 = 440 Hz)
    u32 steps = 1u;
    bool rest = false;
};

struct Sound {
    std::string name;
    Wave wave = Wave::Square;
    f32 volume = 0.5f;          // 0 to 1
    f32 step_seconds = 0.08f;   // Length of one step
    f32 slide = 0.0f;           // Semitones by which the pitch moves during the whole sound
    f32 vibrato = 0.0f;         // Semitones up and down, 6 times per second
    f32 fade = 1.0f;            // 0 = constant loudness, 1 = fades to silence towards the end
    std::vector<Note> notes;
};

struct Track {
    Wave wave = Wave::Square;
    f32 volume = 0.3f;
    std::vector<Note> notes;    // Repeats on its own when it is shorter than the others
};

struct Music {
    std::string name;
    f32 tempo = 120.0f;         // Beats per minute; one step is a quarter of a beat
    bool loop = true;
    std::vector<Track> tracks;
};

// "C4 E4:2 G#4 -:4 Bb3" -> notes. A name is letter, optional # or b, octave 0 to 8; "-" is a rest;
// ":n" is the length in steps (1 to 64). On failure error says what is wrong and where.
bool parse_notes(std::string_view text, std::vector<Note>& out, std::string& error);

// Ready-made sounds and music that every game can use by name.
std::span<const Sound> builtin_sounds();
std::span<const Music> builtin_music();

struct SpatialParams {
    f32 gain = 0.0f;
    f32 pan = 0.0f;
};

// Smooth 2D distance attenuation and horizontal stereo pan.
// gain is in [0, clamp(base_gain, 0, 1)]; pan is in [-1, 1] (-1 = left, 0 = center, 1 = right).
SpatialParams compute_spatial_2d(f32 listener_x, f32 listener_y,
                                 f32 source_x, f32 source_y,
                                 f32 max_distance = 24.0f,
                                 f32 base_gain = 1.0f) noexcept;

// Thread-safe: the game thread gives orders while the device thread renders. Nothing allocates after
// load(), which copies its arguments and stops everything that plays (music that is still there
// under the same name and with the same content goes on).
class Mixer {
public:
    Mixer();
    void load(std::span<const Sound> sounds, std::span<const Music> music);

    // pan: -1 = left, 0 = center, 1 = right. An index out of range does nothing.
    void play(u32 sound, f32 volume = 1.0f, f32 pan = 0.0f) noexcept;
    void play_panned(u32 sound, f32 gain, f32 pan) noexcept;
    static constexpr u32 kNoMusic = 0xFFFFFFFFu;
    // Playing the current piece again does nothing, even if it does not loop and is over; another one
    // replaces it. The longest track ends the piece: then all of them stop or start again together.
    void set_music(u32 music) noexcept;
    void set_paused(bool paused) noexcept;    // Fades out and in within a few milliseconds
    void set_volume(f32 volume) noexcept;     // Master volume, 0 to 1
    void stop_all() noexcept;

    u32 active_voices() const noexcept;
    u32 current_music() const noexcept;

    // Interleaved stereo, kSampleRate. Never clips: the sum is limited softly.
    void render(std::span<i16> stereo) noexcept;

private:
    static constexpr u32 kPauseFrames = 256u;    // Length of the fades, in stereo frames
    static constexpr u32 kTailFrames = 2048u;

    struct Oscillator {
        f64 phase = 0.0;        // 0 to 1
        u32 noise = 1u;         // Random state, never 0
        f32 noise_value = 0.0f;
    };
    struct Voice {
        u32 sound = kNoMusic;
        u32 note = 0u;
        u32 position = 0u;      // Samples since the start of the note
        u64 elapsed = 0u;       // Samples before this note
        u64 length = 0u;        // Samples of the whole sound
        u64 age = 0u;           // For replacing the oldest voice
        f32 left = 0.0f;
        f32 right = 0.0f;
        Oscillator osc;
    };
    struct TrackState {
        u32 note = 0u;
        u32 position = 0u;      // Samples since the start of the note
        Oscillator osc;
    };

    static void render_voice(const Sound& sound, Voice& voice, f32* bus, u32 frames) noexcept;
    static void render_track(const Track& track, TrackState& state, u32 step, u64 left, f32* bus, u32 frames) noexcept;
    void render_music(f32* bus, u32 frames) noexcept;
    void render_tail(f32* bus, u32 frames) noexcept;
    void finish(const f32* bus, u32 frames, i16* out) noexcept;
    void add_to_tail(const f32* bus, u32 first, u32 frames, u32 fade) noexcept;
    void cut_voice(Voice& voice) noexcept;
    void cut_music() noexcept;
    void cut_everything() noexcept;
    void start_music(u32 music) noexcept;
    bool silent() const noexcept;

    mutable std::mutex mutex_;
    std::vector<Sound> sounds_;
    std::vector<Music> music_;
    Voice voices_[kMaxVoices]{};
    TrackState tracks_[kMaxTracks]{};
    u32 current_music_ = kNoMusic;
    u32 music_step_ = 0u;       // Samples per step
    u64 music_length_ = 0u;     // Samples until everything repeats: the longest track
    u64 music_left_ = 0u;
    bool music_done_ = true;    // Nothing left to play
    // What is cut off goes on in here for a moment and fades out, so that nothing clicks.
    f32 tail_[kTailFrames * 2u]{};
    u32 tail_at_ = 0u;
    u32 tail_left_ = 0u;
    u64 next_age_ = 1u;
    f32 volume_ = 0.8f;
    f32 target_volume_ = 0.8f;
    f32 limit_ = 1.0f;          // Gain of the limiter
    u32 open_ = kPauseFrames;   // 0 = silent because of the pause
    bool paused_ = false;
};

// Writes 16-bit stereo PCM as a WAV file (path in UTF-8).
bool write_wav(const char* path, std::span<const i16> stereo);

}  // namespace geai::audio
