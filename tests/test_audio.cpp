#include "geai/audio.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

using namespace geai;
using namespace geai::audio;

// Counts heap allocations to prove that orders and render() perform none.
namespace {
std::atomic<std::size_t> g_allocations{0};
}

void* operator new(std::size_t size) {
    ++g_allocations;
    if (void* p = std::malloc(size == 0u ? 1u : size)) {
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

constexpr f32 kNan = std::numeric_limits<f32>::quiet_NaN();
constexpr f32 kInfinity = std::numeric_limits<f32>::infinity();
constexpr u32 kSecond = kSampleRate;

std::vector<Note> notes(std::string_view text) {
    std::vector<Note> out;
    std::string error;
    if (!parse_notes(text, out, error)) {
        std::fprintf(stderr, "[FAIL] test notes: %s\n", error.c_str());
        ++test::g_failures;
        out = {Note{}};
    }
    return out;
}

// Step: 0.1 s = 4410 samples.
Sound tone(Wave wave, std::string_view text, f32 volume = 0.5f, f32 fade = 0.0f) {
    return {"tone", wave, volume, 0.1f, 0.0f, 0.0f, fade, notes(text)};
}

// Tempo 150: a step is 0.1 s = 4410 samples as well.
Music piece(const char* name, bool loop, std::initializer_list<const char*> tracks, Wave wave = Wave::Sine) {
    Music m{name, 150.0f, loop, {}};
    for (const char* t : tracks) {
        m.tracks.push_back({wave, 0.5f, notes(t)});
    }
    return m;
}

// The mixer is too large for the stack of a test with many of them.
std::unique_ptr<Mixer> mixer(const std::vector<Sound>& sounds, const std::vector<Music>& music = {}) {
    auto m = std::make_unique<Mixer>();
    m->load(sounds, music);
    return m;
}

struct Audio {
    std::vector<i16> samples;  // Stereo

    usize frames() const { return samples.size() / 2u; }
    f64 at(usize frame, u32 side = 0u) const { return samples[2u * frame + side] / 32767.0; }
    f64 peak(usize from = 0u, usize to = ~usize{0}, u32 side = 0u) const {
        f64 p = 0.0;
        for (usize i = from; i < std::min(to, frames()); ++i) {
            p = std::max(p, std::fabs(at(i, side)));
        }
        return p;
    }
    f64 rms(usize from = 0u, usize to = ~usize{0}, u32 side = 0u) const {
        to = std::min(to, frames());
        f64 sum = 0.0;
        for (usize i = from; i < to; ++i) {
            sum += at(i, side) * at(i, side);
        }
        return std::sqrt(sum / static_cast<f64>(to - from));
    }
    f64 largest_jump() const {
        f64 jump = 0.0;
        for (usize i = 1; i < frames(); ++i) {
            jump = std::max({jump, std::fabs(at(i) - at(i - 1u)), std::fabs(at(i, 1u) - at(i - 1u, 1u))});
        }
        return jump;
    }
    // Hz, from the first to the last time the wave rises through zero.
    f64 frequency(usize from, usize to) const {
        f64 first = 0.0;
        f64 last = 0.0;
        u32 count = 0u;
        for (usize i = from + 1u; i < to; ++i) {
            if (at(i - 1u) < 0.0 && at(i) >= 0.0) {
                last = static_cast<f64>(i) - at(i) / (at(i) - at(i - 1u));
                if (count++ == 0u) {
                    first = last;
                }
            }
        }
        return count < 2u ? 0.0 : (count - 1u) * static_cast<f64>(kSampleRate) / (last - first);
    }
    void add(Mixer& m, usize frames) {
        const usize old = samples.size();
        samples.resize(old + frames * 2u);
        m.render(std::span(samples).subspan(old));
    }
};

Audio render(Mixer& m, usize frames) {
    Audio a;
    a.add(m, frames);
    return a;
}

bool close(f64 a, f64 b, f64 tolerance) {
    if (std::fabs(a - b) > tolerance) {
        std::fprintf(stderr, "  %g is not %g +- %g\n", a, b, tolerance);
        return false;
    }
    return true;
}

// ============================================================================

void test_notes() {
    std::vector<Note> n;
    std::string error = "old";
    CHECK(parse_notes("C4 E4:2 G#4 -:4 Bb3", n, error) && error.empty() && n.size() == 5u);
    CHECK(n[0].pitch == 60.0f && n[0].steps == 1u && !n[0].rest);
    CHECK(n[1].pitch == 64.0f && n[1].steps == 2u);
    CHECK(n[2].pitch == 68.0f && n[3].rest && n[3].steps == 4u && n[4].pitch == 58.0f);
    CHECK(parse_notes("\n\tA4:64 - \r\n C0 B8 Cb4 B#4 ", n, error) && n.size() == 6u);
    CHECK(n[0].pitch == 69.0f && n[0].steps == 64u && n[1].rest && n[1].steps == 1u);
    CHECK(n[2].pitch == 12.0f && n[3].pitch == 119.0f && n[4].pitch == 59.0f && n[5].pitch == 72.0f);

    struct Bad {
        const char* text;
        u32 position;
        const char* reason;
    };
    const Bad bad[] = {
        {"", 1u, "no notes"},
        {" \n ", 1u, "no notes"},
        {"H4", 1u, "A to G"},
        {"C4 E4 c4", 7u, "capital"},
        {"C4  E", 6u, "octave"},
        {"C4 E9", 5u, "octave"},
        {"C4 E#", 6u, "octave"},
        {"C##4", 3u, "octave"},
        {"C4 E44", 6u, "space or :"},
        {"C4,E4", 3u, "space or :"},
        {"C4: E4", 4u, "1 to 64"},
        {"C4:0", 4u, "1 to 64"},
        {"-:65", 3u, "1 to 64"},
        {"C4:99999999999999999999", 4u, "1 to 64"},
        {"C4:-1", 4u, "1 to 64"},
        {"C4:2x", 5u, "space after"},
        {"C4:2:2", 5u, "space after"},
        {"--", 2u, "space or :"},
        {"-4", 2u, "space or :"},
        {"C4 \xC3\x87"
         "4",
         4u, "A to G"},
    };
    const std::vector<Note> before = n;
    for (const Bad& b : bad) {
        const bool refused = !parse_notes(b.text, n, error);
        const bool explained = error.starts_with("character " + std::to_string(b.position) + (b.position == 1u ? "" : ",")) &&
                               error.find(b.reason) != std::string::npos;
        if (!refused || !explained) {
            std::fprintf(stderr, "  \"%s\": %s\n", b.text, error.c_str());
        }
        CHECK(refused && explained);
    }
    CHECK(n.size() == before.size());  // Untouched by all that

    // A long word is cut, but not in the middle of a character.
    CHECK(!parse_notes("C4 X23456789012345\xC3\x87\xC3\x87", n, error));
    CHECK(error.find("\"X23456789012345...\"") != std::string::npos);

    std::string many;
    for (u32 i = 0; i < kMaxNotes; ++i) {
        many += "C4 ";
    }
    CHECK(parse_notes(many, n, error) && n.size() == kMaxNotes);
    CHECK(!parse_notes(many + "D4", n, error) && error == "character 1537: more than 512 notes");
}

void test_builtin_sounds() {
    const char* const names[] = {"jump", "land", "coin", "gem", "powerup", "hit", "hurt", "shoot",
                                 "laser", "explosion", "dash", "door", "key", "click", "checkpoint", "bounce",
                                 "splash", "win", "lose", "levelup", "alarm", "step"};
    const std::span<const Sound> sounds = builtin_sounds();
    CHECK(sounds.size() == std::size(names));
    for (const char* name : names) {
        CHECK(std::count_if(sounds.begin(), sounds.end(), [&](const Sound& s) { return s.name == name; }) == 1);
    }
    CHECK(sounds.data() == builtin_sounds().data());

    const auto owner = std::make_unique<Mixer>();
    Mixer& m = *owner;
    m.load(sounds, {});
    for (u32 i = 0; i < sounds.size(); ++i) {
        const Sound& s = sounds[i];
        usize steps = 0u;
        f32 highest = 0.0f;
        for (const Note& note : s.notes) {
            steps += note.steps;
            highest = std::max(highest, note.pitch);
        }
        const usize length = steps * static_cast<usize>(static_cast<f64>(s.step_seconds) * kSampleRate + 0.5);
        CHECK(length > kSecond / 50u && length < 3u * kSecond);

        m.play(i);
        Audio a = render(m, length - 1u);
        CHECK(m.active_voices() == 1u);
        a.add(m, 1u);
        CHECK(m.active_voices() == 0u);  // Ends exactly when it should
        a.add(m, 100u);

        const f64 peak = a.peak();
        const bool audible = peak > 0.1 && peak < 0.7 && a.rms(0u, length) > 0.02;
        // It comes out of silence and goes back into it.
        const bool soft = std::fabs(a.at(0u)) < 0.002 && a.peak(0u, 5u) < 0.12 * peak &&
                          a.peak(length - 5u, length) < 0.05 * peak && a.peak(length) == 0.0;
        // The steepest place of a sine; for a triangle 2/pi of it.
        const f64 turn = 440.0 * std::exp2((highest + std::max(s.slide, 0.0f) - 69.0) / 12.0) / kSampleRate;
        const f64 steepest = s.wave == Wave::Sine || s.wave == Wave::Triangle ? 6.2832 * turn * 1.05 : 2.0;
        const bool smooth = a.largest_jump() <= steepest * peak;
        if (!audible || !soft || !smooth) {
            std::fprintf(stderr, "  %s: peak %g, rms %g, start %g %g, end %g, jump %g\n", s.name.c_str(), peak,
                         a.rms(0u, length), a.at(0u), a.peak(0u, 5u), a.peak(length - 5u, length), a.largest_jump());
        }
        CHECK(audible && soft && smooth);
    }
}

void test_builtin_music() {
    const char* const names[] = {"adventure", "calm", "action", "mystery", "boss"};
    // The tones of its key and the few others that belong to its chords, from C up to B.
    const char* const keys[] = {"x.x.xxxx.x.x", "x.x.xx.x.xx.", "x.xxx.xx.x.x", "xxxxxx.x.xx.", "xxxx.xxxx.xx"};
    const std::span<const Music> music = builtin_music();
    CHECK(music.size() == std::size(names));
    auto m = std::make_unique<Mixer>();
    m->load({}, music);
    for (u32 p = 0; p < music.size() && p < std::size(names); ++p) {
        const Music& piece = music[p];
        CHECK(piece.name == names[p] && piece.loop);
        CHECK(piece.tracks.size() >= 3u && piece.tracks.size() <= kMaxTracks);
        CHECK(std::any_of(piece.tracks.begin(), piece.tracks.end(), [](const Track& t) { return t.wave == Wave::Noise; }));

        // Every track as a list of what sounds in each step.
        std::vector<std::vector<int>> tones;
        for (const Track& t : piece.tracks) {
            CHECK(t.notes.size() <= kMaxNotes);
            std::vector<int> steps;
            for (const Note& note : t.notes) {
                CHECK(t.wave == Wave::Noise || note.rest || keys[p][static_cast<int>(note.pitch) % 12] == 'x');
                steps.insert(steps.end(), note.steps, note.rest ? -1 : static_cast<int>(note.pitch));
            }
            CHECK(steps.size() >= 256u && steps.size() % 64u == 0u);  // 16 bars or more, whole phrases
            CHECK(tones.empty() || steps.size() == tones[0].size());
            if (t.wave != Wave::Noise) {
                tones.push_back(std::move(steps));
            }
        }
        // Harmony: on the beat, no two voices rub at a half tone (or a major seventh), and hardly any at a tritone.
        u32 pairs = 0u;
        u32 tritones = 0u;
        for (usize step = 0; step < tones[0].size(); step += 4u) {
            for (usize a = 0; a < tones.size(); ++a) {
                for (usize b = a + 1u; b < tones.size(); ++b) {
                    if (tones[a][step] >= 0 && tones[b][step] >= 0) {
                        const int distance = std::abs(tones[a][step] - tones[b][step]) % 12;
                        ++pairs;
                        tritones += distance == 6 ? 1u : 0u;
                        CHECK(distance != 1 && distance != 11);
                    }
                }
            }
        }
        CHECK(pairs > 100u && tritones * 20u < pairs);

        m->stop_all();
        (void)render(*m, 2048u);
        m->set_music(p);
        const Audio a = render(*m, 2u * kSecond);  // In the center
        CHECK(a.rms() > 0.03 && a.peak() < 0.6 && std::fabs(a.at(0u)) < 0.002);
        CHECK(a.rms() == a.rms(0u, 2u * kSecond, 1u));
    }
}

void test_pitch() {
    for (const Wave wave : {Wave::Sine, Wave::Square, Wave::Triangle, Wave::Saw}) {
        for (const auto& [text, hertz] :
             {std::pair{"A4:10", 440.0}, std::pair{"C3:10", 130.8128}, std::pair{"C7:10", 2093.005}}) {
            const auto m = mixer({tone(wave, text)});
            m->play(0u);
            CHECK(close(render(*m, kSecond).frequency(1000u, 43000u), hertz, hertz * 0.0005));
        }
    }

    // One octave up, evenly over the sound.
    Sound slide = tone(Wave::Sine, "A3:10");
    slide.slide = 12.0f;
    auto m = mixer({slide});
    m->play(0u);
    Audio a = render(*m, kSecond);
    CHECK(close(a.frequency(0u, 2205u), 220.0 * std::exp2(0.025), 4.0));
    CHECK(close(a.frequency(20948u, 23153u), 220.0 * std::exp2(0.5), 5.0));
    CHECK(close(a.frequency(41895u, 44100u), 220.0 * std::exp2(0.975), 6.0));

    // Vibrato: up in the first half of a sixth of a second, then down, the same on average.
    Sound sings = tone(Wave::Sine, "A5:10");
    sings.vibrato = 1.0f;
    m = mixer({sings});
    m->play(0u);
    a = render(*m, kSecond);
    CHECK(a.frequency(0u, 3675u) > 880.0 * std::exp2(0.5 / 12.0));
    CHECK(a.frequency(3675u, 7350u) < 880.0 * std::exp2(-0.5 / 12.0));
    CHECK(close(a.frequency(0u, 44100u), 880.0, 4.0));

    // Not a jump, but nearly: a square wave has the loudness of its flat parts.
    m = mixer({tone(Wave::Square, "A3:10")});
    m->play(0u);
    a = render(*m, kSecond);
    CHECK(a.rms(1000u, 43000u) > 0.94 * a.peak());
}

// Energy between the harmonics of a high tone, compared to the tone itself.
void test_aliasing() {
    for (const Wave wave : {Wave::Square, Wave::Pulse, Wave::Saw, Wave::Triangle}) {
        const auto m = mixer({tone(wave, "C7:4", 1.0f)});
        m->play(0u);
        const Audio a = render(*m, 12000u);
        const f64 tone_hertz = 2093.0045;
        const auto level = [&](f64 hertz) {
            f64 re = 0.0;
            f64 im = 0.0;
            constexpr usize kFrames = 8192u;
            for (usize i = 0; i < kFrames; ++i) {
                const f64 x = static_cast<f64>(i) / kFrames;
                const f64 window = 0.42 - 0.5 * std::cos(6.283185307 * x) + 0.08 * std::cos(12.56637061 * x);
                re += a.at(i + 1000u) * window * std::cos(6.283185307 * hertz / kSampleRate * static_cast<f64>(i));
                im += a.at(i + 1000u) * window * std::sin(6.283185307 * hertz / kSampleRate * static_cast<f64>(i));
            }
            return std::sqrt(re * re + im * im);
        };
        const f64 loud = level(tone_hertz);
        f64 worst = 0.0;
        for (u32 k = 11; k < 60u; ++k) {  // Harmonics above half the sample rate, mirrored
            f64 mirrored = std::fmod(k * tone_hertz, static_cast<f64>(kSampleRate));
            mirrored = std::min(mirrored, kSampleRate - mirrored);
            if (std::fabs(mirrored / tone_hertz - std::round(mirrored / tone_hertz)) > 0.05 && mirrored < 14000.0) {
                worst = std::max(worst, level(mirrored));
            }
        }
        CHECK(loud > 0.0 && worst < loud * 0.003);  // -50 dB; without the correction about -26 dB
    }
}

// A sine never moves faster than its pitch says, so every click shows up as a jump.
void test_no_clicks() {
    // About 0.5 at full volume; the steepest place of a tone of 262 Hz and what the ramps may add.
    const auto allowed = [](const Audio& a, f64 hertz) { return a.peak() * (6.2832 * hertz / kSampleRate + 0.02); };
    const std::vector<Sound> sounds = {tone(Wave::Sine, "C4:2 C4:2 E3 - C4:3", 1.0f), tone(Wave::Sine, "C4:64", 1.0f)};
    const std::vector<Music> music = {piece("a", true, {"C4 C4 C3 - C4:3"}),
                                      piece("b", true, {"A3:7"}), piece("end", false, {"B3:3"})};

    // Goes on to a moment at which cutting off would be a loud click.
    const auto go_to_crest = [](Audio& audio, Mixer& mix, f64 level) {
        u32 frames = 0u;
        do {
            audio.add(mix, 1u);
        } while (std::fabs(audio.at(audio.frames() - 1u)) < level && ++frames < 1000u);
        CHECK(frames < 1000u);
    };

    // Start, repeated note, change, rest, end
    auto m = mixer(sounds, music);
    m->play(0u);
    Audio a = render(*m, 45000u);
    CHECK(a.peak() > 0.4 && m->active_voices() == 0u && a.largest_jump() < allowed(a, 262.0));

    // Pauses, stops, volume, more voices than there are, load: in the middle of a loud wave.
    m->play(1u);
    a = render(*m, 5033u);
    for (u32 i = 0; i < 6u; ++i) {
        m->set_paused(i % 2u == 0u);
        a.add(*m, 1000u + 37u * i);
    }
    m->set_volume(0.1f);
    a.add(*m, 1500u);
    m->set_volume(0.8f);
    a.add(*m, 1511u);
    go_to_crest(a, *m, 0.4);
    m->stop_all();
    CHECK(m->active_voices() == 0u);
    a.add(*m, 1000u);
    CHECK(a.largest_jump() < allowed(a, 262.0) && a.peak(a.frames() - 700u) == 0.0);
    m->play(1u);
    a.add(*m, 3033u);
    go_to_crest(a, *m, 0.4);
    m->load(sounds, music);
    a.add(*m, 1000u);
    CHECK(a.largest_jump() < allowed(a, 262.0) && a.peak(a.frames() - 700u) == 0.0);

    // The oldest voice makes room
    m->play(1u);
    a = render(*m, 3033u);
    go_to_crest(a, *m, 0.4);
    for (u32 i = 0; i < kMaxVoices; ++i) {
        m->play(1u, 0.0001f);
    }
    a.add(*m, 1000u);
    CHECK(a.largest_jump() < allowed(a, 262.0) && a.peak(a.frames() - 700u) < 0.01);

    // Music: its notes, another piece, silence, the end of a piece
    m = mixer(sounds, music);
    m->set_music(0u);
    a = render(*m, 70033u);
    go_to_crest(a, *m, 0.1);
    m->set_music(1u);
    a.add(*m, 9111u);
    go_to_crest(a, *m, 0.1);
    m->set_music(2u);
    a.add(*m, 9111u);
    go_to_crest(a, *m, 0.1);
    m->set_music(0u);
    a.add(*m, 3033u);
    go_to_crest(a, *m, 0.1);
    m->set_music(Mixer::kNoMusic);
    a.add(*m, 3000u);
    CHECK(a.peak() > 0.1 && a.largest_jump() < allowed(a, 262.0) && a.peak(a.frames() - 900u) == 0.0);
}

void test_mixing() {
    const auto playing = [](const std::vector<Sound>& sounds, f32 volume, f32 pan) {
        const auto m = mixer(sounds);
        for (u32 i = 0; i < sounds.size(); ++i) {
            m->play(i, volume, pan);
        }
        return render(*m, 20000u);
    };
    const Sound low = tone(Wave::Sine, "C4:10");
    const Sound high = tone(Wave::Square, "G4:10");

    // Direction: the power stays the same.
    const f64 center = playing({low}, 1.0f, 0.0f).rms();
    for (const f32 pan : {-1.0f, -0.6f, 0.0f, 0.3f, 1.0f}) {
        const Audio a = playing({low}, 1.0f, pan);
        const f64 left = a.rms(0u, 20000u, 0u);
        const f64 right = a.rms(0u, 20000u, 1u);
        CHECK(close(left * left + right * right, 2.0 * center * center, 0.001 * center));
        CHECK(pan < 0.0f ? left > right : (pan > 0.0f ? right > left : left == right));
        CHECK((pan != -1.0f || right < 0.0001) && (pan != 1.0f || left < 0.0001));
    }
    CHECK(playing({low}, 1.0f, -7.0f).samples == playing({low}, 1.0f, -1.0f).samples);
    CHECK(playing({low}, 1.0f, kNan).samples == playing({low}, 1.0f, 0.0f).samples);
    CHECK(close(playing({low}, 0.25f, 0.0f).rms(), 0.25 * center, 0.0001));
    CHECK(playing({low}, 9.0f, 0.0f).samples == playing({low}, 1.0f, 0.0f).samples);

    // At a normal level the limiter does nothing: the mix is the exact sum.
    const Audio both = playing({low, high}, 1.0f, 0.0f);
    const Audio one = playing({low}, 1.0f, 0.0f);
    const Audio other = playing({high}, 1.0f, 0.0f);
    int difference = 0;
    for (usize i = 0; i < both.samples.size(); ++i) {
        difference = std::max(difference, std::abs(both.samples[i] - one.samples[i] - other.samples[i]));
    }
    CHECK(both.peak() > 0.25 && difference <= 1);

    // Far too much at once: loud, but never at the limit, and still without a jump.
    const std::vector<Sound> loud(kMaxVoices, tone(Wave::Sine, "C4:10", 1.0f));
    const Audio wall = playing(loud, 1.0f, 0.0f);
    CHECK(wall.peak() > 0.7 && wall.peak() < 0.99 && wall.rms(5000u) > 0.45);
    CHECK(wall.peak(5000u) < 0.8);  // By then turned down instead of bent
    CHECK(wall.largest_jump() < 0.35);

    // Every wave is about as loud as the others.
    f64 quietest = 1.0;
    f64 loudest = 0.0;
    for (const Wave wave : {Wave::Square, Wave::Pulse, Wave::Triangle, Wave::Saw, Wave::Sine, Wave::Noise}) {
        const f64 level = playing({tone(wave, "C5:10")}, 1.0f, 0.0f).rms();
        quietest = std::min(quietest, level);
        loudest = std::max(loudest, level);
    }
    CHECK(quietest > 0.05 && loudest < 1.6 * quietest);

    // fade: the loudness at the end
    for (const f32 fade : {0.0f, 0.5f, 1.0f}) {
        const auto m = mixer({tone(Wave::Sine, "C5:10", 0.5f, fade)});
        m->play(0u);
        const Audio a = render(*m, kSecond);
        const f64 end = a.rms(43000u, 43800u) / a.rms(500u, 1300u);
        CHECK(close(end, 1.0 - fade, 0.03));
    }
}

void test_voices_and_volume() {
    auto m = mixer({tone(Wave::Sine, "C4:64"), tone(Wave::Sine, "C5:2"), {"empty"}, tone(Wave::Sine, "-:4")});
    m->play(0u, 1.0f, -1.0f);  // The only one on the left, and the oldest
    CHECK(m->active_voices() == 1u);
    (void)render(*m, 1000u);
    for (u32 i = 1; i < kMaxVoices; ++i) {
        m->play(0u, 0.1f, 1.0f);
        CHECK(m->active_voices() == i + 1u);
    }
    Audio a = render(*m, 4000u);
    CHECK(a.peak(3000u) > 0.1);
    m->play(1u, 0.1f, 1.0f);
    CHECK(m->active_voices() == kMaxVoices);
    a = render(*m, 4000u);
    CHECK(a.peak(300u) < 0.0001 && a.peak(300u, 4000u, 1u) > 0.05);  // The left one was replaced
    (void)render(*m, 2u * 4410u);
    CHECK(m->active_voices() == kMaxVoices - 1u);  // The short one is over
    m->stop_all();
    CHECK(m->active_voices() == 0u);
    m->play(2u);  // Has no notes
    CHECK(m->active_voices() == 0u);
    m->play(3u);  // Rests only
    CHECK(m->active_voices() == 1u);
    (void)render(*m, 300u);
    CHECK(render(*m, 4u * 4410u - 300u).peak() == 0.0 && m->active_voices() == 0u);

    // Master volume; before anything plays it counts from the first sample on.
    m = mixer({tone(Wave::Sine, "C4:64")});
    m->set_volume(0.0f);
    m->play(0u);
    CHECK(render(*m, 5000u).peak() == 0.0);
    m->set_volume(1.0f);
    (void)render(*m, 1000u);
    const f64 full = render(*m, 5000u).rms();
    m->set_volume(0.5f);
    (void)render(*m, 1000u);
    CHECK(close(render(*m, 5000u).rms(), full * 0.5, 0.005) && full > 0.1);
    m->set_volume(kNan);
    CHECK(close(render(*m, 5000u).rms(), full * 0.5, 0.005));
    m->set_volume(50.0f);
    (void)render(*m, 1000u);
    CHECK(close(render(*m, 5000u).rms(), full, 0.005));
}

void test_pause() {
    const std::vector<Sound> sounds = {tone(Wave::Saw, "C4:3 E4:3", 0.5f, 1.0f)};
    const std::vector<Music> music = {piece("a", true, {"C4 E4 G4", "C3:3"})};
    const auto start = [&] {
        auto m = mixer(sounds, music);
        m->play(0u);
        m->set_music(0u);
        return m;
    };
    const auto straight = start();
    const Audio expected = render(*straight, 20000u);

    const auto m = start();
    Audio a = render(*m, 5000u);
    m->set_paused(true);
    a.add(*m, 256u);  // Fades out
    const Audio silence = render(*m, 30000u);
    CHECK(silence.peak() == 0.0 && m->active_voices() == 1u && m->current_music() == 0u);
    m->set_paused(false);
    a.add(*m, 14744u);
    bool same = true;
    for (usize i = 0; i < a.samples.size(); ++i) {  // Goes on as if nothing had happened
        const usize frame = i / 2u;
        same = same && ((frame >= 5000u && frame < 5512u) || a.samples[i] == expected.samples[i]);
    }
    CHECK(same);
    CHECK(a.peak(5240u, 5256u) < 0.1 * a.peak() && a.peak(5256u, 5270u) < 0.1 * a.peak());

    // Stopped during a pause: nothing is left for later.
    m->set_paused(true);
    (void)render(*m, 1000u);
    m->stop_all();
    CHECK(m->active_voices() == 0u && m->current_music() == Mixer::kNoMusic);
    m->set_paused(false);
    CHECK(render(*m, 3000u).peak() == 0.0);
}

void test_music() {
    constexpr usize kStep = 4410u;
    const std::vector<Music> music = {
        piece("uneven", true, {"C5:2 -:4", "-:8"}),
        piece("once", false, {"C5:2 -:1", "-:4 C4:1"}),
        piece("low", true, {"C3:4"}),
        {"nothing", 120.0f, true, {}},
    };
    auto m = mixer({}, music);
    const auto heard = [&](usize steps) {
        std::string s;
        for (usize i = 0; i < steps; ++i) {
            s += render(*m, kStep).rms() > 0.01 ? 'x' : '.';
        }
        return s;
    };
    CHECK(m->current_music() == Mixer::kNoMusic && heard(1u) == ".");
    // The short track repeats, and everything starts again together after the longest one.
    m->set_music(0u);
    CHECK(m->current_music() == 0u && heard(24u) == "xx....xxxx....xxxx....xx");
    CHECK(heard(3u) == "xx.");
    m->set_music(0u);  // Already playing: does not start again
    CHECK(heard(5u) == "...xx");

    // A piece that does not loop ends with its longest track, and setting it again does not restart it.
    m->set_music(1u);
    (void)render(*m, 0u);
    CHECK(heard(5u) == "xx.xx" && m->current_music() == 1u);
    CHECK(render(*m, 3u * kStep).peak() == 0.0);
    m->set_music(1u);
    CHECK(heard(4u) == "....");
    m->set_music(Mixer::kNoMusic);
    CHECK(m->current_music() == Mixer::kNoMusic);
    m->set_music(1u);
    CHECK(heard(6u) == "xx.xx.");

    // Changing replaces: afterwards only the new piece is heard, from its start.
    m->set_music(0u);
    (void)render(*m, 1000u);
    m->set_music(2u);
    (void)render(*m, 2048u);
    CHECK(close(render(*m, 2u * kStep).frequency(0u, 2u * kStep), 130.81, 1.5));
    m->set_music(3u);
    (void)render(*m, 2048u);
    CHECK(m->current_music() == 3u && heard(2u) == "..");

    // load(): a piece that is still there goes on, wherever it is now; a changed one stops.
    const auto undisturbed = mixer({}, music);
    m = mixer({}, music);
    undisturbed->set_music(0u);
    m->set_music(0u);
    CHECK(render(*undisturbed, 30000u).samples == render(*m, 30000u).samples);
    m->load({}, std::vector<Music>{music[2], music[0]});
    CHECK(m->current_music() == 1u && render(*undisturbed, 60000u).samples == render(*m, 60000u).samples);
    Music changed = music[0];
    changed.tracks[0].notes[0].pitch += 1.0f;
    m->load({}, std::vector<Music>{changed});
    CHECK(m->current_music() == Mixer::kNoMusic);
    (void)render(*m, 2048u);
    CHECK(heard(9u) == ".........");
}

// The same orders after the same number of samples, whatever happens in between.
std::vector<i16> play_script(std::initializer_list<u32> sizes) {
    auto m = std::make_unique<Mixer>();
    m->load(builtin_sounds(), builtin_music());
    Audio out;
    auto size = sizes.begin();
    const auto go = [&](u32 frames) {
        while (frames > 0u) {
            const u32 count = std::min(frames, *size);
            out.add(*m, count);
            frames -= count;
            size = size + 1 == sizes.end() ? sizes.begin() : size + 1;
        }
    };
    m->set_music(0u);
    go(3001u);
    for (u32 i = 0; i < 30u; ++i) {
        m->play(i % 22u, 0.3f + 0.02f * static_cast<f32>(i), static_cast<f32>(i % 5u) * 0.5f - 1.0f);
        go(97u + 61u * i);
    }
    m->set_paused(true);
    go(700u);
    m->play(0u);
    m->set_paused(false);
    go(100u);
    m->set_paused(true);
    go(33u);
    m->set_paused(false);
    m->set_volume(0.4f);
    go(5000u);
    m->set_music(4u);
    go(9000u);
    m->set_volume(1.0f);
    for (u32 i = 0; i < 24u; ++i) {
        m->play(9u, 1.0f, 0.2f);  // The limiter has to work
    }
    go(9000u);
    m->load(builtin_sounds(), builtin_music());
    go(2500u);
    m->stop_all();
    go(2500u);
    return out.samples;
}

void test_block_size() {
    const std::vector<i16> expected = play_script({100000u});
    CHECK(play_script({1u}) == expected);
    CHECK(play_script({256u}) == expected);
    CHECK(play_script({441u, 7u, 1024u, 33u, 255u, 257u}) == expected);

    // The same in every build and on every computer.
    u64 hash = 14695981039346656037ULL;
    for (const i16 v : expected) {
        hash = (hash ^ static_cast<u16>(v)) * 1099511628211ULL;
    }
    constexpr u64 kExpected = 0x589C8CE736FB028BULL;
    if (hash != kExpected) {
        std::fprintf(stderr, "  hash 0x%llX\n", static_cast<unsigned long long>(hash));
    }
    CHECK(hash == kExpected);
}

void test_bad_arguments() {
    Mixer m;
    m.play(0u);  // Nothing loaded
    m.set_music(0u);
    CHECK(m.active_voices() == 0u && m.current_music() == Mixer::kNoMusic);
    CHECK(render(m, 1000u).peak() == 0.0);

    // Nonsense in the data is repaired instead of being heard or crashing.
    Sound odd{"odd", static_cast<Wave>(77), kNan, -1.0f, kInfinity, kNan, -3.0f,
              {{kNan, 0u, false}, {9999.0f, 4000000000u, false}}};
    Sound wild{"wild", Wave::Square, 50.0f, 1.0f, -900.0f, 5000.0f, 9.0f, {{127.0f, 3u, false}}};
    Music strange{"strange", 0.0f, true, {}};
    strange.tracks.assign(9u, {Wave::Pulse, kInfinity, {{-kInfinity, 0u, false}, {300.0f, 1u, false}}});
    Music fast{"fast", 1.0e30f, true, {{Wave::Saw, 0.5f, {{60.0f, 1u, false}}}}};
    m.load(std::vector<Sound>{odd, wild}, std::vector<Music>{strange, fast});
    m.play(0u);
    m.play(1u);
    m.play(2u);
    m.play(0xFFFFFFFFu);
    m.play(1u, kNan);
    m.play(1u, 0.0f);
    m.play(1u, -1.0f);
    CHECK(m.active_voices() == 2u);
    m.set_music(0u);
    m.set_music(2u);
    m.set_music(0xFFFFFFFEu);
    CHECK(m.current_music() == 0u);
    CHECK(render(m, 40000u).peak() < 0.99);
    m.set_music(1u);
    CHECK(render(m, 40000u).peak() < 0.99);

    // Half a frame at the end of a buffer is silent; an empty buffer is fine.
    std::vector<i16> odd_size(7u, i16{99});
    m.render(odd_size);
    CHECK(odd_size[6] == 0);
    m.render({});
}

void test_no_allocations() {
    auto m = std::make_unique<Mixer>();
    m->load(builtin_sounds(), builtin_music());
    std::vector<i16> buffer(2048u);
    const std::size_t before = g_allocations;
    for (u32 i = 0; i < 200u; ++i) {
        m->play(i % 22u, 0.5f, 0.1f);
        if (i % 16u == 0u) {
            m->set_music(i / 16u % 6u == 5u ? Mixer::kNoMusic : i / 16u % 6u);
        }
        m->set_paused(i % 32u == 31u);
        m->set_volume(static_cast<f32>(i % 10u) * 0.1f);
        m->render(buffer);
        (void)m->active_voices();
        (void)m->current_music();
        if (i % 64u == 63u) {
            m->stop_all();
        }
    }
    CHECK(g_allocations == before);
}

void test_two_threads() {
    auto m = std::make_unique<Mixer>();
    m->load(builtin_sounds(), builtin_music());
    std::atomic<bool> done{false};
    std::atomic<u32> rounds{0u};
    std::thread device([&] {
        std::vector<i16> buffer(882u);
        while (!done) {
            m->render(buffer);
            ++rounds;
            std::this_thread::sleep_for(std::chrono::microseconds(100));  // Lets go of the lock, like a real one
        }
    });
    for (u32 i = 0; i < 2000u || rounds < 20u; ++i) {
        m->play(i % 25u, 0.5f, 0.0f);
        m->set_music(i / 40u % 6u);
        m->set_paused(i % 100u > 90u);
        m->set_volume(static_cast<f32>(i % 11u) * 0.1f);
        CHECK(m->active_voices() <= kMaxVoices);
        CHECK(m->current_music() < 5u);
        if (i % 500u == 499u) {
            m->load(builtin_sounds(), builtin_music());
        }
        if (i % 700u == 699u) {
            m->stop_all();
            m->set_music(i / 40u % 5u);
        }
    }
    done = true;
    device.join();
    m->set_paused(false);
    m->stop_all();
    (void)render(*m, 2048u);
    CHECK(render(*m, 1000u).peak() == 0.0);
}

void test_wav() {
    namespace fs = std::filesystem;
    const char* const path = "test_audio_\xC3\xA7\xC4\xB1.wav";
    const fs::path file(reinterpret_cast<const char8_t*>(path));
    std::vector<i16> samples(10001u);  // Longer than one buffer, and half a frame too much
    for (usize i = 0; i < samples.size(); ++i) {
        samples[i] = static_cast<i16>(static_cast<i32>(i * 7919u % 65536u) - 32768);
    }
    CHECK(write_wav(path, samples));

    std::vector<u8> bytes(static_cast<usize>(fs::file_size(file)));
    std::FILE* in = nullptr;
#if GEAI_PLATFORM_WINDOWS
    in = _wfopen(file.c_str(), L"rb");
#else
    in = std::fopen(file.c_str(), "rb");
#endif
    CHECK(in != nullptr);
    if (in != nullptr) {
        CHECK(std::fread(bytes.data(), 1u, bytes.size(), in) == bytes.size());
        std::fclose(in);
    }
    const auto number = [&](usize at, u32 size) {
        u32 v = 0u;
        for (u32 i = 0; i < size; ++i) {
            v |= static_cast<u32>(bytes[at + i]) << (8u * i);
        }
        return v;
    };
    const auto name = [&](usize at) { return std::string(reinterpret_cast<const char*>(bytes.data()) + at, 4u); };
    CHECK(bytes.size() == 44u + 20000u);
    if (bytes.size() == 44u + 20000u) {
        CHECK(name(0u) == "RIFF" && number(4u, 4u) == 36u + 20000u && name(8u) == "WAVE");
        CHECK(name(12u) == "fmt " && number(16u, 4u) == 16u && number(20u, 2u) == 1u && number(22u, 2u) == 2u);
        CHECK(number(24u, 4u) == 44100u && number(28u, 4u) == 176400u && number(32u, 2u) == 4u && number(34u, 2u) == 16u);
        CHECK(name(36u) == "data" && number(40u, 4u) == 20000u);
        bool same = true;
        for (usize i = 0; i < 10000u; ++i) {
            same = same && static_cast<i16>(number(44u + 2u * i, 2u)) == samples[i];
        }
        CHECK(same);
    }
    CHECK(write_wav(path, {}) && fs::file_size(file) == 44u);
    CHECK(fs::remove(file));
    CHECK(!write_wav("no_such_folder_here/x.wav", samples));
    CHECK(!write_wav(nullptr, samples));
    CHECK(!write_wav("bad_\xFF\xFF.wav", samples));
}

void test_cost() {
    std::vector<Sound> sounds;
    for (u32 w = 0; w < 6u; ++w) {
        Sound s = tone(static_cast<Wave>(w), "A5:64 A5:64");
        s.slide = 5.0f;
        s.vibrato = 0.5f;
        sounds.push_back(std::move(s));
    }
    Mixer m;
    m.load(sounds, builtin_music());
    m.set_music(4u);
    for (u32 i = 0; i < kMaxVoices; ++i) {
        m.play(i % 6u, 0.2f);
    }
    std::vector<i16> buffer(kSecond / 10u * 2u);
    f64 best = 1.0e9;
    for (u32 i = 0; i < 10u; ++i) {
        const auto start = std::chrono::steady_clock::now();
        m.render(buffer);
        best = std::min(best, std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count() / 0.1);
    }
    CHECK(m.active_voices() == kMaxVoices);
    std::printf("everything playing: %.2f %% of real time\n", best * 100.0);
#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__)
    CHECK(best < 0.04);
#endif
}

void test_stereo_pan_and_play_panned() {
    const auto m = mixer({tone(Wave::Sine, "A4:10", 1.0f)});
    m->play_panned(0u, 1.0f, -1.0f);
    const Audio left = render(*m, 8000u);
    CHECK(left.rms(0u, 8000u, 0u) > 0.2);
    CHECK(left.rms(0u, 8000u, 1u) < 0.0001);

    m->stop_all();
    (void)render(*m, 2048u);
    m->play_panned(0u, 1.0f, 1.0f);
    const Audio right = render(*m, 8000u);
    CHECK(right.rms(0u, 8000u, 1u) > 0.2);
    CHECK(right.rms(0u, 8000u, 0u) < 0.0001);

    m->stop_all();
    (void)render(*m, 2048u);
    m->play_panned(0u, 1.0f, 0.0f);
    const Audio center = render(*m, 8000u);
    CHECK(center.rms(0u, 8000u, 0u) > 0.1);
    CHECK(center.rms(0u, 8000u, 0u) == center.rms(0u, 8000u, 1u));
}

void test_spatial_2d() {
    const SpatialParams at_origin = compute_spatial_2d(10.0f, 5.0f, 10.0f, 5.0f, 24.0f, 0.9f);
    CHECK(close(at_origin.gain, 0.9, 1.0e-5) && close(at_origin.pan, 0.0, 1.0e-5));

    const SpatialParams near_r = compute_spatial_2d(0.0f, 0.0f, 4.0f, 0.0f, 24.0f, 1.0f);
    const SpatialParams mid_r = compute_spatial_2d(0.0f, 0.0f, 12.0f, 0.0f, 24.0f, 1.0f);
    const SpatialParams far_r = compute_spatial_2d(0.0f, 0.0f, 24.0f, 0.0f, 24.0f, 1.0f);
    const SpatialParams beyond = compute_spatial_2d(0.0f, 0.0f, 40.0f, 0.0f, 24.0f, 1.0f);
    CHECK(near_r.gain > mid_r.gain && mid_r.gain > far_r.gain);
    CHECK(far_r.gain == 0.0f && beyond.gain == 0.0f);
    CHECK(close(near_r.pan, 1.0, 1.0e-5) && close(mid_r.pan, 1.0, 1.0e-5));

    const SpatialParams left = compute_spatial_2d(0.0f, 0.0f, -6.0f, 0.0f, 24.0f, 1.0f);
    const SpatialParams ahead = compute_spatial_2d(0.0f, 0.0f, 0.0f, 8.0f, 24.0f, 1.0f);
    const SpatialParams diag = compute_spatial_2d(0.0f, 0.0f, 3.0f, 4.0f, 20.0f, 1.0f);
    CHECK(close(left.pan, -1.0, 1.0e-5));
    CHECK(close(ahead.pan, 0.0, 1.0e-5));
    CHECK(close(diag.pan, 0.6, 1.0e-5));
    CHECK(close(diag.gain, 0.75 * 0.75, 1.0e-5));

    const SpatialParams bad_dist = compute_spatial_2d(0.0f, 0.0f, 1.0f, 0.0f, -5.0f, 1.0f);
    const SpatialParams bad_nan = compute_spatial_2d(kNan, 0.0f, 1.0f, 0.0f, 24.0f, 1.0f);
    CHECK(bad_dist.gain == 0.0f && bad_dist.pan == 0.0f);
    CHECK(bad_nan.gain == 0.0f && bad_nan.pan == 0.0f);
}

void test_soft_limiter_12_voices() {
    const std::vector<Sound> sounds(16u, tone(Wave::Square, "C4:10", 1.0f));
    const auto m = mixer(sounds);
    m->set_volume(1.0f);
    for (u32 i = 0; i < 16u; ++i) {
        m->play_panned(i, 1.0f, (i % 2u == 0u) ? -0.25f : 0.25f);
    }
    CHECK(m->active_voices() == 16u);
    const Audio a = render(*m, 20000u);
    bool no_hard_clip = true;
    for (const i16 s : a.samples) {
        if (s <= -32767 || s >= 32767) {
            no_hard_clip = false;
            break;
        }
    }
    CHECK(no_hard_clip);
    CHECK(a.peak() > 0.7 && a.peak() < 0.99);
}

void test_determinism_stereo_hash() {
    const auto run_once = []() {
        auto m = std::make_unique<Mixer>();
        m->load(builtin_sounds(), builtin_music());
        const SpatialParams s1 = compute_spatial_2d(0.0f, 0.0f, -5.0f, 2.0f, 24.0f, 0.9f);
        const SpatialParams s2 = compute_spatial_2d(0.0f, 0.0f, 8.0f, 1.0f, 24.0f, 0.8f);
        m->play_panned(0u, s1.gain, s1.pan);
        Audio a = render(*m, 4096u);
        m->play_panned(2u, s2.gain, s2.pan);
        a.add(*m, 4096u);
        u64 hash = 14695981039346656037ULL;
        for (const i16 v : a.samples) {
            hash = (hash ^ static_cast<u16>(v)) * 1099511628211ULL;
        }
        return hash;
    };
    const u64 h1 = run_once();
    const u64 h2 = run_once();
    CHECK(h1 != 0u && h1 == h2);
}

}  // namespace

int main() {
    test_notes();
    test_builtin_sounds();
    test_builtin_music();
    test_pitch();
    test_aliasing();
    test_no_clicks();
    test_mixing();
    test_voices_and_volume();
    test_pause();
    test_music();
    test_block_size();
    test_bad_arguments();
    test_no_allocations();
    test_two_threads();
    test_wav();
    test_cost();
    test_stereo_pan_and_play_panned();
    test_spatial_2d();
    test_soft_limiter_12_voices();
    test_determinism_stereo_hash();
    return test::finish("test_audio");
}
