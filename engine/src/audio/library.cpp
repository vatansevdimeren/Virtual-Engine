#include "geai/audio.hpp"

#include <cassert>
#include <initializer_list>

namespace geai::audio {

namespace {

std::vector<Note> notes_of(std::string_view text) {
    std::vector<Note> notes;
    std::string error;
    [[maybe_unused]] const bool ok = parse_notes(text, notes, error);
    assert(ok && "built-in notes are wrong");
    return notes;
}

// ============================================================================
// Sounds
// ============================================================================

std::vector<Sound> make_sounds() {
    struct Row {
        const char* name;
        Wave wave;
        f32 volume, step, slide, vibrato, fade;
        const char* notes;
    };
    constexpr Row kRows[] = {
        // Moving
        {"jump", Wave::Square, 0.55f, 0.02f, 14.0f, 0.0f, 0.7f, "A4:8"},
        {"land", Wave::Triangle, 0.85f, 0.015f, -14.0f, 0.0f, 1.0f, "B3:6"},
        {"dash", Wave::Noise, 0.62f, 0.03f, 20.0f, 0.0f, 1.0f, "C5:7"},
        {"bounce", Wave::Sine, 0.75f, 0.02f, 16.0f, 0.0f, 0.9f, "C4:4 G4:6"},
        {"step", Wave::Noise, 0.32f, 0.015f, -8.0f, 0.0f, 1.0f, "A4:3"},
        {"splash", Wave::Noise, 0.62f, 0.04f, -20.0f, 0.0f, 1.0f, "G5:2 D6:9"},
        // Finding things
        {"coin", Wave::Square, 0.50f, 0.05f, 0.0f, 0.0f, 1.0f, "D6 A6:6"},
        {"gem", Wave::Pulse, 0.50f, 0.04f, 0.0f, 0.0f, 0.9f, "D6 F#6 A6 C#7 E7:6"},
        {"key", Wave::Pulse, 0.50f, 0.05f, 0.0f, 0.0f, 0.9f, "E6 B5 E6 G#6:6"},
        {"powerup", Wave::Square, 0.50f, 0.045f, 0.0f, 0.0f, 0.4f, "A4 C#5 E5 A5 E5 A5 C#6 A5 C#6 E6:6"},
        {"checkpoint", Wave::Pulse, 0.55f, 0.07f, 0.0f, 0.0f, 0.9f, "C5 G5 E5 C6:6"},
        {"levelup", Wave::Pulse, 0.50f, 0.05f, 0.0f, 0.0f, 0.5f, "C5 E5 G5 C6 D5 F5 Bb5 D6 E5 G5 C6 E6:7"},
        // Fighting
        {"shoot", Wave::Pulse, 0.50f, 0.02f, -26.0f, 0.0f, 0.9f, "A5:7"},
        {"laser", Wave::Saw, 0.50f, 0.025f, -34.0f, 0.0f, 0.8f, "B6:9"},
        {"hit", Wave::Noise, 0.80f, 0.02f, -22.0f, 0.0f, 1.0f, "A5:7"},
        {"hurt", Wave::Saw, 0.62f, 0.03f, -5.0f, 0.0f, 0.8f, "E4:3 C4:3 G#3:5"},
        {"explosion", Wave::Noise, 0.85f, 0.05f, -34.0f, 0.0f, 1.0f, "E5:18"},
        // The world and the menu
        {"door", Wave::Triangle, 0.95f, 0.05f, 0.0f, 0.0f, 0.7f, "C3:2 E3:2 G3:2 C4:5"},
        {"click", Wave::Square, 0.60f, 0.02f, 0.0f, 0.0f, 1.0f, "C6:2"},
        {"alarm", Wave::Square, 0.42f, 0.06f, 0.0f, 0.0f, 0.1f, "A5:3 E5:3 A5:3 E5:3 A5:3 E5:3"},
        // The end
        {"win", Wave::Square, 0.50f, 0.09f, 0.0f, 0.0f, 0.4f, "G4 C5 E5 F5:2 D5 F5 A5 G5:2 B5:2 C6:7"},
        {"lose", Wave::Pulse, 0.50f, 0.12f, -1.0f, 0.3f, 0.7f, "E5:2 C5:2 A4:2 G#4:2 A4 E4:7"},
    };
    std::vector<Sound> sounds;
    for (const Row& r : kRows) {
        sounds.push_back({r.name, r.wave, r.volume, r.step, r.slide, r.vibrato, r.fade, notes_of(r.notes)});
    }
    return sounds;
}

// ============================================================================
// Music
//
// A track is written like on paper: its bars by letter, and the order in which they are played.
// A bar is 4 beats, 16 steps. Noise works like a drum kit: C2 bass drum, C5 snare, C7 hi-hat.
// ============================================================================

struct Bar {
    char letter;
    const char* notes;
};

Track make_track(Wave wave, f32 volume, std::string_view order, std::initializer_list<Bar> bars) {
    std::string text;
    for (const char letter : order) {
        if (letter == ' ') {
            continue;
        }
        [[maybe_unused]] bool found = false;
        for (const Bar& bar : bars) {
            if (bar.letter == letter) {
                text.append(bar.notes).append(" ");
                found = true;
            }
        }
        assert(found && "built-in music names a bar that does not exist");
    }
    return {wave, volume, notes_of(text)};
}

// Cheerful side scroller. C major, 144 beats per minute, A A' B.
// C Am F G | C Am F-G C   twice, then   F C Dm Am | F C D G, which leads back to C.
Music make_adventure() {
    return {"adventure", 144.0f, true, {
        make_track(Wave::Square, 0.30f, "abcd aefg  abcd aehi  jklm nopq", {
            {'a', "E5:2 G5:2 E5:2 C5:2 D5:2 E5:4 G4:2"},
            {'b', "A4:2 C5:2 E5:2 C5:2 D5:4 C5:2 A4:2"},
            {'c', "A4:2 C5:2 F5:3 E5:1 D5:2 C5:2 A4:4"},
            {'d', "B4:2 D5:2 G5:4 F5:2 D5:2 B4:2 G4:2"},
            {'e', "A4:2 C5:2 E5:2 A5:4 G5:2 E5:2 C5:2"},
            {'f', "F5:2 A5:2 F5:2 C5:2 D5:2 G5:2 B4:2 D5:2"},
            {'g', "C5:4 G4:2 E4:2 C5:4 -:4"},
            {'h', "A5:2 G5:2 F5:2 E5:2 D5:2 E5:2 F5:2 D5:2"},
            {'i', "C5:2 E5:2 G5:2 C6:6 -:4"},
            {'j', "A5:6 G5:2 F5:4 C5:4"},
            {'k', "G5:6 F5:2 E5:4 C5:4"},
            {'l', "F5:3 E5:3 D5:2 F5:4 A5:4"},
            {'m', "E5:8 C5:4 A4:4"},
            {'n', "A5:6 C6:2 A5:4 F5:4"},
            {'o', "G5:6 E5:2 C5:4 E5:4"},
            {'p', "F#5:3 A5:3 D5:2 F#5:4 A5:4"},
            {'q', "G5:8 -:2 D5:2 F5:2 D5:2"},
        }),
        // Off the beat in A, flowing in B
        make_track(Wave::Pulse, 0.17f, "cafg cahe  cafg cahe  FCDA FCMG", {
            {'c', "-:2 E4:2 -:2 G4:2 -:2 E4:2 -:2 G4:2"},
            {'a', "-:2 C4:2 -:2 E4:2 -:2 C4:2 -:2 E4:2"},
            {'f', "-:2 C4:2 -:2 F4:2 -:2 C4:2 -:2 F4:2"},
            {'g', "-:2 B3:2 -:2 D4:2 -:2 B3:2 -:2 D4:2"},
            {'h', "-:2 C4:2 -:2 F4:2 -:2 B3:2 -:2 D4:2"},
            {'e', "-:2 E4:2 -:2 G4:2 E4:4 -:4"},
            {'F', "C4:2 F4:2 A4:2 F4:2 C4:2 F4:2 A4:2 F4:2"},
            {'C', "C4:2 E4:2 G4:2 E4:2 C4:2 E4:2 G4:2 E4:2"},
            {'D', "D4:2 F4:2 A4:2 F4:2 D4:2 F4:2 A4:2 F4:2"},
            {'A', "C4:2 E4:2 A4:2 E4:2 C4:2 E4:2 A4:2 E4:2"},
            {'M', "D4:2 F#4:2 A4:2 F#4:2 D4:2 F#4:2 A4:2 F#4:2"},
            {'G', "D4:2 G4:2 B4:2 G4:2 D4:2 F4:2 B4:2 F4:2"},
        }),
        make_track(Wave::Triangle, 0.42f, "cafg cahe  cafg cahe  fxda fxmg", {
            {'c', "C3:3 C3:1 G2:2 C3:2 E3:3 E3:1 G2:2 B2:2"},
            {'a', "A2:3 A2:1 E3:2 A2:2 C3:3 C3:1 E3:2 G2:2"},
            {'f', "F2:3 F2:1 C3:2 F2:2 A2:3 A2:1 C3:2 F2:2"},
            {'g', "G2:3 G2:1 D3:2 G2:2 B2:3 B2:1 D3:2 G2:2"},
            {'h', "F2:3 F2:1 C3:2 A2:2 G2:3 G2:1 D3:2 B2:2"},
            {'e', "C3:2 G2:2 E3:2 G2:2 C3:4 -:4"},
            {'x', "C3:3 C3:1 G2:2 C3:2 E3:3 E3:1 C3:2 E3:2"},
            {'d', "D3:3 D3:1 A2:2 D3:2 F3:3 F3:1 D3:2 A2:2"},
            {'m', "D3:3 D3:1 A2:2 D3:2 F#2:3 F#2:1 A2:2 F#2:2"},
        }),
        make_track(Wave::Noise, 0.34f, "xxxx xxxy  xxxx xxxy  zzzz zzzy", {
            {'x', "C2:2 C7:2 C5:2 C7:2 C2:2 C2:2 C5:2 C7:2"},
            {'y', "C2:2 C7:2 C5:2 C7:2 C2:2 C5:1 C5:1 C5:2 C5:2"},
            {'z', "C2:2 C7:1 C7:1 C5:2 C7:2 C2:2 C7:1 C7:1 C5:2 C7:2"},
        }),
    }};
}

// Puzzle. F major, 92 beats per minute.
// F Am Bb C | Dm Am Bb C | Bb C Am Dm | Gm C F C
Music make_calm() {
    return {"calm", 92.0f, true, {
        make_track(Wave::Triangle, 0.34f, "abcd efgh ijkl mnop", {
            {'a', "A4:6 C5:2 F5:6 E5:2"},
            {'b', "E5:8 C5:4 A4:4"},
            {'c', "Bb4:6 D5:2 F5:4 D5:4"},
            {'d', "C5:8 G4:4 C5:4"},
            {'e', "D5:6 E5:2 F5:4 A5:4"},
            {'f', "G5:4 E5:4 C5:8"},
            {'g', "D5:6 F5:2 D5:4 Bb4:4"},
            {'h', "C5:4 D5:4 E5:4 G5:4"},
            {'i', "F5:8 D5:4 F5:4"},
            {'j', "G5:8 E5:4 C5:4"},
            {'k', "E5:6 A5:2 E5:4 C5:4"},
            {'l', "D5:6 F5:2 A5:8"},
            {'m', "Bb5:6 A5:2 G5:4 D5:4"},
            {'n', "G5:6 F5:2 E5:4 C5:4"},
            {'o', "F5:8 C5:4 A4:4"},
            {'p', "G4:4 C5:4 E5:4 -:4"},
        }),
        make_track(Wave::Sine, 0.19f, "fabc dabc bcad gcfc", {
            {'f', "F3:2 C4:2 A3:2 C4:2 F4:2 C4:2 A3:2 C4:2"},
            {'a', "A3:2 E4:2 C4:2 E4:2 A4:2 E4:2 C4:2 E4:2"},
            {'b', "Bb3:2 F4:2 D4:2 F4:2 Bb4:2 F4:2 D4:2 F4:2"},
            {'c', "G3:2 E4:2 C4:2 E4:2 G4:2 E4:2 C4:2 E4:2"},
            {'d', "A3:2 F4:2 D4:2 F4:2 A4:2 F4:2 D4:2 F4:2"},
            {'g', "Bb3:2 G4:2 D4:2 G4:2 Bb4:2 G4:2 D4:2 G4:2"},
        }),
        make_track(Wave::Triangle, 0.31f, "fabc dabc bcad gcfe", {
            {'f', "F2:10 C3:2 F3:4"},
            {'a', "A2:10 E3:2 A2:4"},
            {'b', "Bb2:10 F2:2 Bb2:4"},
            {'c', "C3:10 G2:2 C3:4"},
            {'d', "D3:10 A2:2 D3:4"},
            {'g', "G2:10 D3:2 G2:4"},
            {'e', "C3:8 G2:4 E2:4"},
        }),
        make_track(Wave::Noise, 0.14f, "xxxy xxxy xxxy xxxy", {
            {'x', "C2:4 C7:4 C2:2 C2:2 C7:4"},
            {'y', "C2:4 C7:4 C2:2 C7:2 C7:2 C7:2"},
        }),
    }};
}

// Fast shooter. E minor, 168 beats per minute, A B C.
// Em Em C D | Em Em C B7   G D Em C | G D C B   Am Em Am Em | C D B B7
Music make_action() {
    return {"action", 168.0f, true, {
        make_track(Wave::Square, 0.30f, "abcd aefg  hijk lmno  pqrs tuvw", {
            {'a', "E5:3 E5:1 G5:2 F#5:2 E5:2 B4:2 D5:4"},
            {'b', "E5:3 E5:1 G5:2 A5:2 B5:4 G5:4"},
            {'c', "C6:3 B5:1 G5:2 E5:2 G5:4 E5:4"},
            {'d', "F#5:3 G5:1 A5:2 F#5:2 D5:4 A4:4"},
            {'e', "E5:3 G5:1 B5:2 E6:2 D6:4 B5:4"},
            {'f', "C6:3 B5:1 A5:2 G5:2 E5:4 G5:4"},
            {'g', "F#5:4 A5:4 F#5:4 D#5:4"},
            {'h', "B5:6 A5:2 G5:4 D5:4"},
            {'i', "A5:6 G5:2 F#5:4 D5:4"},
            {'j', "G5:6 F#5:2 E5:4 B4:4"},
            {'k', "E5:4 G5:4 C6:8"},
            {'l', "D6:6 C6:2 B5:4 G5:4"},
            {'m', "A5:6 B5:2 A5:4 F#5:4"},
            {'n', "G5:4 E5:4 C5:4 E5:4"},
            {'o', "D#5:4 F#5:4 B5:6 -:2"},
            {'p', "A5:2 -:2 C6:2 -:2 B5:2 A5:2 E5:4"},
            {'q', "G5:2 -:2 B5:2 -:2 A5:2 G5:2 E5:4"},
            {'r', "A5:2 B5:2 C6:2 D6:2 E6:4 C6:4"},
            {'s', "B5:8 G5:4 E5:4"},
            {'t', "G5:2 E5:2 G5:2 C6:2 G5:2 C6:2 E6:4"},
            {'u', "F#5:2 D5:2 F#5:2 A5:2 F#5:2 A5:2 D6:4"},
            {'v', "D#6:4 B5:4 F#5:4 D#5:4"},
            {'w', "B4:2 D#5:2 F#5:2 A5:2 B5:4 -:4"},
        }),
        // Broken chords, one note per step
        make_track(Wave::Pulse, 0.15f, "eecd eecb  gdec gdcb  aeae cdbb", {
            {'e', "E4 B3 G4 B3 E4 B3 G4 B3 E4 B3 G4 B3 E4 B3 G4 B3"},
            {'c', "E4 C4 G4 C4 E4 C4 G4 C4 E4 C4 G4 C4 E4 C4 G4 C4"},
            {'d', "D4 A3 F#4 A3 D4 A3 F#4 A3 D4 A3 F#4 A3 D4 A3 F#4 A3"},
            {'b', "D#4 B3 F#4 B3 D#4 B3 F#4 B3 D#4 B3 F#4 B3 D#4 B3 F#4 B3"},
            {'g', "D4 B3 G4 B3 D4 B3 G4 B3 D4 B3 G4 B3 D4 B3 G4 B3"},
            {'a', "E4 C4 A4 C4 E4 C4 A4 C4 E4 C4 A4 C4 E4 C4 A4 C4"},
        }),
        make_track(Wave::Triangle, 0.46f, "eecd eecb  gdec gdcb  aeae cdbB", {
            {'e', "E2:2 E2:2 E3:2 E2:2 E2:2 E3:2 D3:2 B2:2"},
            {'c', "C3:2 C3:2 G2:2 C3:2 C3:2 G2:2 C3:2 E3:2"},
            {'d', "D3:2 D3:2 A2:2 D3:2 D3:2 A2:2 D3:2 F#3:2"},
            {'b', "B2:2 B2:2 F#2:2 B2:2 B2:2 F#2:2 B2:2 D#3:2"},
            {'g', "G2:2 G2:2 D3:2 G2:2 G2:2 D3:2 G2:2 B2:2"},
            {'a', "A2:2 A2:2 E3:2 A2:2 A2:2 E3:2 A2:2 C3:2"},
            {'B', "B2:2 B2:2 F#2:2 B2:2 A2:2 F#2:2 B2:4"},
        }),
        make_track(Wave::Noise, 0.36f, "xxxx xxxy  xxxx xxxy  zzzz xxxy", {
            {'x', "C2:2 C7:1 C7:1 C5:2 C7:2 C2:1 C2:1 C7:2 C5:2 C7:2"},
            {'y', "C2:2 C7:2 C5:2 C2:2 C5:1 C5:1 C5:2 C5:1 C5:1 C5:2"},
            {'z', "C2:4 C7:2 C7:2 C5:4 C7:2 C7:2"},
        }),
    }};
}

// Maze, cave. D minor with the leading tone C#, 100 beats per minute, much silence.
// Dm Dm Bb A | Dm Gm A A | Gm Dm Eb A | Dm Bb A Dm
Music make_mystery() {
    return {"mystery", 100.0f, true, {
        make_track(Wave::Sine, 0.36f, "abcd efgh ijkl mnop", {
            {'a', "A4:6 Bb4:2 A4:4 F4:4"},
            {'b', "D5:10 -:6"},
            {'c', "F5:6 E5:2 D5:4 Bb4:4"},
            {'d', "C#5:10 -:6"},
            {'e', "A4:6 Bb4:2 A4:4 D5:4"},
            {'f', "Bb4:6 C5:2 D5:4 G5:4"},
            {'g', "E5:6 F5:2 E5:4 C#5:4"},
            {'h', "A4:10 -:6"},
            {'i', "G5:6 F5:2 D5:4 Bb4:4"},
            {'j', "F5:6 E5:2 D5:4 A4:4"},
            {'k', "Eb5:6 D5:2 Bb4:4 G4:4"},
            {'l', "A4:4 C#5:4 E5:8"},
            {'m', "F5:6 E5:2 D5:4 F5:4"},
            {'n', "D5:6 C5:2 Bb4:4 D5:4"},
            {'o', "C#5:6 D5:2 E5:4 C#5:4"},
            {'p', "D5:8 -:8"},
        }),
        // Water that drips in the distance; the last drops of a bar answer the melody
        make_track(Wave::Pulse, 0.11f, "dDbA dgaA gdea dbaD", {
            {'d', "D4:2 -:2 A4:2 -:2 F4:2 -:2 A4:2 -:2"},
            {'D', "D4:2 -:2 A4:2 -:2 F4:2 D5:2 A5:2 F5:2"},
            {'b', "D4:2 -:2 Bb4:2 -:2 F4:2 -:2 Bb4:2 -:2"},
            {'a', "C#4:2 -:2 A4:2 -:2 E4:2 -:2 A4:2 -:2"},
            {'A', "C#4:2 -:2 A4:2 -:2 E4:2 C#5:2 A5:2 E5:2"},
            {'g', "D4:2 -:2 Bb4:2 -:2 G4:2 -:2 Bb4:2 -:2"},
            {'e', "Eb4:2 -:2 Bb4:2 -:2 G4:2 -:2 Bb4:2 -:2"},
        }),
        make_track(Wave::Triangle, 0.40f, "ddba dgaA gdea dbad", {
            {'d', "D3:12 A2:4"},
            {'b', "Bb2:12 F2:4"},
            {'a', "A2:12 E2:4"},
            {'A', "A2:8 G2:4 E2:4"},
            {'g', "G2:12 D3:4"},
            {'e', "Eb3:12 Bb2:4"},
        }),
        make_track(Wave::Noise, 0.20f, "xyxz xyxz xyxz xyxz", {
            {'x', "C2:4 -:8 C2:2 -:2"},
            {'y', "C2:4 -:6 C7:2 -:2 C7:2"},
            {'z', "C2:4 -:4 C6:1 -:1 C6:1 -:1 C6:2 -:2"},
        }),
    }};
}

// Tense. C minor with much half-tone friction, 160 beats per minute, A B C.
// Cm Cm Ab G | Cm Cm Fm G   Fm Cm Db G | Ab Bb G G   Cm Db Cm Db | Ab Bb G G
Music make_boss() {
    return {"boss", 160.0f, true, {
        make_track(Wave::Saw, 0.36f, "abcd aefg  hijk lmno  pqrs tuvw", {
            {'a', "C5:3 C5:1 Eb5:2 C5:2 F#5:2 G5:6"},
            {'b', "Eb5:3 D5:1 C5:2 G4:2 C5:8"},
            {'c', "Ab5:3 G5:1 Eb5:2 C5:2 Eb5:4 Ab4:4"},
            {'d', "B4:4 D5:4 G5:4 F5:4"},
            {'e', "Eb5:3 F5:1 G5:2 C6:2 Bb5:4 G5:4"},
            {'f', "Ab5:3 G5:1 F5:2 C5:2 F5:4 Ab5:4"},
            {'g', "G5:4 B5:4 D6:4 B5:2 G5:2"},
            {'h', "C6:6 Ab5:2 F5:4 C5:4"},
            {'i', "G5:6 Eb5:2 C5:4 G4:4"},
            {'j', "F5:6 Ab5:2 Db6:4 Ab5:4"},
            {'k', "B5:6 G5:2 D5:4 B4:4"},
            {'l', "C5:4 Eb5:4 Ab5:6 G5:2"},
            {'m', "D5:4 F5:4 Bb5:6 Ab5:2"},
            {'n', "G5:3 G5:1 F5:2 D5:2 G5:3 G5:1 B5:4"},
            {'o', "D6:2 B5:2 G5:2 D5:2 B4:4 -:4"},
            {'p', "C5:1 -:1 C5:1 -:1 G4:2 C5:2 Eb5:2 C5:2 G5:4"},
            {'q', "Db5:1 -:1 Db5:1 -:1 Ab4:2 Db5:2 F5:2 Db5:2 Ab5:4"},
            {'r', "Eb5:1 -:1 Eb5:1 -:1 C5:2 Eb5:2 G5:2 Eb5:2 C6:4"},
            {'s', "F5:1 -:1 F5:1 -:1 Db5:2 F5:2 Ab5:2 F5:2 Db6:4"},
            {'t', "C6:6 Bb5:2 Ab5:4 Eb5:4"},
            {'u', "D6:6 C6:2 Bb5:4 F5:4"},
            {'v', "B5:4 G5:4 D5:4 F5:4"},
            {'w', "G5:2 F5:2 D5:2 B4:2 G4:4 -:4"},
        }),
        make_track(Wave::Pulse, 0.18f, "ccag ccfg  fcdg abgg  cdcd abgg", {
            {'c', "C4 G3 Eb4 G3 C4 G3 Eb4 G3 C4 G3 Eb4 G3 C4 G3 Eb4 G3"},
            {'a', "C4 Ab3 Eb4 Ab3 C4 Ab3 Eb4 Ab3 C4 Ab3 Eb4 Ab3 C4 Ab3 Eb4 Ab3"},
            {'g', "B3 G3 D4 G3 B3 G3 D4 G3 B3 G3 D4 G3 B3 G3 F4 G3"},
            {'f', "C4 Ab3 F4 Ab3 C4 Ab3 F4 Ab3 C4 Ab3 F4 Ab3 C4 Ab3 F4 Ab3"},
            {'d', "Db4 Ab3 F4 Ab3 Db4 Ab3 F4 Ab3 Db4 Ab3 F4 Ab3 Db4 Ab3 F4 Ab3"},
            {'b', "D4 Bb3 F4 Bb3 D4 Bb3 F4 Bb3 D4 Bb3 F4 Bb3 D4 Bb3 F4 Bb3"},
        }),
        make_track(Wave::Square, 0.29f, "ccag ccfg  fcdg abgG  cdcd abgG", {
            {'c', "C2:2 C2:2 C3:2 C2:2 Eb2:2 C2:2 G2:2 Eb2:2"},
            {'a', "Ab2:2 Ab2:2 Ab3:2 Ab2:2 C3:2 Ab2:2 Eb3:2 C3:2"},
            {'g', "G2:2 G2:2 G3:2 G2:2 B2:2 G2:2 D3:2 B2:2"},
            {'f', "F2:2 F2:2 F3:2 F2:2 Ab2:2 F2:2 C3:2 Ab2:2"},
            {'d', "Db3:2 Db3:2 Ab2:2 Db3:2 F3:2 Db3:2 Ab2:2 F2:2"},
            {'b', "Bb2:2 Bb2:2 Bb3:2 Bb2:2 D3:2 Bb2:2 F3:2 D3:2"},
            {'G', "G2:2 G2:2 G2:2 G2:2 G2:2 F2:2 Eb2:2 D2:2"},
        }),
        make_track(Wave::Noise, 0.46f, "xxxx xxxy  xxxx xxxy  zzzz xxxy", {
            {'x', "C2:2 C7:2 C5:2 C2:2 C2:2 C7:2 C5:2 C7:2"},
            {'y', "C2:2 C2:2 C5:2 C2:2 C5:1 C5:1 C5:1 C5:1 C5:2 C5:2"},
            {'z', "C2:2 C2:2 C7:2 C2:2 C5:2 C2:2 C7:2 C5:2"},
        }),
    }};
}

}  // namespace

std::span<const Sound> builtin_sounds() {
    static const std::vector<Sound> sounds = make_sounds();
    return sounds;
}

std::span<const Music> builtin_music() {
    static const std::vector<Music> music = [] {
        std::vector<Music> all;
        all.push_back(make_adventure());
        all.push_back(make_calm());
        all.push_back(make_action());
        all.push_back(make_mystery());
        all.push_back(make_boss());
        return all;
    }();
    return music;
}

}  // namespace geai::audio
