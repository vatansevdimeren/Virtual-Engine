#include "geai/audio.hpp"

#include <utility>

namespace geai::audio {

namespace {

constexpr u32 kMaxSteps = 64u;

bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

// The start of a word for an error message, without cutting a UTF-8 character in half.
std::string quoted(std::string_view word) {
    constexpr usize kLongest = 16u;
    if (word.size() <= kLongest) {
        return "\"" + std::string(word) + "\"";
    }
    usize size = kLongest;
    while (size > 0u && (static_cast<u8>(word[size]) & 0xC0u) == 0x80u) {
        --size;
    }
    return "\"" + std::string(word.substr(0u, size)) + "...\"";
}

// Returns what is wrong, or nullptr. at is then the offset of the first bad character of the word.
const char* parse_word(std::string_view word, Note& note, usize& at) noexcept {
    at = 0u;
    if (word[0] == '-') {
        note.rest = true;
        at = 1u;
    } else {
        constexpr int kSemitones[7] = {9, 11, 0, 2, 4, 5, 7};  // A to G
        if (word[0] >= 'a' && word[0] <= 'g') {
            return "note names are capital letters";
        }
        if (word[0] < 'A' || word[0] > 'G') {
            return "expected a note from A to G, or - for a rest";
        }
        int semitone = kSemitones[word[0] - 'A'];
        at = 1u;
        if (at < word.size() && (word[at] == '#' || word[at] == 'b')) {
            semitone += word[at] == '#' ? 1 : -1;
            ++at;
        }
        if (at >= word.size() || word[at] < '0' || word[at] > '8') {
            return "expected an octave from 0 to 8";
        }
        note.pitch = static_cast<f32>(12 * (word[at] - '0' + 1) + semitone);
        ++at;
    }
    if (at == word.size()) {
        return nullptr;
    }
    if (word[at] != ':') {
        return "expected a space or : here";
    }
    ++at;
    const usize number = at;
    u32 steps = 0u;
    while (at < word.size() && is_digit(word[at]) && steps <= kMaxSteps) {
        steps = steps * 10u + static_cast<u32>(word[at] - '0');
        ++at;
    }
    if (at == number || steps < 1u || steps > kMaxSteps) {
        at = number;
        return "the length must be 1 to 64 steps";
    }
    if (at != word.size()) {
        return "expected a space after the length";
    }
    note.steps = steps;
    return nullptr;
}

}  // namespace

bool parse_notes(std::string_view text, std::vector<Note>& out, std::string& error) {
    std::vector<Note> notes;
    usize i = 0u;
    for (;;) {
        while (i < text.size() && is_space(text[i])) {
            ++i;
        }
        if (i == text.size()) {
            break;
        }
        usize end = i;
        while (end < text.size() && !is_space(text[end])) {
            ++end;
        }
        const std::string_view word = text.substr(i, end - i);
        if (notes.size() == kMaxNotes) {
            error = "character " + std::to_string(i + 1u) + ": more than " + std::to_string(kMaxNotes) + " notes";
            return false;
        }
        Note note;
        usize at = 0u;
        if (const char* problem = parse_word(word, note, at)) {
            error = "character " + std::to_string(i + at + 1u) + ", in " + quoted(word) + ": " + problem;
            return false;
        }
        notes.push_back(note);
        i = end;
    }
    if (notes.empty()) {
        error = "character 1: there are no notes";
        return false;
    }
    out = std::move(notes);
    error.clear();
    return true;
}

}  // namespace geai::audio
