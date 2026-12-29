#include "geai/studio.hpp"

#include "geai/audio_output.hpp"
#include "geai/image.hpp"
#include "geai/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>

namespace geai::studio {

namespace {

using observer::Color;
using observer::SoftwareRenderer;
using platform::Key;
using Update = ai::LiveSession::Update;

constexpr u32 kFps = 60u;
constexpr i32 kW = static_cast<i32>(PlayScreen::kWidth);
constexpr i32 kH = static_cast<i32>(PlayScreen::kHeight);
constexpr Color kWhite{255, 255, 255};
constexpr const char* kKeysHint = "Tab: edit with AI   F4: level editor   F1: help";
constexpr Color kGray{185, 190, 205};
constexpr Color kAccent{120, 200, 255};
constexpr Color kErrorColor{255, 140, 125};

void append_utf8(std::string& s, u32 cp) {
    if (cp < 0x80u) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool is_continuation(char c) noexcept {
    return (static_cast<u8>(c) & 0xC0u) == 0x80u;
}

// The part of text that fits on one line, broken at a space if possible.
std::string_view first_line(std::string_view text, i32 max_width) noexcept {
    usize end = 0u;
    i32 characters = 0;
    while (end < text.size() && (characters + 1) * SoftwareRenderer::kGlyphAdvance <= max_width) {
        do {
            ++end;
        } while (end < text.size() && is_continuation(text[end]));
        ++characters;
    }
    if (end < text.size()) {
        const usize space = text.substr(0, end).rfind(' ');
        end = space != std::string_view::npos && space > 0u ? space + 1u : end;
    }
    return text.substr(0, std::max<usize>(end, 1u));
}

// Splits text into lines that fit. If there are more than kMaxLines, the first ones are given or, for
// a text that is being typed, the last ones. Returns how many there are.
constexpr usize kMaxLines = 5u;
usize wrap(std::string_view text, i32 max_width, bool keep_last, std::string_view (&lines)[kMaxLines]) noexcept {
    usize count = 0u;
    while (!text.empty() && (keep_last || count < kMaxLines)) {
        if (count == kMaxLines) {
            std::move(std::begin(lines) + 1, std::end(lines), std::begin(lines));
            --count;
        }
        lines[count] = first_line(text, max_width);
        text.remove_prefix(lines[count++].size());
    }
    return count;
}

// ----------------------------------------------------------------------------
// The keys that do something in this game
// ----------------------------------------------------------------------------

struct HelpRow {
    std::string_view keys;
    std::string_view what;
};

constexpr usize kMaxHelp = 18u;

struct Help {
    HelpRow rows[kMaxHelp]{};
    usize count = 0u;
    void add(std::string_view keys, std::string_view what) noexcept {
        if (count < kMaxHelp) {
            rows[count++] = {keys, what};
        }
    }
};

void add_controls(Help& help, const game::Blueprint& bp, u32 player) noexcept {
    using game::ControllerType;
    u32 buttons = 0u;                 // Of the rules, for both players
    bool moves = false;
    bool jumps = false;
    bool fires = false;
    bool mouse = false;
    bool drives = false;
    for (const game::Prefab& p : bp.prefabs) {
        const game::Controller& c = p.controller;
        if (c.type == ControllerType::None || c.player != player) {
            continue;
        }
        mouse = mouse || c.follow_mouse;
        moves = moves || !c.follow_mouse;
        jumps = jumps || (c.type == ControllerType::Platformer && c.max_jumps > 0u);
        drives = drives || c.type == ControllerType::Vehicle;
        fires = fires || p.weapon.projectile != game::kNone;
        buttons |= c.dash_speed > 0.0f ? c.dash_button : 0u;
    }
    const auto add_conditions = [&](const std::vector<game::Condition>& conditions) {
        for (const game::Condition& c : conditions) {
            buttons |= c.type == game::ConditionType::Pressed || c.type == game::ConditionType::Held ? c.button : 0u;
        }
    };
    bool clicks = false;
    for (const game::Rule& r : bp.rules) {
        buttons |= r.event == game::EventType::Key ? r.button : 0u;
        clicks = clicks || r.event == game::EventType::Click;
        add_conditions(r.conditions);
    }
    const bool action = (buttons & game::BUTTON_ACTION) != 0u;
    fires = fires || (buttons & game::BUTTON_FIRE) != 0u;
    jumps = jumps || (buttons & game::BUTTON_JUMP) != 0u;
    if (bp.two_players) {
        const bool second = player != 0u;
        help.add(second           ? "Player 2: Arrows"
                 : mouse && moves ? "Player 1: WASD / Mouse"
                 : mouse          ? "Player 1: Mouse"
                                  : "Player 1: WASD",
                 drives ? "drive" : "move");
        if (jumps) {
            help.add(second ? "Up" : "Space / W", "jump");
        }
        if (fires) {
            help.add(second ? "Right Ctrl" : "F / LMB", "fire");
        }
        if (action) {
            help.add(second ? "Enter" : "E", "action");
        }
        if (!second && clicks) {
            help.add("LMB", "select");
        }
        return;
    }
    if (mouse) {
        help.add("Mouse", "move");
    }
    if (moves) {
        help.add("Arrows / WASD", drives ? "drive" : "move");
    }
    if (jumps) {
        help.add("Space / Up", "jump");
    }
    if (fires) {
        help.add("X / J / Ctrl / LMB", "fire");
    }
    if (action) {
        help.add("E / C / Enter", "action");
    }
    if (clicks) {
        help.add("LMB", "select");
    }
}

i32 draw_rows(SoftwareRenderer& canvas, i32 y, const Help& help) noexcept {
    for (usize i = 0; i < help.count; ++i) {
        const HelpRow& row = help.rows[i];
        canvas.draw_text(kW / 2 - 8 - SoftwareRenderer::text_width(row.keys, 1), y, 1, row.keys, kAccent);
        canvas.draw_text(kW / 2 + 8, y, 1, row.what, kWhite);
        y += SoftwareRenderer::kGlyphHeight + 6;
    }
    return y;
}

}  // namespace

PlayScreen::PlayScreen(ai::LiveSession& session, std::string path, Options options)
    : session_(session), path_(std::move(path)), options_(options), title_(options.title_screen) {
    mixer_.set_volume(static_cast<f32>(volume_) / static_cast<f32>(kVolumeSteps));
    load_values();
    load_progress();
    game_replaced(true);
    if (!options_.player_only) {
        show(title_ ? "Tab: edit with AI   F4: level editor" : kKeysHint);  // F1 is for the running game
    }
}

// The game is another one now. everything: what is seen and heard of the old one has to go.
void PlayScreen::game_replaced(bool everything) {
    const game::GameRuntime& game = session_.game();
    mixer_.load(game.blueprint().sounds, game.blueprint().music);
    if (everything) {
        mixer_.set_music(audio::Mixer::kNoMusic);
        effects_.clear();
    }
    mixer_.set_music(game.music());
    ended_frames_ = 0u;
}

void PlayScreen::start_game() {
    title_ = false;
    if (!options_.player_only) {
        show(kKeysHint);
    }
    wait_for_release_ = true;
}

void PlayScreen::restart() {
    store_values();
    session_.game().restart(true);
    brought_ = false;
    game_replaced(true);
    paused_ = false;
    title_ = false;
}

// After the end. Who lost a game with "continue" only has to repeat the last level.
void PlayScreen::play_again() {
    const bool lost = session_.game().status() == game::Status::Lost;
    restart();
    if (lost) {
        load_progress();
        game_replaced(true);
    }
}

// ----------------------------------------------------------------------------
// Values that the game remembers, such as a high score: {"best": 120}
// ----------------------------------------------------------------------------

void PlayScreen::load_values() {
    game::GameRuntime& game = session_.game();
    const game::Blueprint& bp = game.blueprint();
    std::string text;
    json::Value values;
    json::ParseError error;
    if (bp.saved_vars == 0u || path_.empty() || !read_text_file(beside(path_, "", ".save.json"), text) ||
        !json::parse(text, values, error)) {
        return;
    }
    for (u32 v = 0; v < bp.var_names.size(); ++v) {
        const json::Value* value = values.find(bp.var_names[v]);
        if ((bp.saved_vars >> v & 1u) != 0u && value != nullptr && value->is_number() &&
            std::abs(value->as_number()) <= 2147483647.0) {
            game.set_variable(v, static_cast<i32>(value->as_number()));
        }
    }
}

// With "continue": the level that was reached, with lives and variables as they were at its start.
constexpr const char* kProgress = "#continue";  // Not a possible name of a variable

void PlayScreen::load_progress() {
    game::GameRuntime& game = session_.game();
    const game::Blueprint& bp = game.blueprint();
    std::string text;
    json::Value all;
    json::ParseError error;
    if (!bp.continues || path_.empty() || !read_text_file(beside(path_, "", ".save.json"), text) || !json::parse(text, all, error)) {
        return;
    }
    const json::Value* progress = all.find(kProgress);
    if (progress == nullptr || !progress->is_object()) {
        return;
    }
    const auto number = [](const json::Value* v, f64 otherwise) {
        return v != nullptr && v->is_number() && std::abs(v->as_number()) <= 2147483647.0 ? v->as_number() : otherwise;
    };
    const f64 level = number(progress->find("level"), 0.0);
    if (level < 1.0 || level > static_cast<f64>(bp.levels.size())) {
        return;
    }
    std::vector<i32> vars;
    const json::Value* values = progress->find("values");
    for (u32 v = 0; v < bp.var_names.size(); ++v) {
        const f64 now = static_cast<f64>(game.variable(v));
        const bool saved = (bp.saved_vars >> v & 1u) != 0u;  // Those have their own place in the file
        vars.push_back(static_cast<i32>(saved || values == nullptr ? now : number(values->find(bp.var_names[v]), now)));
    }
    (void)game.resume(static_cast<u32>(level) - 1u, static_cast<i32>(number(progress->find("lives"), static_cast<f64>(bp.lives))), vars);
    stored_level_ = game.level();
    brought_ = true;
}

void PlayScreen::store_progress(json::Value& values) const {
    const game::GameRuntime& game = session_.game();
    const game::Blueprint& bp = game.blueprint();
    if (!bp.continues) {
        return;
    }
    // The first level counts too if something was brought back to it, say to a village.
    // Not if only the blueprint has got other starting values since then.
    bool same = true;
    for (u32 v = 0; v < bp.var_names.size(); ++v) {
        const bool saved = (bp.saved_vars >> v & 1u) != 0u;
        same = same && (saved || game.level_start_variable(v) == bp.var_values[v]);
    }
    const bool at_beginning = game.level() == 0u && (!brought_ || same);
    if (at_beginning || game.status() == game::Status::Won) {
        (void)values.erase(kProgress);
        return;
    }
    json::Value vars = json::Value::make_object();
    for (u32 v = 0; v < bp.var_names.size(); ++v) {
        vars.set(bp.var_names[v], json::Value::make_number(static_cast<f64>(game.level_start_variable(v))));
    }
    json::Value progress = json::Value::make_object();
    progress.set("level", json::Value::make_number(static_cast<f64>(game.level() + 1u)));
    progress.set("lives", json::Value::make_number(static_cast<f64>(game.status() == game::Status::Lost ? bp.lives : game.lives())));
    progress.set("values", std::move(vars));
    values.set(kProgress, std::move(progress));
}

std::vector<std::pair<std::string, i32>> PlayScreen::saved_values() const {
    const game::GameRuntime& game = session_.game();
    const game::Blueprint& bp = game.blueprint();
    std::vector<std::pair<std::string, i32>> out;
    for (u32 v = 0; v < bp.var_names.size(); ++v) {
        if ((bp.saved_vars >> v & 1u) != 0u) {
            out.emplace_back(bp.var_names[v], game.variable(v));
        }
    }
    return out;
}

void PlayScreen::set_saved_values(const std::vector<std::pair<std::string, i32>>& values) {
    game::GameRuntime& game = session_.game();
    const game::Blueprint& bp = game.blueprint();
    for (const auto& [name, value] : values) {
        for (u32 v = 0; v < bp.var_names.size(); ++v) {
            if ((bp.saved_vars >> v & 1u) != 0u && bp.var_names[v] == name) {
                game.set_variable(v, value);
            }
        }
    }
}

void PlayScreen::store_values() {
    if ((session_.game().blueprint().saved_vars == 0u && !session_.game().blueprint().continues) || path_.empty()) {
        return;
    }
    // What this version of the game does not know stays: the changes may still be dropped.
    const std::string file = beside(path_, "", ".save.json");
    std::string old;
    json::Value values;
    json::ParseError error;
    if (!read_text_file(file, old) || !json::parse(old, values, error) || !values.is_object()) {
        values = json::Value::make_object();
    }
    for (const auto& [name, value] : saved_values()) {
        values.set(name, json::Value::make_number(static_cast<f64>(value)));
    }
    store_progress(values);
    const std::string text = json::dump(values, 2) + "\n";
    // Not being able to is no reason to disturb the player.
    if (text != old) {
        (void)write_text_file(file, text);
    }
}

std::string PlayScreen::rescue() {
    if (!unsaved_) {
        return {};
    }
    const std::string text = json::dump(session_.document(), 2) + "\n";
    for (const std::string& near : {path_, join_path(temporary_folder(), "game.json")}) {
        for (u32 n = 0; n < 5u; ++n) {
            const std::string target = free_path(beside(near, "_rescue", ".json"));
            const WriteResult written = write_new_text_file(target, text);
            if (written == WriteResult::Ok) {
                unsaved_ = false;
                return target;
            }
            if (written == WriteResult::Failed) {
                break;
            }
        }
    }
    return {};
}

void PlayScreen::show(std::string text, bool is_error) {
    notice_ = std::move(text);
    notice_is_error_ = is_error;
    notice_frames_ = (4u + static_cast<u32>(notice_.size()) / 20u) * kFps;
}

bool PlayScreen::save() {
    if (path_.empty() || !write_text_file(path_, json::dump(session_.document(), 2) + "\n")) {
        show("Could not save: " + path_, true);
        return false;
    }
    unsaved_ = false;
    show("Saved: " + path_);
    return true;
}

bool PlayScreen::save_as(std::string path) {
    path_ = std::move(path);
    return save();
}

void PlayScreen::change_volume(i32 steps) {
    muted_ = steps == 0 ? !muted_ : false;
    volume_ = std::clamp(volume_ + steps, 0, kVolumeSteps);
    mixer_.set_volume(muted_ ? 0.0f : static_cast<f32>(volume_) / static_cast<f32>(kVolumeSteps));
    show(muted_ ? std::string("Sound muted (M: unmute)") : "Volume: " + std::to_string(volume_ * 100 / kVolumeSteps) + "%");
}

void PlayScreen::take_picture() {
    SoftwareRenderer canvas;
    const std::string path = free_path(beside(path_, "_shot", ".png"));
    const bool drawn = editor_.is_open() ? editor_.draw(canvas, kWidth, kHeight)
                                         : game::draw_game(canvas, session_.game(), kWidth, kHeight, &effects_);
    if (drawn && observer::write_png(path.c_str(), canvas.data(), canvas.width(), canvas.height())) {
        show("Screenshot saved: " + path);
    } else {
        show("Could not save screenshot: " + path, true);
    }
}

void PlayScreen::open_prompt() {
    if (!session_.has_model()) {
        show("AI is not connected; see: geai_studio help", true);
    } else if (session_.is_busy()) {
        show("Previous change is still running (Esc: cancel)");
    } else {
        typing_ = true;
        paused_ = false;
        title_ = false;
    }
}

void PlayScreen::open_editor() {
    if (session_.is_busy()) {
        show("Wait for the current change or press Esc to cancel", true);
    } else if (editor_.open(session_.document(), session_.game().level())) {
        paused_ = false;
        title_ = false;
        notice_frames_ = 0u;
    } else {
        show("Could not open level editor", true);
    }
}

// What was changed in the editor becomes the game; F9 undoes all of it.
void PlayScreen::close_editor() {
    if (!editor_.is_open()) {
        return;
    }
    wait_for_release_ = true;
    if (editor_.is_changed()) {
        store_values();
        game::Diagnostics diagnostics;
        if (session_.replace(editor_.document(), editor_.level(), diagnostics)) {
            brought_before_.push_back(brought_);
            unsaved_ = true;
            game_replaced(true);
            show("Level updated  (F9: undo, F2: save)");
        } else {
            show("Could not apply change, game unchanged", true);
        }
    }
    editor_.close();
}

void PlayScreen::finish() {
    close_editor();
    store_values();
}

void PlayScreen::submit_prompt() {
    const usize first = prompt_.find_first_not_of(' ');
    typing_ = false;
    wait_for_release_ = true;
    if (first == std::string::npos) {
        prompt_.clear();
        return;
    }
    if (session_.request_change(prompt_)) {
        sent_ = std::move(prompt_);
        prompt_.clear();
        busy_frames_ = 0u;
        notice_frames_ = 0u;
    } else {
        show("Cannot edit right now", true);
    }
}

void PlayScreen::type(u32 codepoint) {
    if (codepoint == '\n' || codepoint == '\r' || codepoint == '\t') {
        codepoint = ' ';
    }
    const bool printable = codepoint >= 0x20u && codepoint != 0x7Fu && codepoint <= 0x10FFFFu &&
                           !(codepoint >= 0xD800u && codepoint <= 0xDFFFu) && !(codepoint >= 0x80u && codepoint < 0xA0u);
    if (printable && prompt_.size() + 4u <= kMaxPrompt) {
        append_utf8(prompt_, codepoint);
    }
}

void PlayScreen::handle(const platform::WindowEvent& event, const std::function<std::string()>& clipboard) {
    if (editor_.is_open()) {
        switch (event.key) {
            case Key::F4:
            case Key::Escape:
                if (!event.repeat) {
                    close_editor();
                }
                return;
            case Key::F2:
                if (!event.repeat) {
                    close_editor();
                    (void)save();
                }
                return;
            case Key::F12:
                if (!event.repeat) {
                    take_picture();
                }
                return;
            default: editor_.handle(event); return;
        }
    }
    if (event.key == Key::FocusLost) {
        // Nobody can steer now. The keys that were held down are already released.
        paused_ = paused_ || (!typing_ && !title_ && session_.game().status() == game::Status::Playing);
        return;
    }
    if (event.repeat && event.key != Key::None && event.key != Key::Backspace) {
        return;  // Holding a key down must not switch something on and off
    }
    if (typing_) {
        switch (event.key) {
            case Key::Enter: submit_prompt(); return;
            case Key::Escape:
            case Key::Tab:  // The text stays for the next time
                typing_ = false;
                wait_for_release_ = true;
                return;
            case Key::Backspace:
                do {
                    if (prompt_.empty()) {
                        break;
                    }
                    const bool more = is_continuation(prompt_.back());
                    prompt_.pop_back();
                    if (!more) {
                        break;
                    }
                } while (true);
                return;
            case Key::Paste: {
                const std::string text = clipboard ? clipboard() : std::string();
                usize i = 0u;
                while (i < text.size()) {
                    const u8 b0 = static_cast<u8>(text[i]);
                    u32 cp = 0u;
                    usize len = 0u;
                    if (b0 < 0x80u) {
                        cp = b0;
                        len = 1u;
                    } else if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1u < text.size()) {
                        const u8 b1 = static_cast<u8>(text[i + 1u]);
                        if ((b1 & 0xC0u) == 0x80u) {
                            cp = (static_cast<u32>(b0 & 0x1Fu) << 6u) | static_cast<u32>(b1 & 0x3Fu);
                            len = 2u;
                        }
                    } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2u < text.size()) {
                        const u8 b1 = static_cast<u8>(text[i + 1u]);
                        const u8 b2 = static_cast<u8>(text[i + 2u]);
                        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                            cp = (static_cast<u32>(b0 & 0x0Fu) << 12u) |
                                 (static_cast<u32>(b1 & 0x3Fu) << 6u) |
                                 static_cast<u32>(b2 & 0x3Fu);
                            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                                len = 3u;
                            }
                        }
                    } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3u < text.size()) {
                        const u8 b1 = static_cast<u8>(text[i + 1u]);
                        const u8 b2 = static_cast<u8>(text[i + 2u]);
                        const u8 b3 = static_cast<u8>(text[i + 3u]);
                        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                            cp = (static_cast<u32>(b0 & 0x07u) << 18u) |
                                 (static_cast<u32>(b1 & 0x3Fu) << 12u) |
                                 (static_cast<u32>(b2 & 0x3Fu) << 6u) |
                                 static_cast<u32>(b3 & 0x3Fu);
                            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                                len = 4u;
                            }
                        }
                    }
                    if (len == 0u) {
                        ++i;
                        continue;
                    }
                    type(cp);
                    i += len;
                }
                return;
            }
            default:
                if (event.codepoint != 0u && !event.ctrl) {
                    type(event.codepoint);
                }
                return;
        }
    }
    if (title_ && (event.key == Key::Enter || event.codepoint == ' ')) {
        start_game();
        return;
    }
    if (event.key != Key::None) {
        handle_command(event.key);
        return;
    }
    if (event.repeat) {
        return;
    }
    switch (event.codepoint) {
        case 'r':
        case 'R':
            if (session_.game().status() != game::Status::Playing) {
                play_again();
            }
            return;
        case 'm':
        case 'M': change_volume(0); return;
        case '+': change_volume(1); return;
        case '-': change_volume(-1); return;
        default: return;
    }
}

void PlayScreen::handle_command(Key key) {
    switch (key) {
        case Key::F1: paused_ = !paused_ && !title_; return;
        case Key::Escape:
            if (paused_) {
                paused_ = false;
                wait_for_release_ = true;
            } else if (session_.is_busy()) {
                session_.cancel_change();
            } else {
                paused_ = !title_;
            }
            return;
        case Key::F5: restart(); return;
        case Key::F12: take_picture(); return;
        default: break;
    }
    if (options_.player_only) {
        return;
    }
    switch (key) {
        case Key::Tab: open_prompt(); return;
        case Key::F2: (void)save(); return;
        case Key::F3: debug_ = !debug_; return;
        case Key::F4: open_editor(); return;
        case Key::F9:
            if (session_.is_busy()) {
                show("Wait for the current change or press Esc to cancel", true);
            } else {
                // A record is not undone, not even if the file with the values cannot be written.
                store_values();
                const std::vector<std::pair<std::string, i32>> kept = saved_values();
                if (session_.undo()) {
                    if (!brought_before_.empty()) {
                        brought_ = brought_before_.back();
                        brought_before_.pop_back();
                    }
                    load_values();
                    set_saved_values(kept);
                    game_replaced(true);
                    unsaved_ = true;
                    show("Undid last change");
                } else {
                    show("Nothing to undo");
                }
            }
            return;
        default: return;
    }
}

void PlayScreen::apply(Update update) {
    std::string& text = update.message;
    switch (update.kind) {
        case Update::Kind::Applied:
            brought_before_.push_back(brought_);
            unsaved_ = true;
            game_replaced(update.level_restarted);
            show((text.empty() ? std::string("Change applied") : std::move(text)) +
                 (update.level_restarted ? "  Level restarted." : "") + "  (F9: undo, F2: save)");
            break;
        case Update::Kind::Unchanged:
            show(text.empty() ? std::string("No change needed") : std::move(text));
            break;
        case Update::Kind::Failed:
        case Update::Kind::Cancelled:
            // The wish comes back, ready to be sent again.
            if (prompt_.empty()) {
                prompt_ = std::move(sent_);
            }
            if (update.kind == Update::Kind::Failed) {
                show("Failed, game unchanged: " + describe_failure(update.status, text) + "  (Tab: retry)", true);
            } else {
                show("Cancelled, game unchanged");
            }
            break;
        case Update::Kind::None: return;
    }
    sent_.clear();
}

// What the last tick wants to be heard. A sound with a place comes from its side of the picture.
void PlayScreen::play_effects() {
    const game::GameRuntime& game = session_.game();
    effects_.update(game);
    for (const game::Effect& effect : game.effects()) {
        if (effect.type != game::EffectType::Sound) {
            continue;
        }
        f32 pan = 0.0f;
        if (effect.has_place) {
            const AABB view = game.view();
            const f32 width = std::max(view.max.x - view.min.x, 1.0f);
            pan = std::clamp((effect.at.x - (view.min.x + view.max.x) * 0.5f) / width * 1.2f, -0.8f, 0.8f);
        }
        mixer_.play(effect.index, effect.amount, pan);
    }
    mixer_.set_music(game.music());
}

void PlayScreen::update(u32 ticks, game::InputFrame input) {
    ++frame_;
    notice_frames_ -= notice_frames_ > 0u && !paused_ ? 1u : 0u;  // Who pauses may be looking elsewhere
    busy_frames_ += session_.is_busy() ? 1u : 0u;
    apply(session_.poll());

    if (editor_.is_open()) {
        mixer_.set_paused(true);
        editor_.update({input.mouse.x, input.mouse.y, (input.buttons & game::BUTTON_MOUSE) != 0u,
                        static_cast<u32>(input.buttons | input.buttons2)}, kWidth, kHeight);
        return;
    }

    constexpr u32 kGo = game::BUTTON_JUMP | game::BUTTON_FIRE | game::BUTTON_ACTION;
    const u32 pressed = (input.buttons | input.buttons2) & kGo;
    game::GameRuntime& game = session_.game();
    if (title_) {
        // Only a new press counts, not the key that opened the program.
        if (pressed != 0u && !wait_for_release_) {
            start_game();
        }
        wait_for_release_ = pressed != 0u;
        mixer_.set_paused(false);
        return;
    }
    mixer_.set_paused(typing_ || paused_);
    if (typing_ || paused_) {
        return;
    }
    if (wait_for_release_) {
        wait_for_release_ = (input.buttons | input.buttons2) != 0u;
        input.buttons = 0u;
        input.buttons2 = 0u;
    }
    if (game.status() != game::Status::Playing) {
        // Keys that were still being pressed when the game ended do not start it again.
        constexpr u32 kPauseFrames = kFps;
        if (ended_frames_ == 0u) {
            store_values();
        }
        if (++ended_frames_ > kPauseFrames && pressed != 0u && input.buttons + input.buttons2 != 0u) {
            play_again();
            wait_for_release_ = true;
            return;
        }
        if (ended_frames_ == kPauseFrames) {
            wait_for_release_ = true;
        }
    }
    input.mouse = game::compute_camera(game, kWidth, kHeight).to_world(input.mouse.x, input.mouse.y);
    i32 began[game::kMaxVars]{};
    for (u32 v = 0; v < game::kMaxVars; ++v) {
        began[v] = game.level_start_variable(v);
    }
    for (u32 i = 0; i < ticks; ++i) {
        (void)game.tick(input);
        play_effects();
    }
    for (u32 v = 0; v < game.blueprint().var_names.size(); ++v) {
        const bool saved = (game.blueprint().saved_vars >> v & 1u) != 0u;
        brought_ = brought_ || (!saved && game.level_start_variable(v) != began[v]);
    }
    if (game.blueprint().continues && game.level() != stored_level_) {
        stored_level_ = game.level();
        store_values();
    }
}

bool PlayScreen::draw(SoftwareRenderer& canvas) const {
    if (editor_.is_open() && editor_.draw(canvas, kWidth, kHeight)) {
        return true;
    }
    const bool menu = title_ || (paused_ && !typing_);
    if (!game::draw_game(canvas, session_.game(), kWidth, kHeight, &effects_, !menu)) {
        return false;
    }
    if (debug_) {
        game::draw_debug(canvas, session_.game(), kWidth, kHeight);
    }
    if (title_) {
        draw_title(canvas);
    }
    if (paused_ && !typing_) {
        canvas.darken_rect(0, 0, kW - 1, kH - 1, 40u);
        const i32 y = 24 + game::draw_text_block(canvas, kW / 2, 24, kW - 40, 3, "PAUSED", kWhite) + 8;
        draw_help(canvas, y);
    }
    constexpr i32 kLine = SoftwareRenderer::kGlyphHeight + 2;
    char buffer[160];

    if (session_.is_busy()) {
        const ai::DirectorProgress p = session_.progress();
        const char* what = p.stage == ai::DirectorProgress::Stage::Testing   ? "Testing updated game"
                           : p.stage == ai::DirectorProgress::Stage::Waiting ? (p.unreachable ? "Connection failed, retrying"
                                                                                              : "Service busy, retrying")
                                                                             : "AI working";
        const int n = std::snprintf(buffer, sizeof(buffer), "%s%.*s  %us, attempt %u%s", what,
                                    static_cast<int>(1u + frame_ / 20u % 3u), "...", busy_frames_ / kFps, p.attempt,
                                    paused_ ? "" : "  (Esc: cancel)");
        const std::string_view text(buffer, static_cast<usize>(std::clamp(n, 0, static_cast<int>(sizeof(buffer)) - 1)));
        canvas.darken_rect(0, kH - kLine - 4, kW - 1, kH - 1, 70u);
        canvas.draw_text(6, kH - kLine - 1, 1, text, kAccent);
    } else if (notice_frames_ > 0u && !typing_) {
        std::string_view lines[kMaxLines];
        const usize count = wrap(notice_, kW - 12, false, lines);
        const i32 top = kH - static_cast<i32>(count) * kLine - 4;
        canvas.darken_rect(0, top, kW - 1, kH - 1, 70u);
        for (usize i = 0; i < count; ++i) {
            canvas.draw_text(6, top + 3 + static_cast<i32>(i) * kLine, 1, lines[i], notice_is_error_ ? kErrorColor : kWhite);
        }
    }

    if (typing_) {
        std::string_view lines[kMaxLines];
        const usize count = std::max<usize>(wrap(prompt_, kW - 40, true, lines), 1u);
        const i32 top = kH - static_cast<i32>(count + 1u) * kLine - 16;
        canvas.darken_rect(8, top, kW - 9, kH - 7, 45u);
        canvas.draw_rect_outline(8, top, kW - 9, kH - 7, kAccent);
        canvas.draw_text(16, top + 5, 1, "What should I change?   Enter: send   Esc: cancel", kGray);
        for (usize i = 0; i < count; ++i) {
            canvas.draw_text(16, top + 7 + static_cast<i32>(i + 1u) * kLine, 1, lines[i], kWhite);
        }
        if (frame_ / 30u % 2u == 0u) {
            const i32 x = 16 + SoftwareRenderer::text_width(lines[count - 1u], 1);
            const i32 y = top + 7 + static_cast<i32>(count) * kLine;
            canvas.fill_rect(x, y, x + 1, y + SoftwareRenderer::kGlyphHeight - 1, kAccent);
        }
    }
    return true;
}

void PlayScreen::draw_help(SoftwareRenderer& canvas, i32 top) const {
    const game::Blueprint& bp = session_.game().blueprint();
    Help help;
    add_controls(help, bp, 0u);
    if (bp.two_players) {
        add_controls(help, bp, 1u);
    }
    if (!options_.player_only) {
        help.add("Tab", "ask AI for changes");
        help.add("F9 / F2", "undo change / save game");
        help.add("F4", "edit level with mouse");
        help.add("F3 / F12", "debug view / screenshot");
    }
    help.add("F5", "restart from beginning");
    help.add("F11", "fullscreen");
    help.add("M  +  -", "mute, volume up/down");
    help.add("Esc", "resume");
    (void)draw_rows(canvas, top, help);
}

void PlayScreen::draw_title(SoftwareRenderer& canvas) const {
    const game::GameRuntime& game = session_.game();
    const game::Blueprint& bp = game.blueprint();
    canvas.darken_rect(0, 0, kW - 1, kH - 1, 45u);
    Help help;
    add_controls(help, bp, 0u);
    if (bp.two_players) {
        add_controls(help, bp, 1u);
    }
    // How to start is always visible, then the keys, then what is remembered.
    constexpr i32 kStart = kH - 46;
    const i32 keys_height = static_cast<i32>(help.count) * (SoftwareRenderer::kGlyphHeight + 6) + 10;
    i32 scale = 4;  // As large as there is room for
    const auto below_title = [&] {
        return (scale == 4 ? 50 : 24) + game::text_block_height(kW - 40, scale, bp.title) + 14;
    };
    while (scale > 2 && below_title() + keys_height > kStart) {
        --scale;
    }
    (void)game::draw_text_block(canvas, kW / 2, scale == 4 ? 50 : 24, kW - 40, scale, bp.title, kWhite);
    i32 y = below_title();
    for (u32 v = 0; v < bp.var_names.size(); ++v) {
        if ((bp.saved_vars >> v & 1u) != 0u && game.variable(v) != 0 && y + 18 + keys_height <= kStart) {
            char text[96];
            const int n = std::snprintf(text, sizeof(text), "%.60s: %d", bp.var_names[v].c_str(), game.variable(v));
            y += game::draw_text_block(canvas, kW / 2, y, kW - 40, 1,
                                       std::string_view(text, static_cast<usize>(std::max(n, 0))), Color{255, 215, 90}) + 4;
        }
    }
    if (game.level() > 0u && y + 18 + keys_height <= kStart) {
        char text[96];
        const int n = std::snprintf(text, sizeof(text), "Continue: level %u   (F5: restart)", game.level() + 1u);
        y += game::draw_text_block(canvas, kW / 2, y, kW - 40, 1, std::string_view(text, static_cast<usize>(std::max(n, 0))), kGray) + 4;
    }
    y = draw_rows(canvas, y + 10, help) + 14;
    if (frame_ / 30u % 4u != 3u) {
        (void)game::draw_text_block(canvas, kW / 2, std::clamp(y, kStart - 60, kStart), kW - 40, 2, "Press Enter to start", kAccent);
    }
}

bool run_window(PlayScreen& screen, const std::string& title, const WindowOptions& options) {
    platform::Window window;
    if (!window.create(title, PlayScreen::kWidth * 2u, PlayScreen::kHeight * 2u, options.visible)) {
        return false;
    }
    window.on_session_end([&screen] {
        screen.finish();
        (void)screen.rescue();
    });
    SoftwareRenderer canvas;
    platform::AudioOutput speakers;  // Without a sound device the game is just silent
    if (options.visible && options.sound) {
        (void)speakers.open(screen.mixer());
    }
    platform::FramePacer pacer(kFps);
    const std::function<std::string()> clipboard = [&window] { return window.clipboard_text(); };
    for (u32 frame = 0; options.max_frames == 0u || frame < options.max_frames; ++frame) {
        if (!window.pump()) {
            break;
        }
        for (const platform::WindowEvent& event : window.events()) {
            screen.handle(event, clipboard);
        }
        window.share_keyboard(screen.has_two_players());
        const u32 ticks = pacer.wait();
        screen.update(ticks, {window.buttons(), {window.mouse_x(), window.mouse_y()}, window.buttons2()});
        if (!screen.draw(canvas) || !window.present(canvas.data(), canvas.width(), canvas.height())) {
            break;
        }
    }
    screen.finish();
    return true;
}

}  // namespace geai::studio
