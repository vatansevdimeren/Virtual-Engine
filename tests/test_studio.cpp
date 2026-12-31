#include "geai/json.hpp"
#include "geai/image.hpp"
#include "geai/studio.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace geai;
using namespace geai::studio;
using platform::Key;

namespace {

class ScriptedModel final : public ai::LanguageModel {
public:
    explicit ScriptedModel(std::deque<std::string>& answers) : answers_(answers) {}
    ai::LlmResult complete(const ai::LlmRequest&, const ai::CancelToken&,
                           const std::function<void(const ai::LlmProgress&)>& on_progress) override {
        ai::LlmResult r{};
        if (answers_.empty() || answers_.front() == "<offline>") {
            r.status = ai::LlmResult::Status::Network;
            r.error = "offline";
            if (!answers_.empty()) {
                answers_.pop_front();
            }
            return r;
        }
        r.status = ai::LlmResult::Status::Ok;
        r.text = std::move(answers_.front());
        answers_.pop_front();
        if (on_progress) {
            on_progress({r.text.size(), 1u, false});
        }
        return r;
    }

private:
    std::deque<std::string>& answers_;
};

const char* kQuestions = R"({"questions":[{"text":"Yandan mı?","options":["yandan","üstten"]},{"text":"Zorluk?"}]})";
const char* kSpec = R"({"spec":{"title":"Tepe","genre":"platform","view":"side","summary":"Topla ve kaç.","controls":"hızlı",
  "mechanics":["altın toplama"],"enemies":["slime: gezer"],"win":"bayrak","lose":"can biter","difficulty":"hard","visual_style":"gece","levels":[{"name":"Bir","description":"kısa"}]}})";
const char* kJump = R"({"note":"Zıplama güçlendi","patch":[{"op":"replace","path":"/prefabs/hero/controller/jump_height","value":5}]})";

bool contains(const std::string& text, std::string_view part) {
    return text.find(part) != std::string::npos;
}

ai::DirectorConfig quick() {
    ai::DirectorConfig c{};
    c.playtest.search_ticks_per_level = 60000u;
    c.playtest.idle_ticks = 200u;
    return c;
}

json::Value example() {
    json::Value v;
    json::ParseError e;
    CHECK(json::parse(game::blueprint_example(), v, e));
    return v;
}

void press(PlayScreen& screen, Key key) {
    screen.handle({key, 0u, false}, [] { return std::string("yap\xC4\xB1\xC5\x9Ft\xC4\xB1r\n!"); });
}

void type(PlayScreen& screen, std::initializer_list<u32> codepoints) {
    for (const u32 c : codepoints) {
        screen.handle({Key::None, c, false}, {});
    }
}

void test_files() {
    CHECK(file_name_from_title("Alt\xC4\xB1n Tepeler!") == "altin_tepeler");
    CHECK(file_name_from_title("  \xC5\x9E\xC4\xB0MD\xC4\xB0K / ..\\x") == "simdik_x");
    CHECK(file_name_from_title("CON") == "game_con" && file_name_from_title("\xE6\xBC\xA2") == "game");
    const std::string path = "test_studio_\xC5\x9F.txt";
    CHECK(write_text_file(path, "one") && write_text_file(path, "two") && file_exists(path));
    std::string text;
    CHECK(read_text_file(path, text) && text == "two" && !file_exists(path + ".tmp"));
    CHECK(!write_text_file("no_such_folder/x.json", "x") && !read_text_file("no_such_file", text));
    std::filesystem::remove(std::filesystem::path(u8"test_studio_\u015F.txt"));

    // Files that belong to somebody else stay as they are.
    const std::string mine = "test_studio_mine.json";
    const auto content = [&](const std::string& p) { return read_text_file(p, text) ? text : std::string("?"); };
    CHECK(write_text_file(mine + ".tmp", "keep"));
    CHECK(write_new_text_file(mine, "a") == WriteResult::Ok && write_new_text_file(mine, "b") == WriteResult::Exists);
    CHECK(content(mine) == "a" && write_text_file(mine, "c") && content(mine) == "c" && content(mine + ".tmp") == "keep");
    CHECK(!file_exists(mine + ".tmp1"));
    CHECK(free_path(mine) == "test_studio_mine_2.json" && free_path("test_studio_none.json") == "test_studio_none.json");
    CHECK(write_new_text_file("no_such_folder/x.json", "x") == WriteResult::Failed);
    CHECK(prepare_folder_of("test_studio_dir/deep/x.json") && !file_exists("test_studio_dir/deep/x.json"));
    CHECK(std::filesystem::is_empty("test_studio_dir/deep") && !prepare_folder_of(mine + "/x.json"));
    std::filesystem::remove_all("test_studio_dir");
    CHECK(with_ending("a", ".json") == "a.json" && with_ending("a.JSON", ".json") == "a.JSON" && with_ending("a.v2", ".json") == "a.v2.json");
    CHECK(with_ending(".json", ".json") == ".json.json");  // Only an ending is no name
    // Text in another code page is no path, but no reason to give up either.
    const std::string foreign = "kay\xFDt.json";
    CHECK(!file_exists(foreign) && !read_text_file(foreign, text) && !write_text_file(foreign, "x") && !prepare_folder_of(foreign));
    CHECK(write_new_text_file(foreign, "x") == WriteResult::Failed && !file_exists(".tmp") && !is_folder(foreign));
    CHECK(is_folder("x/") && is_folder(".") && !is_folder("") && join_path("", "a") == "a" && join_path("b", "a") == "b/a" && join_path("b/", "a") == "b/a");
    std::remove(mine.c_str());
    std::remove((mine + ".tmp").c_str());
}

void test_play_screen(const char* picture_directory) {
    std::deque<std::string> answers{kJump};
    ScriptedModel model(answers);
    ai::LiveSession session(&model, quick());
    game::Diagnostics d;
    CHECK(session.load(example(), d));
    const std::string path = "test_studio_save.json";
    PlayScreen screen(session, path);
    observer::SoftwareRenderer canvas;
    const auto picture = [&](const char* name) {
        CHECK(screen.draw(canvas));
        if (picture_directory != nullptr) {
            CHECK(canvas.write_ppm((std::string(picture_directory) + "/" + name + ".ppm").c_str()));
        }
    };
    // The title screen waits, also for the key that opened the program to be released.
    picture("start");
    CHECK(screen.is_at_title() && screen.mixer().current_music() == session.game().music());
    CHECK(session.game().music() != game::kNone);
    screen.update(1u, {});
    screen.update(1u, {game::BUTTON_RIGHT, {}});
    press(screen, Key::Escape);
    press(screen, Key::F1);
    CHECK(screen.is_at_title() && !screen.is_paused() && session.game().level_tick() == 0u);
    press(screen, Key::Enter);
    screen.update(1u, {game::BUTTON_ACTION, {}});
    CHECK(!screen.is_at_title() && contains(screen.notice(), "F1"));  // Which keys there are, now that they work
    press(screen, Key::Escape);
    screen.update(3000u, {});
    CHECK(screen.is_paused() && contains(screen.notice(), "F1"));  // Waits as well
    picture("pause");
    press(screen, Key::Escape);
    CHECK(!screen.is_paused());
    screen.update(1u, {});
    press(screen, Key::F5);

    // The game runs, stops for typing, and typed keys do not steer the player afterwards.
    screen.update(10u, {game::BUTTON_RIGHT, {}});
    CHECK(session.game().level_tick() == 10u);
    screen.update(60u, {});  // Comes to rest
    press(screen, Key::Tab);
    CHECK(screen.is_typing());
    type(screen, {'z', 0x131u, 'p', 0x1F600u, 7u});
    CHECK(screen.prompt() == "z\xC4\xB1p\xF0\x9F\x98\x80");
    press(screen, Key::Backspace);
    CHECK(screen.prompt() == "z\xC4\xB1p");
    press(screen, Key::Paste);
    CHECK(screen.prompt() == "z\xC4\xB1pyap\xC4\xB1\xC5\x9Ft\xC4\xB1r !");
    // Invalid UTF-8 bytes (overlong, surrogate, > U+10FFFF, truncated sequence) must be stripped.
    const std::string before_bad = screen.prompt();
    screen.handle({Key::Paste, 0u, false}, [] {
        return std::string("\xFF\xFE\xC0\xAF\xED\xA0\x80\xF4\x90\x80\x80ok\xE2\x82", 15u);
    });
    CHECK(screen.prompt() == before_bad + "ok");
    screen.update(10u, {game::BUTTON_RIGHT, {}});
    CHECK(session.game().level_tick() == 70u);
    press(screen, Key::FocusLost);
    CHECK(screen.is_typing() && !screen.is_paused());
    picture("typing");
    for (u32 i = 0; i < 400u; ++i) {
        type(screen, {0x11Fu, ' '});
    }
    CHECK(screen.prompt().size() <= 600u);
    picture("long");
    press(screen, Key::Enter);
    CHECK(!screen.is_typing() && session.is_busy() && screen.prompt().empty());
    picture("busy");
    const auto player_x = [&] {
        u32 dense = 0u;
        CHECK(session.game().world().try_get_dense_index(session.game().player(), dense));
        return session.game().world().transforms().pos_x[dense];
    };
    const f32 x = player_x();
    screen.update(20u, {game::BUTTON_RIGHT | game::BUTTON_ACTION, {}});
    CHECK(std::abs(player_x() - x) < 0.01f);
    screen.update(1u, {});
    screen.update(20u, {game::BUTTON_RIGHT, {}});
    CHECK(player_x() > x + 1.0f);
    const auto start = std::chrono::steady_clock::now();
    while (session.is_busy() && std::chrono::steady_clock::now() - start < std::chrono::seconds(60)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        screen.update(1u, {});
    }
    CHECK(screen.has_unsaved_changes() && contains(screen.notice(), "Zıplama güçlendi"));
    picture("applied");

    // Save, undo, pause, restart.
    press(screen, Key::F2);
    std::string text;
    json::Value saved;
    json::ParseError e;
    CHECK(!screen.has_unsaved_changes() && read_text_file(path, text) && json::parse(text, saved, e));
    CHECK(json::resolve(saved, "/prefabs/hero/controller/jump_height")->as_number() == 5.0);
    std::remove(path.c_str());
    press(screen, Key::F9);
    CHECK(session.document() == example() && screen.has_unsaved_changes());
    press(screen, Key::F9);
    CHECK(session.undo_steps() == 0u);
    press(screen, Key::Escape);
    const u32 tick = session.game().level_tick();
    screen.update(3u, {});
    CHECK(screen.is_paused() && session.game().level_tick() == tick);
    picture("paused");
    press(screen, Key::Escape);
    CHECK(!screen.is_paused());

    // Looking at another window pauses; holding a key down does not switch back and forth.
    press(screen, Key::FocusLost);
    CHECK(screen.is_paused());
    screen.handle({Key::Escape, 0u, false, true}, {});
    CHECK(screen.is_paused());

    // Volume, faults view, picture.
    type(screen, {'m'});
    CHECK(contains(screen.notice(), "muted"));
    type(screen, {'m', '-'});
    CHECK(contains(screen.notice(), "70%"));
    press(screen, Key::F3);
    picture("debug");
    press(screen, Key::F3);
    press(screen, Key::F12);
    CHECK(contains(screen.notice(), "test_studio_save_shot.png") && file_exists("test_studio_save_shot.png"));
    std::remove("test_studio_save_shot.png");
    press(screen, Key::F5);
    CHECK(!screen.is_paused() && session.game().level_tick() == 0u);

    // Escape cancels a running request; without a model there is no prompt.
    answers.clear();
    press(screen, Key::Tab);
    type(screen, {'x'});
    press(screen, Key::Enter);
    press(screen, Key::Escape);
    while (session.is_busy()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        screen.update(1u, {});
    }
    CHECK(contains(screen.notice(), "unchanged"));
    CHECK(screen.prompt() == "x");  // Ready to be sent again
    press(screen, Key::Tab);
    press(screen, Key::Enter);
    CHECK(screen.prompt().empty());
    const u32 running = session.game().level_tick();
    press(screen, Key::Escape);
    while (session.is_busy()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        screen.update(1u, {});
    }
    CHECK(session.game().level_tick() > running && screen.prompt() == "x");
    ai::LiveSession offline(nullptr);
    CHECK(offline.load(example(), d));
    PlayScreen alone(offline, "x.json");
    press(alone, Key::Tab);
    CHECK(!alone.is_typing() && contains(alone.notice(), "not connected"));
}

// Remembered values, sounds, the end of the game, and exported games.
void test_saved_values_and_sound() {
    json::Value document;
    json::ParseError e;
    CHECK(json::parse(R"({"format":"geai.blueprint/1","title":"Rekor","settings":{"view":"top"},
      "vars":{"best":1,"score":0},"save":["best"],
      "prefabs":{"hero":{"size":[1,1],"controller":{"type":"topdown"}}},
      "levels":[{"bounds":[0,0,20,10],"entities":[{"prefab":"hero","at":[5,5]}]}],
      "rules":[{"when":{"event":"key","button":"action"},"do":[{"action":"add_var","var":"best","value":5},{"action":"add_var","var":"score","value":5},{"action":"sound","sound":"coin"}]},
               {"when":{"event":"key","button":"fire"},"do":[{"action":"lose"}]}]})",
                      document, e));
    const std::string saved = "test_studio_values.save.json";
    std::remove(saved.c_str());
    game::Diagnostics d;
    {
        ai::LiveSession session(nullptr);
        CHECK(session.load(document, d));
        if (!d.ok()) {
            std::fprintf(stderr, "%s\n", d.to_text().c_str());
            return;
        }
        PlayScreen screen(session, "test_studio_values.json");
        press(screen, Key::Enter);
        screen.update(1u, {});
        CHECK(screen.mixer().active_voices() == 0u);
        screen.update(1u, {game::BUTTON_ACTION, {}});
        CHECK(session.game().variable(0u) == 6 && screen.mixer().active_voices() > 0u);
        std::vector<i16> sound(2u * 2048u);
        screen.mixer().render(sound);
        CHECK(std::any_of(sound.begin(), sound.end(), [](i16 v) { return v > 500; }));

        // Lost: the value is written down, and only a new press after a moment starts again.
        screen.update(1u, {});
        screen.update(1u, {game::BUTTON_FIRE, {}});
        for (u32 i = 0; i < 100u; ++i) {
            screen.update(1u, {game::BUTTON_FIRE, {}});
        }
        CHECK(session.game().status() == game::Status::Lost && file_exists(saved));
        screen.update(1u, {});
        screen.update(1u, {game::BUTTON_JUMP, {}});
        CHECK(session.game().status() == game::Status::Playing);
        CHECK(session.game().variable(0u) == 6 && session.game().variable(1u) == 0);
    }
    {
        ai::LiveSession session(nullptr);
        CHECK(session.load(document, d));
        PlayScreen::Options options{};
        options.player_only = true;
        PlayScreen screen(session, "test_studio_values.json", options);
        CHECK(session.game().variable(0u) == 6 && session.game().variable(1u) == 0);
        observer::SoftwareRenderer canvas;
        CHECK(screen.draw(canvas) && screen.notice().empty());
        press(screen, Key::Enter);
        press(screen, Key::Tab);
        press(screen, Key::F2);
        CHECK(!screen.is_typing() && !file_exists("test_studio_values.json"));

        // Unsaved changes go into a new file if there is no time to ask.
        CHECK(screen.rescue().empty());
        screen.mark_unsaved();
        CHECK(write_text_file("test_studio_values_rescue.json", "theirs"));
        CHECK(screen.rescue() == "test_studio_values_rescue_2.json" && !screen.has_unsaved_changes());
        std::string text;
        CHECK(read_text_file("test_studio_values_rescue.json", text) && text == "theirs");
        CHECK(read_text_file("test_studio_values_rescue_2.json", text) && contains(text, "Rekor"));
        std::remove("test_studio_values_rescue.json");
        std::remove("test_studio_values_rescue_2.json");
    }
    // Values of variables that this version of the game does not have stay in the file.
    CHECK(write_text_file(saved, "{\"older\": 120, \"best\": 7}"));
    {
        ai::LiveSession session(nullptr);
        CHECK(session.load(document, d));
        PlayScreen screen(session, "test_studio_values.json");
        CHECK(session.game().variable(0u) == 7);
        session.game().set_variable(0u, 8);
        screen.finish();
        std::string text;
        CHECK(read_text_file(saved, text) && contains(text, "\"older\": 120") && contains(text, "\"best\": 8"));
    }
    // Undoing a change keeps a record, also where nothing can be written.
    {
        std::deque<std::string> answers{R"({"note":"x","patch":[{"op":"replace","path":"/title","value":"Rekor 2"}]})"};
        ScriptedModel model(answers);
        ai::LiveSession session(&model, quick());
        CHECK(session.load(document, d));
        PlayScreen screen(session, "test_studio_missing/values.json");
        press(screen, Key::Enter);
        press(screen, Key::Tab);
        type(screen, {'z'});
        press(screen, Key::Enter);
        for (u32 i = 0; i < 30000u && !screen.has_unsaved_changes(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            screen.update(1u, {});
        }
        CHECK(session.game().blueprint().title == "Rekor 2");
        session.game().set_variable(0u, 9);
        press(screen, Key::F9);
        CHECK(session.game().blueprint().title == "Rekor" && session.game().variable(0u) == 9);
    }
    CHECK(write_text_file(saved, "{\"best\": 1e300, \"score\": 9}"));
    {
        ai::LiveSession session(nullptr);
        CHECK(session.load(document, d));
        const PlayScreen screen(session, "test_studio_values.json");
        CHECK(session.game().variable(0u) == 1 && session.game().variable(1u) == 0);
    }
    std::remove(saved.c_str());
}

// Photos of phones say how they have to be turned.
void test_turned_photos() {
    // 16 x 8 pixels, the left half black. The number at kTurn is the EXIF orientation.
    u8 photo[] = {
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
        0xFF, 0xE1, 0x00, 0x22, 0x45, 0x78, 0x69, 0x66, 0x00, 0x00, 0x4D, 0x4D, 0x00, 0x2A, 0x00, 0x00, 0x00, 0x08, 0x00, 0x01,
        0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
        0x00, 0x0D, 0x09, 0x0A, 0x0B, 0x0A, 0x08, 0x0D, 0x0B, 0x0A, 0x0B, 0x0E, 0x0E, 0x0D, 0x0F, 0x13, 0x20, 0x15, 0x13, 0x12,
        0x12, 0x13, 0x27, 0x1C, 0x1E, 0x17, 0x20, 0x2E, 0x29, 0x31, 0x30, 0x2E, 0x29, 0x2D, 0x2C, 0x33, 0x3A, 0x4A, 0x3E, 0x33,
        0x36, 0x46, 0x37, 0x2C, 0x2D, 0x40, 0x57, 0x41, 0x46, 0x4C, 0x4E, 0x52, 0x53, 0x52, 0x32, 0x3E, 0x5A, 0x61, 0x5A, 0x50,
        0x60, 0x4A, 0x51, 0x52, 0x4F, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x10, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4,
        0x00, 0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07,
        0x08, 0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x30, 0x53, 0xAF, 0xFF, 0xD9};
    constexpr usize kTurn = 49u;
    const std::string path = "test_studio_photo.jpg";
    struct Expected {
        u32 width;
        bool first_black;  // The upper left corner
        bool last_black;   // The lower right corner
    };
    constexpr Expected kExpected[] = {{16u, true, false}, {16u, false, true}, {16u, false, true}, {16u, true, false},
                                      {8u, true, false}, {8u, true, false}, {8u, false, true}, {8u, false, true},
                                      {16u, true, false}};  // 9 does not exist
    for (u32 turn = 1u; turn <= std::size(kExpected); ++turn) {
        photo[kTurn] = static_cast<u8>(turn);
        CHECK(write_text_file(path, std::string(reinterpret_cast<const char*>(photo), sizeof(photo))));
        platform::Picture p;
        const Expected& e = kExpected[turn - 1u];
        CHECK(platform::load_picture(path, p) && p.width == e.width && p.height == 24u - e.width);
        CHECK(p.rgba.size() == 512u && (p.rgba[0] < 90u) == e.first_black && (p.rgba[508] < 90u) == e.last_black);
    }
    std::remove(path.c_str());
}

// "continue": the reached level is there again after closing the program and after losing.
void test_going_on() {
    json::Value document;
    json::ParseError e;
    const std::string level = R"({"bounds":[0,0,20,10],"entities":[{"prefab":"hero","at":[5,5]}]})";
    CHECK(json::parse(R"({"format":"geai.blueprint/1","title":"Yol","settings":{"view":"top","lives":3,"continue":true},"vars":{"gold":0,"best":0},"save":["best"],
      "prefabs":{"hero":{"size":[1,1],"controller":{"type":"topdown"}}},"levels":[)" + level + "," + level + "," + level + R"(],
      "rules":[{"when":{"event":"key","button":"action"},"do":[{"action":"add_var","var":"gold","value":7},{"action":"add_var","var":"best","value":1},{"action":"next_level"}]},
               {"when":{"event":"key","button":"fire"},"do":[{"action":"add_var","var":"gold","value":100},{"action":"lose"}]}]})",
                      document, e));
    const std::string path = "test_studio_going.json";
    const std::string saved = "test_studio_going.save.json";
    std::remove(saved.c_str());
    game::Diagnostics d;
    std::string text;
    const auto tap = [](PlayScreen& screen, u16 button) {
        screen.update(1u, {});
        screen.update(1u, {button, {}});
        screen.update(3u, {});
    };
    {
        ai::LiveSession session(nullptr);
        CHECK(session.load(document, d) && d.ok());
        PlayScreen screen(session, path);
        press(screen, Key::Enter);
        tap(screen, game::BUTTON_ACTION);
        CHECK(session.game().level() == 1u && read_text_file(saved, text) && contains(text, "#continue"));  // At once, not only at the end
        screen.finish();
    }
    {
        ai::LiveSession session(nullptr);
        CHECK(session.load(document, d));
        PlayScreen screen(session, path);
        CHECK(session.game().level() == 1u && session.game().variable(0u) == 7 && session.game().variable(1u) == 1);
        observer::SoftwareRenderer canvas;
        CHECK(screen.draw(canvas));
        press(screen, Key::Enter);
        // Lost: on from here with full lives, without what happened in the lost level.
        tap(screen, game::BUTTON_FIRE);
        CHECK(session.game().status() == game::Status::Lost);
        for (u32 i = 0; i < 100u; ++i) {
            screen.update(1u, {});
        }
        screen.update(1u, {game::BUTTON_JUMP, {}});
        CHECK(session.game().status() == game::Status::Playing && session.game().level() == 1u);
        CHECK(session.game().variable(0u) == 7 && session.game().lives() == 3);
        // F5 is the way back to the very beginning.
        press(screen, Key::F5);
        CHECK(session.game().level() == 0u && session.game().variable(0u) == 0 && session.game().variable(1u) == 1);
        screen.update(2u, {});
        CHECK(read_text_file(saved, text) && !contains(text, "#continue") && contains(text, "best"));
    }
    // Whoever comes back to the first level, say to a village, keeps what they have too.
    {
        json::Value village = document;
        json::Value back;
        CHECK(json::parse(R"({"when":{"event":"key","button":"jump"},"do":[{"action":"goto_level","level":1}]})", back, e));
        village.find("rules")->push_back(std::move(back));
        std::remove(saved.c_str());
        ai::LiveSession session(nullptr);
        CHECK(session.load(village, d));
        PlayScreen screen(session, path);
        press(screen, Key::Enter);
        tap(screen, game::BUTTON_ACTION);
        tap(screen, game::BUTTON_JUMP);
        CHECK(session.game().level() == 0u && session.game().variable(0u) == 7);
        screen.finish();
        ai::LiveSession later(nullptr);
        CHECK(later.load(village, d));
        const PlayScreen again(later, path);
        CHECK(later.game().level() == 0u && later.game().variable(0u) == 7 && later.game().variable(1u) == 1);
    }
    // A starting value that is changed while playing holds from the next start on.
    {
        json::Value richer = document;
        richer.find("vars")->set("gold", json::Value::make_number(5.0));
        std::remove(saved.c_str());
        ai::LiveSession session(nullptr);
        CHECK(session.load(document, d));
        PlayScreen screen(session, path);
        press(screen, Key::Enter);
        screen.update(3u, {});
        CHECK(session.replace(richer, 0u, d));
        screen.update(3u, {});
        screen.finish();
        ai::LiveSession later(nullptr);
        CHECK(later.load(richer, d));
        const PlayScreen again(later, path);
        CHECK(later.game().level() == 0u && later.game().variable(0u) == 5);
    }
    // Nonsense in the file does no harm.
    for (const char* bad : {R"({"#continue":7})", R"({"#continue":{"level":99}})", R"({"#continue":{"level":-1e300,"lives":"x"}})", R"({"#continue":{"level":2,"lives":1e300,"values":[1]}})"}) {
        CHECK(write_text_file(saved, bad));
        ai::LiveSession session(nullptr);
        CHECK(session.load(document, d));
        const PlayScreen screen(session, path);
        CHECK(session.game().level() <= 1u && session.game().lives() == 3 && session.game().variable(0u) == 0);
    }
    std::remove(saved.c_str());
}

void test_export(const std::string& program) {
    const std::string target = "test_studio_export.exe";
    std::remove(target.c_str());
    std::string game;
    CHECK(!read_attached_game(program, game) && !read_attached_game("missing", game));
    const std::string text(game::blueprint_example());
    CHECK(export_game(program, target, text) == WriteResult::Ok && read_attached_game(target, game) && game == text);
    CHECK(export_game(program, target, text) == WriteResult::Exists && export_game("missing", "x.exe", text) == WriteResult::Failed);
    CHECK(export_game(target, "test_studio_export2.exe", text) == WriteResult::Failed);  // One game per program

    StudioIo io{};
    std::string output;
    u32 played = 0u;
    io.print = [&](std::string_view s) { output += s; };
    io.program_path = target;
    io.play = [&](PlayScreen& screen, const std::string& title) {
        ++played;
        press(screen, Key::Enter);
        screen.update(5u, {});
        return title == "Coin Hill";
    };
    CHECK(run_exported(game, io) == 0 && played == 1u && output.empty());
    CHECK(run_exported("{}", io) == 1 && played == 1u && !output.empty());

    // A damaged file is not opened as a game.
    std::string bytes;
    CHECK(read_text_file(target, bytes));
    bytes[bytes.size() - 200u] ^= 1;
    CHECK(write_text_file(target, bytes) && !read_attached_game(target, game));
    std::remove(target.c_str());

    // Malformed PE (bad SizeOfOptionalHeader / Magic) must not have byte at Subsystem patched.
    {
        std::string fake_pe(256u, '\0');
        fake_pe[0] = 'M';
        fake_pe[1] = 'Z';
        fake_pe[0x3Cu] = 0x40;  // PE header offset
        fake_pe[0x40] = 'P';
        fake_pe[0x41] = 'E';
        fake_pe[0x40 + 20] = 60;  // SizeOfOptionalHeader < 70 (invalid)
        fake_pe[0x40 + 24] = 0x0B;
        fake_pe[0x40 + 25] = 0x02;
        fake_pe[0x40 + 92] = 3;  // Subsystem byte must remain untouched
        const std::string fake_src = "test_studio_fake_pe.bin";
        const std::string fake_out = "test_studio_fake_pe.exe";
        std::remove(fake_out.c_str());
        CHECK(write_text_file(fake_src, fake_pe));
        CHECK(export_game(fake_src, fake_out, text) == WriteResult::Ok);
        std::string out_bytes;
        CHECK(read_text_file(fake_out, out_bytes) && out_bytes.size() > 0x40u + 92u &&
              static_cast<u8>(out_bytes[0x40u + 92u]) == 3u);
        std::remove(fake_src.c_str());
        std::remove(fake_out.c_str());
    }
}

struct Terminal {
    std::deque<std::string> input;
    std::deque<std::string> answers;
    std::string output;
    u32 played = 0u;
    std::function<void(PlayScreen&)> while_playing;
    std::function<void()> while_asking;
    ai::LlmResult::Status service = ai::LlmResult::Status::Ok;  // What listing the models gives
    std::vector<std::string> served{"llama3"};
    bool closing = false;
    usize pasted = 0u;                                          // Lines that wait already
    std::string program;

    int run(const std::vector<std::string>& args) {
        output.clear();
        StudioIo io{};
        io.print = [this](std::string_view text) { output.append(text); };
        io.read_line = [this](std::string& out) {
            if (while_asking) {
                while_asking();
            }
            if (input.empty()) {
                return false;
            }
            out = std::move(input.front());
            input.pop_front();
            return true;
        };
        io.make_model = [this](const ai::LlmConfig&) { return std::make_unique<ScriptedModel>(answers); };
        io.play = [this](PlayScreen& screen, const std::string&) {
            ++played;
            if (while_playing) {
                while_playing(screen);
            }
            return true;
        };
        io.environment = [](const char*) { return std::string(); };
        io.list_models = [this](const ai::LlmConfig&, std::vector<std::string>& names) {
            ai::LlmResult r{};
            r.status = service;
            names = served;
            return r;
        };
        io.is_closing = [this] { return closing; };
        io.has_more_input = [this] { return pasted > 0u && pasted-- > 0u; };
        io.program_path = program;
        io.director = quick();
        return run_studio(args, io);
    }
};

void test_commands() {
    Terminal t;
    CHECK(t.run({"help"}) == 0 && contains(t.output, "ANTHROPIC_API_KEY") && contains(t.output, "--lang") && contains(t.output, "GEAI_LANG"));
    CHECK(t.run({"schema"}) == 0 && contains(t.output, "geai.blueprint/1"));
    CHECK(t.run({"nonsense"}) == 2 && t.run({"play"}) == 2 && t.run({"new", "--bad"}) == 2 && t.run({"new", "--out"}) == 2);
    CHECK(t.run({"config"}) == 0 && contains(t.output, "ollama") && contains(t.output, "none"));
    // GEAI_LANG is visible during run_studio() and restored when run_studio() returns.
    const std::string prev_lang = ai::read_environment("GEAI_LANG");
    std::string seen_lang;
    StudioIo lang_io{};
    lang_io.print = [](std::string_view) {};
    lang_io.environment = [](const char*) { return std::string(); };
    lang_io.list_models = [&](const ai::LlmConfig&, std::vector<std::string>&) {
        seen_lang = ai::read_environment("GEAI_LANG");
        ai::LlmResult ok{};
        ok.status = ai::LlmResult::Status::Ok;
        return ok;
    };
    CHECK(run_studio({"models", "--lang", "tr"}, lang_io) == 0 && seen_lang == "tr" &&
          ai::read_environment("GEAI_LANG") == prev_lang);
    CHECK(run_studio({"models", "--lang", "en"}, lang_io) == 0 && seen_lang == "en" &&
          ai::read_environment("GEAI_LANG") == prev_lang);
    CHECK(t.run({"config", "--lang", "!!!"}) == 2);
    CHECK(t.run({"config", "--provider", "x"}) == 1 && t.run({"config", "--config", "missing.json"}) == 1);
    CHECK(t.run({"check", "missing.json"}) == 1);

    CHECK(t.run({"models"}) == 0 && contains(t.output, "llama3"));
    // Nothing is configured and there is no Ollama: said before the first question.
    t.service = ai::LlmResult::Status::Network;
    t.input = {"platform oyunu"};
    CHECK(t.run({"new"}) == 1 && contains(t.output, "ANTHROPIC_API_KEY") && t.input.size() == 1u);
    CHECK(t.run({"models"}) == 1 && contains(t.output, "install Ollama"));
    CHECK(t.run({"new", "--provider", "anthropic"}) == 1 && contains(t.output, "Missing API key") && t.input.size() == 1u);
    CHECK(t.run({"new", "--provider", "gemini"}) == 1 && contains(t.output, "GEMINI_API_KEY"));
    CHECK(t.run({"config", "--provider", "openai"}) == 0 && contains(t.output, "Missing: "));
    t.service = ai::LlmResult::Status::Ok;
    t.served.clear();
    CHECK(t.run({"new"}) == 1 && contains(t.output, "ollama pull") && t.input.size() == 1u);
    t.served = {"llama3"};

    // From the wish to the running game, with a network failure and a revision of the design.
    const std::string path = "test_studio_new.json";
    std::remove(path.c_str());
    t.answers = {"<offline>", kQuestions, kSpec, kSpec, "<offline>", std::string(game::blueprint_example())};
    t.input = {"platform oyunu", "e", "2", "", "daha zor olsun", "", ""};
    int code = t.run({"new", "--out", path});
    CHECK(code == 0 && t.played == 1u && t.answers.empty() && t.input.empty() && file_exists(path));
    if (code != 0) {
        std::fprintf(stderr, "%s\n", t.output.c_str());
    }
    CHECK(contains(t.output, "2. üstten") && contains(t.output, "Tepe") && contains(t.output, "offline"));
    CHECK(t.run({"new", "x", "--out", path}) == 1 && contains(t.output, "will not overwrite"));

    CHECK(t.run({"check", path}) == 0 && contains(t.output, "completable"));
    CHECK(t.run({"check", path, "--json"}) == 0 && t.output.front() == '{');

    // JSON reports have one form, and warnings of the validator are part of them.
    const auto report = [&](const std::string& file) {
        json::Value v;
        json::ParseError e;
        (void)t.run({"check", file, "--json"});
        CHECK(json::parse(t.output, v, e) && v.find("ok") != nullptr && v.find("levels") != nullptr && v.find("diagnostics") != nullptr);
        return v;
    };
    CHECK(!report("missing.json").find("ok")->as_bool() && contains(t.output, "cannot_read"));
    json::Value unused = example();
    json::Value thing = json::Value::make_object();
    thing.set("body", json::Value::make_string("sensor"));
    unused.find("prefabs")->set("thing", std::move(thing));
    CHECK(write_text_file("test_studio_unused.json", json::dump(unused)));
    CHECK(report("test_studio_unused.json").find("ok")->as_bool() && contains(t.output, "unused_prefab"));
    CHECK(write_text_file("test_studio_unused.json", "{}"));
    CHECK(!report("test_studio_unused.json").find("ok")->as_bool() && contains(t.output, "missing_member"));
    std::remove("test_studio_unused.json");

    // Changes made while playing are kept if the user wants that.
    t.while_playing = [](PlayScreen& screen) {
        press(screen, Key::Tab);
        type(screen, {'z'});
        press(screen, Key::Enter);
        for (u32 i = 0; i < 30000u && !screen.has_unsaved_changes(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            screen.update(1u, {});
        }
    };
    std::string before;
    std::string after;
    CHECK(read_text_file(path, before));
    t.answers = {kJump};
    t.input = {"h"};
    CHECK(t.run({"play", path}) == 0 && read_text_file(path, after) && after == before);
    t.answers = {kJump};
    t.input = {""};
    CHECK(t.run({"play", path}) == 0 && read_text_file(path, after) && after != before);
    std::remove(path.c_str());

    // Closing the console leaves no time for questions.
    CHECK(write_text_file(path, before));
    t.closing = true;
    t.answers = {kJump};
    t.input = {"e"};
    CHECK(t.run({path}) == 0 && read_text_file(path, after) && after == before && t.input.size() == 1u);
    CHECK(contains(t.output, "test_studio_new_rescue.json") && read_text_file("test_studio_new_rescue.json", after) && after != before);
    std::remove("test_studio_new_rescue.json");
    t.closing = false;

    // Exporting. Any file will do as the program here.
    t.program = path;
    CHECK(t.run({"export", path, "test_studio_out.exe"}) == 0 && file_exists("test_studio_out.exe"));
    CHECK(t.run({"export", path, "test_studio_out.exe"}) == 1 && contains(t.output, "will not overwrite"));
    CHECK(t.run({"export", path}) == 0 && file_exists("test_studio_new.exe") && t.run({"export", "missing.json"}) == 1);
    // Into a folder, into one that does not exist yet, and without the ending.
    CHECK(t.run({"export", path, "test_studio_folder/"}) == 0 && file_exists("test_studio_folder/test_studio_new.exe"));
    std::filesystem::remove_all("test_studio_folder");
    CHECK(std::filesystem::create_directory("test_studio_folder"));
    CHECK(t.run({"export", path, "test_studio_folder"}) == 0 && file_exists("test_studio_folder/test_studio_new.exe"));
    CHECK(t.run({"export", path, "test_studio_folder/deep/mine"}) == 0 && file_exists("test_studio_folder/deep/mine.exe"));
    std::filesystem::remove_all("test_studio_folder");
    std::remove("test_studio_out.exe");
    std::remove("test_studio_new.exe");
    std::remove(path.c_str());

    // Answers in all spellings; anything that is not an answer is asked again.
    const auto keeps = [&](std::deque<std::string> words) {
        CHECK(write_text_file(path, before));
        t.while_playing = [](PlayScreen& screen) { screen.mark_unsaved(); };
        t.input = std::move(words);
        CHECK(t.run({"play", path}) == 0 && t.input.empty());
        return contains(t.output, "Saved");
    };
    for (const char* yes : {"", "y", "YES!", "ok", "e", "EVET", "Tamam.", " olur "}) {
        CHECK(keeps({yes}));
    }
    for (const char* no : {"n", "no", "cancel", "h", "HAYIR", "Hay\u0131r!", "\u0130ptal", "vazge\u00E7", "Kaydetme"}) {
        CHECK(!keeps({no}));
    }
    CHECK(keeps({"maybe", "y"}) && !keeps({"not sure", "no"}));
    // A copy exists while the question is open; it only stays if there was no answer.
    const std::string copy = "test_studio_new_rescue.json";
    CHECK(!file_exists(copy));
    t.while_asking = [&] { CHECK(file_exists(copy)); };
    CHECK(keeps({"e"}) && !file_exists(copy) && !keeps({"h"}) && !file_exists(copy));
    CHECK(!keeps({}) && contains(t.output, copy) && file_exists(copy));
    t.while_asking = {};
    std::remove(copy.c_str());
    std::remove(path.c_str());

    // A pasted wish of several lines is one wish. "Yok" is no answer to the design but a wish, too.
    t.while_playing = {};
    t.answers = {kQuestions, kSpec, kSpec, std::string(game::blueprint_example())};
    t.pasted = 2u;
    t.input = {"platform oyunu", "altınlar olsun", "gece geçsin", "1", "2", "yok, daha kolay", "Evet"};
    CHECK(t.run({"new", "--no-play", "--out", path}) == 0 && t.input.empty() && t.answers.empty());
    std::remove(path.c_str());
    // So is a pasted change to the design, even if it begins with an empty line.
    t.answers = {kQuestions, kSpec, kSpec, std::string(game::blueprint_example())};
    t.input = {"1", "2", "", "yandan değil", "ejderha ekle", ""};
    u32 asked = 0u;
    t.while_asking = [&] { t.pasted = ++asked == 3u ? 2u : t.pasted; };
    CHECK(t.run({"new", "x", "--no-play", "--out", path}) == 0 && t.input.empty() && t.answers.empty());
    t.while_asking = {};
    t.pasted = 0u;
    std::remove(path.c_str());

    // The design survives a failed build.
    std::remove("game_tepe_design.json");
    t.answers = {kQuestions, kSpec, "<offline>"};
    t.input = {"1", "2", "", "h"};
    CHECK(t.run({"new", "x", "--no-play", "--out", path}) == 1 && contains(t.output, "--design \"game_tepe_design.json\""));
    t.answers = {std::string(game::blueprint_example())};
    CHECK(t.run({"new", "--design", "game_tepe_design.json", "--no-play", "--out", path}) == 0 && file_exists(path));
    CHECK(t.run({"new", "--design", path, "--no-play", "--out", "x.json"}) == 1 && contains(t.output, "Design file has errors"));
    std::remove("game_tepe_design.json");
    std::remove(path.c_str());
    // Also a failed revision and the end of the input; a "no" and a finished game remove the file.
    const std::string design = "game_tepe_design.json";
    t.answers = {kQuestions, kSpec, "<offline>"};
    t.input = {"1", "2", "daha zor", "h"};
    CHECK(t.run({"new", "x", "--no-play", "--out", path}) == 1 && contains(t.output, "--design") && file_exists(design));
    std::remove(design.c_str());
    t.answers = {kQuestions, kSpec};
    t.input = {"1", "2"};
    CHECK(t.run({"new", "x", "--no-play", "--out", path}) == 1 && file_exists(design));
    std::remove(design.c_str());
    t.answers = {kQuestions, kSpec};
    t.input = {"1", "2", "h"};
    CHECK(t.run({"new", "x", "--no-play", "--out", path}) == 1 && !file_exists(design));
    t.answers = {kQuestions, kSpec, std::string(game::blueprint_example())};
    t.input = {"1", "2", ""};
    CHECK(t.run({"new", "x", "--no-play", "--out", path}) == 0 && !file_exists(design));
    std::remove(path.c_str());

    // Giving up at any point, also at the end of the input.
    t.while_playing = {};
    t.played = 0u;
    CHECK(t.run({"new"}) == 1);
    t.answers = {kQuestions};
    CHECK(t.run({"new", "x"}) == 1);
    t.answers = {kQuestions, kSpec};
    t.input = {"1", "2", "h"};
    CHECK(t.run({"new", "x"}) == 1 && t.played == 0u);
}

// A finished game must not get lost because of a file problem.
void test_saving_troubles() {
    Terminal t;
    const auto script = [&] {
        t.answers = {kQuestions, kSpec, std::string(game::blueprint_example())};
        t.played = 0u;
    };
    const std::string folder = "test_studio_folder";
    const auto clean = [&] { std::filesystem::remove_all(folder); };
    clean();

    // Impossible from the start: said before the model is asked anything.
    CHECK(write_text_file("test_studio_file", "x"));
    script();
    CHECK(t.run({"new", "x", "--out", "test_studio_file/game.json"}) == 1 && t.answers.size() == 3u);
    std::remove("test_studio_file");

    // The folder disappears during the interview: another place is asked for, and the game opens.
    script();
    t.while_asking = clean;
    t.input = {"1", "2", "", "test_studio_rescued.json"};
    CHECK(t.run({"new", "x", "--out", folder + "/game.json"}) == 0 && t.played == 1u);
    CHECK(file_exists("test_studio_rescued.json"));
    std::remove("test_studio_rescued.json");

    // An answer that is no path at all is asked for again. A folder is enough as an answer.
    script();
    t.input = {"1", "2", "", "kay\xFDt.json", "test_studio_other/"};
    CHECK(t.run({"new", "x", "--no-play", "--out", folder + "/game.json"}) == 0 && file_exists("test_studio_other/coin_hill.json"));
    t.while_asking = {};
    script();
    t.input = {"1", "2", ""};
    CHECK(t.run({"new", "x", "--no-play", "--out", "test_studio_other"}) == 0 && file_exists("test_studio_other/coin_hill_2.json"));
    std::filesystem::remove_all("test_studio_other");
    script();
    t.input = {"1", "2", ""};
    CHECK(t.run({"new", "x", "--no-play", "--out", "test_studio_other/"}) == 0 && file_exists("test_studio_other/coin_hill.json"));
    std::filesystem::remove_all("test_studio_other");
    t.while_asking = clean;

    // Nobody answers: the temporary folder.
    script();
    t.input = {"1", "2", ""};
    CHECK(t.run({"new", "x", "--no-play", "--out", folder + "/game.json"}) == 0);
    const std::string mark = "Game ready: ";
    const usize at = t.output.find(mark);
    CHECK(at != std::string::npos);
    if (at != std::string::npos) {
        const std::string saved = t.output.substr(at + mark.size(), t.output.find(" (", at) - at - mark.size());
        CHECK(file_exists(saved) && contains(saved, "coin_hill"));
        std::remove(saved.c_str());
    }

    // Somebody else creates the file in the meantime.
    script();
    t.while_asking = [] { CHECK(write_text_file("test_studio_race.json", "theirs")); };
    t.input = {"1", "2", ""};
    CHECK(t.run({"new", "x", "--no-play", "--out", "test_studio_race.json"}) == 0);
    std::string text;
    CHECK(read_text_file("test_studio_race.json", text) && text == "theirs" && file_exists("test_studio_race_2.json"));
    std::remove("test_studio_race.json");
    std::remove("test_studio_race_2.json");

    // Changes that cannot be saved after playing.
    t.while_asking = {};
    CHECK(prepare_folder_of(folder + "/game.json") && write_text_file(folder + "/game.json", std::string(game::blueprint_example())));
    t.while_playing = [&](PlayScreen& screen) {
        screen.mark_unsaved();
        clean();
    };
    t.input = {"e", "test_studio_rescued.json"};
    CHECK(t.run({"play", folder + "/game.json"}) == 0 && file_exists("test_studio_rescued.json"));
    std::remove("test_studio_rescued.json");
}

void test_window_loop() {
#if defined(_WIN32)
    ai::LiveSession session(nullptr);
    game::Diagnostics d;
    CHECK(session.load(example(), d));
    PlayScreen::Options options{};
    options.title_screen = false;
    PlayScreen screen(session, "x.json", options);
    CHECK(run_window(screen, "test", {false, true, 90u}));
    CHECK(session.game().level_tick() >= 89u);
#endif
}

}  // namespace

// A picture as the look of a thing.
void test_sprite_import() {
    const auto picture = [](u32 w, u32 h, auto&& pixel) {
        platform::Picture p;
        p.width = w;
        p.height = h;
        for (u32 y = 0; y < h; ++y) {
            for (u32 x = 0; x < w; ++x) {
                const u32 c = pixel(x, y);
                for (const u32 shift : {24u, 16u, 8u, 0u}) {
                    p.rgba.push_back(static_cast<u8>(c >> shift));
                }
            }
        }
        return p;
    };
    json::Value s;
    std::string error;
    const auto rows = [&](usize frame) -> const json::Value& { return (*s.find("frames"))[frame]; };

    // Small pictures stay exact, empty edges go away, and all frames keep the same part.
    CHECK(sprite_from_picture(picture(8, 4, [](u32 x, u32 y) { return y == 1u && (x == 1u || x == 6u) ? 0xFF0000FFu : 0u; }), 2u, s, error));
    CHECK(s.find("frames")->size() == 2u && rows(0).size() == 1u && rows(0)[0].as_string() == "a." && rows(1)[0].as_string() == ".a");
    CHECK(s.find("colors")->size() == 1u && s.find("colors")->string_at("a") == "#ff0000");
    // A plain background is left out; a picture of one color is kept.
    CHECK(sprite_from_picture(picture(5, 5, [](u32 x, u32 y) { return x == 2u && y > 0u && y < 4u ? 0x00FF00FFu : 0xFFFFFFFFu; }), 1u, s, error));
    CHECK(rows(0).size() == 3u && rows(0)[0].as_string() == "a");
    // But not inside the figure, here a ring. JPEG backgrounds are not quite plain.
    CHECK(sprite_from_picture(picture(7, 7, [](u32 x, u32 y) {
        const bool inner = x > 0u && x < 6u && y > 0u && y < 6u;
        const bool ring = inner && (x == 1u || x == 5u || y == 1u || y == 5u);
        return ring ? 0x000000FFu : (inner ? 0xFFFFFFFFu : ((x + y) % 2u == 0u ? 0xFFFFFFFFu : 0xFAFCFFFFu));
    }), 1u, s, error));
    CHECK(rows(0).size() == 5u && rows(0)[2].as_string() == "abbba" && s.find("colors")->size() == 2u);
    CHECK(sprite_from_picture(picture(1, 1, [](u32, u32) { return 0x123456FFu; }), 1u, s, error) && rows(0)[0].as_string() == "a");
    CHECK(sprite_from_picture(picture(3, 2, [](u32, u32) { return 0x123456FFu; }), 1u, s, error) && rows(0)[1].as_string() == "aaa");
    // Large and colorful: reduced, but still something the engine accepts.
    CHECK(sprite_from_picture(picture(300, 150, [](u32 x, u32 y) { return (x * 7u % 256u) << 24u | (y * 3u % 256u) << 16u | ((x + y) % 256u) << 8u | 0xFFu; }), 1u, s, error));
    CHECK(rows(0).size() == 16u && rows(0)[0].as_string().size() == 32u && s.find("colors")->size() <= 64u && s.find("colors")->size() > 20u);
    CHECK(sprite_from_picture(picture(4000, 1, [](u32, u32) { return 0xFFu; }), 1u, s, error) && rows(0).size() == 1u);
    // What cannot work.
    CHECK(!sprite_from_picture(picture(4, 4, [](u32, u32) { return 0xFFFFFF00u; }), 1u, s, error) && contains(error, "transparent"));
    CHECK(!sprite_from_picture(picture(4, 4, [](u32, u32) { return 0xFFu; }), 3u, s, error) && !sprite_from_picture(picture(4, 4, [](u32, u32) { return 0xFFu; }), 0u, s, error));
    CHECK(!sprite_from_picture(platform::Picture{}, 1u, s, error));

#if defined(_WIN32)
    // The whole way with real files.
    Terminal t;
    const auto temp_dir = std::filesystem::temp_directory_path() /
                          ("geai_test_studio_sprite_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code dir_ec;
    std::filesystem::create_directories(temp_dir, dir_ec);
    struct TempDirGuard {
        std::filesystem::path dir;
        ~TempDirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } temp_guard{temp_dir};
    const std::string game = (temp_dir / "test_studio_sprite.json").string();
    const std::string image = (temp_dir / "test_studio_sprite.png").string();
    const std::string wide_image = (temp_dir / "test_studio_sprite_anim.png").string();
    std::string before;
    std::string after;
    const platform::Picture drawn = picture(12, 10, [](u32 x, u32 y) { return x > 2u && x < 9u && y > 1u ? 0xC08040FFu : 0xFFFFFFFFu; });
    std::vector<u8> rgb;
    for (usize i = 0; i < drawn.rgba.size(); ++i) {
        if (i % 4u != 3u) {
            rgb.push_back(drawn.rgba[i]);
        }
    }
    CHECK(observer::write_png(image.c_str(), rgb.data(), 12u, 10u) && write_text_file(game, game::blueprint_example()));
    platform::Picture loaded;
    CHECK(platform::load_picture(image, loaded) && loaded.width == 12u && loaded.height == 10u && loaded.rgba == drawn.rgba);
    CHECK(!platform::load_picture(game, loaded) && !platform::load_picture("missing.png", loaded) && !platform::load_picture("", loaded) &&
          loaded.width == 12u);
    CHECK(read_text_file(game, before));
    CHECK(t.run({"sprite", game, "nobody", image}) == 1 && contains(t.output, "hero"));
    CHECK(t.run({"sprite", game, "hero", game}) == 1 && t.run({"sprite", game, "hero", image, "--frames", "5"}) == 1 &&
          t.run({"sprite", game, "hero", image, "--frames", "x"}) == 1 && t.run({"sprite", "missing.json", "hero", image}) == 1);
    CHECK(read_text_file(game, after) && after == before);  // Failures change nothing
    t.output.clear();
    CHECK(t.run({"sprite", game, "hero", image}) == 0 && contains(t.output, "6x8"));
    std::vector<u8> wide(40u * 4u * 3u, 0u);
    for (usize i = 0; i < wide.size(); i += 7u) {
        wide[i] = 200u;
    }
    CHECK(observer::write_png(wide_image.c_str(), wide.data(), 40u, 4u));
    t.output.clear();
    CHECK(t.run({"sprite", game, "hero", wide_image}) == 0 && contains(t.output, "Note:"));  // It would look squashed
    CHECK(t.run({"sprite", game, "hero", image}) == 0);
    game::Blueprint bp;
    game::Diagnostics d;
    CHECK(read_text_file(game, after) && game::load_blueprint(after, bp, d) && contains(after, "#c08040"));
#endif
}

int main(int argc, char** argv) {
    test_sprite_import();
    test_files();
    test_play_screen(argc > 1 ? argv[1] : nullptr);
    test_saved_values_and_sound();
    test_turned_photos();
    test_going_on();
    test_export(argv[0]);
    test_commands();
    test_saving_troubles();
    test_window_loop();
    return test::finish("test_studio");
}
