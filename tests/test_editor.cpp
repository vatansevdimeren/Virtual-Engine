#include "geai/image.hpp"
#include "geai/level_editor.hpp"
#include "geai/studio.hpp"
#include "test_support.hpp"

#include <cstdio>
#include <string>

using namespace geai;
using namespace geai::studio;
using platform::Key;

namespace {

const char* kGame = R"({"format":"geai.blueprint/1","title":"Deneme","settings":{"view":"side","view_size":[32,18]},
  "prefabs":{
    "hero":{"tag":"player","size":[0.8,0.8],"controller":{"type":"platformer"}},
    "wall":{"body":"static","color":"#808080"},
    "coin":{"body":"sensor","size":[0.5,0.5]},
    "exit":{"body":"sensor","size":[1,2],"visible":false}},
  "levels":[
    {"name":"Bir","bounds":[0,0,32,18],
     "tiles":{"legend":{"#":"wall","P":"hero"},"rows":["....","P...","####"]},
     "entities":[{"prefab":"coin","at":[10,5],"repeat":{"count":3,"step":[2,0]}},{"prefab":"exit","at":[20,1]},
                 {"prefab":"wall","at":[20,9],"size":[4,2]}]},
    {"name":"Iki","bounds":[0,0,32,18],"entities":[{"prefab":"hero","at":[2,2]},{"prefab":"wall","at":[16,0.5],"size":[32,1]}]}],
  "rules":[{"when":{"event":"touch","a":"hero","b":"exit"},"do":[{"action":"win"}]}]})";

json::Value parsed(const char* text) {
    json::Value v;
    json::ParseError e;
    CHECK(json::parse(text, v, e));
    return v;
}

struct Hand {  // Uses the mouse at places of the world
    LevelEditor editor;
    explicit Hand(const json::Value& document, u32 level = 0u) {
        CHECK(editor.open(document, level));
        idle();
    }
    void at(Vec2 world, bool left) {
        const Vec2 p = editor.camera().to_screen(world);
        editor.update({p.x, p.y, left, 0u}, 640u, 360u);
    }
    void idle() { editor.update({}, 640u, 360u); }
    void click(Vec2 world) {
        at(world, true);
        at(world, false);
    }
    void drag(Vec2 from, Vec2 to) {
        at(from, true);
        at(to, true);
        at(to, false);
    }
    void key(Key k) { editor.handle({k}); }
    void type(char c) { editor.handle({Key::None, static_cast<u32>(c)}); }
    void right_click(Vec2 world) {
        at(world, false);
        key(Key::RightClick);
    }
    std::string row(usize r) const {
        return (*(*editor.document().find("levels"))[0].find("tiles")->find("rows"))[r].as_string();
    }
    const json::Value& entities(usize level = 0u) const { return *(*editor.document().find("levels"))[level].find("entities"); }
    usize count(u32 prefab) const {
        usize n = 0u;
        for (const LevelEditor::Item& item : editor.items()) {
            n += item.prefab == prefab ? 1u : 0u;
        }
        return n;
    }
};

constexpr u32 kHero = 0u;
constexpr u32 kWall = 1u;
constexpr u32 kCoin = 2u;

void test_tiles() {
    const json::Value document = parsed(kGame);
    Hand hand(document);
    CHECK(!hand.editor.is_changed());
    CHECK(hand.count(kWall) == 5u && hand.count(kCoin) == 3u && hand.count(kHero) == 1u);

    // Walls go into the map, one stroke is one step.
    hand.editor.choose(kWall);
    hand.at({1.5f, 2.5f}, true);
    hand.at({2.5f, 2.5f}, true);
    hand.at({3.5f, 2.4f}, true);
    hand.at({3.5f, 2.4f}, false);
    CHECK(hand.row(0) == ".###");
    hand.key(Key::F9);
    CHECK(hand.row(0) == "....");
    CHECK(!hand.editor.is_changed());
    CHECK(hand.editor.document() == document);

    // A tile can be moved and removed; the player is only moved, never doubled or removed.
    hand.drag({3.5f, 0.5f}, {3.5f, 2.5f});
    CHECK(hand.row(2) == "###." && hand.row(0) == "...#");
    hand.right_click({3.5f, 2.5f});
    CHECK(hand.row(0) == "....");
    hand.editor.choose(kHero);
    hand.click({2.5f, 1.5f});
    CHECK(hand.row(1) == "..P." && hand.count(kHero) == 1u);
    hand.right_click({2.5f, 1.4f});
    CHECK(hand.row(1) == "..P.");
    CHECK(hand.editor.notice().find("player") != std::string::npos);

    // Not into a wall, not outside of the level.
    hand.editor.choose(kHero);
    hand.click({20.0f, 11.5f});
    CHECK(hand.count(kHero) == 1u);
    hand.editor.choose(kWall);
    const json::Value before = hand.editor.document();
    hand.click({33.0f, 5.0f});
    CHECK(hand.editor.document() == before);

    // Beside the map it becomes an entry, on the grid.
    hand.click({8.1f, 3.4f});
    const json::Value& last = hand.entities()[hand.entities().size() - 1u];
    CHECK(last.string_at("prefab") == "wall" && json::dump(*last.find("at")) == "[8,3.5]");
    CHECK(last.find("size") == nullptr);

    // Non-ASCII byte in row must not alias ASCII legend key '#' (0x23 vs 0xA3).
    json::Value non_ascii = parsed(kGame);
    (*(*non_ascii.find("levels"))[0].find("tiles")->find("rows"))[0] = json::Value::make_string("\xA3...");
    LevelEditor na_ed;
    if (na_ed.open(non_ascii, 0u)) {
        usize walls = 0u;
        for (const LevelEditor::Item& it : na_ed.items()) {
            walls += it.prefab == kWall ? 1u : 0u;
        }
        CHECK(walls == 4u);  // Only the 3 bottom tiles + 1 entity wall, not 0xA3 aliased to '#'
    }
}

void test_entries() {
    Hand hand(parsed(kGame));
    // The middle one of a row: the others stay.
    hand.right_click({12.0f, 5.0f});
    CHECK(hand.count(kCoin) == 2u);
    CHECK(hand.entities().size() == 4u && hand.entities()[0].find("repeat") == nullptr);
    CHECK(json::dump(*hand.entities()[1].find("at")) == "[14,5]");
    // A click alone moves nothing but chooses the kind of thing.
    const json::Value before = hand.editor.document();
    hand.click({14.1f, 5.1f});
    CHECK(hand.editor.document() == before && hand.editor.chosen() == kCoin);
    hand.drag({14.0f, 5.0f}, {15.1f, 6.9f});
    CHECK(json::dump(*hand.entities()[hand.entities().size() - 1u].find("at")) == "[15.25,6.75]");

    // A size of its own is kept when moving; the corner stays when resizing.
    hand.drag({20.0f, 9.0f}, {20.0f, 12.0f});
    CHECK(json::dump(*hand.entities()[hand.entities().size() - 1u].find("size")) == "[4,2]");
    hand.at({20.0f, 11.2f}, false);
    hand.type('2');
    hand.type('3');
    const json::Value& wall = hand.entities()[hand.entities().size() - 1u];
    CHECK(json::dump(*wall.find("size")) == "[4.5,1.5]" && json::dump(*wall.find("at")) == "[20.25,11.75]");
    for (u32 i = 0; i < 10u; ++i) {
        hand.type('3');
    }
    CHECK(hand.editor.notice() == "Cannot make it smaller");
    hand.at({1.0f, 1.4f}, false);

    // Everything can be undone, step by step.
    while (hand.editor.is_changed()) {
        hand.key(Key::F9);
    }
    CHECK(hand.editor.document() == parsed(kGame));
    hand.key(Key::F9);
    CHECK(hand.editor.document() == parsed(kGame));
}

// A sign keeps its text and a door its partner, whatever is done to them.
void test_own_members() {
    std::string text = kGame;
    const std::string old = R"({"prefab":"exit","at":[20,1]},)";
    text.replace(text.find(old), old.size(), R"({"prefab":"exit","at":[20,1],"id":"in","to":"out"},{"prefab":"exit","at":[26,1],"id":"out","to":"in"},
        {"prefab":"wall","at":[10,9.5],"text":"Dikkat"},)");
    Hand hand(parsed(text.c_str()));
    const auto find = [&](const char* member, const char* value) -> const json::Value* {
        for (const json::Value& e : hand.entities().items()) {
            if (e.string_at(member) == value) {
                return &e;
            }
        }
        return nullptr;
    };
    hand.drag({10.0f, 9.5f}, {1.5f, 2.5f});  // Into the map, where a wall would become a character
    const json::Value* sign = find("text", "Dikkat");
    CHECK(sign != nullptr && hand.row(0) == "...." && hand.count(kWall) == 6u);
    hand.drag({20.0f, 1.0f}, {22.0f, 1.0f});
    const json::Value* door = find("id", "in");
    CHECK(door != nullptr && door->string_at("to") == "out");
    hand.at({22.0f, 1.0f}, false);
    hand.type('2');
    door = find("id", "in");
    CHECK(door != nullptr && door->string_at("to") == "out" && door->find("size") != nullptr);
    // Without its partner a door leads nowhere, and the person is told.
    hand.right_click({26.0f, 1.0f});
    door = find("id", "in");
    CHECK(find("id", "out") == nullptr && door != nullptr && door->find("to") == nullptr);
    CHECK(hand.editor.notice().find("Deleted") != std::string::npos);
    hand.key(Key::F9);
    door = find("id", "in");
    CHECK(door != nullptr && door->string_at("to") == "out" && find("id", "out") != nullptr);
}

// A player that is larger or smaller in this level stands on the floor, too.
void test_player_of_own_size() {
    for (const f32 height : {0.5f, 1.5f, 2.0f}) {
        json::Value document = parsed(R"({"format":"geai.blueprint/1","title":"T","settings":{"view":"side","view_size":[32,18]},
          "prefabs":{"hero":{"size":[0.8,1],"controller":{"type":"platformer"}},"wall":{"size":[1,1]},"exit":{"body":"sensor"}},
          "levels":[{"bounds":[0,0,32,18],"entities":[{"prefab":"hero","at":[4,3]},{"prefab":"wall","at":[16,0.5],"size":[32,1]},{"prefab":"exit","at":[20,2]}]}],
          "rules":[{"when":{"event":"touch","a":"hero","b":"exit"},"do":[{"action":"win"}]}]})");
        json::Value size = json::Value::make_array();
        size.push_back(json::Value::make_number(0.8));
        size.push_back(json::Value::make_number(static_cast<f64>(height)));
        (*(*document.find("levels"))[0].find("entities"))[0].set("size", std::move(size));
        Hand hand(document);
        hand.editor.choose(kHero);
        hand.click({9.0f, 1.0f + height * 0.5f});
        CHECK(hand.count(kHero) == 1u);
        for (const LevelEditor::Item& item : hand.editor.items()) {
            if (item.prefab == kHero) {
                CHECK(std::fabs(item.box.min.y - 1.0f) < 0.01f && std::fabs(item.box.size().y - height) < 0.01f && std::fabs(item.box.center().x - 9.0f) < 0.5f);
            }
        }
    }
}

void test_never_twice() {
    Hand hand(parsed(kGame));
    hand.editor.choose(kCoin);
    hand.click({6.0f, 6.0f});
    CHECK(hand.count(kCoin) == 4u);
    const json::Value before = hand.editor.document();
    // Beside the small coin, but on the same place of the grid.
    hand.click({6.12f, 6.12f});
    hand.click({6.0f, 6.0f});
    CHECK(hand.count(kCoin) == 4u && hand.editor.document() == before);
}

void test_levels() {
    Hand hand(parsed(kGame));
    hand.key(Key::F7);
    CHECK(hand.editor.level() == 0u);
    hand.key(Key::F8);
    hand.idle();
    CHECK(hand.editor.level() == 1u && !hand.editor.is_changed());
    hand.editor.choose(kCoin);
    hand.click({16.0f, 8.0f});
    CHECK(hand.entities(1u).size() == 3u);
    hand.type('n');
    CHECK(hand.editor.level() == 2u && hand.entities(2u).size() == 3u);
    hand.key(Key::F9);
    CHECK(hand.editor.level() == 1u && hand.editor.document().find("levels")->size() == 2u);

    // A game with one level goes on in the new one instead of ending.
    std::string one = kGame;
    one.replace(one.find(R"({"name":"Iki")") - 6u, one.rfind(R"(}],
  "rules")") + 1u - (one.find(R"({"name":"Iki")") - 6u), "");
    Hand single(parsed(one.c_str()));
    single.type('n');
    const json::Value& rule = (*single.editor.document().find("rules"))[0];
    CHECK(single.editor.level() == 1u && (*rule.find("do"))[0].string_at("action") == "next_level");

    // What the hud shows in a level is shown in its copy, and there is an end to the levels.
    json::Value with_hud = parsed(kGame);
    with_hud.set("hud", parsed(R"({"h":[{"text":"a","levels":[1]},{"text":"b","levels":[2]},{"text":"c"}]})").find("h")[0]);
    Hand many(with_hud);
    many.type('n');
    const json::Value& hud = *many.editor.document().find("hud");
    CHECK(json::dump(*hud[0].find("levels")) == "[1,3]" && json::dump(*hud[1].find("levels")) == "[2]" && hud[2].find("levels") == nullptr);
    for (u32 i = 0; i < game::kMaxLevels; ++i) {
        many.type('n');
    }
    CHECK(many.editor.document().find("levels")->size() == game::kMaxLevels);
    CHECK(many.editor.notice().find("at most") != std::string::npos);

    LevelEditor other;
    CHECK(!other.open(parsed("{}"), 0u) && !other.is_open());
    CHECK(other.open(parsed(kGame), 99u) && other.level() == 1u);
}

// Many random actions: the document always stays a game and undo leads back to the beginning.
void test_random(const char* file) {
    std::string text;
    CHECK(read_text_file(std::string(GEAI_GAMES_DIR) + "/" + file, text));
    const json::Value document = parsed(text.c_str());
    Hand hand(document);
    PCG32 rng(7u);
    game::Blueprint first;
    game::Diagnostics none;
    CHECK(game::compile_blueprint(document, first, none));
    const AABB inside = first.levels[0].bounds;
    const AABB bounds{inside.min - Vec2{1.0f, 1.0f}, inside.max + Vec2{1.0f, 1.0f}};
    u32 changes = 0u;
    const auto somewhere = [&] { return Vec2{rng.range_f32(bounds.min.x, bounds.max.x), rng.range_f32(bounds.min.y, bounds.max.y)}; };
    for (u32 i = 0; i < 120u; ++i) {
        switch (rng.bounded_u32(8u)) {
            case 0: hand.drag(somewhere(), somewhere()); break;
            case 1: hand.right_click(somewhere()); break;
            case 2: hand.key(rng.bounded_u32(2u) == 0u ? Key::F7 : Key::F8); hand.idle(); break;
            case 3: hand.type("1234qeg+-"[rng.bounded_u32(9u)]); break;
            case 4: hand.key(Key::F9); break;
            default: hand.editor.choose(rng.bounded_u32(64u)); hand.click(somewhere()); break;
        }
        game::Diagnostics d;
        game::Blueprint bp;
        CHECK(game::compile_blueprint(hand.editor.document(), bp, d));
        changes += hand.editor.is_changed() ? 1u : 0u;
    }
    CHECK(changes > 60u);
    while (hand.editor.is_changed()) {
        hand.key(Key::F9);
    }
    CHECK(hand.editor.document() == document);
}

void test_in_the_game() {
    ai::LiveSession session(nullptr);
    game::Diagnostics d;
    CHECK(session.load(parsed(kGame), d));
    PlayScreen screen(session, "test_editor_game.json", {false, false});
    const auto press = [&](Key key) { screen.handle({key}, {}); };
    const auto run = [&](u32 frames, game::InputFrame input = {}) {
        for (u32 i = 0; i < frames; ++i) {
            screen.update(1u, input);
        }
    };
    run(30u);
    const u32 tick = session.game().level_tick();
    press(Key::F4);
    CHECK(screen.is_editing());
    run(20u);
    CHECK(session.game().level_tick() == tick);  // The game waits

    // Without a change nothing happens to the game.
    press(Key::Escape);
    run(1u);
    CHECK(!screen.is_editing() && !screen.has_unsaved_changes() && session.game().level_tick() == tick + 1u);

    press(Key::F4);
    run(1u);
    screen.editor().choose(kCoin);
    const Vec2 p = screen.editor().camera().to_screen({6.0f, 6.0f});
    run(1u, {game::BUTTON_MOUSE, p, 0u});
    run(1u, {0u, p, 0u});
    observer::SoftwareRenderer canvas;
    CHECK(screen.draw(canvas));
    CHECK(observer::write_png("test_editor.png", canvas.data(), canvas.width(), canvas.height()));
    press(Key::F12);
    CHECK(screen.notice().find("Screenshot") != std::string::npos || screen.notice().find("shot") != std::string::npos);
    std::remove("test_editor_game_shot.png");
    const u32 things = session.game().world().entity_count();
    press(Key::F4);
    CHECK(!screen.is_editing() && screen.has_unsaved_changes() && session.undo_steps() == 1u);
    CHECK(session.game().world().entity_count() == things + 1u && session.game().level_tick() == 0u);
    press(Key::F9);
    CHECK(session.game().world().entity_count() == things && session.game().level_tick() == tick + 1u);
    CHECK(session.document() == parsed(kGame));

    // Closing the window in the middle of it loses nothing.
    press(Key::F4);
    run(1u);
    screen.editor().choose(kCoin);
    run(1u, {game::BUTTON_MOUSE, p, 0u});
    run(1u, {0u, p, 0u});
    screen.finish();
    CHECK(!screen.is_editing() && session.game().world().entity_count() == things + 1u);

    // A changed level starts again, so what was collected in it counts no longer.
    std::string scored = kGame;
    scored.replace(scored.find(R"("rules":[)"), 9u, R"("vars":{"score":0,"best":0},"save":["best"],"rules":[{"when":{"event":"key","button":"fire"},"do":[{"action":"add_var","var":"score","value":5},{"action":"add_var","var":"best","value":5}]},)");
    ai::LiveSession other(nullptr);
    CHECK(other.load(parsed(scored.c_str()), d));
    CHECK(other.game().blueprint().var_names.size() == 2u);
    for (u32 v = 0; v < 2u; ++v) {
        CHECK(other.game().blueprint().var_names[v] == (v == 0u ? "score" : "best"));
    }
    game::InputFrame fire{};
    fire.buttons = game::BUTTON_FIRE;
    (void)other.game().tick(fire);
    CHECK(other.game().variable(0u) == 5 && other.game().variable(1u) == 5);
    CHECK(other.replace(other.document(), 0u, d));
    CHECK(other.game().variable(0u) == 0 && other.game().variable(1u) == 5);

    // An exported game has no editor.
    PlayScreen exported(session, "test_editor_game.json", {false, true});
    exported.handle({Key::F4}, {});
    CHECK(!exported.is_editing());
}

}  // namespace

int main() {
    test_tiles();
    test_entries();
    test_own_members();
    test_never_twice();
    test_player_of_own_size();
    test_levels();
    test_random("golden_hills.json");
    test_random("crate_master.json");
    test_random("midnight_run.json");
    test_in_the_game();
    return test::finish("test_editor");
}
