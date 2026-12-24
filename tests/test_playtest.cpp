#include "geai/game_view.hpp"
#include "geai/playtest.hpp"
#include "test_support.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace geai;
using namespace geai::game;

namespace {

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

Blueprint compile(std::string_view text) {
    Blueprint bp;
    Diagnostics d;
    if (!load_blueprint(text, bp, d)) {
        std::fprintf(stderr, "[FAIL] blueprint:\n%s", d.to_text().c_str());
        ++test::g_failures;
    }
    return bp;
}

std::string platformer(const std::string& level_entities, const std::string& rules, const std::string& prefabs = "") {
    return R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side","lives":3},"prefabs":{
      "hero":{"controller":{"type":"platformer","jump_height":3}},"ground":{},"flag":{"body":"sensor","tag":"goal"})" +
           prefabs + R"(},"levels":[{"bounds":[0,0,40,15],"entities":[)" + level_entities + R"(]}],"rules":[)" + rules + "]}";
}

// More members for the controller of the hero.
std::string with_member(std::string text, const std::string& member) {
    const std::string at = R"("jump_height":3)";
    return text.replace(text.find(at), at.size(), at + "," + member);
}

const std::string kFloor = R"({"prefab":"ground","at":[20,0.5],"size":[40,1]},)";
const std::string kFinish = R"({"id":"f","when":{"event":"touch","a":"hero","b":"flag"},"do":[{"action":"win"}]})";

PlaytestConfig quick(u32 search = 60000u) {
    PlaytestConfig c;
    c.search_ticks_per_level = search;
    return c;
}

void expect(const std::string& text, std::string_view code, bool is_error) {
    const PlaytestReport r = run_playtest(compile(text), quick());
    if (!r.diagnostics.has(code) || r.ok() == is_error) {
        std::fprintf(stderr, "[FAIL] expected %s, got:\n%s", std::string(code).c_str(), r.diagnostics.to_text().c_str());
        ++test::g_failures;
    }
}

void test_findings() {
    const PlaytestReport good =
        run_playtest(compile(platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"flag","at":[30,1.5]})", kFinish)), quick());
    CHECK(good.ok() && good.all_levels_completed() && good.diagnostics.items.empty());
    CHECK(!good.levels[0].solution.empty() && good.levels[0].completion_ticks > 100u);

    // The flag hangs higher than the player can jump: only a warning, with useful numbers.
    const PlaytestReport high =
        run_playtest(compile(platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"flag","at":[30,9]})", kFinish)), quick());
    CHECK(high.ok() && !high.all_levels_completed() && high.diagnostics.has("not_completed"));
    CHECK(high.levels[0].details.find("units") != std::string::npos);
    json::Value parsed;
    json::ParseError error;
    CHECK(json::parse(high.to_json(), parsed, error));

    expect(platformer(R"({"prefab":"hero","at":[3,1.5]},{"prefab":"flag","at":[30,1.5]})", kFinish), "dies_at_start", true);
    expect(platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"flag","at":[3,1.5]})", kFinish), "wins_by_itself", true);
    expect(platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"ground","at":[2,2.5],"size":[1,3]},{"prefab":"ground","at":[4,2.5],"size":[1,3]},{"prefab":"ground","at":[3,2.5],"size":[1,1]},{"prefab":"flag","at":[30,1.5]})", kFinish),
           "player_cannot_move", true);
    // An enemy on a pillar as wide as itself turns around forever.
    json::Value pillar;
    json::ParseError pillar_error;
    CHECK(json::parse(platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"ground","at":[20,3],"size":[1,1]},{"prefab":"walker","at":[20,4]},{"prefab":"flag","at":[30,1.5]})", kFinish),
                      pillar, pillar_error));
    json::Value walker;
    CHECK(json::parse(R"({"body":"kinematic","size":[1,1],"behaviors":[{"type":"patrol","speed":2}]})", walker, pillar_error));
    pillar.find("prefabs")->set("walker", std::move(walker));
    expect(json::dump(pillar), "stuck", false);
    expect(platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"flag","at":[10,1.5]})",
                      kFinish + R"(,{"id":"x","when":{"event":"touch","a":"hero","b":"far"},"do":[{"action":"lose"}]})",
                      R"(,"far":{"body":"sensor"},"bird":{"body":"kinematic","gravity_scale":0,"on_exit":"ignore","behaviors":[{"type":"linear","velocity":[0,9]}]})"),
           "rule_never_ran", false);
    // A hint that the automatic player did not need is fine, one that can never come is not.
    const auto hint = [](const std::string& least) {
        std::string text = platformer(
            kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"coin","at":[6,1.5]},{"prefab":"flag","at":[10,1.5]})",
            R"({"when":{"event":"touch","a":"hero","b":"coin"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"gold","value":1}]},
               {"when":{"event":"touch","a":"hero","b":"flag"},"if":[{"var":"gold","op":">=","value":1}],"do":[{"action":"win"}]},
               {"when":{"event":"touch","a":"hero","b":"flag"},"if":[{"var":"gold",)" + least + R"(}],"do":[{"action":"message","text":"First the coin"}]})",
            R"(,"coin":{"body":"sensor"})");
        text.insert(text.find("\"prefabs\""), R"("vars":{"gold":0},)");
        const PlaytestReport r = run_playtest(compile(text), quick());
        CHECK(r.ok() && r.all_levels_completed());
        return r.diagnostics.has("rule_never_ran");
    };
    CHECK(!hint(R"("op":"<","value":1)") && hint(R"("op":">=","value":9)"));
    expect(platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"bird","at":[20,5]},{"prefab":"flag","at":[10,1.5]})", kFinish,
                      R"(,"bird":{"body":"kinematic","gravity_scale":0,"on_exit":"ignore","behaviors":[{"type":"linear","velocity":[0,9]}]})"),
           "out_of_bounds", false);
    expect(platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"flag","at":[10,1.5]})",
                      kFinish + R"(,{"id":"s","when":{"event":"timer","every":0.02},"do":[{"action":"spawn","prefab":"rock","at":[20,10]},{"action":"spawn","prefab":"rock","at":[21,10]}]})",
                      R"(,"rock":{"body":"sensor"})"),
           "capacity", false);

    std::string two = platformer(kFloor + R"({"prefab":"hero","at":[3,1.5]},{"prefab":"flag","at":[10,1.5]})", kFinish);
    two.replace(two.find(R"(}],"rules")"), 1u, R"(},{"bounds":[0,0,10,10],"entities":[{"prefab":"ground","at":[5,0.5],"size":[10,1]},{"prefab":"hero","at":[3,1.5]}]})");
    expect(two, "level_unreachable", true);

    // An idle player dies, but whoever flaps gets through: not a fault.
    const PlaytestReport flappy = run_playtest(compile(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side","gravity":20},"prefabs":{
      "bird":{"size":[0.6,0.6],"controller":{"type":"platformer","speed":5,"auto_run":true,"max_jumps":1000,"jump_height":1.5}},
      "pipe":{"tag":"hazard","body":"sensor"},"flag":{"tag":"goal","body":"sensor","size":[1,16]}},
      "levels":[{"bounds":[0,0,40,16],"entities":[{"prefab":"bird","at":[3,9]},{"prefab":"pipe","at":[15,2],"size":[1,4]},
        {"prefab":"pipe","at":[15,14],"size":[1,4]},{"prefab":"flag","at":[30,8]}]}],
      "rules":[{"id":"p","when":{"event":"touch","a":"bird","b":"pipe"},"do":[{"action":"lose_life"}]},
               {"id":"f","when":{"event":"touch","a":"bird","b":"flag"},"do":[{"action":"win"}]}]})"), quick());
    CHECK(flappy.ok() && flappy.all_levels_completed() && !flappy.diagnostics.has("dies_at_start"));

    // A turret that is not meant to move, in a game without an end.
    const PlaytestReport turret = run_playtest(compile(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"vars":{"score":0},"prefabs":{
      "gun":{"controller":{"type":"topdown","speed":0},"weapon":{"projectile":"shot","aim":"mouse"}},
      "shot":{"tag":"projectile","body":"sensor","size":[0.3,0.3]},
      "rock":{"tag":"enemy","body":"sensor","behaviors":[{"type":"chase","speed":1}]}},
      "levels":[{"bounds":[0,0,30,20],"entities":[{"prefab":"gun","at":[15,10]}]}],
      "rules":[{"id":"s","when":{"event":"timer","every":2},"do":[{"action":"spawn","prefab":"rock","at":[1,1,29,3]}]},
               {"id":"h","when":{"event":"touch","a":"shot","b":"rock"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"score","value":1}]},
               {"id":"w","when":{"event":"condition"},"if":[{"var":"score","op":">=","value":100000}],"do":[{"action":"win"}]}]})"), quick());
    CHECK(turret.ok() && !turret.diagnostics.has("player_cannot_move") && turret.diagnostics.has("not_completed"));

    // Going back through a door does not complete a level, unless that is all there is to do in it.
    const auto door = [](const std::string& exit, const std::string& with_it = "") {
        return run_playtest(compile(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"vars":{"key":0},"prefabs":{
          "hero":{"controller":{"type":"topdown","speed":6}},"wall":{"tag":"wall","color":"#888888"},"flag":{"tag":"goal","body":"sensor"},"door":{"body":"sensor"}},
          "levels":[{"bounds":[0,0,20,10],"entities":[{"prefab":"hero","at":[3,5]},{"prefab":"flag","at":[9,5]}]},
                    {"bounds":[0,0,30,10],"entities":[{"prefab":"hero","at":[3,5]},{"prefab":"door","at":[6,5]},{"prefab":"wall","at":[20,5],"size":[1,10]})" +
          exit + R"(]}],"rules":[{"id":"n","levels":[1],"when":{"event":"touch","a":"hero","b":"flag"},"do":[{"action":"goto_level","level":2}]},
                    {"id":"b","levels":[2],"when":{"event":"touch","a":"hero","b":"door"},"do":[)" + with_it + R"({"action":"goto_level","level":1}]})" +
          (exit.empty() ? "" : R"(,{"id":"w","levels":[2],"when":{"event":"touch","a":"hero","b":"flag"},"if":[{"var":"key","op":"==","value":1}],"do":[{"action":"win"}]})") + "]}"), quick());
    };
    const PlaytestReport sealed = door(R"(,{"prefab":"flag","at":[27,5]})");
    CHECK(sealed.levels[0].completed && !sealed.levels[1].completed && sealed.diagnostics.has("not_completed"));
    const PlaytestReport with_key = door(R"(,{"prefab":"flag","at":[27,5]})", R"({"action":"set_var","var":"key","value":1},)");
    CHECK(with_key.levels[1].completed);
    const PlaytestReport side_room = door("");
    CHECK(side_room.levels[0].completed && side_room.levels[1].completed);

    // Losing the whole game at once is no better than losing a life.
    expect(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"prefabs":{"hero":{"controller":{"type":"topdown","speed":6}},"flag":{"tag":"goal","body":"sensor"}},
      "levels":[{"bounds":[0,0,100,20],"entities":[{"prefab":"hero","at":[3,10]},{"prefab":"flag","at":[90,10]}]}],
      "rules":[{"id":"g","when":{"event":"touch","a":"hero","b":"flag"},"do":[{"action":"win"}]},{"id":"l","when":{"event":"timer","every":1},"do":[{"action":"lose"}]}]})", "dies_at_start", true);

    // The same after a level in which the player walks.
    const PlaytestReport mixed = run_playtest(compile(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"vars":{"score":0},"prefabs":{
      "hero":{"controller":{"type":"topdown","speed":6}},"flag":{"tag":"goal","body":"sensor"},
      "gun":{"controller":{"type":"topdown","speed":0},"weapon":{"projectile":"shot","aim":"mouse"}},
      "shot":{"tag":"projectile","body":"sensor","size":[0.3,0.3]},
      "rock":{"tag":"enemy","body":"sensor","behaviors":[{"type":"chase","speed":1}]}},
      "levels":[{"bounds":[0,0,30,20],"entities":[{"prefab":"hero","at":[3,10]},{"prefab":"flag","at":[10,10]}]},
                {"bounds":[0,0,30,20],"entities":[{"prefab":"gun","at":[15,10]}]}],
      "rules":[{"id":"g","when":{"event":"touch","a":"hero","b":"flag"},"do":[{"action":"next_level"}]},
               {"id":"s","when":{"event":"timer","every":2},"do":[{"action":"spawn","prefab":"rock","at":[1,1,29,3]}],"levels":[2]},
               {"id":"h","when":{"event":"touch","a":"shot","b":"rock"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"score","value":1}]},
               {"id":"w","when":{"event":"condition"},"if":[{"var":"score","op":">=","value":100000}],"do":[{"action":"win"}]}]})"), quick());
    CHECK(mixed.ok() && mixed.levels[0].completed && !mixed.diagnostics.has("player_cannot_move"));

    // An endless game that kills an idle player can be survived all the same; what else goes on in it is looked at, too.
    const PlaytestReport endless = run_playtest(compile(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side","gravity":20},"prefabs":{
      "bird":{"size":[0.6,0.6],"controller":{"type":"platformer","speed":0,"max_jumps":1000,"jump_height":1.5}},
      "pipe":{"tag":"hazard","body":"sensor","size":[1,4],"behaviors":[{"type":"linear","velocity":[-4,0]}]},
      "crow":{"body":"kinematic","gravity_scale":0,"on_exit":"ignore","behaviors":[{"type":"linear","velocity":[0,9]}]}},
      "levels":[{"bounds":[0,0,40,16],"entities":[{"prefab":"bird","at":[6,9]},{"prefab":"crow","at":[20,9]}]}],
      "rules":[{"id":"p","when":{"event":"touch","a":"bird","b":"pipe"},"do":[{"action":"lose_life"}]},
               {"id":"s","when":{"event":"timer","every":3},"do":[{"action":"spawn","prefab":"pipe","at":[39,2]},{"action":"spawn","prefab":"pipe","at":[39,14]}]}]})"), quick());
    CHECK(endless.ok() && !endless.diagnostics.has("dies_at_start") && endless.diagnostics.has("out_of_bounds"));

    // Variables keep their value from level to level, in the test as in the game.
    const auto stars = [](const std::string& second) {
        return R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"vars":{"stars":0},"prefabs":{
          "hero":{"controller":{"type":"platformer"}},"ground":{},"star":{"tag":"goal","body":"sensor"}},
          "levels":[{"bounds":[0,0,30,12],"entities":[{"prefab":"ground","at":[15,0.5],"size":[30,1]},{"prefab":"hero","at":[3,1.5]},{"prefab":"star","at":[8,1.5],"repeat":{"count":3,"step":[3,0]}}]},
                    {"bounds":[0,0,30,12],"entities":[{"prefab":"ground","at":[15,0.5],"size":[30,1]},{"prefab":"hero","at":[3,1.5]},{"prefab":"star","at":[8,1.5],"repeat":{"count":3,"step":[3,0]}}]}],
          "rules":[{"id":"s","when":{"event":"touch","a":"hero","b":"star"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"stars","value":1}]},
                   {"id":"n","when":{"event":"condition"},"if":[{"var":"stars","op":">=","value":3}],"do":[{"action":"next_level"}],"levels":[1]},
                   {"id":"w","when":{"event":"condition"},"if":[{"var":"stars","op":">=","value":)" + second + R"(}],"do":[{"action":"win"}],"levels":[2]}]})";
    };
    const PlaytestReport cumulative = run_playtest(compile(stars("6")), quick());
    CHECK(cumulative.ok() && cumulative.all_levels_completed() && cumulative.diagnostics.items.empty());
    CHECK(cumulative.levels[1].entered_from == 0u);
    const PlaytestReport skipped = run_playtest(compile(stars("3")), quick());
    CHECK(!skipped.ok() && skipped.diagnostics.has("wins_by_itself"));

    PlaytestConfig cancelled = quick();
    cancelled.cancelled = [] { return true; };
    const PlaytestReport stopped = run_playtest(compile(blueprint_example()), cancelled);
    CHECK(stopped.cancelled && !stopped.ok());
}

std::string top_view(const std::string& hero, const std::string& prefabs, const std::string& level, const std::string& rules,
                     const std::string& more = "") {
    return R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"vars":{"n":0,"m":0},"prefabs":{"hero":{)" + hero +
           R"(},"wall":{"tag":"wall"},"flag":{"body":"sensor","tag":"goal"})" + prefabs + R"(},"levels":[)" + level + R"(],"rules":[)" + rules +
           "]" + more + "}";
}

// The automatic player has to cope with every kind of game the format offers.
void test_kinds_of_games() {
    const std::string grid = R"("size":[0.9,0.9],"controller":{"type":"grid","step":0.1})";
    struct Case {
        const char* name;
        std::string text;
    };
    const std::string tiles = R"("tiles":{"legend":{"#":"wall","P":"hero",)";
    const std::vector<Case> cases{
        {"crates", top_view(grid, R"(,"crate":{"body":"dynamic","size":[0.9,0.9]},"spot":{"body":"sensor","size":[0.4,0.4]},"done":{"body":"static","size":[0.9,0.9]})",
            R"({"bounds":[0,0,9,6],)" + tiles + R"("o":"crate","x":"spot"},"rows":["#########","#   #   #","# o   x #","#P  # o #","#   # x #","#########"]}})",
            R"({"when":{"event":"touch","a":"crate","b":"spot"},"do":[{"action":"destroy","target":"b"},{"action":"become","target":"a","prefab":"done"}]},
               {"when":{"event":"condition"},"if":[{"count":"spot","op":"==","value":0}],"do":[{"action":"win"}]})")},
        {"snake", top_view(R"("size":[0.9,0.9],"controller":{"type":"grid","step":0.1,"keep_moving":true})", R"(,"apple":{"body":"sensor","size":[0.6,0.6]},"body":{"body":"sensor","size":[0.8,0.8],"behaviors":[{"type":"lifetime","seconds":0.8}]})",
            R"({"bounds":[0,0,16,12],"entities":[{"prefab":"hero","at":[4.5,5.5]},{"prefab":"apple","at":[10.5,5.5]}]})",
            R"({"when":{"event":"touch","a":"hero","b":"apple"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"n","value":1},{"action":"spawn","prefab":"apple","at":[1,1,15,11]}]},
               {"when":{"event":"condition"},"if":[{"var":"n","op":">=","value":8}],"do":[{"action":"win"}]})")},
        {"maze", top_view(R"("size":[0.9,0.9],"controller":{"type":"topdown","speed":6})", R"(,"spike":{"body":"sensor","tag":"hazard"})",
            R"({"bounds":[0,0,13,9],)" + tiles + R"("s":"spike","F":"flag"},"rows":["#############","#P    #     #","# ### # ### #","# #   #   # #","# # ##### # #","# #       # #","# ####### # #","#     s # #F#","#############"]}})",
            kFinish + R"(,{"when":{"event":"touch","a":"hero","b":"spike"},"do":[{"action":"lose_life"}]})")},
        {"race", top_view(R"("size":[0.9,0.9],"controller":{"type":"vehicle","speed":9})", R"(,"gate":{"body":"sensor","visible":false,"size":[1,8]})",
            R"({"bounds":[0,0,40,30],"entities":[{"prefab":"wall","at":[20,15],"size":[20,12]},{"prefab":"hero","at":[20,4.5]},{"prefab":"gate","at":[24,4.5]},{"prefab":"gate","at":[36,24],"size":[8,1]},{"prefab":"gate","at":[4,24],"size":[8,1]},{"prefab":"flag","at":[8,4.5],"size":[1,8]}]})",
            R"({"when":{"event":"touch","a":"hero","b":"gate"},"do":[{"action":"destroy","target":"b"}]},
               {"when":{"event":"touch","a":"hero","b":"flag","stay":true},"if":[{"count":"gate","op":"==","value":0}],"do":[{"action":"win"}]})")},
        {"pong", top_view(R"("size":[0.6,3],"controller":{"type":"topdown","speed":10,"axis":"y"})", R"(,"cpu":{"size":[0.6,3],"body":"kinematic","behaviors":[{"type":"chase","target":"ball","speed":4,"axis":"y"}]},
                "left":{"body":"sensor","size":[0.4,16]},"right":{"body":"sensor","size":[0.4,16]},"ball":{"size":[0.6,0.6],"body":"kinematic","on_exit":"ignore","behaviors":[{"type":"bounce","speed":10,"direction":[-1,0.6]}]})",
            R"({"bounds":[0,0,28,16],"entities":[{"prefab":"wall","at":[14,0.25],"size":[28,0.5]},{"prefab":"wall","at":[14,15.75],"size":[28,0.5]},{"prefab":"hero","at":[1.5,8]},{"prefab":"cpu","at":[26.5,8]},{"prefab":"left","at":[0.25,8]},{"prefab":"right","at":[27.75,8]},{"prefab":"ball","at":[14,8]}]})",
            R"({"when":{"event":"touch","a":"ball","b":"left"},"do":[{"action":"add_var","var":"m","value":1},{"action":"destroy","target":"a"},{"action":"spawn","prefab":"ball","at":[14,8]}]},
               {"when":{"event":"touch","a":"ball","b":"right"},"do":[{"action":"add_var","var":"n","value":1},{"action":"destroy","target":"a"},{"action":"spawn","prefab":"ball","at":[14,8]}]},
               {"when":{"event":"condition"},"if":[{"var":"n","op":">=","value":5}],"do":[{"action":"win"}]},
               {"when":{"event":"condition"},"if":[{"var":"m","op":">=","value":5}],"do":[{"action":"lose"}]})")},
        {"two players", top_view(R"("size":[0.9,0.9],"controller":{"type":"topdown","speed":6})", R"(,"friend":{"size":[0.9,0.9],"controller":{"type":"topdown","speed":6,"player":2}},"plate":{"body":"sensor"})",
            R"({"bounds":[0,0,20,12],"entities":[{"prefab":"hero","at":[2,2]},{"prefab":"friend","at":[2,10]},{"prefab":"wall","at":[10,6],"size":[20,1]},{"prefab":"flag","at":[18,2]},{"prefab":"plate","at":[18,10]}]})",
            R"({"when":{"event":"touch","a":"hero","b":"flag"},"do":[{"action":"destroy","target":"b"}]},{"when":{"event":"touch","a":"friend","b":"plate"},"do":[{"action":"destroy","target":"b"}]},
               {"when":{"event":"condition"},"if":[{"count":"flag","op":"==","value":0},{"count":"plate","op":"==","value":0}],"do":[{"action":"win"}]})")},
        {"mouse", top_view(R"("size":[0.9,0.9],"controller":{"type":"topdown","speed":8,"mouse":true})", "",
            R"({"bounds":[0,0,24,16],"entities":[{"prefab":"hero","at":[2,2]},{"prefab":"flag","at":[20,14]},{"prefab":"wall","at":[12,6],"size":[1,12]}]})", kFinish)},
        {"lever and wait", top_view(R"("size":[0.9,0.9],"controller":{"type":"topdown","speed":6})", R"(,"lever":{"body":"sensor"},"door":{})",
            R"({"bounds":[0,0,20,10],"entities":[{"prefab":"hero","at":[2,5]},{"prefab":"lever","at":[6,8]},{"prefab":"door","at":[12,5],"size":[1,10]},{"prefab":"flag","at":[17,5]}]})",
            R"({"when":{"event":"touch","a":"hero","b":"lever","stay":true},"if":[{"pressed":"action"}],"do":[{"action":"destroy","target":"door"}]},
               {"when":{"event":"touch","a":"hero","b":"flag"},"do":[{"action":"popup","text":"!","at":"player"},{"action":"wait","seconds":2},{"action":"win"}]})")},
        {"ladders", platformer(R"({"prefab":"ground","at":[20,0.5],"size":[40,1]},{"prefab":"ground","at":[17,6.5],"size":[34,1]},{"prefab":"ladder","at":[34.5,4],"size":[1,6]},
                {"prefab":"hero","at":[20,1.5]},{"prefab":"flag","at":[3,7.5]})", kFinish, R"(,"ladder":{"body":"sensor","zone":{"type":"ladder"}})")},
        {"shaft", with_member(platformer(R"({"prefab":"ground","at":[20,0.5],"size":[40,1]},{"prefab":"hero","at":[20,1.5]},{"prefab":"ground","at":[16.5,8],"size":[1,10]},{"prefab":"ground","at":[23.5,6],"size":[1,10]},
                {"prefab":"ground","at":[30,10.5],"size":[12,1]},{"prefab":"flag","at":[33,11.5]})", kFinish), R"("wall_jump":true)")},
        {"wide gap", with_member(platformer(R"({"prefab":"ground","at":[7,0.5],"size":[14,1]},{"prefab":"ground","at":[32,0.5],"size":[16,1]},{"prefab":"hero","at":[3,1.5]},{"prefab":"flag","at":[36,1.5]})", kFinish),
                                 R"("speed":7,"dash":{"speed":22,"time":0.25})")},
        {"sea", platformer(R"({"prefab":"ground","at":[4,3.5],"size":[8,7]},{"prefab":"sea","at":[20,3.5],"size":[24,7]},{"prefab":"ground","at":[20,0.5],"size":[24,1]},{"prefab":"ground","at":[36,3.5],"size":[8,7]},
                {"prefab":"hero","at":[3,7.5]},{"prefab":"flag","at":[37,7.5]})", kFinish, R"(,"sea":{"body":"sensor","zone":{"type":"water"}})")},
    };
    for (const Case& c : cases) {
        for (const u64 seed : {1ULL, 2ULL}) {
            PlaytestConfig config = quick(300000u);
            config.seed = seed;
            const PlaytestReport r = run_playtest(compile(c.text), config);
            std::printf("%-16s %8llu ticks  %s %us\n", c.name, static_cast<unsigned long long>(r.total_ticks), r.all_levels_completed() ? "ok" : "??",
                        r.levels.empty() ? 0u : r.levels[0].completion_ticks / 60u);
            if (!r.ok() || !r.all_levels_completed() || r.diagnostics.has("soft_lock")) {
                std::fprintf(stderr, "[FAIL] %s:\n%s", c.name, r.diagnostics.to_text().c_str());
                ++test::g_failures;
            }
        }
    }
}

void test_traps() {
    // A pit that is too deep to jump out of, next to the way; the same one with a step or with spikes is fine.
    const auto pit = [](const std::string& more) {
        return platformer(R"({"prefab":"hero","at":[3,6.5]},{"prefab":"flag","at":[36,6.5]},{"prefab":"ground","at":[7,3],"size":[14,6]},{"prefab":"ground","at":[28,3],"size":[24,6]},
                             {"prefab":"ground","at":[15,0.5],"size":[2,1]})" + more,
                          kFinish + R"(,{"when":{"event":"touch","a":"hero","b":"spike"},"do":[{"action":"lose_life"}]})", R"(,"spike":{"body":"sensor","tag":"hazard"})");
    };
    expect(pit(""), "soft_lock", false);
    for (const char* more : {R"(,{"prefab":"spike","at":[15,1.5],"size":[2,1]})", R"(,{"prefab":"ground","at":[15,2],"size":[2,3]})"}) {
        const PlaytestReport r = run_playtest(compile(pit(more)), quick());
        CHECK(r.all_levels_completed() && !r.diagnostics.has("soft_lock"));
    }

    // A ball that cannot get lost needs no player.
    const auto bricks = [](const std::string& ball, const std::string& walls) {
        return top_view(R"("size":[3,0.5],"controller":{"type":"topdown","speed":10,"axis":"x"})",
            R"(,"ball":{"size":[0.5,0.5],"body":"kinematic",)" + ball + R"("behaviors":[{"type":"bounce","speed":10,"direction":[0.5,1]}]},"brick":{"size":[1.8,0.8]})",
            R"({"bounds":[0,0,20,16],"entities":[{"prefab":"hero","at":[10,1]},{"prefab":"ball","at":[10,3]},{"prefab":"brick","at":[2,12],"repeat":{"count":9,"step":[2,0]}})" + walls + "]}",
            R"({"when":{"event":"touch","a":"ball","b":"brick"},"do":[{"action":"destroy","target":"b"}]},
               {"when":{"event":"leave_bounds","a":"ball"},"do":[{"action":"lose_life"},{"action":"spawn","prefab":"ball","at":[10,3]}]},
               {"when":{"event":"condition"},"if":[{"count":"brick","op":"==","value":0}],"do":[{"action":"win"}]})");
    };
    expect(bricks(R"("on_exit":"clamp",)", ""), "plays_by_itself", false);
    const PlaytestReport fair = run_playtest(compile(bricks("", R"(,{"prefab":"wall","at":[0.25,8],"size":[0.5,16]},{"prefab":"wall","at":[19.75,8],"size":[0.5,16]},{"prefab":"wall","at":[10,15.75],"size":[20,0.5]})")), quick(300000u));
    CHECK(fair.ok() && fair.all_levels_completed() && !fair.diagnostics.has("plays_by_itself"));
}

void test_determinism() {
    const Blueprint bp = compile(blueprint_example());
    const PlaytestReport a = run_playtest(bp, quick());
    const PlaytestReport b = run_playtest(bp, quick());
    CHECK(a.to_json() == b.to_json() && a.total_ticks == b.total_ticks);
}

void test_duplicate_id() {
    Diagnostics d;
    Blueprint bp;
    std::string text(blueprint_example());
    const usize at = text.find("\"id\": \"");
    CHECK(at != std::string::npos);
    const usize from = at + 7u;
    const std::string id = text.substr(from, text.find('"', from) - from);
    const usize next = text.find("\"id\": \"", from);
    CHECK(next != std::string::npos);
    text.replace(next + 7u, text.find('"', next + 7u) - next - 7u, id);
    CHECK(load_blueprint(text, bp, d) && d.has("duplicate_id"));
}

// Gates that come back for the next lap; the finish counts only after all of them.
void test_laps() {
    const std::string gate = R"({"action":"spawn","prefab":"gate","at":)";
    const std::string text = top_view(R"("size":[0.9,0.9],"controller":{"type":"vehicle","speed":9})", R"(,"gate":{"body":"sensor"},"oil":{"body":"sensor"})",
        R"({"bounds":[0,0,30,20],"entities":[{"prefab":"wall","at":[15,10],"size":[14,6]},{"prefab":"hero","at":[12,3]},{"prefab":"oil","at":[20,3]},
            {"prefab":"gate","at":[26,10],"size":[6,1]},{"prefab":"gate","at":[4,10],"size":[6,1]},{"prefab":"flag","at":[15,3],"size":[1,5]}]})",
        R"({"when":{"event":"touch","a":"hero","b":"gate"},"do":[{"action":"destroy","target":"b"}]},
           {"when":{"event":"touch","a":"hero","b":"oil"},"do":[{"action":"sound","sound":"splash"}]},
           {"when":{"event":"touch","a":"hero","b":"flag"},"if":[{"count":"gate","op":"==","value":0}],"do":[{"action":"add_var","var":"n","value":1},)" +
            gate + "[26,10]}," + gate + R"([4,10]}]},
           {"when":{"event":"condition"},"if":[{"var":"n","op":">=","value":3}],"do":[{"action":"win"}]})");
    for (const u64 seed : {1ULL, 2ULL, 3ULL}) {
        PlaytestConfig config = quick(300000u);
        config.seed = seed;
        const PlaytestReport r = run_playtest(compile(text), config);
        CHECK(r.ok() && r.all_levels_completed());
    }
}

// Every game shipped with the engine must be free of errors and warnings and possible to finish.
void test_shipped_games(const char* picture_dir) {
    std::vector<std::pair<std::string, std::string>> games{{"example", std::string(blueprint_example())}};
    for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::path(reinterpret_cast<const char8_t*>(GEAI_GAMES_DIR)))) {
        const bool saved_values = entry.path().stem().extension() == ".kayit";  // Somebody has played here
        if (entry.path().extension() == ".json" && !saved_values) {
            games.emplace_back(entry.path().filename().string(), read_file(entry.path()));
        }
    }
    CHECK(games.size() >= 5u);
    for (const auto& [name, text] : games) {
        Diagnostics d;
        Blueprint bp;
        if (!load_blueprint(text, bp, d) || !d.items.empty()) {
            std::fprintf(stderr, "[FAIL] %s:\n%s", name.c_str(), d.to_text().c_str());
            ++test::g_failures;
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        const PlaytestReport r = run_playtest(bp);
        const f64 seconds = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
        std::printf("%-26s %8llu ticks %6.2f s", name.c_str(), static_cast<unsigned long long>(r.total_ticks), seconds);
        for (const LevelReport& l : r.levels) {
            std::printf("  L%u %s %us (%u)", l.level + 1u, l.completed ? "ok" : "??", l.completion_ticks / 60u, l.situations);
        }
        std::printf("\n");
        if (!r.all_levels_completed() || !r.diagnostics.items.empty()) {
            std::fprintf(stderr, "[FAIL] %s:\n%s", name.c_str(), r.diagnostics.to_text().c_str());
            ++test::g_failures;
        }
        if (picture_dir != nullptr) {
            GameRuntime game;
            CHECK(game.init(bp));
            for (const LevelReport& l : r.levels) {
                if (game.level() != l.level) {
                    game.load_level(l.level);
                }
                u32 left = l.completion_ticks / 2u;
                for (const InputRun& run : l.solution) {
                    for (u32 t = 0; t < run.ticks; ++t) {
                        (void)game.tick(run.input);
                        if (--left == 0u) {
                            observer::SoftwareRenderer canvas;
                            CHECK(draw_game(canvas, game, 640u, 360u));
                            CHECK(canvas.write_ppm((std::string(picture_dir) + "/" + name + std::to_string(l.level + 1u) + ".ppm").c_str()));
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    // Without arguments everything; in parts, the parts can run at the same time.
    const std::string part = argc > 1 ? argv[1] : "all";
    const bool all = part == "all";
    if (all || part == "findings") {
        test_findings();
        test_traps();
        test_determinism();
        test_duplicate_id();
        test_laps();
    }
    if (all || part == "kinds") {
        test_kinds_of_games();
    }
    if (all || part == "games") {
        test_shipped_games(argc > 2 ? argv[2] : nullptr);
    }
    CHECK(all || part == "findings" || part == "kinds" || part == "games");
    return test::finish("test_playtest");
}
