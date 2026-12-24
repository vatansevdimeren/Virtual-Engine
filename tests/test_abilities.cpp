#include "geai/game_view.hpp"
#include "game_support.hpp"

#include <vector>

// Guards with eyes, ammunition, doors that lead to each other, labels, bars, calculations, going on at a
// reached level, and the order in which rules see things.

namespace {

bool reports(const std::string& text, std::string_view code) {
    Blueprint bp;
    Diagnostics d;
    (void)load_blueprint(text, bp, d);
    for (const Diagnostic& x : d.items) {
        if (x.code == code) {
            return true;
        }
    }
    std::fprintf(stderr, "       no \"%s\" in:\n%s", std::string(code).c_str(), d.to_text().c_str());
    return false;
}

bool heard(const GameRuntime& game, std::string_view sound) {
    for (const Effect& e : game.effects()) {
        if (e.type == EffectType::Sound && game.blueprint().sounds[e.index].name == sound) {
            return true;
        }
    }
    return false;
}

std::string with(std::string text, std::string_view from, std::string_view to) {
    const usize at = text.find(from);
    CHECK(at != std::string::npos);
    return at == std::string::npos ? text : text.replace(at, from.size(), to);
}

const std::string kTopHero = R"({"prefab":"hero","at":[5.5,5.5]})";

// ----------------------------------------------------------------------------
// Rules
// ----------------------------------------------------------------------------

void test_rules_see_the_event() {
    // Two rules that switch a lamp on and off do not undo each other.
    const std::string lamp = R"("off":{"body":"sensor"},"on":{"body":"sensor"})";
    const std::string toggle = R"({"when":{"event":"touch","a":"hero","b":"off"},"do":[{"action":"become","target":"b","prefab":"on"}]},
        {"when":{"event":"touch","a":"hero","b":"on"},"do":[{"action":"become","target":"b","prefab":"off"}]})";
    Sim s(top_game(lamp, kTopHero + R"(,{"prefab":"off","at":[8.5,5.5]})", toggle));
    s.run(60, BUTTON_RIGHT);
    CHECK(s.count("on") == 1u && s.count("off") == 0u);

    // The thing is gone after the wait, but its place is known: this is how something comes back.
    Sim back(top_game(R"("coin":{"body":"sensor"})", kTopHero + R"(,{"prefab":"coin","at":[7.5,5.5]})",
                      R"({"when":{"event":"touch","a":"hero","b":"coin"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"n","value":1},
                          {"action":"wait","seconds":1},{"action":"spawn","prefab":"coin","at":"b"}]})"));
    back.run(40, BUTTON_RIGHT);
    CHECK(back.count("coin") == 0u && back.var() == 1);
    back.run(60);
    CHECK(back.count("coin") == 1u && near(back.pos("coin").x, 7.5f) && near(back.pos("coin").y, 5.5f));

    // A player who becomes something else stays wounded.
    Sim hurt(with(top_game(R"("big":{"size":[1,1],"health":5,"controller":{"type":"topdown"}},"cap":{"body":"sensor"},"spike":{"body":"sensor"})",
                           kTopHero + R"(,{"prefab":"spike","at":[7.5,5.5]},{"prefab":"cap","at":[10.5,5.5]})",
                           R"({"when":{"event":"touch","a":"hero","b":"spike"},"do":[{"action":"damage","target":"a","value":2}]},
                              {"when":{"event":"touch","a":"hero","b":"cap"},"do":[{"action":"become","target":"a","prefab":"big"}]})"),
                  R"("hero":{"size":[1,1])", R"("hero":{"size":[1,1],"health":5)"));
    hurt.run(80, BUTTON_RIGHT);
    CHECK(hurt.count("big") == 1u && hurt.game.actor(hurt.game.player())->health == 3);

    CHECK(reports(top_game(R"("coin":{"body":"sensor"})", kTopHero + R"(,{"prefab":"coin","at":[7.5,5.5]})",
                           R"({"when":{"event":"touch","a":"hero","b":"coin"},"do":[{"action":"destroy","target":"b"}]},
                              {"when":{"event":"touch","a":"hero","b":"coin"},"do":[{"action":"add_var","var":"n","value":1}]})"),
                  "rule_shadowed"));
}

void test_calculations() {
    const auto after = [](const std::string& actions) {
        Sim s(top_game("", kTopHero, R"({"when":{"event":"key","button":"action"},"do":[)" + actions + "]}"));
        s.run(1, BUTTON_ACTION);
        return s.var();
    };
    const std::string set = R"({"action":"set_var","var":"n","value":17},)";
    CHECK(after(set + R"({"action":"sub_var","var":"n","value":20})") == -3);
    CHECK(after(set + R"({"action":"mul_var","var":"n","value":3})") == 51);
    CHECK(after(set + R"({"action":"div_var","var":"n","value":5})") == 3);
    CHECK(after(set + R"({"action":"div_var","var":"n","value":0})") == 17);
    CHECK(after(set + R"({"action":"sub_var","var":"n","value":"n"})") == 0);
    // No overflow, whatever the numbers are.
    const std::string big = R"({"action":"set_var","var":"n","value":1000000},{"action":"mul_var","var":"n","value":1000000},{"action":"mul_var","var":"n","value":"n"})";
    CHECK(after(big) > 0);
    CHECK(after(big + R"(,{"action":"mul_var","var":"n","value":-1},{"action":"mul_var","var":"n","value":1000000},{"action":"div_var","var":"n","value":-1})") > 0);

    // Damage and healing by a variable.
    Sim s(top_game(R"("rock":{"health":50})", kTopHero + R"(,{"prefab":"rock","at":[15,15]})",
                   R"({"when":{"event":"level_start"},"do":[{"action":"set_var","var":"n","value":30}]},
                      {"when":{"event":"key","button":"action"},"do":[{"action":"damage","target":"rock","value":"n"}]},
                      {"when":{"event":"key","button":"fire"},"do":[{"action":"heal","target":"rock","value":[7,7]}]})"));
    s.run(2);
    s.run(1, BUTTON_ACTION);
    CHECK(s.game.actor_at(s.dense("rock")).health == 20);
    s.run(1, BUTTON_FIRE);
    CHECK(s.game.actor_at(s.dense("rock")).health == 27);
}

void test_touch_end() {
    // A pressure plate: the gate is open as long as somebody stands on it.
    Sim s(top_game(R"("plate":{"body":"sensor"},"ghost":{"body":"sensor"})", kTopHero + R"(,{"prefab":"plate","at":[8.5,5.5]})",
                   R"({"when":{"event":"touch","a":"hero","b":"plate"},"do":[{"action":"add_var","var":"n","value":1}]},
                      {"when":{"event":"touch_end","a":"hero","b":"plate"},"do":[{"action":"add_var","var":"n","value":10}]},
                      {"when":{"event":"key","button":"action"},"do":[{"action":"destroy","target":"plate"}]})"));
    s.run(30, BUTTON_RIGHT);
    CHECK(s.var() == 1);
    s.run(60);
    CHECK(s.var() == 1);
    s.run(60, BUTTON_RIGHT);
    CHECK(s.var() == 11);
    s.run(66, BUTTON_LEFT);
    CHECK(s.var() == 12);
    s.run(2, BUTTON_ACTION);  // Destroyed under the feet
    s.run(3);
    CHECK(s.var() == 22);
    CHECK(reports(top_game("", kTopHero, R"({"when":{"event":"touch_end","a":"hero"},"do":[{"action":"win"}]})"), "missing_member"));
}

void test_health_condition() {
    const std::string boss = R"("boss":{"health":10,"body":"sensor"})";
    Sim s(top_game(boss, kTopHero + R"(,{"prefab":"boss","at":[20,10]})",
                   R"({"when":{"event":"key","button":"action"},"do":[{"action":"damage","target":"boss","value":4}]},
                      {"when":{"event":"condition"},"if":[{"health":"boss","op":"<=","value":5}],"do":[{"action":"add_var","var":"n","value":1}]})"));
    s.run(3);
    s.run(1, BUTTON_ACTION);
    s.run(3);
    CHECK(s.var() == 0);
    s.run(1, BUTTON_ACTION);
    s.run(30);
    CHECK(s.var() == 1);  // Once, when it becomes true
    CHECK(reports(top_game(boss, kTopHero + R"(,{"prefab":"boss","at":[20,10]})",
                           R"({"when":{"event":"level_start"},"if":[{"health":"a","op":"<","value":5}],"do":[{"action":"win"}]})"),
                  "no_such_party"));
}

void test_linked_doors() {
    const std::string door = R"("door":{"body":"sensor"})";
    const std::string rule = R"({"when":{"event":"touch","a":"hero","b":"door"},"do":[{"action":"add_var","var":"n","value":1},{"action":"teleport","target":"a","to":"link"}]})";
    const std::string doors = R"(,{"prefab":"door","at":[8.5,5.5],"id":"in","to":"out"},{"prefab":"door","at":[30.5,15.5],"id":"out","to":"in"})";
    Sim s(top_game(door, kTopHero + doors, rule));
    s.run(40, BUTTON_RIGHT);
    s.run(120);  // Stands in the other door, which does not send it back
    CHECK(s.pos("hero").x > 29.0f && near(s.pos("hero").y, 15.5f, 0.6f) && s.var() == 1);
    s.run(40, BUTTON_RIGHT);
    s.run(60, BUTTON_LEFT);  // Left it and comes again
    CHECK(s.pos("hero").x < 20.0f && s.var() == 2);

    CHECK(reports(top_game(door, kTopHero + R"(,{"prefab":"door","at":[8.5,5.5],"to":"nowhere"})", rule), "unknown_id"));
    CHECK(reports(top_game(door, kTopHero + R"(,{"prefab":"door","at":[8.5,5.5],"id":"x"},{"prefab":"door","at":[9.5,5.5],"id":"x"})", rule), "duplicate_id"));
    CHECK(reports(top_game(door, kTopHero + R"(,{"prefab":"door","at":[8.5,5.5],"id":"x","repeat":{"count":2,"step":[1,0]}})", rule), "repeated_id"));
    CHECK(reports(top_game(door, kTopHero + R"(,{"prefab":"door","at":[8.5,5.5]})", rule), "no_links"));
    const std::string stay = with(rule, R"("b":"door")", R"("b":"door","stay":true)");
    CHECK(reports(top_game(door, kTopHero + doors, stay), "link_every_tick"));
    Blueprint fine;
    Diagnostics none;
    CHECK(load_blueprint(top_game(door, kTopHero + doors, with(stay, R"("do")", R"("if":[{"pressed":"action"}],"do")")), fine, none) &&
          std::none_of(none.items.begin(), none.items.end(), [](const Diagnostic& i) { return i.code == "link_every_tick"; }));

    // A door that leads nowhere sends nobody back.
    const std::string one_way = R"(,{"prefab":"door","at":[8.5,5.5],"to":"out"},{"prefab":"door","at":[30.5,15.5],"id":"out"})";
    CHECK(!reports(top_game(door, kTopHero + one_way, stay), "link_every_tick"));

    // Who arrives beside the door has not touched it.
    Sim beside(top_game(door, kTopHero + doors, with(rule, R"("to":"link")", R"("to":"link","offset":[3,0])") +
                        R"(,{"when":{"event":"touch_end","a":"hero","b":"door"},"do":[{"action":"add_var","var":"n","value":10}]})"));
    beside.run(40, BUTTON_RIGHT);
    beside.run(60);
    CHECK(beside.var() == 11 && beside.pos("hero").x > 32.0f);
}

// ----------------------------------------------------------------------------
// Weapons and creatures
// ----------------------------------------------------------------------------

void test_ammunition() {
    const std::string text = with(top_game(R"("shot":{"body":"sensor","size":[0.2,0.2]})", kTopHero,
                                           R"({"when":{"event":"level_start"},"do":[{"action":"set_var","var":"n","value":5}]})"),
                                  R"("controller":{)", R"("weapon":{"projectile":"shot","speed":1,"cooldown":0.1,"ammo":"n","ammo_per_shot":2},"controller":{)");
    Sim s(text);
    s.run(2);
    s.run(60, BUTTON_FIRE);
    CHECK(s.count("shot") == 2u && s.var() == 1);
    s.run(2);
    bool click = false;
    for (u32 i = 0; i < 10u; ++i) {
        s.run(1, BUTTON_FIRE);
        click = click || heard(s.game, "click");
    }
    CHECK(click && s.count("shot") == 2u);
    CHECK(reports(with(text, R"("ammo":"n",)", ""), "missing_member"));
    CHECK(reports(with(text, R"("ammo":"n",)", R"("ammo":"lives",)"), "read_only_variable"));
}

void test_eyes() {
    const auto guard = [](const std::string& members, const std::string& more) {
        return top_game(R"("guard":{"body":"kinematic","behaviors":[{"type":"chase","speed":2,"radius":15)" + members + "}]}",
                        R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"guard","at":[12.5,5.5]})" + more);
    };
    const std::string wall = R"(,{"prefab":"wall","at":[9.5,5.5],"size":[1,4]})";
    const auto moved = [&](const std::string& text) {
        Sim s(text);
        s.run(60);
        return (s.pos("guard") - Vec2{12.5f, 5.5f}).length() > 0.5f;
    };
    CHECK(moved(guard("", wall)));  // Feels the hero through the wall, as before
    CHECK(!moved(guard(R"(,"sight":"clear")", wall)));
    CHECK(moved(guard(R"(,"sight":"clear")", "")));
    // Creatures look to the right at the start, and the hero is on the left.
    CHECK(!moved(guard(R"(,"view_angle":90)", "")));
    Sim ahead(with(guard(R"(,"view_angle":90)", ""), "[12.5,5.5]", "[2.5,5.5]"));  // Now it is in front
    ahead.run(60);
    CHECK(ahead.pos("guard").x > 3.0f);
    CHECK(reports(guard(R"(,"sight":"far")", ""), "unknown_value"));

    // Who has seen the hero looks at them, and does not forget them because of the patrol.
    for (const bool chase_first : {false, true}) {
        const std::string patrol = R"({"type":"patrol","axis":"x","speed":1,"range":2})";
        const std::string chase = R"({"type":"chase","speed":4,"radius":12,"sight":"clear","view_angle":90})";
        Sim s(top_game(R"("guard":{"body":"kinematic","behaviors":[)" + (chase_first ? chase + "," + patrol : patrol + "," + chase) + "]}",
                       R"({"prefab":"hero","at":[13,3]},{"prefab":"guard","at":[8,3]})"));
        s.run(120, BUTTON_UP);
        s.run(180);
        CHECK((s.pos("guard") - s.pos("hero")).length() < 1.6f);
    }
    // Before that it patrols, and one that walks up and down does not look to the side first.
    Sim calm(top_game(R"("guard":{"body":"kinematic","behaviors":[{"type":"patrol","axis":"y","speed":1,"range":2},{"type":"chase","speed":4,"radius":12,"view_angle":90}]})",
                      R"({"prefab":"hero","at":[13,8]},{"prefab":"guard","at":[8,8]})"));
    calm.run(200);
    CHECK(near(calm.pos("guard").x, 8.0f));
}

// Patrol and chase together: the order in the list does not matter, and the eyes go where the feet go.
void test_patrol_and_chase() {
    const auto game = [](bool swapped, const std::string& one, const std::string& two, const std::string& more, const std::string& entities) {
        return top_game(R"("shot":{"body":"sensor","behaviors":[{"type":"lifetime","seconds":0.4}]},"g":{"body":"kinematic","behaviors":[)" +
                            (swapped ? two + "," + one : one + "," + two) + more + "]}", entities);
    };
    for (const bool swapped : {false, true}) {
        // The chase only follows up and down. At the same height it has nothing to do, and the patrol goes on.
        Sim level(game(swapped, R"({"type":"patrol","axis":"x","speed":3,"range":3})", R"({"type":"chase","axis":"y","speed":2})",
                       R"(,{"type":"shoot","projectile":"shot","speed":8,"every":0.5,"aim":"facing"})", R"({"prefab":"hero","at":[30,8]},{"prefab":"g","at":[15,5]})"));
        level.run(200);
        u32 wrong = 0u;
        for (u32 i = 0; i < 400u; ++i) {
            const f32 x = level.pos("g").x;
            level.run(1);
            const f32 way = level.pos("g").x - x;
            wrong += std::fabs(way) > 0.001f && way * level.game.actor_at(level.dense("g")).facing.x <= 0.0f ? 1u : 0u;
        }
        CHECK(wrong == 0u);

        // It does not lose sight of the hero in every second tick.
        Sim across(game(swapped, R"({"type":"patrol","axis":"x","speed":1})", R"({"type":"chase","axis":"y","speed":2,"radius":20,"view_angle":90})", "",
                        R"({"prefab":"hero","at":[24,10]},{"prefab":"g","at":[12,5]})"));
        across.run(120);
        CHECK(near(across.pos("g").y, 9.0f, 0.1f));

        for (const char* view : {"90", "180", "360"}) {
            Sim shy(game(swapped, R"({"type":"patrol","axis":"x","speed":1})",
                         std::string(R"({"type":"chase","speed":4,"radius":8,"away":true,"view_angle":)") + view + "}", "",
                         R"({"prefab":"hero","at":[25,5]},{"prefab":"g","at":[20,5]})"));
            shy.run(180);
            CHECK(shy.pos("g").x < 17.5f);
        }
    }
    // Without a patrol: who walks away from the hero does not see them, not even at the very start.
    for (const char* walk : {R"({"type":"linear","velocity":[-2,0]})", R"({"type":"bounce","speed":2,"direction":[-1,0]})"}) {
        Sim s(game(false, walk, R"({"type":"chase","speed":4,"radius":8,"view_angle":90})", "", R"({"prefab":"hero","at":[35,5]},{"prefab":"g","at":[30,5]})"));
        s.run(60);
        CHECK(near(s.pos("g").x, 28.0f, 0.1f));
    }
}

// A crate on its way stays where it belongs when it becomes something else or somebody is in the way.
void test_crates() {
    const auto grid = [](const std::string& prefabs, const std::string& entities, const std::string& rules) {
        return with(top_game(prefabs, entities, rules), R"({"type":"topdown","speed":6})", R"({"type":"grid","cell":1,"step":0.15})");
    };
    for (const char* body : {"sensor", "kinematic", "static"}) {
        const std::string things = std::string(R"("crate":{"body":"dynamic","size":[0.9,0.9]},"hole":{"body":"sensor","size":[0.9,0.9]},"bridge":{"size":[0.9,0.9],"body":")") + body + "\"}";
        Sim s(grid(things, R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"crate","at":[6.5,5.5]},{"prefab":"hole","at":[7.5,5.5]})",
                   R"({"when":{"event":"touch","a":"crate","b":"hole"},"do":[{"action":"destroy","target":"b"},{"action":"become","target":"a","prefab":"bridge"}]},
                      {"when":{"event":"key","button":"action"},"do":[{"action":"become","target":"bridge","prefab":"crate"}]})"));
        s.run(8, BUTTON_RIGHT);
        s.run(120);
        CHECK(s.count("bridge") == 1u && near(s.pos("bridge").x, 7.5f) && near(s.pos("bridge").y, 5.5f));
        s.run(1, BUTTON_ACTION);
        s.run(60);
        CHECK(near(s.pos("crate").x, 7.5f) && near(s.pos("crate").y, 5.5f));
    }
    const std::string crate = R"("crate":{"body":"dynamic","size":[0.9,0.9]},"beast":{"body":"kinematic","size":[0.9,0.9]})";
    Sim blocked(grid(crate, R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"crate","at":[6.5,5.5]},{"prefab":"beast","at":[7.5,5.5]})", ""));
    blocked.run(60, BUTTON_RIGHT);
    CHECK(near(blocked.pos("crate").x, 6.5f) && near(blocked.pos("crate").y, 5.5f) && near(blocked.pos("hero").x, 5.5f));
    // Two people who want into the same cell, one of them with a crate.
    for (const u32 delay : {0u, 1u, 3u}) {
        Sim two(grid(R"("crate":{"body":"dynamic","size":[0.9,0.9]},"other":{"size":[1,1],"controller":{"type":"grid","cell":1,"step":0.15,"player":2}})",
                               R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"crate","at":[6.5,5.5]},{"prefab":"other","at":[8.5,5.5]})", ""));
        for (u32 i = 0; i < 40u; ++i) {
            InputFrame in{};
            in.buttons = i >= delay && i < delay + 3u ? static_cast<u16>(BUTTON_RIGHT) : static_cast<u16>(0u);
            in.buttons2 = i < 3u ? static_cast<u16>(BUTTON_LEFT) : static_cast<u16>(0u);
            (void)two.game.tick(in);
        }
        const f32 x = two.pos("crate").x;
        CHECK((near(x, 6.5f, 0.001f) || near(x, 7.5f, 0.001f)) && near(two.pos("crate").y, 5.5f, 0.001f));
    }
    // Somebody follows into the cell that the crate is just leaving.
    for (u32 delay = 0; delay < 14u; ++delay) {
        const std::string text = top_game(R"("crate":{"body":"dynamic","size":[0.9,0.9]},"other":{"size":[0.9,0.9],"controller":{"type":"grid","cell":1,"step":0.15,"player":2}})",
                                          R"({"prefab":"hero","at":[7.5,3.5]},{"prefab":"other","at":[6.5,4.5]},{"prefab":"crate","at":[6.5,3.5]})");
        Sim two(with(text, R"("size":[1,1],"controller":{"type":"topdown","speed":6})", R"("size":[0.9,0.9],"controller":{"type":"grid","cell":1,"step":0.15})"));
        for (u32 i = 0; i < 90u; ++i) {
            InputFrame in{};
            in.buttons = i == delay ? static_cast<u16>(BUTTON_LEFT) : static_cast<u16>(0u);
            in.buttons2 = i < 3u ? static_cast<u16>(BUTTON_DOWN) : static_cast<u16>(0u);
            (void)two.game.tick(in);
        }
        const f32 x = two.pos("crate").x;  // In whatever cell, but in the middle of it
        CHECK(near(x - std::floor(x), 0.5f, 0.002f) && near(two.pos("crate").y - std::floor(two.pos("crate").y), 0.5f, 0.002f));
    }
    // One that lies between two cells is back on the grid with the next push.
    Sim askew(grid(crate, R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"crate","at":[6.5,5.7]})", ""));
    askew.run(8, BUTTON_RIGHT);
    askew.run(60);
    CHECK(near(askew.pos("crate").x, 7.5f) && near(askew.pos("crate").y, 5.5f));
}

// Pushing a crate is one touch, at every speed, although the crate runs ahead of the pusher all the time.
void test_touching_crates() {
    for (const bool side : {false, true}) {
        for (const char* speed : {"3", "6", "8", "10", "16"}) {
            const std::string crate = R"("crate":{"body":"dynamic"})";
            const std::string rules = R"({"when":{"event":"touch","a":"hero","b":"crate"},"do":[{"action":"add_var","var":"n","value":1}]},
                {"when":{"event":"touch_end","a":"hero","b":"crate"},"do":[{"action":"add_var","var":"n","value":100}]})";
            const std::string things = R"({"prefab":"hero","at":[3,1.5]},{"prefab":"crate","at":[6.2,1.5]})";
            Sim s(with(side ? side_game(crate, things, rules) : top_game(crate, things, rules), R"("speed":6)", std::string("\"speed\":") + speed));
            s.run(100, BUTTON_RIGHT);
            CHECK(s.var() == 1 && s.pos("crate").x > 6.5f);
            s.run(60, BUTTON_LEFT);
            CHECK(s.var() == 101);
        }
    }
    // Neither do shots pass by unnoticed.
    for (const char* speed : {"8", "16", "24"}) {
        Sim s(top_game(std::string(R"("crate":{"body":"dynamic"},"shot":{"body":"kinematic","size":[0.2,0.2],"destroy_on_solid":true,"behaviors":[{"type":"linear","velocity":[)") + speed + ",0]}]}",
                       kTopHero + R"(,{"prefab":"shot","at":[10,10]},{"prefab":"crate","at":[14.3,10]})",
                       R"({"when":{"event":"touch","a":"shot","b":"crate"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"n","value":1}]})"));
        s.run(60);
        CHECK(s.var() == 1 && s.count("crate") == 0u);
    }
}

// A dash into a crate and a belt that carries both are one touch, too.
void test_touching_by_dash_and_belt() {
    const std::string rules = R"({"when":{"event":"touch","a":"hero","b":"crate"},"do":[{"action":"add_var","var":"n","value":1}]},
        {"when":{"event":"touch_end","a":"hero","b":"crate"},"do":[{"action":"add_var","var":"n","value":1000}]})";
    for (const char* speed : {"9", "12", "15"}) {
        for (const char* x : {"7.2", "8", "9"}) {
            Sim s(with(top_game(R"("crate":{"body":"dynamic"})", kTopHero + R"(,{"prefab":"crate","at":[)" + x + ",5.5]}", rules), R"("speed":6)",
                       std::string(R"("speed":6,"dash":{"speed":)") + speed + R"(,"time":0.15,"cooldown":0.6,"button":"action"})"));
            s.run(5, BUTTON_RIGHT);
            i32 before = 0;
            bool early = false;
            for (u32 i = 0; i < 100u; ++i) {
                s.run(1, BUTTON_RIGHT | BUTTON_ACTION);
                early = early || (s.var() / 1000 > before / 1000 && s.pos("crate").x - s.pos("hero").x - 1.0f < 0.99f);
                before = s.var();
            }
            CHECK(!early && s.var() % 1000 >= 1);
        }
    }
    for (const char* speed : {"2", "5", "7"}) {
        Sim s(side_game(std::string(R"("belt":{"conveyor":)") + speed + R"(},"crate":{"body":"dynamic"})",
                        R"({"prefab":"belt","at":[20,1.5],"size":[40,1]},{"prefab":"hero","at":[5,2.5]},{"prefab":"crate","at":[6,2.5]})", rules));
        s.run(150);
        CHECK(s.var() % 1000 == 1);
    }
}

// Whatever destroys a thing: "destroyed" and "touch_end" follow, each of them once.
void test_ends_of_things() {
    const std::string things = R"("plate":{"body":"sensor"},"x":{"body":"sensor"},"gate":{})";
    const std::string entities = kTopHero + R"(,{"prefab":"plate","at":[5.5,5.5]},{"prefab":"x","at":[5.5,5.5]},{"prefab":"gate","at":[20,10]})";
    Sim s(top_game(things, entities, R"({"when":{"event":"touch_end","a":"hero","b":"x"},"do":[{"action":"add_var","var":"n","value":1000}]},
        {"when":{"event":"touch_end","a":"hero","b":"plate"},"do":[{"action":"add_var","var":"n","value":100},{"action":"destroy","target":"x"}]},
        {"when":{"event":"destroyed","a":"gate"},"do":[{"action":"add_var","var":"n","value":10}]},
        {"when":{"event":"key","button":"action"},"do":[{"action":"add_var","var":"n","value":1}]},
        {"when":{"event":"condition"},"if":[{"var":"n","op":"==","value":1}],"do":[{"action":"destroy","target":"gate"},{"action":"destroy","target":"plate"}]})"));
    s.run(5);
    s.run(1, BUTTON_ACTION);
    s.run(5);
    CHECK(s.var() == 1111 && s.count("gate") + s.count("plate") + s.count("x") == 0u);
}

void test_wounds() {
    const std::string star = R"("star":{"size":[1,1],"controller":{"type":"topdown"}})";
    const auto game = [&](const std::string& between) {
        Sim s(with(top_game(star, kTopHero, R"({"when":{"event":"key","button":"fire"},"do":[{"action":"damage","target":"hero","value":3}]},
            {"when":{"event":"key","button":"action"},"do":[{"action":"become","target":"hero","prefab":"star"},)" + between + R"({"action":"wait","seconds":0.1},{"action":"become","target":"star","prefab":"hero"}]})"),
                   R"("hero":{"size":[1,1])", R"("hero":{"size":[1,1],"health":5)"));
        s.run(1, BUTTON_FIRE);
        s.run(1);
        s.run(1, BUTTON_ACTION);
        s.run(20);
        CHECK(s.count("hero") == 1u);
        return s.game.actor(s.game.player())->health;
    };
    CHECK(game("") == 2);  // The other form has only 1 health, but nothing is forgotten
    CHECK(game(R"({"action":"heal","target":"star","value":2},)") == 4);
}

void test_spring_under_a_load() {
    const auto sounds = [](const std::string& more) {
        Sim s(side_game(R"("crate":{"body":"dynamic"},"pad":{"spring":3,"size":[2,1]})",
                        R"({"prefab":"pad","at":[20,1.5]},{"prefab":"crate","at":[20,2.5]})" + more));
        u32 n = 0u;
        for (u32 i = 0; i < 300u; ++i) {
            s.run(1);
            n += heard(s.game, "bounce") || heard(s.game, "spring") ? 1u : 0u;
        }
        return n;
    };
    const u32 open = sounds(R"(,{"prefab":"hero","at":[5,1.5]})");
    const u32 shut = sounds(R"(,{"prefab":"hero","at":[20,3.5]})");  // It stands on the crate
    CHECK(open >= 2u && open < 20u && shut <= 1u);
}

// ----------------------------------------------------------------------------
// Picture
// ----------------------------------------------------------------------------

u32 pixels_of(const observer::SoftwareRenderer& canvas, observer::Color c) {
    u32 n = 0u;
    const std::span<const u8> p{canvas.data(), static_cast<usize>(canvas.width()) * canvas.height() * 3u};
    for (usize i = 0; i + 2u < p.size(); i += 3u) {
        n += p[i] == c.r && p[i + 1u] == c.g && p[i + 2u] == c.b ? 1u : 0u;
    }
    return n;
}

void test_labels_and_bars() {
    const std::string text = top_game(R"("sign":{"body":"sensor","text":"Price {n}","text_color":"#ff00fe","text_at":"above"},
        "boss":{"body":"sensor","health":10,"health_bar":true},"note":{"body":"sensor","visible":false,"text":"X","text_color":"#00fffe","text_size":3})",
                                      kTopHero + R"(,{"prefab":"sign","at":[10,10]},{"prefab":"sign","at":[20,10],"text":"Other"},
        {"prefab":"note","at":[30,10]},{"prefab":"boss","at":[30,5]})",
                                      R"({"when":{"event":"key","button":"action"},"do":[{"action":"damage","target":"boss","value":6}]},
        {"when":{"event":"key","button":"fire"},"do":[{"action":"destroy","target":"boss"}]})");
    const std::string hud = R"("hud":[{"bar_of":"boss","text":"Boss","color":"#fe01fe"},{"text":"Only","color":"#01fe01","if":[{"var":"n","op":">","value":3}]},
        {"text":"Later","color":"#0101fe","levels":[1],"if":[{"count":"boss","op":"==","value":0}]}],"rules")";
    Sim s(with(text, "\"rules\"", hud));
    observer::SoftwareRenderer canvas;
    const auto draw = [&] { CHECK(draw_game(canvas, s.game, 640u, 360u)); };
    draw();
    CHECK(pixels_of(canvas, {255, 0, 254}) > 40u && pixels_of(canvas, {0, 255, 254}) > 20u);
    CHECK(s.game.label(s.dense("sign")) == "Price {n}");
    Sim shop(top_game(R"("item":{"body":"sensor"},"sold":{"body":"sensor","text":"SOLD"},"tree":{"body":"sensor"})",
                      kTopHero + R"(,{"prefab":"item","at":[10,10],"text":"10 gold"})",
                      R"({"when":{"event":"key","button":"action"},"do":[{"action":"become","target":"item","prefab":"sold"}]},
                         {"when":{"event":"key","button":"fire"},"do":[{"action":"become","target":"sold","prefab":"tree"}]})"));
    CHECK(shop.game.label(shop.dense("item")) == "10 gold");
    shop.run(1, BUTTON_ACTION);
    CHECK(shop.game.label(shop.dense("sold")) == "SOLD");
    shop.run(1, BUTTON_FIRE);
    CHECK(shop.game.label(shop.dense("tree")).empty());
    CHECK(pixels_of(canvas, {254, 1, 254}) > 0u && pixels_of(canvas, {1, 254, 1}) == 0u && pixels_of(canvas, {1, 1, 254}) == 0u);
    const u32 full = pixels_of(canvas, {240, 200, 80});
    s.run(1, BUTTON_ACTION);
    s.game.set_variable(0u, 4);
    draw();
    CHECK(pixels_of(canvas, {240, 200, 80}) > full);  // The bar over it, less than half full
    CHECK(pixels_of(canvas, {1, 254, 1}) > 0u);
    s.run(1, BUTTON_FIRE);
    s.run(2);
    draw();
    CHECK(pixels_of(canvas, {254, 1, 254}) == 0u && pixels_of(canvas, {1, 1, 254}) > 0u);

    // A text that is too long for the picture is broken, and not cut off.
    const std::string longer = "word word word word word word word word word word word word word word word word word word word word word word word word word word word end";
    Sim wide(with(text, "\"rules\"", "\"hud\":[{\"text\":\"" + longer + "\",\"color\":\"#01fe01\"}],\"rules\""));
    CHECK(draw_game(canvas, wide.game, 640u, 360u));
    const std::span<const u8> p{canvas.data(), static_cast<usize>(canvas.width()) * canvas.height() * 3u};
    u32 lowest = 0u;
    for (u32 y = 0; y < 360u; ++y) {
        for (u32 x = 0; x < 640u; ++x) {
            const usize at = (static_cast<usize>(y) * 640u + x) * 3u;
            lowest = p[at] == 1u && p[at + 1u] == 254u && p[at + 2u] == 1u ? y : lowest;
        }
    }
    CHECK(lowest > 20u && lowest < 80u);

    // A label stands above the picture of the thing, also if that is larger than its box.
    for (const char* view : {"top", "side"}) {
        for (const char* size : {"", R"(,"size":[1,1.45])", R"(,"size":[1,2.5])", R"(,"size":[1,3])"}) {
            for (const char* body : {"kinematic", "static"}) {
                const std::string giant = std::string(R"({"format":"geai.blueprint/1","title":"T","settings":{"view":")") + view +
                    R"(","view_size":[40,22.5]},"sprites":{"s":{"frames":[["g"]],"colors":{"g":"#01fe01"}}},
                    "prefabs":{"hero":{"size":[1,1],"controller":{"type":"topdown"}},"big":{"body":")" + body +
                    R"(","gravity_scale":0,"size":[1,1],"sprite":"s","sprite_scale":3,"text":"Hi","text_color":"#ff00fe","text_at":"above"}},
                    "levels":[{"bounds":[0,0,40,22.5],"entities":[{"prefab":"hero","at":[3,3]},{"prefab":"big","at":[20,10])" + size + R"(}]}],"rules":[]})";
                Sim big(giant);
                CHECK(draw_game(canvas, big.game, 640u, 360u));
                u32 text_ends = 0u;
                u32 picture_starts = 360u;
                for (u32 i = 0; i < 640u * 360u; ++i) {
                    const u8* c = canvas.data() + static_cast<usize>(i) * 3u;
                    text_ends = c[0] == 255u && c[1] == 0u && c[2] == 254u ? i / 640u : text_ends;
                    picture_starts = c[0] == 1u && c[1] == 254u && c[2] == 1u ? std::min(picture_starts, i / 640u) : picture_starts;
                }
                CHECK(text_ends > 0u && picture_starts < 360u && text_ends < picture_starts && picture_starts - text_ends < 12u);
            }
        }
    }

    // The bar of a pressed or random thing would change the game while drawing.
    for (const char* wrong : {R"({"pressed":"fire"})", R"({"chance":0.5})", R"({"health":"a","op":"<","value":2})", R"({"var":"n","op":"<","value":[1,3]})"}) {
        CHECK(reports(with(text, "\"rules\"", std::string(R"("hud":[{"text":"x","if":[)") + wrong + R"(]}],"rules")"), "bad_hud_condition"));
    }
}

// Two people: both are in the picture, and if that is impossible at least the first one.
void test_camera_for_two() {
    const auto game = [](const char* x) {
        return with(with(top_game(R"("other":{"size":[1,1],"controller":{"type":"topdown","player":2}})",
                                  std::string(R"({"prefab":"hero","at":[5,5]},{"prefab":"other","at":[)") + x + ",5]}"),
                         "[0,0,40,20]", R"([0,0,400,20])"),
                    R"("view":"top")", R"("view":"top","view_size":[20,11.25],"camera":{"mode":"follow"})");
    };
    for (const char* x : {"8", "30", "300"}) {
        Sim s(game(x));
        s.run(1);
        const Camera c = compute_camera(s.game, 640u, 360u);
        const Vec2 one = c.to_screen(s.pos("hero"));
        const Vec2 two = c.to_screen(s.pos("other"));
        CHECK(one.x > 0.0f && one.x < 640.0f && one.y > 0.0f && one.y < 360.0f);
        CHECK((two.x > 0.0f && two.x < 640.0f) == (s.pos("other").x < 100.0f));
    }
}

void test_message_until_the_next() {
    Sim s(top_game("", kTopHero, R"({"when":{"event":"level_start"},"do":[{"action":"message","text":"Hello","seconds":0}]},
        {"when":{"event":"key","button":"action"},"do":[{"action":"message","text":"Bye","seconds":1}]})"));
    s.run(4000);
    CHECK(s.game.message() == "Hello");
    Blueprint changed = s.game.blueprint();
    changed.texts.insert(changed.texts.begin(), "new");  // Other numbers
    for (Rule& rule : changed.rules) {
        for (Action& a : rule.actions) {
            a.text += a.type == ActionType::Message ? 1u : 0u;
        }
    }
    CHECK(s.game.hot_reload(changed) && s.game.message() == "Hello");
    s.run(1, BUTTON_ACTION);
    CHECK(s.game.message() == "Bye");
    s.run(70);
    CHECK(s.game.message().empty());
}

// ----------------------------------------------------------------------------
// Going on at a reached level
// ----------------------------------------------------------------------------

void test_resume() {
    const std::string one = R"({"bounds":[0,0,40,20],"entities":[{"prefab":"hero","at":[5.5,5.5]}]})";
    const std::string text = with(with(top_game("", kTopHero, R"({"when":{"event":"key","button":"action"},"do":[{"action":"add_var","var":"n","value":3},{"action":"next_level"}]})"),
                                       R"("view":"top")", R"("view":"top","continue":true)"),
                                  "]}],\"rules\"", "]}," + one + "," + one + "],\"rules\"");
    Sim s(text);
    CHECK(s.game.blueprint().continues);
    s.run(1, BUTTON_ACTION);
    s.run(2);
    CHECK(s.game.level() == 1u && s.game.level_start_variable(0u) == 3);
    Sim other(text);
    const i32 vars[] = {3};
    CHECK(other.game.resume(1u, 2, vars) && other.game.level() == 1u && other.game.lives() == 2 && other.var() == 3);
    other.run(1, BUTTON_ACTION);
    other.run(2);
    CHECK(other.game.level() == 2u && other.var() == 6);
    CHECK(!other.game.resume(3u, 2, vars) && other.game.level() == 2u);
}

// ----------------------------------------------------------------------------
// All of it: no allocations, exact snapshots, equal runs
// ----------------------------------------------------------------------------

void test_all_together() {
    const std::string text = with(with(top_game(
        R"("shot":{"body":"sensor","size":[0.3,0.3],"behaviors":[{"type":"lifetime","seconds":1}]},"door":{"body":"sensor","text":"{n}"},"crate":{"body":"dynamic","size":[0.9,0.9]},
           "guard":{"body":"kinematic","health":6,"health_bar":true,"behaviors":[{"type":"chase","speed":3,"radius":12,"sight":"clear","view_angle":200},
             {"type":"shoot","projectile":"shot","speed":8,"every":0.7,"aim":"target","radius":10,"sight":"clear"}]})",
        kTopHero + R"(,{"prefab":"door","at":[8.5,5.5],"id":"in","to":"out"},{"prefab":"door","at":[30.5,15.5],"id":"out","to":"in"},
           {"prefab":"guard","at":[20,10]},{"prefab":"guard","at":[25,5]},{"prefab":"wall","at":[15,8],"size":[1,6]},{"prefab":"crate","at":[10,10],"repeat":{"count":5,"step":[1,0]}})",
        R"({"when":{"event":"touch","a":"hero","b":"door"},"do":[{"action":"teleport","target":"a","to":"link"},{"action":"add_var","var":"n","value":5}]},
           {"when":{"event":"touch_end","a":"hero","b":"door"},"do":[{"action":"mul_var","var":"n","value":2},{"action":"div_var","var":"n","value":3}]},
           {"when":{"event":"touch","a":"shot","b":"guard"},"do":[{"action":"damage","target":"b","value":"n"},{"action":"wait","seconds":0.5},{"action":"popup","text":"+","at":"b"}]},
           {"when":{"event":"condition"},"if":[{"health":"guard","op":"<","value":4}],"do":[{"action":"sub_var","var":"n","value":1},{"action":"message","text":"!","seconds":0}]},
           {"when":{"event":"timer","every":2},"do":[{"action":"add_var","var":"n","value":4}]})"),
        R"("controller":{)", R"("weapon":{"projectile":"shot","speed":9,"cooldown":0.2,"ammo":"n"},"controller":{)"),
        "\"rules\"", R"("hud":[{"bar_of":"guard"},{"text":"{n}","if":[{"var":"n","op":">","value":1}]}],"rules")");
    Sim a(text);
    Sim b(text);
    PCG32 rng(99u, 7u);
    GameSnapshot snapshot;
    std::vector<InputFrame> since;
    u64 at_snapshot = 0u;
    u32 buttons = 0u;
    std::size_t heap = 0u;
    for (u32 i = 0; i < 6000u; ++i) {
        buttons = i % 13u == 0u ? rng.bounded_u32(128u) : buttons;
        const InputFrame in{static_cast<u16>(buttons), {}};
        if (i % 1000u == 0u) {
            CHECK(a.game.save_snapshot(snapshot));
            at_snapshot = a.game.state_hash();
            since.clear();
        }
        since.push_back(in);
        const std::size_t before = g_allocations;
        (void)a.game.tick(in);
        heap += g_allocations - before;
        (void)b.game.tick(in);
        if (a.game.state_hash() != b.game.state_hash()) {
            CHECK(!"two equal games went different ways");
            break;
        }
    }
    CHECK(heap == 0u);
    CHECK(a.game.dropped() == 0u);
    const u64 end = a.game.state_hash();
    CHECK(a.game.restore_snapshot(snapshot) && a.game.state_hash() == at_snapshot);
    for (const InputFrame& in : since) {
        (void)a.game.tick(in);
    }
    CHECK(a.game.state_hash() == end);
    // The same on every build of the engine.
    if (end != 0x7f2a39f98647d83eULL) {
        std::fprintf(stderr, "[FAIL] state hash 0x%016llx\n", static_cast<unsigned long long>(end));
        ++test::g_failures;
    }

    // Drawing does not change the game, nor does it allocate once the picture exists.
    observer::SoftwareRenderer canvas;
    CHECK(draw_game(canvas, a.game, 640u, 360u));
    const std::size_t before = g_allocations;
    CHECK(draw_game(canvas, a.game, 640u, 360u));
    CHECK(g_allocations == before && a.game.state_hash() == end);
}

}  // namespace

int main() {
    test_rules_see_the_event();
    test_calculations();
    test_touch_end();
    test_health_condition();
    test_linked_doors();
    test_ammunition();
    test_eyes();
    test_crates();
    test_touching_crates();
    test_touching_by_dash_and_belt();
    test_patrol_and_chase();
    test_ends_of_things();
    test_wounds();
    test_spring_under_a_load();
    test_labels_and_bars();
    test_camera_for_two();
    test_message_until_the_next();
    test_resume();
    test_all_together();
    return test::finish("test_abilities");
}
