#include "geai/game_view.hpp"
#include "game_support.hpp"

#include <functional>
#include <set>
#include <vector>

// Movement kinds, zones, special floors, pathfinding, effects, cameras, and the rules that go with them.

namespace {

bool fails_with(const std::string& text, std::string_view code) {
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

Vec2 speed(const Sim& s, std::string_view name) {
    const u32 i = s.dense(name);
    return {s.game.world().velocities().vel_x[i], s.game.world().velocities().vel_y[i]};
}

u32 effects_of(const GameRuntime& game, EffectType type) {
    u32 n = 0u;
    for (const Effect& e : game.effects()) {
        n += e.type == type ? 1u : 0u;
    }
    return n;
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

// The hero of side_game() with more members in its controller.
std::string hero_with(const std::string& text, const std::string& members) {
    return with(text, R"("jump_height":3)", R"("jump_height":3,)" + members);
}

// ----------------------------------------------------------------------------
// Platformer
// ----------------------------------------------------------------------------

void test_ladder() {
    // A floor at height 6 with a hole that is as wide as the ladder in it.
    const std::string text = side_game(
        R"("ladder":{"body":"sensor","zone":{"type":"ladder"}})",
        kHero + R"(,{"prefab":"ladder","at":[8.5,1.5],"repeat":{"count":5,"step":[0,1]}},
                   {"prefab":"ground","at":[4,5.5],"size":[8,1]},{"prefab":"ground","at":[14,5.5],"size":[10,1]})");
    Sim s(text);
    while (s.pos("hero").x < 8.2f) {
        s.run(1, BUTTON_RIGHT);
    }
    s.run(20, BUTTON_UP | BUTTON_JUMP);  // The up key is a jump key as well
    CHECK((s.game.actor(s.game.player())->flags & ACTOR_CLIMBING) != 0u);
    CHECK(near(speed(s, "hero").y, 5.0f, 0.001f));
    s.run(20);  // Holds on without keys
    const Vec2 rest = s.pos("hero");
    s.run(30);
    CHECK(near(s.pos("hero").y, rest.y, 0.001f) && near(rest.x, 8.5f, 0.01f));
    f32 top = 0.0f;
    for (u32 i = 0; i < 120u; ++i) {
        s.run(1, BUTTON_UP | BUTTON_JUMP);
        top = std::max(top, s.pos("hero").y);
    }
    s.run(60);
    CHECK(near(s.pos("hero").y, 6.5f, 0.01f));  // Stands on the upper end
    s.run(30, BUTTON_RIGHT);
    CHECK(s.pos("hero").x > 10.0f && near(s.pos("hero").y, 6.5f, 0.01f));
    s.run(60, BUTTON_LEFT);  // Walks over the hole
    CHECK(s.pos("hero").x < 7.0f && near(s.pos("hero").y, 6.5f, 0.01f));
    while (s.pos("hero").x < 8.3f) {
        s.run(1, BUTTON_RIGHT);
    }
    s.run(150, BUTTON_DOWN);
    CHECK(near(s.pos("hero").y, 1.5f, 0.01f));
    CHECK((s.game.actor(s.game.player())->flags & ACTOR_CLIMBING) == 0u);

    // Jumping off, and falling past a ladder without holding on to it.
    s.run(30, BUTTON_UP);
    s.run(1);
    s.run(5, BUTTON_JUMP);
    CHECK((s.game.actor(s.game.player())->flags & ACTOR_CLIMBING) == 0u && speed(s, "hero").y > 5.0f);
    s.run(120);
    CHECK(near(s.pos("hero").y, 1.5f, 0.01f) || near(s.pos("hero").y, 6.5f, 0.01f));
}

void test_water() {
    const std::string text = side_game(R"("sea":{"body":"sensor","zone":{"type":"water"},"size":[20,6]})",
                                       R"({"prefab":"hero","at":[20,12]},{"prefab":"sea","at":[20,4]},
                                          {"prefab":"ground","at":[31,4],"size":[2,6]})");
    Sim s(text);
    bool splash = false;
    for (u32 i = 0; i < 120u && !splash; ++i) {
        s.run(1);
        splash = heard(s.game, "splash");
    }
    CHECK(splash);
    s.run(40);
    CHECK(speed(s, "hero").y > -4.5f && s.pos("hero").y > 1.6f);  // Sinks slowly
    s.run(200, BUTTON_JUMP);
    CHECK(s.pos("hero").y > 6.0f);  // Swims up and stays at the surface
    // Out of the water onto the shore.
    s.run(300, BUTTON_JUMP | BUTTON_RIGHT);
    CHECK(s.pos("hero").x > 30.0f && s.game.lives() == 3);
}

void test_wind_and_floors() {
    // An updraft carries the hero up, a side wind along.
    Sim up(side_game(R"("fan":{"body":"sensor","zone":{"type":"wind","speed":[0,6]},"size":[4,12]})",
                     kHero + R"(,{"prefab":"fan","at":[5,7]})"));
    up.run(90);
    CHECK(up.pos("hero").y > 5.0f);
    Sim side(side_game(R"("fan":{"body":"sensor","zone":{"type":"wind","speed":[3,0]},"size":[20,4]})",
                       kHero + R"(,{"prefab":"fan","at":[12,2]})"));
    side.run(60);
    CHECK(near(side.pos("hero").x, 8.0f, 0.15f));

    // On ice the hero is slow to stop, on a conveyor it moves without walking, a spring throws it up.
    const auto floor = [](const std::string& member) {
        return with(side_game("", kHero), R"("ground":{"tag":"wall")", R"("ground":{"tag":"wall",)" + member);
    };
    Sim ice(floor(R"("friction":0.05)"));
    Sim rock(floor(R"("friction":1)"));
    for (Sim* s : {&ice, &rock}) {
        s->run(240, BUTTON_RIGHT);
        const f32 x = s->pos("hero").x;
        s->run(20);
        const f32 slid = s->pos("hero").x - x;
        CHECK(s == &ice ? slid > 1.0f : slid < 0.6f);
    }
    Sim belt(floor(R"("conveyor":-2)"));
    belt.run(60);
    CHECK(near(belt.pos("hero").x, 3.0f, 0.1f));
    belt.run(60, BUTTON_RIGHT);
    CHECK(belt.pos("hero").x > 6.0f);  // 6 - 2 units per second

    // Crates ride along, too, and are thrown.
    Sim crate(with(side_game(R"("crate":{"body":"dynamic"},"pad":{"spring":4,"size":[2,1]})",
                             R"({"prefab":"hero","at":[5,1.5]},{"prefab":"crate","at":[20,1.5]},{"prefab":"crate","at":[30,4]},{"prefab":"pad","at":[30,1.5]})"),
                   R"("ground":{"tag":"wall")", R"("ground":{"tag":"wall","conveyor":3)"));
    f32 thrown = 0.0f;
    for (u32 i = 0; i < 60u; ++i) {
        crate.run(1);
        for (u32 k = 0; k < crate.game.world().entity_count(); ++k) {
            thrown = i > 25u && crate.game.world().transforms().pos_x[k] > 25.0f && crate.game.prefab_at(k).body == Body::Dynamic
                         ? std::max(thrown, crate.game.world().transforms().pos_y[k])
                         : thrown;
        }
    }
    CHECK(near(crate.pos("crate").x, 23.0f, 0.1f) && near(crate.pos("crate").y, 1.5f, 0.05f) && thrown > 5.0f);

    Sim spring(side_game(R"("pad":{"spring":8,"size":[2,1]})", R"({"prefab":"hero","at":[10,5]},{"prefab":"pad","at":[10,1.5]})"));
    f32 top = 0.0f;
    bool bounced = false;
    for (u32 i = 0; i < 100u; ++i) {
        spring.run(1);
        bounced = bounced || heard(spring.game, "bounce");
        top = i > 25u ? std::max(top, spring.pos("hero").y) : top;
    }
    CHECK(near(top, 10.5f, 0.15f) && bounced);

    CHECK(fails_with(side_game(R"("x":{"body":"sensor","friction":0})", kHero), "not_a_floor"));
    CHECK(fails_with(side_game(R"("x":{"zone":{"type":"water"}})", kHero), "zone_not_sensor"));
    CHECK(fails_with(top_game(R"("x":{"body":"sensor","zone":{"type":"ladder"}})", kHero), "ladder_in_top_view"));
}

void test_wall_jump_and_dash() {
    const std::string walls = R"(,{"prefab":"ground","at":[1,8],"size":[2,14]},{"prefab":"ground","at":[8,8],"size":[2,14]})";
    const auto climb = [&](const std::string& extra) {
        Sim s(extra.empty() ? side_game("", kHero + walls) : hero_with(side_game("", kHero + walls), extra));
        f32 top = 0.0f;
        bool right = true;
        for (u32 i = 0; i < 400u; ++i) {
            const u32 flags = s.game.actor(s.game.player())->flags;
            const bool on_wall = (flags & ACTOR_HIT_X) != 0u && (flags & ACTOR_GROUNDED) == 0u && speed(s, "hero").y <= 0.0f;
            const bool jump = on_wall || (flags & ACTOR_GROUNDED) != 0u || speed(s, "hero").y > 0.0f;
            s.run(1, (right ? BUTTON_RIGHT : BUTTON_LEFT) | (jump ? BUTTON_JUMP : 0u));
            right = on_wall ? !right : right;
            top = std::max(top, s.pos("hero").y);
        }
        return top;
    };
    CHECK(climb("") < 5.0f);
    CHECK(climb(R"("wall_jump":true)") > 9.0f);

    // Sliding down a wall is slower than falling.
    Sim slide(hero_with(side_game("", R"({"prefab":"hero","at":[5,14]})" + walls), R"("wall_jump":true)"));
    slide.run(60, BUTTON_RIGHT);
    CHECK(near(speed(slide, "hero").y, -3.0f, 0.6f));

    // A dash covers a fixed way in a straight line, then has to recover.
    Sim dash(hero_with(side_game("", R"({"prefab":"hero","at":[5,12]})"), R"("dash":{"speed":24,"time":0.2,"cooldown":0.5})"));
    dash.run(3, BUTTON_RIGHT);
    const Vec2 before = dash.pos("hero");
    dash.run(1, BUTTON_ACTION);
    CHECK(heard(dash.game, "dash"));
    dash.run(11);
    CHECK(near(dash.pos("hero").x - before.x, 4.8f, 0.05f) && near(dash.pos("hero").y, before.y, 0.001f));
    dash.run(5);
    const f32 x = dash.pos("hero").x;
    dash.run(10, BUTTON_ACTION);
    CHECK(dash.pos("hero").x - x < 1.5f);  // Not yet
}

// ----------------------------------------------------------------------------
// Other kinds of control
// ----------------------------------------------------------------------------

std::string with_controller(const std::string& controller, const std::string& prefabs, const std::string& entities,
                            const std::string& rules = "") {
    return with(top_game(prefabs, entities, rules), R"({"type":"topdown","speed":6})", controller);
}

void test_vehicle() {
    Sim s(with_controller(R"({"type":"vehicle","speed":8,"acceleration":10,"turn_speed":90})", "", R"({"prefab":"hero","at":[5,10]})"));
    s.run(120, BUTTON_UP);
    CHECK(near(speed(s, "hero").x, 8.0f, 0.01f) && s.pos("hero").x > 13.0f);
    s.run(60, BUTTON_UP | BUTTON_LEFT);  // A quarter turn
    CHECK(near(speed(s, "hero").x, 0.0f, 0.05f) && near(speed(s, "hero").y, 8.0f, 0.05f));
    CHECK(near(s.game.actor(s.game.player())->facing.length(), 1.0f, 0.0001f));
    s.run(600);
    CHECK(speed(s, "hero").length() < 0.05f);
    s.run(120, BUTTON_DOWN);
    CHECK(near(speed(s, "hero").length(), 3.2f, 0.05f));  // Slower in reverse

    // Without grip and drag it is a space ship: it keeps its course while it turns.
    Sim ship(with_controller(R"({"type":"vehicle","speed":5,"acceleration":10,"turn_speed":90,"grip":0,"drag":0})", "",
                             R"({"prefab":"hero","at":[5,10]})"));
    ship.run(60, BUTTON_UP);
    ship.run(60, BUTTON_LEFT);
    CHECK(near(speed(ship, "hero").x, 5.0f, 0.01f) && near(speed(ship, "hero").y, 0.0f, 0.01f));
}

void test_grid() {
    const std::string grid = R"({"type":"grid","cell":1,"step":0.1})";
    Sim s(with_controller(grid, "", R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"wall","at":[8.5,5.5]})"));
    s.run(1, BUTTON_RIGHT);  // A tap is one cell
    s.run(20);
    CHECK(s.pos("hero") == (Vec2{6.5f, 5.5f}));
    s.run(60, BUTTON_RIGHT);
    CHECK(s.pos("hero") == (Vec2{7.5f, 5.5f}));  // The wall
    s.run(1, BUTTON_UP);
    s.run(2);
    s.run(1, BUTTON_RIGHT);  // Pressed on the way: comes next
    s.run(20);
    CHECK(s.pos("hero") == (Vec2{8.5f, 6.5f}));

    // Pushing a crate, but not two, and not into a wall.
    const std::string crate = R"("crate":{"body":"dynamic","size":[0.9,0.9]})";
    Sim c(with_controller(grid, crate, R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"crate","at":[6.5,5.5]},{"prefab":"wall","at":[9.5,5.5]})"));
    c.run(100, BUTTON_RIGHT);
    CHECK(near(c.pos("crate").x, 8.5f, 0.001f) && near(c.pos("crate").y, 5.5f, 0.001f));
    CHECK(c.pos("hero") == (Vec2{7.5f, 5.5f}));
    Sim two(with_controller(grid, crate, R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"crate","at":[6.5,5.5],"repeat":{"count":2,"step":[1,0]}})"));
    two.run(60, BUTTON_RIGHT);
    CHECK(two.pos("hero") == (Vec2{5.5f, 5.5f}));

    // Goes on by itself, wraps around, and stays on the grid forever.
    Sim snake(with(with_controller(R"({"type":"grid","step":0.05,"keep_moving":true})", "", R"({"prefab":"hero","at":[5.5,5.5]})"),
                   R"("hero":{)", R"("hero":{"on_exit":"wrap",)"));
    snake.run(1, BUTTON_RIGHT);
    snake.run(3000);
    CHECK(near(snake.pos("hero").y, 5.5f, 0.0001f) && snake.game.lives() == 3);
    snake.run(1, BUTTON_DOWN);
    snake.run(10);
    CHECK(snake.pos("hero").y < 5.0f);
    CHECK(fails_with(with(side_game("", kHero), R"({"type":"platformer","speed":6,"jump_height":3})", R"({"type":"grid"})"), "grid_in_side_view"));

    // A teleport is a new place on the grid.
    Sim t(with_controller(grid, "", R"({"prefab":"hero","at":[5.5,5.5]})",
                          R"({"when":{"event":"key","button":"action"},"do":[{"action":"teleport","target":"hero","to":[20.5,10.5]}]})"));
    t.run(3, BUTTON_RIGHT);
    t.run(1, BUTTON_ACTION | BUTTON_RIGHT);
    t.run(30);
    CHECK(t.pos("hero") == (Vec2{20.5f, 10.5f}));
    // Also if it is only the next cell.
    Sim n(with_controller(grid, R"("tile":{"body":"sensor","size":[0.5,0.5]})", R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"tile","at":[6.5,5.5]})",
                          R"({"when":{"event":"touch","a":"hero","b":"tile"},"do":[{"action":"teleport","target":"a","to":"b","offset":[0,1]}]})"));
    n.run(1, BUTTON_RIGHT);
    n.run(30);
    CHECK(n.pos("hero") == (Vec2{6.5f, 6.5f}));
}

// Crates, checkpoints, portals and edges must not bring a player off the grid.
void test_grid_puzzles() {
    // One tap, one cell, whatever the size, the pace and the order in the level.
    for (const f32 size : {0.8f, 0.9f, 1.0f}) {
        for (const char* step : {"0.05", "0.1", "0.14", "0.2", "0.3"}) {
            for (const bool crate_first : {false, true}) {
                const std::string box = "[" + std::to_string(size) + "," + std::to_string(size) + "]";
                const std::string hero = R"({"prefab":"hero","at":[5.5,5.5]})";
                const std::string crate = R"({"prefab":"crate","at":[6.5,5.5]})";
                std::string text = with_controller(R"({"type":"grid","step":)" + std::string(step) + "}",
                                                   R"("crate":{"body":"dynamic","size":)" + box + "}",
                                                   crate_first ? crate + "," + hero : hero + "," + crate);
                text = with(text, R"("hero":{"size":[1,1])", R"("hero":{"size":)" + box);
                Sim s(text);
                s.run(1, BUTTON_RIGHT);
                s.run(40);
                CHECK(s.pos("hero") == (Vec2{6.5f, 5.5f}) && (s.pos("crate") - Vec2{7.5f, 5.5f}).length() < 0.001f);
                s.run(120, BUTTON_RIGHT);
                CHECK(s.pos("hero").x > 8.0f && near(s.pos("hero").y, 5.5f, 0.001f) && near(s.pos("crate").y, 5.5f, 0.001f));
            }
        }
    }

    const std::string grid = R"({"type":"grid","step":0.14})";
    const std::string things = R"("crate":{"body":"dynamic","size":[0.9,0.9]},"done":{"size":[0.9,0.9]},"spot":{"body":"sensor","size":[0.9,0.9]})";
    const auto small = [](std::string text) { return with(std::move(text), R"("hero":{"size":[1,1])", R"("hero":{"size":[0.9,0.9])"); };

    // A crate that becomes something else on its way stands in the cell it was pushed to, also after
    // a change of the game.
    const std::string store = small(with_controller(grid, things, R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"crate","at":[6.5,5.5]},{"prefab":"spot","at":[7.5,5.5]})",
        R"({"when":{"event":"touch","a":"crate","b":"spot"},"do":[{"action":"destroy","target":"b"},{"action":"become","target":"a","prefab":"done"}]})"));
    Sim stored(store);
    stored.run(1, BUTTON_RIGHT);
    stored.run(40);
    CHECK(stored.count("crate") == 0u && stored.pos("done") == (Vec2{7.5f, 5.5f}) && stored.pos("hero") == (Vec2{6.5f, 5.5f}));
    const u64 tick = stored.game.level_tick();
    CHECK(stored.game.hot_reload(compile(store)) && stored.game.level_tick() == tick);
    CHECK(stored.count("done") == 1u && stored.pos("done") == (Vec2{7.5f, 5.5f}));

    // A crate sent away in mid-step stays where it was sent.
    Sim portal(small(with_controller(grid, things, R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"crate","at":[6.5,5.5]},{"prefab":"spot","at":[7.5,5.5]})",
        R"({"when":{"event":"touch","a":"crate","b":"spot"},"do":[{"action":"teleport","target":"a","to":[20.5,12.5]}]})")));
    portal.run(1, BUTTON_RIGHT);
    portal.run(60);
    CHECK(portal.pos("crate") == (Vec2{20.5f, 12.5f}));

    // The checkpoint is the cell, not the place where the hero touched it.
    Sim check(small(with_controller(grid, things, R"({"prefab":"hero","at":[5.5,5.5]},{"prefab":"spot","at":[8.5,5.5]})",
        R"({"when":{"event":"touch","a":"hero","b":"spot"},"do":[{"action":"checkpoint"}]},{"when":{"event":"key","button":"action"},"do":[{"action":"lose_life"}]})")));
    check.run(100, BUTTON_RIGHT);
    check.run(1, BUTTON_ACTION);
    check.run(30);
    CHECK(check.game.lives() == 2 && check.pos("hero") == (Vec2{8.5f, 5.5f}));

    // Around the level and back on the same cells, but not into a wall on the other side.
    const std::string round = with(small(with_controller(grid, "", R"({"prefab":"hero","at":[38.5,5.5]},{"prefab":"wall","at":[1.5,6.5]})")),
                                   R"("hero":{)", R"("hero":{"on_exit":"wrap",)");
    Sim wraps(round);
    wraps.run(3000, BUTTON_RIGHT);
    wraps.run(30);
    const f32 x = wraps.pos("hero").x;
    CHECK(near(x - std::floor(x), 0.5f, 0.0001f));
    Sim blocked(with(round, R"("at":[1.5,6.5])", R"("at":[0.5,5.5])"));
    blocked.run(120, BUTTON_RIGHT);
    blocked.run(30);
    CHECK(near(blocked.pos("hero").x, 39.5f, 0.0001f));

    // A change that starts the level anew puts the hero into a cell.
    Sim walks(small(with_controller(grid, "", R"({"prefab":"hero","at":[5.5,5.5]})")));
    walks.run(12, BUTTON_RIGHT);
    CHECK(walks.game.hot_reload(compile(small(with_controller(grid, "", R"({"prefab":"hero","at":[4.5,5.5]},{"prefab":"wall","at":[20,15]})")))));
    walks.run(30);
    const Vec2 at = walks.pos("hero");
    CHECK(near(at.x - std::floor(at.x), 0.5f, 0.0001f) && near(at.y, 5.5f, 0.0001f));
}

void test_mouse_and_second_player() {
    Sim m(with_controller(R"({"type":"topdown","speed":10,"mouse":true})", "", R"({"prefab":"hero","at":[5,5]})",
                          R"({"when":{"event":"click"},"do":[{"action":"spawn","prefab":"wall","at":"mouse"}]})"));
    m.run(120, 0u, {15.0f, 9.0f});
    CHECK(near(m.pos("hero").x, 15.0f, 0.03f) && near(m.pos("hero").y, 9.0f, 0.03f));
    m.run(1, BUTTON_MOUSE, {3.0f, 4.0f});
    CHECK(m.count("wall") == 1u && m.pos("wall") == (Vec2{3.0f, 4.0f}));

    const std::string text = top_game(R"("friend":{"controller":{"type":"topdown","speed":6,"player":2}})",
                                      R"({"prefab":"hero","at":[10,5]},{"prefab":"friend","at":[10,10]})");
    Sim two(text);
    CHECK(two.game.blueprint().two_players);
    for (u32 i = 0; i < 60u; ++i) {
        (void)two.game.tick(InputFrame{BUTTON_LEFT, {}, BUTTON_RIGHT});
    }
    CHECK(two.pos("hero").x < 5.0f && two.pos("friend").x > 15.0f);
    CHECK(fails_with(top_game(R"("twin":{"controller":{"type":"topdown"}})", R"({"prefab":"hero","at":[10,5]},{"prefab":"twin","at":[10,10]})"),
                     "several_players"));
}

// ----------------------------------------------------------------------------
// Enemies
// ----------------------------------------------------------------------------

void test_targets() {
    // The first player stays the first one, whatever is destroyed.
    Sim two(top_game(R"("friend":{"controller":{"type":"topdown","player":2},"health":3},"coin":{"body":"sensor"})",
                     R"({"prefab":"coin","at":[5,6]},{"prefab":"hero","at":[5,5]},{"prefab":"friend","at":[30,5]})",
                     R"({"when":{"event":"touch","a":"hero","b":"coin"},"do":[{"action":"destroy","target":"b"}]})"));
    const EntityId first = two.game.player();
    two.run(30, BUTTON_UP);
    CHECK(two.count("coin") == 0u && two.game.player() == first && two.game.actor(first)->prefab == two.game.blueprint().find_prefab("hero"));

    // Nobody chases itself, and one chases from far away as well.
    const std::string pack = R"("wolf":{"tag":"enemy","body":"kinematic","behaviors":[{"type":"chase","speed":4,"target":"tag:enemy"}]})";
    Sim wolves(top_game(pack, kHero + R"(,{"prefab":"wolf","at":[10,10]},{"prefab":"wolf","at":[30,10]})"));
    wolves.run(60);
    CHECK(wolves.pos("wolf").x > 13.0f);
    Sim far(with(top_game(R"("ghost":{"tag":"enemy","body":"kinematic","behaviors":[{"type":"chase","speed":4,"pathfinding":true}]})",
                          R"({"prefab":"hero","at":[5,5]},{"prefab":"ghost","at":[150,5]})"), "[0,0,40,20]", "[0,0,200,20]"));
    far.run(60);
    CHECK(far.pos("ghost").x < 147.0f);

    // A push moves a car sideways, too. A lift does not gather speed for a later fall.
    Sim car(with_controller(R"({"type":"vehicle"})", "", R"({"prefab":"hero","at":[10,10]})",
                            R"({"when":{"event":"key","button":"action"},"do":[{"action":"push","target":"hero","from":[10,5],"speed":12}]})"));
    car.run(1, BUTTON_ACTION);
    car.run(60);
    CHECK(car.pos("hero").y > 11.0f);
    Sim lift(side_game(R"("lift":{"body":"kinematic","behaviors":[{"type":"path","points":[[0,0],[5,0]],"speed":1}]})", kHero + R"(,{"prefab":"lift","at":[12,8]})"));
    lift.run(120);
    CHECK(speed(lift, "lift").y == 0.0f && near(lift.pos("lift").y, 8.0f, 0.001f));
}

void test_pathfinding() {
    // The way from the ghost to the hero leads around a U-shaped wall.
    const std::string level = R"({"prefab":"hero","at":[20.5,10.5]},{"prefab":"ghost","at":[30.5,10.5]},
        {"prefab":"wall","at":[24.5,10.5],"size":[1,9]},{"prefab":"wall","at":[20.5,14.5],"size":[7,1]},{"prefab":"wall","at":[20.5,6.5],"size":[7,1]})";
    const auto ghost = [&](const std::string& extra) {
        return top_game(R"("ghost":{"tag":"enemy","body":"kinematic","size":[0.9,0.9],"behaviors":[{"type":"chase","speed":5)" + extra + "}]}", level);
    };
    Sim blind(ghost(""));
    blind.run(900);
    CHECK((blind.pos("ghost") - blind.pos("hero")).length() > 4.0f);
    Sim clever(ghost(R"(,"pathfinding":true)"));
    u32 needed = 0u;
    while (needed < 900u && (clever.pos("ghost") - clever.pos("hero")).length() > 0.5f) {
        clever.run(1);
        ++needed;
    }
    CHECK(needed < 480u);  // About 27 units at 5 per second
    CHECK(clever.game.dropped() == 0u);

    // Someone who flees gets away.
    Sim flee(top_game(R"("mouse":{"body":"kinematic","behaviors":[{"type":"chase","speed":3,"radius":8,"away":true}]})",
                      R"({"prefab":"hero","at":[10,10]},{"prefab":"mouse","at":[12,10]})"));
    flee.run(300);
    CHECK(near(flee.pos("mouse").x, 18.0f, 0.2f));

    CHECK(fails_with(side_game(R"("g":{"body":"kinematic","behaviors":[{"type":"chase","speed":3,"pathfinding":true}]})", kHero), "cannot_find_way"));
}

void test_spread() {
    Sim s(with(top_game(R"("shot":{"body":"sensor","size":[0.2,0.2],"tag":"projectile"})", R"({"prefab":"hero","at":[20,10]})"),
               R"("speed":6})", R"("speed":6},"weapon":{"projectile":"shot","speed":10,"cooldown":5,"count":8,"spread":360})"));
    s.run(1, BUTTON_FIRE);
    CHECK(s.count("shot") == 8u && heard(s.game, "shoot"));
    Vec2 sum{};
    std::set<std::pair<int, int>> directions;
    for (u32 i = 0; i < s.game.world().entity_count(); ++i) {
        const Vec2 v{s.game.world().velocities().vel_x[i], s.game.world().velocities().vel_y[i]};
        if (s.game.prefab_at(i).name == "shot") {
            CHECK(near(v.length(), 10.0f, 0.001f));
            sum += v;
            directions.insert({static_cast<int>(std::lround(v.x)), static_cast<int>(std::lround(v.y))});
        }
    }
    CHECK(near(sum.length(), 0.0f, 0.001f) && directions.size() == 8u);
}

// ----------------------------------------------------------------------------
// Rules
// ----------------------------------------------------------------------------

void test_push_and_direction() {
    // Whatever is pushed away comes to rest, or goes on with what it did before.
    const std::string push = R"({"when":{"event":"key","button":"action"},"do":[{"action":"push","target":"mob","from":"player","speed":10}]})";
    const auto pushed = [&](const std::string& mob, bool side) {
        const std::string prefab = R"("mob":{"tag":"enemy",)" + mob + "}";
        const std::string at = R"({"prefab":"hero","at":[5,1.5]},{"prefab":"mob","at":[9,1.5]})";
        Sim s(side ? side_game(prefab, at, push) : top_game(prefab, at, push));
        s.run(30);
        s.run(1, BUTTON_ACTION);
        CHECK(speed(s, "mob").x > 5.0f);
        s.run(120);
        return s;
    };
    for (const bool side : {false, true}) {
        for (const char* mob : {R"("body":"kinematic")", R"("body":"sensor")", R"("body":"kinematic","behaviors":[{"type":"shoot","projectile":"mob","speed":1,"every":600}])"}) {
            Sim s = pushed(mob, side);
            const f32 x = s.pos("mob").x;
            CHECK(x > 10.0f && x < 13.0f && speed(s, "mob").x == 0.0f);
            s.run(60);
            CHECK(s.pos("mob").x == x);
        }
        const Sim walks = pushed(R"("body":"kinematic","behaviors":[{"type":"linear","velocity":[-1,0]}])", side);
        CHECK(near(speed(walks, "mob").x, -1.0f, 0.001f));
    }
    // A bullet that is pushed flies on in the new direction.
    Sim bullet(top_game(R"("mob":{"body":"sensor"})", kHero,
                        R"({"when":{"event":"level_start"},"do":[{"action":"spawn","prefab":"mob","at":[20,1.5],"velocity":[-8,0]}]},)" + push));
    bullet.run(60);
    bullet.run(1, BUTTON_ACTION);
    bullet.run(60);
    CHECK(near(speed(bullet, "mob").x, 10.0f, 0.001f));
    // Speeds from rules stay as they are.
    Sim shot(top_game(R"("mob":{"body":"sensor"})", R"({"prefab":"hero","at":[5,5]},{"prefab":"mob","at":[9,5]})",
                      R"({"when":{"event":"level_start"},"do":[{"action":"push","target":"mob","from":"player","speed":1},{"action":"set_velocity","target":"mob","y":2}]})"));
    shot.run(60);
    CHECK(near(speed(shot, "mob").y, 2.0f, 0.001f));

    // Things look where they move to.
    const auto faces = [](const std::string& behavior) {
        Sim s(top_game(R"("mob":{"body":"kinematic","behaviors":[)" + behavior + "]}", R"({"prefab":"hero","at":[5,5]},{"prefab":"mob","at":[12,8]})"));
        s.run(10);
        return s.game.actor(s.game.world().entity_at(s.dense("mob")))->facing;
    };
    CHECK(faces(R"({"type":"linear","velocity":[-4,0]})") == (Vec2{-1.0f, 0.0f}));
    CHECK(faces(R"({"type":"path","points":[[0,0],[-9,0]],"speed":2})") == (Vec2{-1.0f, 0.0f}));
    CHECK(faces(R"({"type":"bounce","direction":[0,-1],"speed":2})") == (Vec2{0.0f, -1.0f}));
    Sim spawned(top_game(R"("mob":{"body":"sensor"})", kHero,
                         R"({"when":{"event":"level_start"},"do":[{"action":"spawn","prefab":"mob","at":[12,8],"velocity":[-3,0]}]})"));
    spawned.run(10);
    CHECK(spawned.game.actor(spawned.game.world().entity_at(spawned.dense("mob")))->facing == (Vec2{-1.0f, 0.0f}));

    // An updraft lifts what floats, too. The top of the level is only open for the player.
    Sim leaf(side_game(R"("fan":{"body":"sensor","zone":{"type":"wind","speed":[0,3]},"size":[4,12]},"leaf":{"body":"kinematic","gravity_scale":0},"box":{"body":"dynamic","gravity_scale":0})",
                       kHero + R"(,{"prefab":"fan","at":[12,7]},{"prefab":"leaf","at":[11.4,4]},{"prefab":"box","at":[12.8,4]})"));
    leaf.run(60);
    CHECK(leaf.pos("leaf").y > 6.0f && leaf.pos("box").y > 5.5f);
    Sim ball(side_game(R"("ball":{"body":"kinematic","gravity_scale":0,"on_exit":"clamp","behaviors":[{"type":"bounce","direction":[0,1],"speed":9}]})",
                       kHero + R"(,{"prefab":"ball","at":[12,8]})"));
    const f32 ceiling = ball.game.blueprint().levels[0].bounds.max.y;
    f32 highest = 0.0f;
    for (u32 i = 0; i < 300u; ++i) {
        ball.run(1);
        highest = std::max(highest, ball.pos("ball").y);
    }
    CHECK(highest > ceiling - 1.0f && highest < ceiling);
}

void test_rules() {
    const std::string vars = R"("n":0,"m":5,"w":0)";
    const auto game = [&](const std::string& rules) { return side_game("", kHero, rules, "", vars); };

    // Comparing and adding variables, and "else".
    Sim a(game(R"({"when":{"event":"key","button":"action"},"if":[{"var":"n","op":"<","value":"m"}],
                   "do":[{"action":"add_var","var":"n","value":2}],"else":[{"action":"set_var","var":"n","value":"m"},{"action":"set_var","var":"w","value":1}]})"));
    for (u32 i = 0; i < 3u; ++i) {
        a.run(1, BUTTON_ACTION);
        a.run(1);
    }
    CHECK(a.var(0u) == 6 && a.var(2u) == 0);
    a.run(1, BUTTON_ACTION);
    CHECK(a.var(0u) == 5 && a.var(2u) == 1);

    // Random numbers stay within their range and reach both ends.
    Sim r(game(R"({"when":{"event":"timer","every":0.02},"do":[{"action":"set_var","var":"n","value":[3,6]}]})"));
    std::set<i32> seen;
    for (u32 i = 0; i < 300u; ++i) {
        r.run(1);
        seen.insert(r.var(0u));
    }
    seen.erase(0);
    CHECK((seen == std::set<i32>{3, 4, 5, 6}));

    // What follows "wait" comes later, once for each time; a new level forgets it.
    Sim w(game(R"({"when":{"event":"key","button":"action"},"do":[{"action":"add_var","var":"n","value":1},
                   {"action":"wait","seconds":0.5},{"action":"add_var","var":"n","value":10},{"action":"wait","seconds":0.5},{"action":"add_var","var":"n","value":100}]},
                  {"when":{"event":"key","button":"fire"},"do":[{"action":"restart_level"}]})"));
    w.run(1, BUTTON_ACTION);
    w.run(10);
    w.run(1, BUTTON_ACTION);
    CHECK(w.var() == 2);
    w.run(15);
    CHECK(w.var() == 2);
    w.run(20);
    CHECK(w.var() == 22);
    GameSnapshot snapshot;  // Waiting rules are part of the state
    CHECK(w.game.save_snapshot(snapshot));
    w.run(40);
    CHECK(w.var() == 222);
    CHECK(w.game.restore_snapshot(snapshot));
    w.run(40);
    CHECK(w.var() == 222);
    w.run(1, BUTTON_ACTION);
    w.run(1, BUTTON_FIRE);
    const i32 after = w.var();
    w.run(100);
    CHECK(w.var() == after);

    // "Press the action key next to it."
    const std::string door = side_game(R"("lever":{"body":"sensor"})", kHero + R"(,{"prefab":"lever","at":[8,1.5]})",
        R"({"when":{"event":"touch","a":"hero","b":"lever","stay":true},"if":[{"pressed":"action"}],"do":[{"action":"add_var","var":"n","value":1}]})");
    Sim l(door);
    l.run(5, BUTTON_ACTION);
    CHECK(l.var() == 0);
    l.run(30, BUTTON_RIGHT);
    l.run(5, BUTTON_ACTION);
    CHECK(l.var() == 1);

    // Push throws away from a point and takes the control for a moment.
    Sim p(game(R"({"when":{"event":"key","button":"action"},"do":[{"action":"push","target":"hero","from":[3,1.5],"speed":12}]})"));
    p.run(1, BUTTON_ACTION);
    p.run(8, BUTTON_LEFT);
    CHECK(p.pos("hero").x > 6.2f);

    CHECK(fails_with(game(R"({"when":{"event":"key","button":"action"},"do":[{"action":"win"}],"else":[{"action":"win"}]})"), "else_without_if"));
    CHECK(fails_with(game(R"({"when":{"event":"key","button":"action"},"do":[{"action":"set_var","var":"n","value":[6,3]}]})"), "inverted_range"));
    CHECK(fails_with(top_game(R"("ball":{"body":"kinematic","on_exit":"clamp"})", kHero, R"({"when":{"event":"leave_bounds","a":"ball"},"do":[{"action":"lose_life"}]})"), "never_leaves"));
    CHECK(fails_with(with(game(""), R"("vars")", R"("save":["lives"],"vars")"), "unknown_variable"));
    const Blueprint saved = compile(with(game(""), R"("vars")", R"("save":["m"],"vars")"));
    CHECK(saved.saved_vars == 2u);
}

// ----------------------------------------------------------------------------
// Cameras
// ----------------------------------------------------------------------------

void test_cameras() {
    const auto game = [](const std::string& camera, const std::string& more) {
        return with(top_game("", R"({"prefab":"hero","at":[5,5]})" + more), R"("view":"top")",
                    R"("view":"top","view_size":[16,9],"camera":)" + camera);
    };
    Sim rooms(game(R"({"mode":"rooms"})", ""));
    CHECK(near(rooms.game.view().center().x, 8.0f, 0.001f) && near(rooms.game.view().center().y, 4.5f, 0.001f));
    rooms.run(150, BUTTON_RIGHT);
    CHECK(near(rooms.game.view().center().x, 24.0f, 0.001f));

    // A scrolling picture pushes the hero, and squeezes it against a wall.
    Sim scroll(game(R"({"mode":"scroll","speed":[4,0]})", R"(,{"prefab":"wall","at":[25,5],"size":[1,4]})"));
    scroll.run(180);
    CHECK(near(scroll.pos("hero").x, 12.5f, 0.1f) && scroll.game.lives() == 3);
    scroll.run(180);
    CHECK(scroll.game.lives() == 2 && scroll.game.level_tick() < 100u);
    scroll.run(100, BUTTON_RIGHT);
    CHECK(scroll.pos("hero").x <= scroll.game.view().max.x);
    scroll.run(1000, BUTTON_UP);  // Past the wall; it stops at the end of the level
    CHECK(near(scroll.game.view().max.x, 40.0f, 0.001f));
    CHECK(fails_with(game(R"({"mode":"scroll"})", ""), "camera_speed"));
}

// ----------------------------------------------------------------------------
// Effects and pictures
// ----------------------------------------------------------------------------

const char* const kPictures = R"("sprites":{"man":{"colors":{"r":"#ff0000","b":"#0000ff","g":"#00ff00"},"fps":10,
    "frames":[["rb","rb"],["gb","gb"]],"animations":{"idle":[0],"run":[1]}}},)";

void test_effects() {
    const std::string rules = R"({"when":{"event":"key","button":"action"},"do":[
        {"action":"sound","sound":"zap","volume":0.5},{"action":"particles","at":"player","style":"confetti","count":30},
        {"action":"shake","strength":0.5,"seconds":0.5},{"action":"flash","color":"#ffffff","seconds":0.2},
        {"action":"popup","text":"+{n}","at":"player"},{"action":"music","music":"boss"}]})";
    const std::string text = with(side_game("", kHero, rules, R"(,"music":"calm")"), R"("vars")",
        R"("sounds":{"zap":{"wave":"saw","notes":"C5 G4 C4","step":0.05,"slide":-5}},"vars")");
    Sim s(text);
    CHECK(s.game.blueprint().music[s.game.music()].name == "calm");
    s.run(5);
    CHECK(s.game.effects().empty());
    const u64 before = s.game.state_hash();
    CHECK(before == s.game.state_hash());
    s.run(1, BUTTON_ACTION);
    CHECK(heard(s.game, "zap") && effects_of(s.game, EffectType::Particles) == 1u && effects_of(s.game, EffectType::Popup) == 1u);
    CHECK(effects_of(s.game, EffectType::Shake) == 1u && effects_of(s.game, EffectType::Flash) == 1u);
    CHECK(s.game.blueprint().music[s.game.music()].name == "boss");

    EffectsLayer layer;
    layer.update(s.game);
    CHECK(layer.particle_count() == 30u && layer.shake() != Vec2{});
    observer::SoftwareRenderer canvas;
    CHECK(draw_game(canvas, s.game, 320u, 180u, &layer));
    for (u32 i = 0; i < 300u; ++i) {
        s.run(1);
        layer.update(s.game);
    }
    CHECK(layer.particle_count() == 0u && layer.shake() == Vec2{});

    // The usual sounds come without rules, and can be changed or turned off.
    Sim jump(side_game("", kHero));
    jump.run(10);
    jump.run(1, BUTTON_JUMP);
    CHECK(heard(jump.game, "jump"));
    Sim own(with(side_game("", kHero), R"("hero":{)", R"("hero":{"sounds":{"jump":"laser"},)"));
    own.run(10);
    own.run(1, BUTTON_JUMP);
    CHECK(heard(own.game, "laser") && !heard(own.game, "jump"));
    Sim silent(side_game("", kHero, "", R"(,"default_effects":false)"));
    silent.run(10);
    silent.run(1, BUTTON_JUMP);
    CHECK(silent.game.effects().empty());
    CHECK(fails_with(side_game("", kHero, R"({"when":{"event":"level_start"},"do":[{"action":"sound","sound":"jmp"}]})"), "unknown_sound"));
    CHECK(fails_with(with(text, "C5 G4 C4", "C5 H4"), "bad_notes"));
}

u32 pixels_of(const observer::SoftwareRenderer& canvas, observer::Color c) {
    u32 n = 0u;
    for (usize i = 0; i + 2u < canvas.byte_size(); i += 3u) {
        n += canvas.data()[i] == c.r && canvas.data()[i + 1u] == c.g && canvas.data()[i + 2u] == c.b ? 1u : 0u;
    }
    return n;
}

void test_pictures() {
    const std::string text = with(with(top_game("", R"({"prefab":"hero","at":[20,10]})"), R"("vars")", std::string(kPictures) + R"("vars")"),
                                  R"("hero":{)", R"("hero":{"sprite":"man",)");
    Sim s(text);
    observer::SoftwareRenderer canvas;
    CHECK(draw_game(canvas, s.game, 640u, 360u));
    const u32 red = pixels_of(canvas, {255, 0, 0});
    CHECK(red > 50u && red == pixels_of(canvas, {0, 0, 255}));  // Left half, right half
    const auto leftmost = [&](observer::Color c) {
        for (u32 x = 0; x < 640u; ++x) {
            const u8* p = canvas.data() + (180u * 640u + x) * 3u;
            if (p[0] == c.r && p[1] == c.g && p[2] == c.b) {
                return x;
            }
        }
        return 0u;
    };
    CHECK(leftmost({255, 0, 0}) < leftmost({0, 0, 255}));
    s.run(20, BUTTON_LEFT);
    CHECK(draw_game(canvas, s.game, 640u, 360u));
    CHECK(pixels_of(canvas, {255, 0, 0}) == 0u && pixels_of(canvas, {0, 255, 0}) == red);  // Runs
    CHECK(leftmost({0, 0, 255}) < leftmost({0, 255, 0}));                                   // and looks to the left

    // Turned by its direction, a picture keeps its size.
    Sim t(with(text, R"("sprite":"man",)", R"("sprite":"man","rotate":"facing",)"));
    t.run(30, BUTTON_UP);
    CHECK(draw_game(canvas, t.game, 640u, 360u));
    CHECK(std::abs(static_cast<int>(pixels_of(canvas, {0, 0, 255})) - static_cast<int>(red)) <= 40);

    CHECK(fails_with(with(text, R"(["gb","gb"])", R"(["rb","r?"])"), "unknown_color"));
    CHECK(fails_with(with(text, R"(["gb","gb"])", R"(["rb"])"), "frame_size"));
    CHECK(fails_with(with(text, R"("run":[1])", R"("run":[2])"), "out_of_range"));
    CHECK(fails_with(with(text, R"("sprite":"man")", R"("sprite":"men")"), "unknown_sprite"));

    // Every background and every kind of thing can be drawn at any size, without the heap.
    std::string scene = side_game(
        R"("ladder":{"body":"sensor","zone":{"type":"ladder"}},"sea":{"body":"sensor","size":[4,3],"zone":{"type":"water"}},
           "fan":{"body":"sensor","size":[3,3],"zone":{"type":"wind","speed":[2,3]}},"belt":{"conveyor":2},"ice":{"friction":0},
           "saw":{"body":"sensor","shape":"diamond","spin":90})",
        kHero + R"(,{"prefab":"ladder","at":[8,2]},{"prefab":"sea","at":[14,2]},{"prefab":"fan","at":[2,4]},{"prefab":"belt","at":[9,4]},
                   {"prefab":"ice","at":[10,4]},{"prefab":"saw","at":[7,5]})", "",
        R"(,"background":{"top":"#203050","bottom":"#80a0c0","stars":60,"layers":[{"kind":"clouds"},{"kind":"mountains"},{"kind":"city"},{"kind":"trees"}]})");
    scene = with(scene, R"("rules":[)", R"("hud":[{"bar":"n","max":10,"anchor":"top_left"},{"bar":"n","max":10,"text":"Can","anchor":"bottom_left"},{"text":"{n}"}],"rules":[)");
    Sim all(scene);
    EffectsLayer layer;
    CHECK(draw_game(canvas, all.game, 640u, 360u, &layer));
    const std::size_t heap = g_allocations;
    for (u32 i = 0; i < 60u; ++i) {
        all.run(1, BUTTON_RIGHT);
        layer.update(all.game);
        CHECK(draw_game(canvas, all.game, 640u, 360u, &layer));
        draw_debug(canvas, all.game, 640u, 360u);
    }
    CHECK(g_allocations == heap);
    for (const u32 size : {1u, 2u, 7u, 50u}) {
        CHECK(draw_game(canvas, all.game, size, size, &layer));
    }
    // Hills in front of nothing: use them on their own as well.
    Sim hills(with(scene, R"({"kind":"trees"})", R"({"kind":"hills","height":0.9,"parallax":1})"));
    CHECK(draw_game(canvas, hills.game, 320u, 180u));
}

// ----------------------------------------------------------------------------
// Live changes
// ----------------------------------------------------------------------------

// Pictures that are larger or smaller than their box.
void test_scaled_pictures() {
    const auto game = [](const std::string& scale, bool tiles) {
        const std::string blocks = kHero + (tiles ? "" : R"(,{"prefab":"block","at":[4.5,4.5],"repeat":{"count":4,"step":[1,0]}})");
        std::string text = top_game(R"("block":{"sprite":"s","sprite_scale":)" + scale + "}", blocks);
        text = with(text, R"("prefabs":)", R"("sprites":{"s":{"colors":{"r":"#ff0000"},"frames":[["r"]]}},"prefabs":)");
        return tiles ? with(text, R"("levels":[{)", R"("levels":[{"tiles":{"origin":[4,4],"legend":{"#":"block"},"rows":["####"]},)") : text;
    };
    // Drawn from a tile map, blocks look the same as one by one.
    const auto red = [](const std::string& text) {
        Sim s(text);
        observer::SoftwareRenderer canvas;
        CHECK(draw_game(canvas, s.game, 320u, 180u));
        std::vector<bool> out;
        for (usize i = 0; i < static_cast<usize>(320u) * 180u; ++i) {
            const u8* c = canvas.data() + i * 3u;
            out.push_back(c[0] > 200u && c[1] < 50u && c[2] < 50u);
        }
        return out;
    };
    for (const char* scale : {"0.5", "1", "2"}) {
        const std::vector<bool> one = red(game(scale, true));
        CHECK(one == red(game(scale, false)) && std::count(one.begin(), one.end(), true) > 50);
        const std::string sized = with(game(scale, false), R"("at":[4.5,4.5],"repeat":{"count":4,"step":[1,0]})", R"("at":[6,4.5],"size":[4,1])");
        CHECK(one == red(sized));
    }
}

// What must survive a change of the running game, or a snapshot from another version of it.
void test_records_and_old_snapshots() {
    const std::string base = with(top_game(R"("coin":{"body":"sensor"})", R"({"prefab":"hero","at":[5,5]})",
        R"({"when":{"event":"key","button":"action"},"do":[{"action":"set_var","var":"best","value":120}]},{"when":{"event":"key","button":"fire"},"do":[{"action":"win"}]})"),
        R"("vars":{"n":0})", R"("vars":{"n":0,"best":0},"save":["best"])");
    for (const bool over : {false, true}) {
        Sim s(base);
        s.run(1, BUTTON_ACTION);
        s.run(1);
        s.run(over ? 1 : 0, BUTTON_FIRE);
        // A wall where the hero stands: the level starts again.
        const std::string next = over ? base : with(base, R"("entities":[{"prefab":"hero","at":[5,5]})", R"("entities":[{"prefab":"hero","at":[15,5]},{"prefab":"wall","at":[5,5],"size":[3,3]})");
        CHECK(s.game.hot_reload(compile(next)));
        CHECK(s.var(1) == 120);
    }

    // A rule waits, but the blueprint has no such rule any more.
    Sim waits(top_game("", kHero, R"({"when":{"event":"level_start"},"do":[{"action":"wait","seconds":0.5},{"action":"add_var","var":"n","value":1}]})"));
    waits.run(5);
    GameSnapshot snapshot;
    CHECK(waits.game.save_snapshot(snapshot) && waits.game.hot_reload(compile(top_game("", kHero))));
    CHECK(waits.game.restore_snapshot(snapshot));
    waits.run(120);
    CHECK(waits.var() == 0);

    // More things in the level than there are now.
    Sim many(top_game("", kHero + R"(,{"prefab":"wall","at":[1.5,15],"repeat":{"count":30,"step":[1.2,0]}})"));
    many.run(5);
    CHECK(many.game.save_snapshot(snapshot) && many.game.hot_reload(compile(top_game("", kHero))));
    CHECK(many.game.restore_snapshot(snapshot) && many.game.hot_reload(compile(top_game("", kHero))));
    many.run(60);
}

void test_live_changes() {
    Blueprint next;
    Diagnostics d;
    const std::string bat = R"("bat":{"body":"kinematic","gravity_scale":0,"on_exit":"clamp","behaviors":[{"type":"patrol","speed":3}]},"coin":{"body":"sensor"})";
    const std::string things = kHero + R"(,{"prefab":"bat","at":[20,10]},{"prefab":"coin","at":[7,1.5]},{"prefab":"coin","at":[30,1.5]})";
    const std::string rule = R"({"when":{"event":"touch","a":"hero","b":"coin"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"n","value":1}]})";
    const std::string text = side_game(bat, things, rule);
    Sim s(text);
    s.run(40, BUTTON_RIGHT);
    CHECK(s.var() == 1 && s.count("coin") == 1u);
    const Vec2 hero = s.pos("hero");
    const Vec2 was = s.pos("bat");

    // A new wall, a new coin and a removed one: the rest goes on, and what was used up stays so.
    CHECK(load_blueprint(side_game(bat, kHero + R"(,{"prefab":"bat","at":[20,10]},{"prefab":"coin","at":[7,1.5]},{"prefab":"coin","at":[33,1.5]},
                                                    {"prefab":"coin","at":[35,1.5]},{"prefab":"ground","at":[36,3],"size":[1,4]})", rule), next, d));
    CHECK(s.game.hot_reload(next));
    CHECK(s.game.level_tick() == 40u && s.var() == 1 && s.count("coin") == 2u && s.pos("hero") == hero && s.pos("bat") == was);
    s.run(1);
    CHECK(s.pos("bat") != was && s.game.dropped() == 0u);

    // A wall where the hero stands: the level starts again, with the variables of its start.
    CHECK(load_blueprint(side_game(bat, things + R"(,{"prefab":"ground","at":[)" + std::to_string(hero.x) + R"(,3],"size":[4,4]})", rule), next, d));
    CHECK(s.game.hot_reload(next));
    CHECK(s.game.level_tick() == 0u && s.var() == 0 && s.count("coin") == 2u);

    // What loses its behavior stops.
    Sim stop(text);
    stop.run(30);
    CHECK(load_blueprint(with(text, R"([{"type":"patrol","speed":3}])", "[]"), next, d));
    CHECK(stop.game.hot_reload(next));
    const Vec2 there = stop.pos("bat");
    stop.run(60);
    CHECK(stop.pos("bat") == there && stop.game.level_tick() == 90u);
    Sim stunned(side_game(bat + R"(,"stone":{"body":"kinematic","gravity_scale":0})", things,
                          R"({"when":{"event":"key","button":"action"},"do":[{"action":"become","target":"bat","prefab":"stone"}]})"));
    stunned.run(30);
    stunned.run(1, BUTTON_ACTION);
    const Vec2 stood = stunned.pos("stone");
    stunned.run(60);
    CHECK((stunned.pos("stone") - stood).length() < 0.001f);

    // A hero that grows on the ground stays there.
    Sim grow(text);
    grow.run(60, BUTTON_RIGHT);
    const f32 x = grow.pos("hero").x;
    CHECK(load_blueprint(with(with(text, R"("hero":{"size":[1,1])", R"("hero":{"size":[1.2,2])"), kHero, R"({"prefab":"hero","at":[5,2]})"), next, d));
    CHECK(grow.game.hot_reload(next) && near(grow.pos("hero").x, x, 0.001f) && near(grow.pos("hero").y, 2.0f, 0.02f));
}

// ----------------------------------------------------------------------------
// Everything at once: deterministic, no heap, snapshots exact
// ----------------------------------------------------------------------------

void test_all_together() {
    const std::string text = hero_with(side_game(
        R"("ladder":{"body":"sensor","zone":{"type":"ladder"}},"sea":{"body":"sensor","size":[6,3],"zone":{"type":"water"}},
           "fan":{"body":"sensor","size":[3,8],"zone":{"type":"wind","speed":[1,8]}},"belt":{"size":[4,0.5],"conveyor":2},
           "pad":{"size":[1,0.5],"spring":6},"shot":{"body":"sensor","size":[0.2,0.2],"behaviors":[{"type":"lifetime","seconds":1}]},
           "eye":{"tag":"enemy","body":"kinematic","gravity_scale":0,"on_exit":"clamp","behaviors":[{"type":"chase","speed":3,"pathfinding":true},
                  {"type":"shoot","projectile":"shot","speed":6,"every":0.7,"count":5,"spread":90,"aim":"target"}]})",
        kHero + R"(,{"prefab":"ladder","at":[10,1.5],"repeat":{"count":6,"step":[0,1]}},{"prefab":"ground","at":[15,7],"size":[8,0.6]},
                   {"prefab":"sea","at":[24,2.5]},{"prefab":"fan","at":[32,5]},{"prefab":"belt","at":[16,1.25]},{"prefab":"pad","at":[2,1.25]},
                   {"prefab":"eye","at":[35,15]},{"prefab":"eye","at":[20,15]})",
        R"({"when":{"event":"timer","every":0.3},"if":[{"chance":0.5}],"do":[{"action":"add_var","var":"n","value":[1,3]},{"action":"wait","seconds":0.2},
            {"action":"particles","at":"player"}],"else":[{"action":"shake"}]},
           {"when":{"event":"touch","a":"hero","b":"shot"},"do":[{"action":"push","target":"a","from":"b","speed":9},{"action":"destroy","target":"b"}]})"),
        R"("wall_jump":true,"dash":{},"max_jumps":2)");
    Sim a(text);
    Sim b(text);
    PCG32 rng(7u);
    GameSnapshot snapshot;
    CHECK(a.game.save_snapshot(snapshot));
    u64 at_snapshot = 0u;
    std::vector<InputFrame> since;
    since.reserve(1000u);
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
    CHECK(heap == 0u && a.game.dropped() == 0u);
    const u64 end = a.game.state_hash();
    CHECK(a.game.restore_snapshot(snapshot) && a.game.state_hash() == at_snapshot);
    for (const InputFrame& in : since) {
        (void)a.game.tick(in);
    }
    CHECK(a.game.state_hash() == end);

    // The same on every build of the engine.
    if (end != 0xc21d7b52956f8b28ULL) {
        std::fprintf(stderr, "[FAIL] state hash 0x%016llx\n", static_cast<unsigned long long>(end));
        ++test::g_failures;
    }
}

}  // namespace

int main() {
    test_ladder();
    test_water();
    test_wind_and_floors();
    test_wall_jump_and_dash();
    test_vehicle();
    test_grid();
    test_grid_puzzles();
    test_mouse_and_second_player();
    test_targets();
    test_pathfinding();
    test_spread();
    test_push_and_direction();
    test_rules();
    test_cameras();
    test_effects();
    test_pictures();
    test_scaled_pictures();
    test_records_and_old_snapshots();
    test_live_changes();
    test_all_together();
    return test::finish("test_features");
}
