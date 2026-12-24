#include "game_support.hpp"

#include <functional>
#include <tuple>
#include <vector>

namespace {

void test_platformer_movement() {
    Sim s(side_game("", kHero + R"(,{"prefab":"ground","at":[12,2],"size":[1,2]})"));
    s.run(30);
    CHECK(near(s.pos("hero").y, 1.5f, 0.001f));

    // Full jump reaches jump_height; a tap reaches clearly less.
    f32 top = 0.0f;
    s.run(1, BUTTON_JUMP);
    for (u32 i = 0; i < 60u; ++i) {
        s.run(1, BUTTON_JUMP);
        top = std::max(top, s.pos("hero").y);
    }
    CHECK(near(top, 4.5f, 0.05f));
    s.run(30, BUTTON_JUMP);  // Holding the button does not jump again
    CHECK(near(s.pos("hero").y, 1.5f, 0.001f));
    s.run(1);
    s.run(3, BUTTON_JUMP);
    top = 0.0f;
    for (u32 i = 0; i < 60u; ++i) {
        s.run(1);
        top = std::max(top, s.pos("hero").y);
    }
    CHECK(top > 1.9f && top < 3.5f);

    // Speed, wall, and jumping over it.
    s.run(120, BUTTON_RIGHT);
    CHECK(near(s.pos("hero").x, 11.0f, 0.001f));
    s.run(40, BUTTON_RIGHT | BUTTON_JUMP);
    s.run(60, BUTTON_RIGHT);
    CHECK(s.pos("hero").x > 14.0f);

    // The sides of the level block.
    s.run(600, BUTTON_RIGHT);
    CHECK(near(s.pos("hero").x, 39.5f, 0.001f));
    CHECK(s.game.lives() == 3 && s.game.dropped() == 0u);
}

void test_coyote_and_buffer() {
    const std::string text = R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"prefabs":{
      "hero":{"controller":{"type":"platformer","speed":6,"jump_height":3,"max_jumps":2}},"ground":{}},
      "levels":[{"bounds":[0,-20,40,20],"entities":[{"prefab":"ground","at":[5,0.5],"size":[10,1]},
      {"prefab":"hero","at":[9,1.5]}]}]})";
    Sim s(text);
    s.run(10);
    while (s.pos("hero").x < 10.55f) {
        s.run(1, BUTTON_RIGHT);
    }
    s.run(2, BUTTON_RIGHT);  // In the air now
    CHECK((s.game.actor_at(s.dense("hero")).flags & ACTOR_GROUNDED) == 0u);
    s.run(1, BUTTON_JUMP);
    CHECK(s.game.actor_at(s.dense("hero")).jumps_used == 1u);
    s.run(10, BUTTON_JUMP);
    s.run(1);
    s.run(1, BUTTON_JUMP);
    CHECK(s.game.actor_at(s.dense("hero")).jumps_used == 2u);
    s.run(1);
    s.run(1, BUTTON_JUMP);
    CHECK(s.game.actor_at(s.dense("hero")).jumps_used == 2u);
    s.run(240);
    CHECK(s.game.lives() < 3);  // Fell out of the level and came back
}

void test_one_way_and_lift() {
    Sim s(side_game(R"("ledge":{"one_way":true},"lift":{"behaviors":[{"type":"path","points":[[6,0],[6,3]],"speed":3}]})",
                    kHero + R"(,{"prefab":"ledge","at":[5,3],"size":[3,0.4]},{"prefab":"lift","at":[15,3],"size":[4,0.5]})"));
    s.run(5);
    s.run(40, BUTTON_JUMP);
    s.run(40);
    CHECK(near(s.pos("hero").y, 3.7f, 0.001f));  // Jumped through the ledge and stands on it
    s.run(5, BUTTON_DOWN);
    s.run(60);
    CHECK(near(s.pos("hero").y, 1.5f, 0.001f));

    // Rides along with a platform, sideways, up and down again.
    Sim r(side_game(R"("lift":{"behaviors":[{"type":"path","points":[[6,0],[6,3]],"speed":3}]})",
                    R"({"prefab":"lift","at":[15,3],"size":[4,0.5]},{"prefab":"hero","at":[15,3.75]})"));
    f32 highest = 0.0f;
    for (u32 i = 0; i < 400u; ++i) {
        r.run(1);
        const Vec2 offset = r.pos("hero") - r.pos("lift");
        highest = std::max(highest, r.pos("lift").y);
        if (!near(offset.x, 0.0f, 0.01f) || !near(offset.y, 0.75f, 0.03f)) {
            std::fprintf(stderr, "[FAIL] lost the platform at tick %u\n", i);
            ++test::g_failures;
            break;
        }
    }
    CHECK(near(highest, 6.0f));
}

void test_rules() {
    const std::string prefabs = R"("coin":{"body":"sensor","size":[0.5,0.5]},
      "slime":{"tag":"enemy","body":"kinematic","behaviors":[{"type":"patrol","speed":2}]},
      "flag":{"tag":"goal","body":"sensor","size":[1,2]})";
    const std::string rules = R"(
      {"id":"c","when":{"event":"touch","a":"hero","b":"coin"},"do":[{"action":"destroy","target":"b"},{"action":"add_var","var":"n","value":5}]},
      {"id":"stomp","when":{"event":"touch","a":"hero","b":"slime","side":"top"},"do":[{"action":"destroy","target":"b"},{"action":"set_velocity","target":"a","y":10}]},
      {"id":"hurt","when":{"event":"touch","a":"hero","b":"slime","side":["left","right"]},"do":[{"action":"damage","target":"a"}]},
      {"id":"dead","when":{"event":"destroyed","a":"slime"},"do":[{"action":"add_var","var":"n","value":100}]},
      {"id":"all","when":{"event":"condition"},"if":[{"count":"coin","op":"==","value":0}],"do":[{"action":"spawn","prefab":"flag","at":[20,2]}]},
      {"id":"win","when":{"event":"touch","a":"hero","b":"flag"},"do":[{"action":"win"}]})";
    Sim s(side_game(prefabs, kHero + R"(,{"prefab":"coin","at":[8,1.5]},{"prefab":"coin","at":[10,1.5]})", rules));
    s.run(20, BUTTON_RIGHT);
    CHECK(s.count("coin") == 2u && s.var() == 0);
    s.run(50, BUTTON_RIGHT);
    CHECK(s.count("coin") == 0u && s.var() == 10 && s.count("flag") == 1u);
    s.run(200, BUTTON_RIGHT);
    CHECK(s.game.status() == Status::Won);
    const u64 frozen = s.game.state_hash();
    s.run(10, BUTTON_LEFT);
    CHECK(s.game.state_hash() == frozen);

    // Stomping from above, and being hurt from the side.
    Sim t(side_game(prefabs, R"({"prefab":"hero","at":[5,6]},{"prefab":"slime","at":[5,1.5]},{"prefab":"ground","at":[4,2],"size":[1,2]},{"prefab":"ground","at":[6,2],"size":[1,2]},{"prefab":"coin","at":[30,5]})", rules));
    t.run(60);
    CHECK(t.count("slime") == 0u && t.var() == 100 && t.game.lives() == 3);
    Sim u(side_game(prefabs, kHero + R"(,{"prefab":"slime","at":[10,1.5]},{"prefab":"coin","at":[30,5]})", rules));
    u.run(80, BUTTON_RIGHT);
    CHECK(u.game.lives() == 2 && u.count("slime") == 1u);
}

void test_levels_lives_and_vars() {
    const std::string text = R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side","lives":2,"on_death":"restart_level"},
      "vars":{"n":1},"prefabs":{"hero":{"controller":{"type":"platformer"}},"ground":{}},
      "levels":[{"bounds":[0,0,20,10],"message":"hi {n}","entities":[{"prefab":"ground","at":[10,0.5],"size":[20,1]},{"prefab":"hero","at":[3,1.5]}]},
                {"bounds":[0,0,20,10],"entities":[{"prefab":"hero","at":[4,5]}]}],
      "rules":[{"id":"k","when":{"event":"key","button":"action"},"levels":[1],"do":[{"action":"add_var","var":"n","value":1}]},
               {"id":"f","when":{"event":"key","button":"fire"},"do":[{"action":"next_level"}]},
               {"id":"o","when":{"event":"timer","every":0.1},"once":true,"do":[{"action":"add_var","var":"n","value":10}]}]})";
    Sim s(text);
    CHECK(s.game.message() == "hi {n}");
    char buffer[16];
    CHECK(std::string(buffer, s.game.expand_text(s.game.message(), buffer, sizeof(buffer))) == "hi 1");
    CHECK(s.game.expand_text("{lives}/{level}/{nope}abcdefghijk", buffer, 7u) == 7u);
    CHECK(std::string(buffer, 7u) == "2/1/{no");
    s.run(20);
    CHECK(s.var() == 11);  // Once per level
    s.run(3, BUTTON_ACTION);
    CHECK(s.var() == 12);  // Held down counts once
    s.run(1, BUTTON_FIRE);
    CHECK(s.game.level() == 1u && s.var() == 12 && s.var(VAR_LEVEL) == 2);
    s.run(200);  // Level 2 has no floor
    CHECK(s.game.status() == Status::Lost && s.game.lives() == 0);
    s.game.restart();
    CHECK(s.game.status() == Status::Playing && s.game.lives() == 2 && s.var() == 1 && s.game.level() == 0u);

    Sim limit(side_game("", kHero, "", R"(,"time_limit":1,"lives":3)"));
    limit.run(59);
    CHECK(limit.game.lives() == 3 && limit.var(VAR_TIME_LEFT) == 1);
    limit.run(1);
    CHECK(limit.game.lives() == 2 && limit.game.level_tick() == 0u);
}

void test_top_down() {
    Sim s(top_game(R"("ghost":{"tag":"enemy","body":"kinematic","behaviors":[{"type":"chase","speed":3}]},
                      "bullet":{"tag":"projectile","body":"sensor","size":[0.3,0.3],"destroy_on_solid":true})",
                   R"({"prefab":"hero","at":[5,10]},{"prefab":"wall","at":[10,10],"size":[1,6]},{"prefab":"ghost","at":[30,10]})"));
    s.run(100, BUTTON_RIGHT);
    CHECK(near(s.pos("hero").x, 9.0f, 0.001f));
    CHECK(s.pos("ghost").x < 26.0f);
    s.run(100, BUTTON_UP | BUTTON_LEFT);
    s.run(200, BUTTON_UP);
    CHECK(near(s.pos("hero").y, 19.5f, 0.001f));  // Clamped to the level
    CHECK(s.game.lives() == 3);

    // Weapon: aims with the mouse, bullets stop at walls and hit fast without tunnelling.
    Sim w(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"vars":{"n":0},"prefabs":{
      "hero":{"controller":{"type":"topdown"},"weapon":{"projectile":"bullet","speed":60,"cooldown":0.5,"aim":"mouse"}},
      "bullet":{"body":"sensor","size":[0.2,0.2],"destroy_on_solid":true},"wall":{},
      "thin":{"body":"sensor","size":[0.1,2],"health":2}},
      "levels":[{"bounds":[0,0,40,20],"entities":[{"prefab":"hero","at":[5,10]},{"prefab":"thin","at":[20.37,10]},{"prefab":"wall","at":[5,15],"size":[4,0.1]}]}],
      "rules":[{"id":"h","when":{"event":"touch","a":"bullet","b":"thin"},"do":[{"action":"destroy","target":"a"},{"action":"damage","target":"b"},{"action":"add_var","var":"n","value":1}]}]})");
    w.run(1, BUTTON_FIRE, {30.0f, 10.0f});
    CHECK(w.count("bullet") == 1u);
    w.run(29, BUTTON_FIRE, {30.0f, 10.0f});
    CHECK(w.var() == 1 && w.count("bullet") == 0u && w.count("thin") == 1u);
    w.run(30, BUTTON_FIRE, {30.0f, 10.0f});
    CHECK(w.var() == 2 && w.count("thin") == 0u);
    w.run(1, BUTTON_FIRE, {5.0f, 19.0f});
    w.run(20);
    CHECK(w.count("bullet") == 0u && w.var() == 2);
}

void test_breakout_ball() {
    Sim s(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"vars":{"n":0},"prefabs":{
      "paddle":{"size":[4,0.5],"controller":{"type":"topdown","axis":"x","speed":14}},
      "ball":{"size":[0.5,0.5],"body":"kinematic","behaviors":[{"type":"bounce","speed":10,"direction":[0.4,1]}]},
      "wall":{},"brick":{"size":[2,1]}},
      "levels":[{"bounds":[0,0,20,20],"entities":[{"prefab":"paddle","at":[10,1]},{"prefab":"ball","at":[10,5]},
        {"prefab":"wall","at":[0.5,10],"size":[1,20]},{"prefab":"wall","at":[19.5,10],"size":[1,20]},{"prefab":"wall","at":[10,19.5],"size":[18,1]},
        {"prefab":"brick","at":[4,15],"repeat":{"count":6,"step":[2.2,0]}}]}],
      "rules":[{"id":"b","when":{"event":"touch","a":"ball","b":"brick"},"do":[{"action":"destroy","target":"b"}]},
               {"id":"l","when":{"event":"leave_bounds","a":"ball"},"do":[{"action":"lose_life"},{"action":"spawn","prefab":"ball","at":[10,5]}]},
               {"id":"w","when":{"event":"condition"},"if":[{"count":"brick","op":"==","value":0}],"do":[{"action":"win"}]}]})");
    // A trivial bot follows the ball, always hitting it off-center to vary the angle.
    for (u32 i = 0; i < 60u * 120u && s.game.status() == Status::Playing; ++i) {
        const f32 aim = s.pos("ball").x + ((i / 300u) % 2u == 0u ? 0.9f : -0.7f);
        const f32 dx = aim - s.pos("paddle").x;
        s.run(1, dx > 0.2f ? BUTTON_RIGHT : (dx < -0.2f ? BUTTON_LEFT : 0u));
    }
    CHECK(s.game.status() == Status::Won);
    CHECK(s.game.lives() == 3);

    Sim miss(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"prefabs":{
      "paddle":{"size":[1,0.5],"controller":{"type":"topdown","axis":"x"}},
      "ball":{"body":"kinematic","behaviors":[{"type":"bounce","speed":10,"direction":[0,-1]}]}},
      "levels":[{"bounds":[0,0,20,20],"entities":[{"prefab":"paddle","at":[3,1]},{"prefab":"ball","at":[10,5]}]}],
      "rules":[{"id":"l","when":{"event":"leave_bounds","a":"ball"},"do":[{"action":"lose_life"},{"action":"spawn","prefab":"ball","at":[10,5]}]}]})");
    miss.run(40);
    CHECK(miss.game.lives() == 2 && miss.count("ball") == 1u);
}

void test_dynamic_and_others() {
    // A crate falls, is pushed along by the player, and can be stood on.
    Sim s(side_game(R"("crate":{"body":"dynamic"})", kHero + R"(,{"prefab":"crate","at":[8,5]})"));
    s.run(90);
    CHECK(near(s.pos("crate").y, 1.5f, 0.02f));
    const f32 before = s.pos("crate").x;
    s.run(90, BUTTON_RIGHT);
    CHECK(s.pos("crate").x > before + 1.0f && s.pos("hero").x < s.pos("crate").x - 0.9f);
    s.run(30);
    s.run(30, BUTTON_JUMP | BUTTON_RIGHT);
    s.run(6, BUTTON_RIGHT);
    s.run(60);
    CHECK(s.pos("hero").y > 1.4f && s.game.lives() == 3);

    // Hop, shoot, lifetime, wrap, patrol at edges, become, checkpoint, teleport.
    Sim t(side_game(R"("frog":{"body":"kinematic","behaviors":[{"type":"hop","every":0.5,"height":2}]},
      "gun":{"behaviors":[{"type":"shoot","projectile":"shot","every":0.5,"speed":10,"aim":"left"}]},
      "shot":{"body":"sensor","size":[0.3,0.3],"behaviors":[{"type":"lifetime","seconds":1}]},
      "bird":{"body":"kinematic","gravity_scale":0,"on_exit":"wrap","behaviors":[{"type":"linear","velocity":[10,0]}]},
      "walker":{"body":"kinematic","behaviors":[{"type":"patrol","speed":3}]},"box":{})",
                    kHero + R"(,{"prefab":"frog","at":[10,1.5]},{"prefab":"gun","at":[30,10]},{"prefab":"bird","at":[20,15]},
                       {"prefab":"box","at":[20,5],"size":[6,1]},{"prefab":"walker","at":[20,6]})"));
    f32 frog_top = 0.0f;
    f32 walker_low = 100.0f;
    f32 walker_min = 100.0f;
    f32 walker_max = 0.0f;
    for (u32 i = 0; i < 600u; ++i) {
        t.run(1);
        frog_top = std::max(frog_top, t.pos("frog").y);
        walker_low = std::min(walker_low, t.pos("walker").y);
        walker_min = std::min(walker_min, t.pos("walker").x);
        walker_max = std::max(walker_max, t.pos("walker").x);
        CHECK(t.count("shot") <= 2u);
    }
    CHECK(near(frog_top, 3.5f, 0.06f));
    CHECK(near(walker_low, 6.0f, 0.001f) && walker_min > 16.4f && walker_min < 17.6f && walker_max > 22.4f);
    CHECK(t.count("bird") == 1u && t.count("shot") >= 1u);

    Sim c(side_game(R"("big":{"size":[2,2],"controller":{"type":"platformer"}},"pit":{"body":"sensor"},"mark":{"body":"sensor"})",
                    kHero + R"(,{"prefab":"mark","at":[10,1.5]},{"prefab":"pit","at":[15,1.5]},{"prefab":"mark","at":[30,1.5]})",
                    R"({"id":"m","when":{"event":"touch","a":"tag:player","b":"mark"},"do":[{"action":"checkpoint"},{"action":"become","target":"a","prefab":"big"}]},
                       {"id":"p","when":{"event":"touch","a":"tag:player","b":"pit"},"do":[{"action":"lose_life"}]},
                       {"id":"k","when":{"event":"key","button":"action"},"do":[{"action":"teleport","target":"tag:player","to":[25,5]}]})"));
    c.run(60, BUTTON_RIGHT);
    CHECK(c.count("big") == 1u && c.count("hero") == 0u);
    c.run(1);
    while (c.game.lives() == 3 && c.game.total_ticks() < 1000u) {
        c.run(1, BUTTON_RIGHT);
    }
    CHECK(c.game.lives() == 2 && c.pos("big").x > 8.0f && c.pos("big").x < 11.0f);
    c.run(1, BUTTON_ACTION);
    CHECK(near(c.pos("big").x, 25.0f, 0.2f));
    c.run(60);
    CHECK(near(c.pos("big").y, 2.0f, 0.001f));

    // A checkpoint over a pit is touched while falling: back to where the player last stood, with
    // its feet on the floor although it has grown since.
    Sim v(side_game(R"("big":{"size":[2,2],"controller":{"type":"platformer"}},"high":{"size":[1,3]},"mark":{"body":"sensor","size":[1,4]})",
                    R"({"prefab":"high","at":[5,1.5],"size":[8,3]},{"prefab":"hero","at":[5,3.5]},{"prefab":"mark","at":[11,2]})",
                    R"({"id":"m","when":{"event":"touch","a":"tag:player","b":"mark"},"once":true,"do":[{"action":"checkpoint"},{"action":"become","target":"a","prefab":"big"}]},
                       {"id":"k","when":{"event":"key","button":"action"},"do":[{"action":"lose_life"}]})"));
    v.run(60, BUTTON_RIGHT);
    v.run(1, BUTTON_ACTION);
    v.run(30);
    CHECK(v.game.lives() == 2 && v.count("big") == 1u);
    CHECK(v.pos("big").x > 8.0f && v.pos("big").x < 10.0f && near(v.pos("big").y, 4.0f, 0.001f));
}

InputFrame scripted(PCG32& rng, InputFrame last) {
    if (rng.next_u32() % 12u == 0u) {
        last.buttons = static_cast<u16>(rng.next_u32() & 0xFFu);
        last.mouse = {rng.range_f32(0.0f, 40.0f), rng.range_f32(0.0f, 14.0f)};
    }
    return last;
}

u64 play_example(u32 ticks) {
    GameRuntime game;
    CHECK(game.init(compile(std::string(blueprint_example()))));
    PCG32 rng;
    rng.seed(5u);
    InputFrame in{};
    u64 hash = kFnv1aOffsetBasis64;
    for (u32 i = 0; i < ticks; ++i) {
        in = scripted(rng, in);
        (void)game.tick(in);
        if (game.status() != Status::Playing) {
            game.restart();
        }
        hash = fnv1a_64_value(hash, game.state_hash());
    }
    CHECK(game.dropped() == 0u);
    return hash;
}

void test_determinism() {
    const u64 hash = play_example(6000u);
    CHECK(hash == play_example(6000u));
    // The same number in every build configuration. Changes only when the game rules change.
    constexpr u64 kGolden = 0xee38be1c6b661539ULL;
    if (hash != kGolden) {
        std::fprintf(stderr, "[FAIL] state hash 0x%016llx, expected 0x%016llx\n", static_cast<unsigned long long>(hash),
                     static_cast<unsigned long long>(kGolden));
        ++test::g_failures;
    }
}

void test_snapshots() {
    GameRuntime game;
    CHECK(game.init(compile(std::string(blueprint_example()))));
    PCG32 rng;
    rng.seed(8u);
    std::vector<InputFrame> inputs(900u);
    InputFrame in{};
    for (InputFrame& frame : inputs) {
        frame = in = scripted(rng, in);
    }
    GameSnapshot snapshot;
    CHECK(!game.restore_snapshot(snapshot));
    for (u32 i = 0; i < 300u; ++i) {
        (void)game.tick(inputs[i]);
    }
    CHECK(game.save_snapshot(snapshot));
    const u64 at_save = game.state_hash();
    std::vector<u64> expected;
    for (u32 i = 300u; i < 900u; ++i) {
        (void)game.tick(inputs[i]);
        expected.push_back(game.state_hash());
    }
    CHECK(game.restore_snapshot(snapshot) && game.state_hash() == at_save);
    bool same = true;
    for (u32 i = 300u; i < 900u; ++i) {
        (void)game.tick(inputs[i]);
        same = same && game.state_hash() == expected[i - 300u];
    }
    CHECK(same);

    GameRuntime moved = std::move(game);
    CHECK(!game.is_initialized() && moved.restore_snapshot(snapshot) && moved.state_hash() == at_save);
}

void test_no_heap_in_tick() {
    GameRuntime game;
    CHECK(game.init(compile(side_game(
        R"("crate":{"body":"dynamic"},"gun":{"behaviors":[{"type":"shoot","projectile":"shot","every":0.1}]},
           "shot":{"body":"sensor","destroy_on_solid":true,"size":[0.2,0.2]},"slime":{"body":"kinematic","behaviors":[{"type":"chase"}]})",
        kHero + R"(,{"prefab":"gun","at":[30,10]},{"prefab":"crate","at":[8,3],"repeat":{"count":8,"step":[1.5,0.5]}},{"prefab":"slime","at":[25,1.5]})",
        R"({"id":"a","when":{"event":"touch","a":"shot","b":"hero"},"do":[{"action":"damage","target":"b"},{"action":"destroy","target":"a"},{"action":"message","text":"ouch {n}"}]},
           {"id":"b","when":{"event":"timer","every":0.5},"do":[{"action":"spawn","prefab":"crate","at":[2,10,38,18]}]},
           {"id":"c","when":{"event":"touch","a":"any","b":"any","stay":true},"do":[{"action":"add_var","var":"n","value":1}]})",
        R"(,"lives":99,"on_death":"restart_level")"))));
    GameSnapshot snapshot;
    CHECK(game.save_snapshot(snapshot));
    PCG32 rng;
    rng.seed(3u);
    InputFrame in{};
    const std::size_t before = g_allocations;
    for (u32 i = 0; i < 3000u; ++i) {
        in = scripted(rng, in);
        (void)game.tick(in);
        if (i % 100u == 99u) {
            CHECK(game.save_snapshot(snapshot));
        }
    }
    CHECK(g_allocations == before);
}

json::Value patched(std::string_view text, std::string_view patch) {
    json::Value doc;
    json::Value ops;
    json::ParseError error;
    json::PatchError patch_error;
    CHECK(json::parse(text, doc, error) && json::parse(patch, ops, error));
    CHECK(json::apply_patch(doc, ops, patch_error));
    return doc;
}

void test_hot_reload() {
    Sim s{std::string(blueprint_example())};
    s.run(50, BUTTON_RIGHT);
    s.run(20, BUTTON_RIGHT | BUTTON_JUMP);
    const Vec2 hero = s.pos("hero");
    const Vec2 slime = s.pos("slime");
    const u64 before = s.game.state_hash();

    // The same blueprint again changes nothing.
    CHECK(s.game.hot_reload(compile(std::string(blueprint_example()))));
    CHECK(s.pos("hero") == hero && s.pos("slime") == slime);
    GameSnapshot snapshot;
    CHECK(s.game.save_snapshot(snapshot));

    // Tuning keeps every position.
    Blueprint next;
    Diagnostics d;
    CHECK(compile_blueprint(patched(blueprint_example(),
                                    R"([{"op":"replace","path":"/prefabs/hero/controller/jump_height","value":5},
                                        {"op":"add","path":"/vars/extra","value":7},{"op":"remove","path":"/rules/0"}])"),
                            next, d));
    CHECK(s.game.hot_reload(next));
    CHECK(s.pos("hero") == hero && s.pos("slime") == slime && s.var(1u) == 7);
    CHECK(s.game.blueprint().prefabs[s.game.blueprint().find_prefab("hero")].controller.jump_height == 5.0f);

    // Going back to the old blueprint and state is exact.
    CHECK(s.game.hot_reload(compile(std::string(blueprint_example()))) && s.game.restore_snapshot(snapshot));
    CHECK(s.game.state_hash() != 0u && s.pos("hero") == hero);
    (void)before;

    // Something new appears in the running level, and everything else goes on.
    CHECK(compile_blueprint(patched(blueprint_example(),
                                    R"([{"op":"add","path":"/levels/0/entities/-","value":{"prefab":"spike","at":[35,2.3]}}])"),
                            next, d));
    CHECK(s.game.hot_reload(next));
    CHECK(s.pos("hero") == hero && s.count("spike") == 3u && s.game.level_tick() == 70u);
    CHECK(s.pos("slime") == slime);

    // Many more entities than the runtime had room for.
    CHECK(compile_blueprint(patched(blueprint_example(),
                                    R"([{"op":"add","path":"/levels/0/entities/-","value":{"prefab":"coin","at":[1,10],"repeat":{"count":200,"step":[0.1,0]}}},
                                        {"op":"add","path":"/levels/0/entities/-","value":{"prefab":"coin","at":[1,9],"repeat":{"count":200,"step":[0.1,0]}}}])"),
                            next, d));
    const u32 capacity = s.game.capacity();
    CHECK(s.game.hot_reload(next) && s.game.capacity() > capacity && s.count("coin") > 390u);
    CHECK(!s.game.restore_snapshot(snapshot));  // Other capacity: refused, not misread
    s.run(100, BUTTON_RIGHT);
}

void test_moving_ground() {
    // A checkpoint touched on a lift must not put the player into the pit below the lift's way.
    const std::string rules = R"({"id":"m","when":{"event":"touch","a":"hero","b":"mark"},"do":[{"action":"checkpoint"}]},
                                 {"id":"k","when":{"event":"key","button":"action"},"do":[{"action":"lose_life"}]})";
    const std::string level = R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"prefabs":{
      "hero":{"size":[1,1],"controller":{"type":"platformer","speed":6}},"ground":{},"mark":{"body":"sensor","size":[1,4]},
      "lift":{"behaviors":[{"type":"path","points":[[10,0]],"speed":3}]}},
      "levels":[{"bounds":[0,0,40,20],"entities":[{"prefab":"ground","at":[4,2],"size":[4,1]},LIFT,
        {"prefab":"hero","at":[HERO,3]},{"prefab":"mark","at":[14,3]}]}],"rules":[)" + rules + "]}";
    const auto with = [&](const std::string& lift, const std::string& hero) {
        std::string text = level;
        text.replace(text.find("LIFT"), 4u, lift);
        text.replace(text.find("HERO"), 4u, hero);
        return text;
    };
    Sim s(with(R"({"prefab":"lift","at":[8,2],"size":[4,1]})", "5"));
    s.run(20, BUTTON_RIGHT);
    s.run(120);
    CHECK(s.pos("hero").x > 13.0f);
    s.run(1, BUTTON_ACTION);
    s.run(120);
    CHECK(s.game.lives() == 2 && s.pos("hero").x < 6.7f && near(s.pos("hero").y, 3.0f, 0.001f));

    // Tiles carry their rider like one large platform, sideways and up.
    for (const char* point : {"[10,0]", "[0,8]", "[6,6]"}) {
        std::string tiles = with(R"({"prefab":"lift","at":[8,2],"repeat":{"count":6,"step":[1,0]}})", "9.5");
        std::string whole = with(R"({"prefab":"lift","at":[10.5,2],"size":[6,1]})", "9.5");
        for (std::string* text : {&tiles, &whole}) {
            text->replace(text->find("[10,0]"), 6u, point);
            text->replace(text->find(R"("speed":3)"), 9u, R"("speed":1.5)");
        }
        Sim a(tiles);
        Sim b(whole);
        a.run(5);
        b.run(5);
        u32 airborne = 0u;
        for (u32 i = 0; i < 150u; ++i) {
            a.run(1);
            b.run(1);
            airborne += (a.game.actor_at(a.dense("hero")).flags & ACTOR_GROUNDED) == 0u ? 1u : 0u;
        }
        CHECK(near(a.pos("hero").x, b.pos("hero").x, 0.01f) && near(a.pos("hero").y, b.pos("hero").y, 0.01f));
        CHECK(airborne == 0u);
    }

    // Also on the way down, where the tiles block each other by rounding errors.
    for (const auto& [x, y, speed] : {std::tuple<i32, i32, i32>{7, -5, 6}, {3, -8, 2}, {-6, -6, 2}, {-9, -2, 5}, {9, -7, 3}}) {
        for (const char* at : {"25.5", "25.8", "26.1"}) {
            Sim d(std::string(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"prefabs":{
              "hero":{"size":[0.8,1.2],"controller":{"type":"platformer"}},"lift":{"size":[1,0.5],"behaviors":[{"type":"path","points":[[)") +
                  std::to_string(x) + "," + std::to_string(y) + R"(]],"speed":)" + std::to_string(speed) + R"(}]}},
              "levels":[{"bounds":[0,0,60,40],"entities":[{"prefab":"lift","at":[)" + at + R"(,20],"repeat":{"count":6,"step":[1,0]}},
                {"prefab":"hero","at":[28.3,20.85]}]}]})");
            d.run(2);
            const f32 offset = d.pos("hero").x - d.pos("lift").x;
            const u32 ticks = static_cast<u32>(std::sqrt(static_cast<f32>(x * x + y * y)) / static_cast<f32>(speed) * 60.0f) - 5u;
            u32 airborne = 0u;
            for (u32 i = 0; i < ticks; ++i) {
                d.run(1);
                airborne += d.pos("hero").y - d.pos("lift").y > 0.852f ? 1u : 0u;
            }
            CHECK(airborne <= 2u && near(d.pos("hero").x - d.pos("lift").x, offset, 0.05f));
        }
    }
    // Just over the border between two tiles.
    for (const char* hero : {"10.6", "10.62", "10.65", "10.68"}) {
        Sim d(std::string(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"prefabs":{
          "hero":{"size":[0.8,1.2],"controller":{"type":"platformer"}},"lift":{"size":[1,0.5],"behaviors":[{"type":"path","points":[[6,3]],"speed":8}]}},
          "levels":[{"bounds":[0,0,60,40],"entities":[{"prefab":"lift","at":[8.5,10],"repeat":{"count":6,"step":[1,0]}},{"prefab":"hero","at":[)") + hero + R"(,10.85]}]}]})");
        d.run(2);
        const f32 offset = d.pos("hero").x - d.pos("lift").x;
        d.run(300);
        CHECK(near(d.pos("hero").x - d.pos("lift").x, offset, 0.05f) && near(d.pos("hero").y - d.pos("lift").y, 0.85f, 0.01f));
    }
}

void test_growing() {
    const std::string big = R"("big":{"size":[2,2],"controller":{"type":"platformer","speed":6}})";
    const std::string rule = R"({"id":"b","when":{"event":"key","button":"action"},"do":[{"action":"become","target":"tag:player","prefab":"big"}]},
                                {"id":"l","when":{"event":"key","button":"fire"},"do":[{"action":"lose_life"}]})";
    // Against a wall: it is pushed back and the wall still holds.
    Sim s(side_game(big, kHero + R"(,{"prefab":"ground","at":[12,5],"size":[1,8]})", rule));
    s.run(120, BUTTON_RIGHT);
    s.run(1, BUTTON_ACTION | BUTTON_RIGHT);
    s.run(120, BUTTON_RIGHT);
    CHECK(s.count("big") == 1u && near(s.pos("big").x, 10.5f, 0.001f));

    // In a corridor there is no room: it becomes the other prefab but keeps its size.
    Sim t(side_game(big, kHero + R"(,{"prefab":"ground","at":[20,2.7],"size":[40,1]})", rule));
    t.run(1, BUTTON_ACTION);
    t.run(30);
    CHECK(t.count("big") == 1u && near(t.pos("big").y, 1.5f, 0.001f));
    CHECK(t.game.world().colliders().half_w[t.dense("big")] == 0.5f);

    // The place to start from may be too narrow for the grown player.
    Sim u(side_game(big, R"({"prefab":"ground","at":[4,5],"size":[1,8]},{"prefab":"hero","at":[5,1.5]})", rule));
    u.run(60, BUTTON_RIGHT);
    u.run(1, BUTTON_ACTION);
    u.run(1);
    u.run(1, BUTTON_FIRE);
    u.run(30, BUTTON_LEFT);
    CHECK(u.game.lives() == 2 && near(u.pos("big").x, 5.5f, 0.001f));

    const auto half = [](Sim& sim, const char* name) { return sim.game.world().colliders().half_w[sim.dense(name)]; };
    // The edge of the level is a wall, too.
    Sim e(side_game(big, R"({"prefab":"ground","at":[1.5,5],"size":[1,8]},{"prefab":"hero","at":[0.5,1.5]})", rule));
    e.run(1, BUTTON_ACTION);
    e.run(60, BUTTON_RIGHT);
    CHECK(e.count("big") == 1u && near(e.pos("big").x, 0.5f, 0.001f) && half(e, "big") == 0.5f);

    // No room at all where the level starts: it comes back with the size it had there.
    Sim p(side_game(big, R"({"prefab":"ground","at":[4,2.5],"size":[1,3]},{"prefab":"ground","at":[6,2.5],"size":[1,3]},{"prefab":"hero","at":[5,1.5]})",
                    rule + R"(,{"id":"t","when":{"event":"key","button":"up"},"do":[{"action":"teleport","target":"tag:player","to":[20,1.5]}]})"));
    p.run(1, BUTTON_UP);
    p.run(5);
    p.run(1, BUTTON_ACTION);
    p.run(60, BUTTON_RIGHT);
    p.run(1, BUTTON_FIRE);
    p.run(2);
    CHECK(p.game.lives() == 2 && half(p, "big") == 0.5f && near(p.pos("big").x, 5.0f, 0.001f) && near(p.pos("big").y, 1.5f, 0.001f));
    p.run(60, BUTTON_RIGHT);
    CHECK(near(p.pos("big").x, 5.0f, 0.001f));

    // It does not get through a thin ceiling, and grows as soon as it has left the tunnel.
    const std::string more = R"("big":{"size":[2,3],"controller":{"type":"platformer","speed":6}},"mini":{"size":[0.4,0.4],"controller":{"type":"platformer","speed":6}})";
    Sim c(side_game(more, kHero + R"(,{"prefab":"ground","at":[5,2.45],"size":[6,0.3]})",
                    rule + R"(,{"id":"m","when":{"event":"key","button":"up"},"do":[{"action":"become","target":"tag:player","prefab":"mini"}]})"));
    c.run(1, BUTTON_ACTION);
    c.run(30);
    CHECK(c.count("big") == 1u && near(c.pos("big").y, 1.5f, 0.001f) && half(c, "big") == 0.5f);
    Sim m = Sim(side_game(more, kHero + R"(,{"prefab":"ground","at":[5,2.45],"size":[6,0.3]})",
                          rule + R"(,{"id":"m","when":{"event":"key","button":"up"},"do":[{"action":"become","target":"tag:player","prefab":"mini"}]})"));
    m.run(1, BUTTON_ACTION);
    m.run(1, BUTTON_UP);
    m.run(5);
    CHECK(m.count("mini") == 1u && half(m, "mini") == 0.2f && near(m.pos("mini").y, 1.2f, 0.001f));
    c.run(90, BUTTON_RIGHT);
    c.run(30);
    CHECK(half(c, "big") == 1.0f && near(c.pos("big").y, 2.5f, 0.001f) && c.pos("big").x > 9.0f);

    // It grows in the air over a pit, on the way out of a low corridor. That is no place to come back to.
    Sim a(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"prefabs":{
      "hero":{"size":[0.8,0.8],"controller":{"type":"platformer","speed":6}},"big":{"size":[1.6,1.6],"controller":{"type":"platformer","speed":6}},"ground":{}},
      "levels":[{"bounds":[0,0,40,20],"entities":[{"prefab":"ground","at":[4,2.5],"size":[8,1]},{"prefab":"ground","at":[4,4.5],"size":[8,1]},
        {"prefab":"ground","at":[30,2.5],"size":[20,1]},{"prefab":"hero","at":[4,3.4]}]}],"rules":[)" + rule + "]}");
    a.run(1, BUTTON_ACTION);
    for (u32 i = 0; i < 300u && a.game.lives() == 3; ++i) {
        a.run(1, BUTTON_RIGHT);
    }
    CHECK(a.game.lives() == 2);
    a.run(300);
    CHECK(a.game.lives() == 2 && near(a.pos("big").y, 3.4f, 0.001f) && half(a, "big") == 0.4f);

    // On a one-way ledge below a ceiling it does not sink through the ledge.
    Sim l(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"prefabs":{
      "hero":{"size":[0.8,0.8],"controller":{"type":"platformer","speed":6}},"big":{"size":[1.6,1.6],"controller":{"type":"platformer","speed":6}},"ground":{},"ledge":{"one_way":true}},
      "levels":[{"bounds":[0,0,40,20],"entities":[{"prefab":"ground","at":[20,0.5],"size":[40,1]},{"prefab":"ledge","at":[10,5],"size":[6,0.4]},
        {"prefab":"ground","at":[10,7],"size":[6,1]},{"prefab":"hero","at":[10,5.6]}]}],"rules":[)" + rule + "]}");
    l.run(1, BUTTON_ACTION);
    l.run(60);
    CHECK(near(l.pos("big").y, 5.6f, 0.001f) && half(l, "big") == 0.4f);

    // An enemy that can only grow later goes on along its path on the floor; "start" is safe for it, too.
    const std::string walkers = R"("small":{"tag":"enemy","body":"kinematic","size":[0.8,0.8]},"block":{},
      "large":{"tag":"enemy","body":"kinematic","size":[1.6,1.6],"behaviors":[{"type":"path","points":[[4,0]],"speed":1}]})";
    Sim g(side_game(walkers, kHero + R"(,{"prefab":"small","at":[20,1.4]},{"prefab":"block","at":[20,2.4],"size":[1,1]},{"prefab":"ground","at":[18.6,3],"size":[2,4]})",
        R"({"id":"b","when":{"event":"key","button":"action"},"do":[{"action":"become","target":"tag:enemy","prefab":"large"}]},
           {"id":"d","when":{"event":"key","button":"fire"},"do":[{"action":"destroy","target":"block"}]},
           {"id":"t","when":{"event":"key","button":"up"},"do":[{"action":"teleport","target":"tag:enemy","to":"start"}]})"));
    g.run(1, BUTTON_ACTION);
    g.run(10);
    CHECK(half(g, "large") == 0.4f);
    g.run(1, BUTTON_FIRE);
    g.run(60);
    CHECK(half(g, "large") == 0.8f && near(g.pos("large").y, 1.8f, 0.001f));
    g.run(1, BUTTON_UP);
    CHECK(g.pos("large").x - half(g, "large") > 19.599f && near(g.pos("large").y, 1.8f, 0.001f));
}

void test_own_projectiles() {
    // One selector for all projectiles: nobody is hit by a shot at the moment of firing it.
    Sim s(side_game(R"("boss":{"tag":"enemy","body":"kinematic","health":5,"behaviors":[{"type":"shoot","projectile":"ball","every":0.5,"aim":"up"}]},
                       "ball":{"tag":"projectile","body":"sensor","size":[0.4,0.4]},
                       "turret":{"behaviors":[{"type":"shoot","projectile":"dart","every":0.5,"aim":"left"}]},
                       "dart":{"tag":"projectile","body":"sensor","size":[0.2,0.2],"destroy_on_solid":true})",
                    kHero + R"(,{"prefab":"boss","at":[20,1.5]},{"prefab":"turret","at":[30,10]})",
                    R"({"id":"h","when":{"event":"touch","a":"tag:projectile","b":"boss"},"do":[{"action":"damage","target":"b"},{"action":"destroy","target":"a"}]})"));
    s.run(200);
    CHECK(s.count("boss") == 1u && s.game.actor_at(s.dense("boss")).health == 5);
    CHECK(s.count("ball") >= 1u && s.count("dart") >= 2u);

    // But it can be hit by one that comes back or comes from another.
    Sim t(side_game(R"("boss":{"tag":"enemy","body":"kinematic","health":5},
                       "gun":{"body":"sensor","behaviors":[{"type":"shoot","projectile":"ball","every":0.5,"aim":"left"}]},
                       "ball":{"tag":"projectile","body":"sensor","size":[0.4,0.4]})",
                    kHero + R"(,{"prefab":"boss","at":[20,1.5]},{"prefab":"gun","at":[24,1.5]})",
                    R"({"id":"h","when":{"event":"touch","a":"tag:projectile","b":"boss"},"do":[{"action":"damage","target":"b"},{"action":"destroy","target":"a"}]})"));
    t.run(100);
    CHECK(t.game.actor_at(t.dense("boss")).health < 5);
}

void test_edges_and_falling() {
    // "linear" leaves falling and hopping alone.
    Sim s(side_game(R"("walker":{"body":"kinematic","behaviors":[{"type":"linear","velocity":[-3,0]}]},
                       "hopper":{"body":"kinematic","behaviors":[{"type":"linear","velocity":[1,0]},{"type":"hop","every":0.5,"height":2}]})",
                    kHero + R"(,{"prefab":"ground","at":[30,5],"size":[4,1]},{"prefab":"walker","at":[30,6]},{"prefab":"hopper","at":[10,1.5]})"));
    f32 top = 0.0f;
    for (u32 i = 0; i < 120u; ++i) {
        s.run(1);
        top = std::max(top, s.pos("hopper").y);
    }
    CHECK(near(s.pos("walker").y, 1.5f, 0.001f) && near(top, 3.5f, 0.1f));

    // A ball without walls bounces off the edges of the level.
    Sim b(top_game(R"("ball":{"body":"kinematic","size":[0.5,0.5],"on_exit":"clamp","behaviors":[{"type":"bounce","speed":9,"direction":[1,0.7]}]})",
                   R"({"prefab":"hero","at":[5,5]},{"prefab":"ball","at":[20,10]})"));
    f32 low = 100.0f;
    f32 high = 0.0f;
    for (u32 i = 0; i < 1200u; ++i) {
        b.run(1);
        const u32 ball = b.dense("ball");
        low = std::min(low, b.pos("ball").x);
        high = std::max(high, b.pos("ball").x);
        CHECK(near(b.game.actor_at(ball).heading.length(), 1.0f, 0.001f));
    }
    CHECK(near(low, 0.25f, 0.2f) && near(high, 39.75f, 0.2f));

    // on_exit "destroy" costs the player a life.
    Sim d(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"prefabs":{
      "hero":{"controller":{"type":"topdown","speed":6},"on_exit":"destroy"}},
      "levels":[{"bounds":[0,0,40,20],"entities":[{"prefab":"hero","at":[3,5]}]}]})");
    d.run(60, BUTTON_LEFT);
    CHECK(d.game.lives() == 2 && d.count("hero") == 1u);

    // The clamped bottom edge is firm ground for checkpoints.
    Sim c(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"prefabs":{
      "hero":{"controller":{"type":"platformer","speed":6},"on_exit":"clamp"},"mark":{"body":"sensor"}},
      "levels":[{"bounds":[0,0,40,20],"entities":[{"prefab":"hero","at":[3,0.5]},{"prefab":"mark","at":[10,0.5]}]}],
      "rules":[{"id":"m","when":{"event":"touch","a":"hero","b":"mark"},"do":[{"action":"checkpoint"}]},
               {"id":"k","when":{"event":"key","button":"action"},"do":[{"action":"lose_life"}]}]})");
    c.run(90, BUTTON_RIGHT);
    c.run(1, BUTTON_ACTION);
    CHECK(c.game.lives() == 2 && c.pos("hero").x > 8.0f);
}

void test_hot_reload_of_changed_things() {
    const std::string bat = R"("bat":{"body":"kinematic","gravity_scale":0,"on_exit":"clamp","behaviors":[{"type":"patrol","axis":"x","speed":3,"range":3}]},
                               "big":{"size":[2,2],"controller":{"type":"platformer"}})";
    const std::string text = side_game(bat, kHero + R"(,{"prefab":"bat","at":[20,10]})",
        R"({"id":"b","when":{"event":"key","button":"action"},"do":[{"action":"become","target":"tag:player","prefab":"big"}]},
           {"id":"k","when":{"event":"key","button":"fire"},"do":[{"action":"add_var","var":"n","value":1},{"action":"add_var","var":"lives","value":-9}]})");
    Blueprint next;
    Diagnostics d;

    // Another axis takes effect at once.
    Sim s(text);
    s.run(30);
    CHECK(compile_blueprint(patched(text, R"([{"op":"replace","path":"/prefabs/bat/behaviors/0/axis","value":"y"}])"), next, d));
    CHECK(s.game.hot_reload(next));
    const f32 y = s.pos("bat").y;
    s.run(30);
    CHECK(std::fabs(s.pos("bat").y - y) > 1.0f);

    // The prefab the player has become disappears: the player does not.
    s.run(1, BUTTON_ACTION);
    CHECK(s.count("big") == 1u);
    CHECK(compile_blueprint(patched(text, R"([{"op":"remove","path":"/prefabs/big"},{"op":"remove","path":"/rules/0"}])"), next, d));
    CHECK(s.game.hot_reload(next) && s.game.player().is_valid() && s.count("hero") == 1u);

    // A change after the game was lost starts the level again instead of losing at once.
    Sim t(text);
    t.run(30, BUTTON_RIGHT);
    t.run(1, BUTTON_FIRE);
    CHECK(t.game.status() == Status::Lost && t.var() == 1);
    CHECK(compile_blueprint(patched(text, R"([{"op":"replace","path":"/prefabs/hero/controller/speed","value":9}])"), next, d));
    CHECK(t.game.hot_reload(next));
    CHECK(t.game.status() == Status::Playing && t.game.lives() == 3 && t.game.level_tick() == 0u && t.var() == 0);
    CHECK(near(t.pos("hero").x, 5.0f, 0.001f));
    t.run(60);
    CHECK(t.game.status() == Status::Playing && t.game.lives() == 3);

    // A player that grows by an edit next to a wall does not end up inside of it.
    const std::string walled = side_game("", R"({"prefab":"hero","at":[5,2.5]},{"prefab":"ground","at":[12,5],"size":[1,8]})");
    Sim w(walled);
    w.run(120, BUTTON_RIGHT);
    CHECK(compile_blueprint(patched(walled, R"([{"op":"replace","path":"/prefabs/hero/size","value":[2,2]}])"), next, d));
    CHECK(w.game.hot_reload(next));
    w.run(60, BUTTON_RIGHT);
    CHECK(near(w.pos("hero").x, 10.5f, 0.001f) && near(w.pos("hero").y, 2.0f, 0.001f));

    // Nor in a shaft that is too narrow for it: there it stays as it is.
    const std::string shaft = side_game(R"("big":{"size":[1.6,1.8],"controller":{"type":"platformer","speed":6}})",
        R"({"prefab":"hero","at":[10,1.5]},{"prefab":"ground","at":[8.5,5],"size":[1,8]},{"prefab":"ground","at":[11.5,5],"size":[1,8]})",
        R"({"id":"b","when":{"event":"key","button":"action"},"do":[{"action":"become","target":"tag:player","prefab":"big"}]})");
    Sim n(shaft);
    n.run(1, BUTTON_ACTION);
    n.run(30, BUTTON_RIGHT);
    CHECK(near(n.pos("big").x, 10.2f, 0.001f));
    CHECK(compile_blueprint(patched(shaft, R"([{"op":"replace","path":"/prefabs/big/size","value":[2.4,1.8]}])"), next, d));
    CHECK(n.game.hot_reload(next));
    n.run(60, BUTTON_RIGHT);
    CHECK(near(n.pos("big").x, 10.2f, 0.001f) && near(n.game.world().colliders().half_w[n.dense("big")], 0.8f, 0.001f));

    // Sizes given by the level stay, even if they were the same as those of the prefab.
    const std::string sized = side_game(R"("block":{"size":[1,1]})", kHero + R"(,{"prefab":"block","at":[10,4],"size":[1,1]})");
    Sim b(sized);
    b.run(30, BUTTON_RIGHT);
    CHECK(compile_blueprint(patched(sized, R"([{"op":"replace","path":"/prefabs/block/size","value":[3,2]}])"), next, d));
    CHECK(b.game.hot_reload(next) && b.game.level_tick() == 30u);
    CHECK(near(b.pos("block").y, 4.0f, 0.001f) && b.game.world().colliders().half_w[b.dense("block")] == 0.5f);

    // Ground that gets thicker under the player does not swallow it.
    const std::string icy = side_game(R"("ice":{"size":[2,1]},"stone":{"size":[2,1]})",
        R"({"prefab":"stone","at":[5,3.5]},{"prefab":"hero","at":[5,4.5]})",
        R"({"id":"b","when":{"event":"key","button":"action"},"do":[{"action":"become","target":"stone","prefab":"ice"}]})");
    Sim f(icy);
    f.run(1, BUTTON_ACTION);
    f.run(20);
    CHECK(f.count("ice") == 1u);
    CHECK(compile_blueprint(patched(icy, R"([{"op":"replace","path":"/prefabs/ice/size","value":[2,1.4]}])"), next, d));
    CHECK(f.game.hot_reload(next));
    f.run(120);
    CHECK(f.game.lives() == 3 && near(f.pos("hero").y, 4.5f, 0.001f));
}

// Smaller parts of the rules, each with its documented numbers.
void test_rule_details() {
    Sim s(R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side","lives":3},
      "vars":{"n":0,"hits":0,"rolls":0,"late":0},
      "prefabs":{"ground":{"body":"static","size":[60,1]},
        "hero":{"body":"kinematic","size":[1,1],"health":5,"controller":{"type":"platformer"}},
        "lamp":{"body":"sensor","size":[1,1]}},
      "rules":[
        {"when":{"event":"timer","every":1,"delay":0.5},"do":[{"action":"add_var","var":"late","value":1}]},
        {"when":{"event":"timer","every":0.02},"do":[{"action":"add_var","var":"rolls","value":1}]},
        {"when":{"event":"timer","every":0.02},"if":[{"chance":0.25}],"do":[{"action":"add_var","var":"hits","value":1}]},
        {"when":{"event":"key","button":"fire"},"do":[{"action":"damage","target":"tag:player","value":3}]},
        {"when":{"event":"key","button":"action"},"do":[{"action":"heal","target":"tag:player","value":2}]},
        {"when":{"event":"key","button":"down"},"do":[{"action":"goto_level","level":3}]},
        {"when":{"event":"key","button":"left"},"do":[{"action":"restart_level"}]},
        {"when":{"event":"click","a":"lamp"},"do":[{"action":"destroy","target":"a"},{"action":"set_var","var":"n","value":7}]}],
      "levels":[
        {"name":"1","bounds":[0,0,40,20],"entities":[{"prefab":"ground","at":[20,0.5]},{"prefab":"hero","at":[5,1.5]},{"prefab":"lamp","at":[10,8]},{"prefab":"lamp","at":[14,8]}]},
        {"name":"2","bounds":[0,0,40,20],"entities":[{"prefab":"ground","at":[20,0.5]},{"prefab":"hero","at":[5,1.5]}]},
        {"name":"3","bounds":[0,0,40,20],"entities":[{"prefab":"ground","at":[20,0.5]},{"prefab":"hero","at":[5,1.5]}]}]})");
    const auto health = [&] { return s.game.actor(s.game.player())->health; };
    s.run(29);
    CHECK(s.var(3) == 0);
    s.run(3);
    CHECK(s.var(3) == 1);
    s.run(1, BUTTON_FIRE);
    CHECK(health() == 2);
    s.run(1);
    s.run(1, BUTTON_FIRE);
    CHECK(health() == 2);  // Invulnerable for a second
    s.run(1, BUTTON_ACTION);
    CHECK(health() == 4);
    s.run(1);
    s.run(1, BUTTON_ACTION);
    CHECK(health() == 5);  // Not above the maximum
    s.run(1, BUTTON_MOUSE, {12.0f, 8.0f});
    CHECK(s.count("lamp") == 2u && s.var() == 0);
    s.run(1);
    s.run(1, BUTTON_MOUSE, {14.0f, 8.0f});
    CHECK(s.count("lamp") == 1u && near(s.pos("lamp").x, 10.0f) && s.var() == 7);
    s.run(6000);
    CHECK(s.var(1) * 100 > s.var(2) * 15 && s.var(1) * 100 < s.var(2) * 35);
    const i32 rolls = s.var(2);
    s.run(1, BUTTON_DOWN);
    s.run(1);
    CHECK(s.game.level() == 2u);
    s.run(600);
    CHECK(s.var(2) > rolls + 100);
    s.run(1, BUTTON_LEFT);
    CHECK(s.game.level() == 2u && s.game.level_tick() < 3u && s.var(2) <= rolls + 2 && s.game.lives() == 3);
}

}  // namespace

int main() {
    test_platformer_movement();
    test_coyote_and_buffer();
    test_one_way_and_lift();
    test_rules();
    test_rule_details();
    test_levels_lives_and_vars();
    test_top_down();
    test_breakout_ball();
    test_dynamic_and_others();
    test_determinism();
    test_snapshots();
    test_no_heap_in_tick();
    test_hot_reload();
    test_moving_ground();
    test_growing();
    test_own_projectiles();
    test_edges_and_falling();
    test_hot_reload_of_changed_things();
    return test::finish("test_game");
}
