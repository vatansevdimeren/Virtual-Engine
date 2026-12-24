#include "geai/blueprint.hpp"
#include "geai/ecs.hpp"
#include "geai/game.hpp"
#include "test_support.hpp"

#include <string>
#include <vector>

using namespace geai;
using namespace geai::game;

namespace {

json::Value example() {
    json::Value doc;
    json::ParseError error;
    CHECK(json::parse(blueprint_example(), doc, error));
    return doc;
}

// Applies a patch to the example and returns what the validator says.
Diagnostics after(std::string_view patch) {
    json::Value doc = example();
    json::Value ops;
    json::ParseError error;
    json::PatchError patch_error;
    if (!json::parse(patch, ops, error) || !json::apply_patch(doc, ops, patch_error)) {
        std::fprintf(stderr, "bad patch in test: %s %s\n", error.message.c_str(), patch_error.message.c_str());
        ++test::g_failures;
    }
    Diagnostics d;
    Blueprint bp;
    (void)compile_blueprint(doc, bp, d);
    return d;
}

void expect(std::string_view patch, std::string_view code, std::string_view path, bool is_error = true) {
    const Diagnostics d = after(patch);
    bool found = false;
    for (const Diagnostic& item : d.items) {
        found = found || (item.code == code && item.path == path && (item.severity == Severity::Error) == is_error);
    }
    if (!found || d.ok() == is_error) {
        std::fprintf(stderr, "[FAIL] expected %s at %s for %s\ngot:\n%s", std::string(code).c_str(),
                     std::string(path).c_str(), std::string(patch).c_str(), d.to_text().c_str());
        ++test::g_failures;
    }
}

void test_example() {
    Blueprint bp;
    Diagnostics d;
    json::Value doc;
    CHECK(load_blueprint(blueprint_example(), bp, d, &doc));
    if (!d.items.empty()) {
        std::fprintf(stderr, "%s", d.to_text().c_str());
        ++test::g_failures;
    }
    CHECK(doc.is_object());
    CHECK(bp.title == "Coin Hill" && bp.side_view && bp.gravity == 32.0f && bp.lives == 3);
    CHECK(bp.var_names.size() == 1u && bp.prefabs.size() == 8u && bp.levels.size() == 1u && bp.rules.size() == 5u);
    const u32 hero = bp.find_prefab("hero");
    const u32 ground = bp.find_prefab("ground");
    CHECK(bp.player_mask == (1ULL << hero));
    CHECK(bp.prefabs[hero].tag == ecs::TAG_PLAYER && bp.prefabs[hero].body == Body::Kinematic);
    CHECK(bp.prefabs[ground].mergeable);

    // 80 ground tiles in the two bottom rows become a single box.
    u32 ground_boxes = 0u;
    for (const Placement& e : bp.levels[0].entities) {
        ground_boxes += e.prefab == ground ? 1u : 0u;
        if (e.prefab == ground && e.half.x == 20.0f) {
            CHECK(e.half.y == 1.0f && e.position == (Vec2{20.0f, 1.0f}));
        }
        if (e.prefab == hero) {
            CHECK(e.position.x == 2.5f && e.position.y > 2.59f && e.position.y < 2.61f);  // Stands on its cell
        }
    }
    CHECK(ground_boxes == 4u);
}

void test_reference_is_complete() {
    const std::string& text = blueprint_reference();
    for (const std::string_view word : blueprint_keywords()) {
        if (text.find(word) == std::string::npos) {
            std::fprintf(stderr, "[FAIL] the reference does not mention \"%s\"\n", std::string(word).c_str());
            ++test::g_failures;
        }
    }
    CHECK(text.size() < 26000u);
}

void test_errors() {
    expect(R"([{"op":"add","path":"/titel","value":"x"}])", "unknown_member", "/titel");
    expect(R"([{"op":"remove","path":"/settings"}])", "missing_member", "/settings");
    expect(R"([{"op":"replace","path":"/format","value":"v2"}])", "bad_format", "/format");
    expect(R"([{"op":"replace","path":"/settings/lives","value":2.5}])", "not_whole", "/settings/lives");
    expect(R"([{"op":"replace","path":"/settings/lives","value":0}])", "out_of_range", "/settings/lives");
    expect(R"([{"op":"replace","path":"/settings/view","value":"sied"}])", "unknown_value", "/settings/view");
    expect(R"([{"op":"replace","path":"/settings/view","value":"top"}])", "gravity_in_top_view", "/settings/gravity");
    expect(R"([{"op":"add","path":"/vars/lives","value":1}])", "reserved_name", "/vars/lives");
    expect(R"([{"op":"add","path":"/vars/Bad","value":1}])", "bad_name", "/vars/Bad");
    expect(R"([{"op":"add","path":"/prefabs/coin/color","value":"red"}])", "bad_color", "/prefabs/coin/color");
    expect(R"([{"op":"add","path":"/prefabs/coin/tag","value":"player"}])", "player_needs_controller", "/prefabs/coin/tag");
    expect(R"([{"op":"add","path":"/prefabs/coin/one_way","value":true}])", "one_way_not_static", "/prefabs/coin/one_way");
    expect(R"([{"op":"replace","path":"/prefabs/hero/controller/jump_height","value":50},
               {"op":"replace","path":"/settings/gravity","value":100}])",
           "jump_too_fast", "/prefabs/hero/controller/jump_height");
    expect(R"([{"op":"add","path":"/prefabs/ground/behaviors","value":[{"type":"patrol"}]}])", "static_cannot_move",
           "/prefabs/ground/behaviors/0");
    expect(R"([{"op":"add","path":"/prefabs/slime/behaviors/-","value":{"type":"path"}}])", "missing_member",
           "/prefabs/slime/behaviors/1/points");
    expect(R"([{"op":"add","path":"/prefabs/slime/behaviors/-","value":{"type":"shoot","projectile":"coins"}}])",
           "unknown_prefab", "/prefabs/slime/behaviors/1/projectile");
    expect(R"([{"op":"add","path":"/prefabs/slime/behaviors/-","value":{"type":"shoot","projectile":"ground"}}])",
           "static_projectile", "/prefabs/slime/behaviors/1/projectile");
    expect(R"([{"op":"replace","path":"/rules/0/when/a","value":"player"}])", "unknown_prefab", "/rules/0/when/a");
    expect(R"([{"op":"add","path":"/rules/0","value":{"id":"d","when":{"event":"destroyed","a":"hero"},"do":[{"action":"win"}]}}])",
           "player_not_destroyed", "/rules/0/when", false);
    expect(R"([{"op":"replace","path":"/prefabs/slime/body","value":"dynamic"}])", "patrol_never_turns",
           "/prefabs/slime/behaviors/0", false);
    expect(R"([{"op":"replace","path":"/prefabs/slime/body","value":"sensor"}])", "patrol_never_turns",
           "/prefabs/slime/behaviors/0", false);
    expect(R"([{"op":"replace","path":"/rules/0/when/a","value":"tag:none2"}])", "unknown_value", "/rules/0/when/a");
    expect(R"([{"op":"replace","path":"/rules/0/when/a","value":"tag:projectile"}])", "empty_selector", "/rules/0/when/a");
    expect(R"([{"op":"replace","path":"/rules/0/do/1/var","value":"scor"}])", "unknown_variable", "/rules/0/do/1/var");
    expect(R"([{"op":"replace","path":"/rules/0/do/1/var","value":"time"}])", "read_only_variable", "/rules/0/do/1/var");
    expect(R"([{"op":"replace","path":"/rules/0/when","value":{"event":"level_start"}}])", "no_such_party", "/rules/0/do/0/target");
    expect(R"([{"op":"replace","path":"/rules/0/do/0","value":{"action":"goto_level","level":2}}])", "unknown_level", "/rules/0/do/0");
    expect(R"([{"op":"add","path":"/rules/0/levels","value":[2]}])", "unknown_level", "/rules/0/levels");
    expect(R"([{"op":"replace","path":"/rules/0/do/0","value":{"action":"spawn","prefab":"hero","at":[5,5]}}])",
           "spawned_player", "/rules/0/do/0");
    expect(R"([{"op":"replace","path":"/rules/0/do/0","value":{"action":"become","target":"a","prefab":"coin"}}])",
           "become_player", "/rules/0/do/0");
    expect(R"([{"op":"replace","path":"/rules/0/do/0","value":{"action":"spawn","prefab":"coin","at":"start"}}])",
           "bad_place", "/rules/0/do/0/at");
    expect(R"([{"op":"replace","path":"/rules/0/do","value":[]}])", "wrong_type", "/rules/0/do");
    expect(R"([{"op":"replace","path":"/hud/0/text","value":"{coins}"}])", "unknown_variable", "/hud/0/text");
    expect(R"([{"op":"replace","path":"/hud/0/text","value":"{score"}])", "unknown_variable", "/hud/0/text");
    expect(R"([{"op":"replace","path":"/levels/0/bounds","value":[0,0,-1,5]}])", "bad_bounds", "/levels/0/bounds");
    expect(R"([{"op":"replace","path":"/levels/0/entities/0/at","value":[500,5]}])", "outside_bounds", "/levels/0/entities/0");
    expect(R"([{"op":"replace","path":"/levels/0/tiles/rows/0","value":"..?"}])", "unknown_tile", "/levels/0/tiles/rows/0");
    expect(R"([{"op":"replace","path":"/levels/0/tiles/rows/11","value":""}])", "no_player", "/levels/0");
    expect(R"([{"op":"add","path":"/levels/0/entities/-","value":{"prefab":"hero","at":[5,1]}}])", "spawn_blocked",
           "/levels/0/entities/3");
    expect(R"([{"op":"add","path":"/levels/0/entities/-","value":{"prefab":"slime","at":[5,1]}}])", "spawn_blocked",
           "/levels/0/entities/3", false);
    expect(R"([{"op":"remove","path":"/rules/4"}])", "no_win", "/rules", false);
    expect(R"([{"op":"add","path":"/prefabs/extra","value":{}}])", "unused_prefab", "/prefabs/extra", false);
}

void test_diagnostics() {
    Diagnostics d;
    Blueprint bp;
    bp.title = "untouched";
    CHECK(!load_blueprint("{\"format\": }", bp, d));
    CHECK(d.has("invalid_json") && bp.title == "untouched");
    CHECK(!load_blueprint("[]", bp, d) && !load_blueprint("{}", bp, d));
    json::Value parsed;
    json::ParseError error;
    CHECK(json::parse(d.to_json(), parsed, error));
    CHECK(parsed.find("errors")->as_number() == static_cast<f64>(d.error_count));

    // Hints: closest name, and the tag syntax.
    CHECK(after(R"([{"op":"replace","path":"/rules/0/when/b","value":"coni"}])").to_text().find("did you mean \"coin\"") !=
          std::string::npos);
    CHECK(after(R"([{"op":"replace","path":"/rules/0/when/b","value":"enemy"}])").to_text().find("tag:enemy") !=
          std::string::npos);

    Diagnostics many;
    for (int i = 0; i < 100; ++i) {
        many.add(Severity::Warning, "w", "", "");
    }
    many.add(Severity::Error, "e", "", "");
    CHECK(many.items.size() == Diagnostics::kMaxItems && many.has("e"));
    CHECK(many.warning_count == 100u && many.error_count == 1u);
}

// Damages the example at random places. The validator must neither crash nor let through anything
// the runtime cannot execute.
void collect(json::Value& v, std::vector<json::Value*>& out) {
    out.push_back(&v);
    for (usize i = 0; i < v.size(); ++i) {
        collect(v[i], out);
    }
}

void test_fuzz() {
    PCG32 rng;
    rng.seed(99u);
    const json::Value base = example();
    const char* words[] = {"hero", "coin", "ground", "slime", "lift", "a", "b", "any", "tag:enemy", "top", "static",
                           "dynamic", "kinematic", "sensor", "touch", "destroyed", "path", "bounce", "chase", "hop",
                           "x", "y", "both", "score", "lives", "become", "spawn", "teleport", "player", "start", ""};
    const f64 numbers[] = {0, 1, -1, 2, 0.5, 60, -60, 1e9, -1e9, 4096, 1e-9, 0.05, 512, 3};
    u32 accepted = 0u;
    GameRuntime game;
#if defined(NDEBUG)
    constexpr u32 kRounds = 1500u;
#else
    constexpr u32 kRounds = 500u;  // Unoptimized builds, possibly with a sanitizer, are much slower
#endif
    for (u32 round = 0; round < kRounds; ++round) {
        json::Value doc = base;
        const u32 edits = 1u + rng.next_u32() % 3u;
        for (u32 e = 0; e < edits; ++e) {
            std::vector<json::Value*> nodes;
            collect(doc, nodes);
            json::Value& target = *nodes[rng.next_u32() % nodes.size()];
            const json::Value& source = *nodes[rng.next_u32() % nodes.size()];
            switch (rng.next_u32() % 5u) {
                case 0: target = json::Value::make_number(numbers[rng.next_u32() % std::size(numbers)]); break;
                case 1: target = json::Value::make_string(words[rng.next_u32() % std::size(words)]); break;
                case 2: { json::Value copy = source; target = std::move(copy); break; }
                case 3:
                    if (target.is_array() && target.size() > 0u) {
                        target.erase_index(rng.next_u32() % target.size());
                    } else if (target.is_object() && target.size() > 0u) {
                        const std::string key = target.keys()[rng.next_u32() % target.size()];
                        target.erase(key);
                    }
                    break;
                default:
                    if (target.is_string()) {
                        target = json::Value::make_string(words[rng.next_u32() % std::size(words)]);
                    } else if (target.is_number()) {
                        target = json::Value::make_number(numbers[rng.next_u32() % std::size(numbers)]);
                    }
                    break;
            }
        }
        Blueprint bp;
        Diagnostics d;
        if (!compile_blueprint(doc, bp, d)) {
            CHECK(!d.items.empty());
            continue;
        }
        ++accepted;
        CHECK((round % 2u == 0u && game.is_initialized()) ? game.hot_reload(bp) : game.init(bp));
        for (u32 t = 0; t < 40u; ++t) {
            InputFrame in{};
            in.buttons = static_cast<u16>(rng.next_u32() & 0xFFu);
            in.mouse = {rng.range_f32(0.0f, 40.0f), rng.range_f32(0.0f, 14.0f)};
            (void)game.tick(in);
        }
    }
    CHECK(accepted > kRounds / 15u);
    std::printf("fuzz: %u of %u variants accepted\n", accepted, kRounds);
}

}  // namespace

int main() {
    test_example();
    test_reference_is_complete();
    test_errors();
    test_diagnostics();
    test_fuzz();
    return test::finish("test_blueprint");
}
