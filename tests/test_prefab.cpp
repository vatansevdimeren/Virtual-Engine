#include "test_support.hpp"

#include "geai/prefab.hpp"

#include <string>
#include <vector>

namespace {

using geai::json::Value;
using geai::prefab::PrefabRegistry;

void test_single_and_bundle_registration() {
    PrefabRegistry reg;
    std::string err;

    CHECK(!reg.has("actor"));
    CHECK(reg.list_names().empty());

    CHECK(reg.register_from_json(R"({
        "name": "actor",
        "components": {
            "transform": { "x": 0, "y": 0, "scale": 1.0 },
            "health": { "current": 100, "max": 100 }
        },
        "tags": ["entity", "damageable", "entity"]
    })", err));
    CHECK(err.empty());
    CHECK(reg.has("actor"));
    CHECK(!reg.has("enemy"));

    // Invalid single prefabs
    CHECK(!reg.register_from_json("{bad json", err));
    CHECK(!err.empty());

    CHECK(!reg.register_from_json(R"([])", err));
    CHECK(!err.empty());

    CHECK(!reg.register_from_json(R"({ "name": "" })", err));
    CHECK(!err.empty());

    CHECK(!reg.register_from_json(R"({ "components": {} })", err));
    CHECK(!err.empty());

    CHECK(!reg.register_from_json(R"({ "name": "bad_base", "base": 123 })", err));
    CHECK(!err.empty());

    CHECK(!reg.register_from_json(R"({ "name": "bad_comp", "components": [1, 2] })", err));
    CHECK(!err.empty());

    CHECK(!reg.register_from_json(R"({ "name": "bad_tags", "tags": ["ok", 42] })", err));
    CHECK(!err.empty());

    // Atomic bundle failure: "temp_valid" must not be committed when "broken" fails.
    CHECK(!reg.register_from_json(R"({
        "prefabs": [
            { "name": "temp_valid", "components": {} },
            { "name": "", "components": {} }
        ]
    })", err));
    CHECK(!err.empty());
    CHECK(!reg.has("temp_valid"));

    // Valid bundle registration
    CHECK(reg.register_from_json(R"({
        "prefabs": [
            { "name": "zebra", "tags": ["z"] },
            { "name": "alpha", "tags": ["a"] },
            { "name": "middle", "tags": ["m"] }
        ]
    })", err));
    CHECK(err.empty());

    const std::vector<std::string> names = reg.list_names();
    CHECK(names.size() == 4u);
    CHECK(names[0] == "actor");
    CHECK(names[1] == "alpha");
    CHECK(names[2] == "middle");
    CHECK(names[3] == "zebra");
}

void test_multilevel_inheritance_and_deep_merge() {
    PrefabRegistry reg;
    std::string err;

    CHECK(reg.register_from_json(R"({
        "prefabs": [
            {
                "name": "base_entity",
                "components": {
                    "transform": { "x": 1, "y": 2, "z": 3 },
                    "render": { "mesh": "cube", "material": { "color": "white", "roughness": 0.5 } }
                },
                "tags": ["world", "active", "world"]
            },
            {
                "name": "enemy",
                "base": "base_entity",
                "components": {
                    "transform": { "y": 20 },
                    "health": { "current": 50, "max": 50 },
                    "render": { "material": { "color": "red" } }
                },
                "tags": ["hostile", "active"]
            },
            {
                "name": "boss",
                "base": "enemy",
                "components": {
                    "health": { "max": 500 },
                    "render": { "mesh": "boss_mesh", "material": { "emissive": true } },
                    "ai": { "phase": 1 }
                },
                "tags": ["boss", "hostile", "elite"]
            }
        ]
    })", err));
    CHECK(err.empty());

    Value merged;
    std::vector<std::string> tags;
    CHECK(reg.resolve("boss", merged, tags, err));
    CHECK(err.empty());

    // transform: x=1 (grandparent), y=20 (parent), z=3 (grandparent)
    const Value* transform = merged.find("transform");
    CHECK(transform != nullptr && transform->is_object());
    CHECK(transform->find("x") != nullptr && transform->find("x")->as_number() == 1.0);
    CHECK(transform->find("y") != nullptr && transform->find("y")->as_number() == 20.0);
    CHECK(transform->find("z") != nullptr && transform->find("z")->as_number() == 3.0);

    // health: current=50 (parent), max=500 (child)
    const Value* health = merged.find("health");
    CHECK(health != nullptr && health->is_object());
    CHECK(health->find("current") != nullptr && health->find("current")->as_number() == 50.0);
    CHECK(health->find("max") != nullptr && health->find("max")->as_number() == 500.0);

    // render.material: color=red (parent), roughness=0.5 (grandparent), emissive=true (child)
    const Value* render = merged.find("render");
    CHECK(render != nullptr && render->is_object());
    CHECK(render->string_at("mesh") == "boss_mesh");
    const Value* mat = render->find("material");
    CHECK(mat != nullptr && mat->is_object());
    CHECK(mat->string_at("color") == "red");
    CHECK(mat->find("roughness") != nullptr && mat->find("roughness")->as_number() == 0.5);
    CHECK(mat->find("emissive") != nullptr && mat->find("emissive")->as_bool() == true);

    // ai: phase=1 (child)
    const Value* ai = merged.find("ai");
    CHECK(ai != nullptr && ai->is_object());
    CHECK(ai->find("phase") != nullptr && ai->find("phase")->as_number() == 1.0);

    // Tags must be deterministically sorted and deduplicated
    CHECK(tags.size() == 5u);
    CHECK(tags[0] == "active");
    CHECK(tags[1] == "boss");
    CHECK(tags[2] == "elite");
    CHECK(tags[3] == "hostile");
    CHECK(tags[4] == "world");
}

void test_instance_overrides() {
    PrefabRegistry reg;
    std::string err;

    CHECK(reg.register_from_json(R"({
        "name": "soldier",
        "components": {
            "transform": { "x": 0, "y": 0 },
            "health": { "current": 100, "max": 100 }
        },
        "tags": ["unit", "friendly"]
    })", err));
    CHECK(err.empty());

    // Null overrides
    Value entity_default;
    CHECK(reg.instantiate("soldier", nullptr, entity_default, err));
    CHECK(err.empty());
    CHECK(entity_default.string_at("prefab") == "soldier");
    const Value* def_comps = entity_default.find("components");
    CHECK(def_comps != nullptr && def_comps->find("health")->find("current")->as_number() == 100.0);

    // Structured override with components, tags, and extra id field
    Value structured_ov;
    geai::json::ParseError perr;
    CHECK(geai::json::parse(R"({
        "id": "soldier_42",
        "components": {
            "transform": { "x": 12.5 },
            "health": { "current": 75 }
        },
        "tags": ["squad_alpha", "unit"]
    })", structured_ov, perr));

    Value entity_struct;
    CHECK(reg.instantiate("soldier", &structured_ov, entity_struct, err));
    CHECK(err.empty());
    CHECK(entity_struct.string_at("prefab") == "soldier");
    CHECK(entity_struct.string_at("id") == "soldier_42");
    const Value* sc = entity_struct.find("components");
    CHECK(sc != nullptr);
    CHECK(sc->find("transform")->find("x")->as_number() == 12.5);
    CHECK(sc->find("transform")->find("y")->as_number() == 0.0);
    CHECK(sc->find("health")->find("current")->as_number() == 75.0);
    CHECK(sc->find("health")->find("max")->as_number() == 100.0);
    const Value* st = entity_struct.find("tags");
    CHECK(st != nullptr && st->is_array() && st->size() == 3u);
    CHECK((*st)[0].as_string() == "friendly");
    CHECK((*st)[1].as_string() == "squad_alpha");
    CHECK((*st)[2].as_string() == "unit");

    // Direct component override map (no "components" wrapper)
    Value direct_ov;
    CHECK(geai::json::parse(R"({
        "transform": { "y": 99.0 }
    })", direct_ov, perr));

    Value entity_direct;
    CHECK(reg.instantiate("soldier", &direct_ov, entity_direct, err));
    CHECK(err.empty());
    const Value* dc = entity_direct.find("components");
    CHECK(dc != nullptr);
    CHECK(dc->find("transform")->find("x")->as_number() == 0.0);
    CHECK(dc->find("transform")->find("y")->as_number() == 99.0);
    CHECK(dc->find("health")->find("current")->as_number() == 100.0);

    // Invalid override (not an object)
    Value bad_ov = Value::make_number(7.0);
    Value entity_bad;
    CHECK(!reg.instantiate("soldier", &bad_ov, entity_bad, err));
    CHECK(!err.empty());
}

void test_cycles_and_missing_base() {
    PrefabRegistry reg;
    std::string err;

    // Self cycle
    CHECK(reg.register_from_json(R"({ "name": "self", "base": "self" })", err));
    Value out;
    std::vector<std::string> tags;
    CHECK(!reg.resolve("self", out, tags, err));
    CHECK(err.find("cycle") != std::string::npos);

    // 3-node cycle: a -> b -> c -> a
    CHECK(reg.register_from_json(R"({
        "prefabs": [
            { "name": "a", "base": "b" },
            { "name": "b", "base": "c" },
            { "name": "c", "base": "a" }
        ]
    })", err));
    CHECK(!reg.resolve("a", out, tags, err));
    CHECK(err.find("cycle") != std::string::npos);

    // Missing base
    CHECK(reg.register_from_json(R"({ "name": "orphan", "base": "ghost" })", err));
    CHECK(!reg.resolve("orphan", out, tags, err));
    CHECK(err.find("ghost") != std::string::npos);

    // Missing top-level prefab
    CHECK(!reg.resolve("does_not_exist", out, tags, err));
    CHECK(!err.empty());
}

void test_overwrite_existing_prefab() {
    PrefabRegistry reg;
    std::string err;

    CHECK(reg.register_from_json(R"({
        "name": "item",
        "components": { "value": { "gold": 10 } },
        "tags": ["old"]
    })", err));
    CHECK(reg.register_from_json(R"({
        "name": "item",
        "components": { "value": { "gold": 50 } },
        "tags": ["new"]
    })", err));

    Value out;
    std::vector<std::string> tags;
    CHECK(reg.resolve("item", out, tags, err));
    CHECK(out.find("value")->find("gold")->as_number() == 50.0);
    CHECK(tags.size() == 1u && tags[0] == "new");
}

}  // namespace

int main() {
    test_single_and_bundle_registration();
    test_multilevel_inheritance_and_deep_merge();
    test_instance_overrides();
    test_cycles_and_missing_base();
    test_overwrite_existing_prefab();
    return ::test::finish("test_prefab");
}
