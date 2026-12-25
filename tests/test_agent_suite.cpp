#include "geai/input_map.hpp"
#include "geai/level_kit.hpp"
#include "geai/materials_assets.hpp"
#include "geai/scene.hpp"
#include "geai/sequencer_qa.hpp"
#include "test_support.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace {

using namespace geai;

void test_scene_graph_patch_and_cycle_rejection() {
    const char* valid_scene = R"JSON({
        "name": "crypt_hall",
        "prefabs": [
            {"id": "pillar", "mesh": "cube", "material": "stone"}
        ],
        "entities": [
            {"uuid": "root-1", "name": "Arena", "transform": {"position": [0, 0, 0]}},
            {"uuid": "ent-2", "name": "PillarA", "parent_uuid": "root-1", "prefab": "pillar", "transform": {"position": [4, 0, 4]}}
        ]
    })JSON";

    scene::SceneDoc doc{};
    scene::SceneValidationReport rep{};
    CHECK(scene::parse_scene_json(valid_scene, doc, rep));
    CHECK(rep.ok && rep.entity_count == 2u && rep.prefab_count == 1u);

    // Atomic RFC 6902 patch adding a third entity
    const char* add_patch = R"JSON([
        {"op": "add", "path": "/entities/-", "value": {
            "uuid": "ent-3", "name": "PillarB", "parent_uuid": "root-1", "prefab": "pillar"
        }}
    ])JSON";
    std::string patched;
    CHECK(scene::apply_scene_patch_json(valid_scene, add_patch, patched, rep));
    CHECK(rep.ok && rep.entity_count == 3u);

    // Cycle injection must be rejected atomically
    const char* cycle_patch = R"JSON([
        {"op": "add", "path": "/entities/0/parent_uuid", "value": "ent-2"}
    ])JSON";
    std::string bad_out;
    CHECK(!scene::apply_scene_patch_json(valid_scene, cycle_patch, bad_out, rep));
    CHECK(!rep.ok && !rep.errors.empty());

    // Transactional rollback history
    scene::SceneHistory hist;
    hist.commit(valid_scene);
    hist.commit(patched);
    std::string rolled;
    CHECK(hist.rollback(1u, rolled));
    CHECK(rolled == valid_scene);
}

void test_materials_input_level_and_sequencer() {
    // 1. Declarative material
    assets::MaterialDef mat{};
    std::string err;
    CHECK(assets::parse_material_json(
        R"JSON({"name":"obsidian","albedo":[0.1,0.12,0.18,1.0],"metallic":0.8,"roughness":0.25,"blend":"alpha"})JSON",
        mat, err));
    CHECK(mat.name == "obsidian" && mat.metallic > 0.79f && !mat.additive_blend);

    // 2. Declarative input map
    input::InputMap imap{};
    CHECK(input::parse_input_map_json(
        R"JSON({"name":"action_rpg","actions":{"move_left":["A","Left"],"fire":["Space","LMB"],"jump":["Z"]}})JSON",
        imap, err));
    CHECK(imap.bindings.size() == 3u);
    const u32 mask = input::resolve_action_mask(imap, {"A", "Z"});
    CHECK((mask & GEAI_BTN_LEFT) != 0u && (mask & GEAI_BTN_JUMP) != 0u);

    // 3. Level auto-tiler & reachability gate
    const char* good_lvl = R"JSON({
        "name": "room_1",
        "rows": [
            "#######",
            "#S...E#",
            "#.##..#",
            "#....G#",
            "#######"
        ]
    })JSON";
    level::LevelMap lvl{};
    level::LevelValidationReport lrep{};
    CHECK(level::parse_and_validate_level_json(good_lvl, lvl, lrep));
    CHECK(lrep.ok && lrep.goal_reachable && lrep.shortest_path_steps == 6u);
    CHECK(lvl.autotile[0u] != 0u);

    const char* blocked_lvl = R"JSON({
        "name": "blocked",
        "rows": [
            "#####",
            "#S#G#",
            "#####"
        ]
    })JSON";
    CHECK(!level::parse_and_validate_level_json(blocked_lvl, lvl, lrep));
    CHECK(!lrep.ok && !lrep.goal_reachable);

    // 4. Sequencer timeline & scenario spec
    sequencer::Timeline tl{};
    tl.duration_sec = 2.0f;
    tl.tracks.push_back({"camera.zoom", {{0.0f, 1.0f, anim::Ease::Linear}, {2.0f, 2.0f, anim::Ease::Linear}}});
    CHECK(std::fabs(tl.evaluate("camera.zoom", 1.0f) - 1.5f) < 0.01f);

    sequencer::ScenarioSpec scen{};
    CHECK(sequencer::parse_scenario_json(
        R"JSON({"name":"combat","ticks":120,"inputs":[{"start_tick":0,"end_tick":60,"actions":["move_right","fire"]}],"assertions":{"min_quads":5,"min_lights":1,"max_anomalies":0}})JSON",
        scen, err));
    CHECK(scen.ticks == 120u && scen.steps.size() == 1u && scen.assertions.min_quads == 5u);
}

}  // namespace

int main() {
    test_scene_graph_patch_and_cycle_rejection();
    test_materials_input_level_and_sequencer();
    return ::test::finish("test_agent_suite");
}
