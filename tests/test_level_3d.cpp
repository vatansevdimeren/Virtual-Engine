#include "geai/level_3d.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);    \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

int main() {
    const char* valid_level = R"({
      "name": "unit_arena",
      "geometry": [
        { "id": "floor", "kind": "box", "pos": [0, -0.5, 0], "scale": [20, 1, 20] },
        { "id": "ramp1", "kind": "ramp", "pos": [0, 0.5, 4], "scale": [2, 1, 3] }
      ],
      "lights": [
        { "id": "l0", "kind": "point", "pos": [0, 5, 0], "color": [1, 1, 1], "intensity": 2.0, "range": 15.0 }
      ],
      "nav_zones": [
        { "verts": [[-5, 0, -5], [5, 0, -5], [5, 0, 0], [-5, 0, 0]] },
        { "verts": [[-5, 0,  0], [5, 0,  0], [5, 0, 5], [-5, 0, 5]] }
      ],
      "spawns": [
        { "id": "p0", "tag": "player", "pos": [0, 0, 3] },
        { "id": "o0", "tag": "objective", "pos": [0, 0, -3] }
      ]
    })";

    geai::level3d::Level3D lvl;
    std::vector<std::string> errs;
    CHECK(geai::level3d::parse_level_json(valid_level, lvl, errs));
    CHECK(errs.empty());

    const auto rep = geai::level3d::validate_level(lvl, "");
    CHECK(rep.ok);
    CHECK(rep.navmesh_reachable);
    CHECK(rep.objectives_total == 1u);
    CHECK(rep.objectives_reachable == 1u);

    // Disconnected navmesh must FAIL reachability
    const char* broken_nav = R"({
      "name": "isolated_arena",
      "nav_zones": [
        { "verts": [[-5, 0, -10], [5, 0, -10], [5, 0, -6], [-5, 0, -6]] },
        { "verts": [[-5, 0,   6], [5, 0,   6], [5, 0, 10], [-5, 0, 10]] }
      ],
      "spawns": [
        { "id": "p0", "tag": "player", "pos": [0, 0, 8] },
        { "id": "o0", "tag": "objective", "pos": [0, 0, -8] }
      ]
    })";
    geai::level3d::Level3D bad_lvl;
    CHECK(geai::level3d::parse_level_json(broken_nav, bad_lvl, errs));
    const auto bad_rep = geai::level3d::validate_level(bad_lvl, "");
    CHECK(!bad_rep.ok);
    CHECK(!bad_rep.navmesh_reachable);
    CHECK(bad_rep.objectives_reachable == 0u);

    // Atomic RFC 6902 patch: valid succeeds
    std::string patched;
    geai::level3d::ValidationReport patch_rep;
    const char* good_patch = R"([
      { "op": "replace", "path": "/name", "value": "patched_arena" },
      { "op": "add", "path": "/lights/-", "value": { "id": "l1", "kind": "spot", "pos": [0,6,0], "dir": [0,-1,0] } }
    ])";
    CHECK(geai::level3d::apply_level_patch_json(valid_level, good_patch, "", patched, patch_rep));
    CHECK(patch_rep.ok);
    CHECK(patch_rep.light_count == 2u);
    CHECK(!patched.empty());

    // Atomic RFC 6902 patch: invalid rejects without emitting patched output
    std::string bad_patched;
    geai::level3d::ValidationReport bad_patch_rep;
    const char* bad_patch = R"([
      { "op": "replace", "path": "/spawns/1/tag", "value": "invalid_tag" }
    ])";
    CHECK(!geai::level3d::apply_level_patch_json(valid_level, bad_patch, "", bad_patched, bad_patch_rep));
    CHECK(!bad_patch_rep.ok);
    CHECK(bad_patched.empty());

    // Path traversal and absolute path rejection in prefabs
    const char* bad_prefab_level = R"({
      "name": "traversal_arena",
      "prefabs": [
        { "id": "p_rel", "glb_path": "../escape.glb" },
        { "id": "p_abs", "glb_path": "C:/Windows/System32/cmd.exe" }
      ]
    })";
    geai::level3d::Level3D trav_lvl;
    errs.clear();
    CHECK(geai::level3d::parse_level_json(bad_prefab_level, trav_lvl, errs));
    const auto trav_rep = geai::level3d::validate_level(trav_lvl, ".");
    CHECK(!trav_rep.ok);
    CHECK(trav_rep.errors.size() >= 2u);

    // Explicit type-mismatch parse errors
    const char* type_mismatch_level = R"({
      "name": "bad_types",
      "environment": {
        "skybox": 123,
        "fog": "nope",
        "water": [],
        "shadow_config": 42,
        "reverb": true
      },
      "geometry": [
        { "id": "g0", "kind": "box", "material": 99 }
      ],
      "lights": [
        { "id": "l0", "kind": 7 }
      ]
    })";
    geai::level3d::Level3D tm_lvl;
    errs.clear();
    CHECK(!geai::level3d::parse_level_json(type_mismatch_level, tm_lvl, errs));
    CHECK(errs.size() >= 7u);

    // Objectives without player spawn must fail
    const char* no_player_level = R"({
      "name": "no_player",
      "nav_zones": [
        { "verts": [[-5, 0, -5], [5, 0, -5], [5, 0, 5], [-5, 0, 5]] }
      ],
      "spawns": [
        { "id": "o0", "tag": "objective", "pos": [0, 0, 0] }
      ]
    })";
    geai::level3d::Level3D np_lvl;
    errs.clear();
    CHECK(geai::level3d::parse_level_json(no_player_level, np_lvl, errs));
    const auto np_rep = geai::level3d::validate_level(np_lvl, "");
    CHECK(!np_rep.ok);
    CHECK(!np_rep.navmesh_reachable);

    // Off-navmesh objective spawn must fail even when nav_zones exist
    const char* off_nav_level = R"({
      "name": "off_nav",
      "nav_zones": [
        { "verts": [[-5, 0, -5], [5, 0, -5], [5, 0, 5], [-5, 0, 5]] }
      ],
      "spawns": [
        { "id": "p0", "tag": "player", "pos": [0, 0, 0] },
        { "id": "o0", "tag": "objective", "pos": [25, 0, 25] }
      ]
    })";
    geai::level3d::Level3D on_lvl;
    errs.clear();
    CHECK(geai::level3d::parse_level_json(off_nav_level, on_lvl, errs));
    const auto on_rep = geai::level3d::validate_level(on_lvl, "");
    CHECK(!on_rep.ok);
    CHECK(!on_rep.navmesh_reachable);
    CHECK(on_rep.objectives_reachable == 0u);

    // collider.layer clamps negative and huge finite values to [0, 0xFFFFFFFF]
    const char* layer_clamp_level = R"({
      "name": "layer_clamp",
      "geometry": [
        { "id": "g_neg", "kind": "box", "collider": { "enabled": true, "layer": -5 } },
        { "id": "g_big", "kind": "box", "collider": { "enabled": true, "layer": 1e20 } }
      ]
    })";
    geai::level3d::Level3D lc_lvl;
    errs.clear();
    CHECK(geai::level3d::parse_level_json(layer_clamp_level, lc_lvl, errs));
    CHECK(errs.empty());
    CHECK(lc_lvl.geometry.size() == 2u);
    if (lc_lvl.geometry.size() == 2u) {
        CHECK(lc_lvl.geometry[0].layer == 0u);
        CHECK(lc_lvl.geometry[1].layer == 4294967295u);
    }

    if (g_failures == 0) {
        std::printf("PASS test_level_3d\n");
        return 0;
    }
    return 1;
}
