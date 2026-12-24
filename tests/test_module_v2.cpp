#include "test_support.hpp"

#include "geai/conflict_checker.hpp"
#include "geai/json.hpp"
#include "geai/module_api.h"
#include "geai/module_host.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using geai::conflict::AgentSystemSpec;
using geai::conflict::ConflictReport;
using geai::conflict::HazardKind;

bool has_hazard(const ConflictReport& r, HazardKind kind) {
    return std::any_of(r.hazards.begin(), r.hazards.end(),
                       [kind](const auto& h) { return h.kind == kind; });
}

size_t count_hazard(const ConflictReport& r, HazardKind kind) {
    return static_cast<size_t>(std::count_if(
        r.hazards.begin(), r.hazards.end(),
        [kind](const auto& h) { return h.kind == kind; }));
}

void test_clean_20_agent_schedule() {
    std::vector<AgentSystemSpec> specs;
    specs.reserve(20);

    // Phase INPUT (2 agents)
    specs.push_back({"input_keyboard", "agent_01", GEAI_PHASE_INPUT, 0, GEAI_COMP_TAG, {}, {"systems/input_kb.cpp"}});
    specs.push_back({"input_mouse",    "agent_02", GEAI_PHASE_INPUT, 0, GEAI_COMP_CAMERA, {}, {"systems/input_mouse.cpp"}});

    // Phase AI (3 agents chained on AI component)
    specs.push_back({"ai_perception",  "agent_03", GEAI_PHASE_AI, GEAI_COMP_TRANSFORM, GEAI_COMP_AI, {}, {"systems/ai_perc.cpp"}});
    specs.push_back({"ai_planner",     "agent_04", GEAI_PHASE_AI, GEAI_COMP_AI, GEAI_COMP_AI, {"ai_perception"}, {"systems/ai_plan.cpp"}});
    specs.push_back({"ai_steering",    "agent_05", GEAI_PHASE_AI, GEAI_COMP_AI, GEAI_COMP_VELOCITY, {"ai_planner"}, {"systems/ai_steer.cpp"}});

    // Phase SIMULATION (4 agents with explicit ordering and disjoint writes)
    specs.push_back({"sim_inventory",  "agent_06", GEAI_PHASE_SIMULATION, GEAI_COMP_TAG, GEAI_COMP_INVENTORY, {}, {"systems/sim_inv.cpp"}});
    specs.push_back({"sim_combat",     "agent_07", GEAI_PHASE_SIMULATION, GEAI_COMP_TRANSFORM | GEAI_COMP_INVENTORY, GEAI_COMP_HEALTH, {"sim_inventory"}, {"systems/sim_combat.cpp"}});
    specs.push_back({"sim_buffs",      "agent_08", GEAI_PHASE_SIMULATION, GEAI_COMP_TAG, GEAI_COMP_HEALTH, {"sim_combat"}, {"systems/sim_buffs.cpp"}});
    specs.push_back({"sim_spawner",    "agent_09", GEAI_PHASE_SIMULATION, GEAI_COMP_INVENTORY, GEAI_COMP_PARTICLES, {"sim_inventory"}, {"systems/sim_spawn.cpp"}});

    // Phase PHYSICS (3 agents chained)
    specs.push_back({"phys_broadphase", "agent_10", GEAI_PHASE_PHYSICS, GEAI_COMP_TRANSFORM | GEAI_COMP_COLLIDER, 0, {}, {"systems/phys_bp.cpp"}});
    specs.push_back({"phys_integrate",  "agent_11", GEAI_PHASE_PHYSICS, GEAI_COMP_VELOCITY, GEAI_COMP_TRANSFORM, {"phys_broadphase"}, {"systems/phys_int.cpp"}});
    specs.push_back({"phys_resolve",    "agent_12", GEAI_PHASE_PHYSICS, GEAI_COMP_COLLIDER, GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY, {"phys_integrate"}, {"systems/phys_res.cpp"}});

    // Phase POST_PHYSICS (2 agents)
    specs.push_back({"post_particles",  "agent_13", GEAI_PHASE_POST_PHYSICS, GEAI_COMP_TRANSFORM, GEAI_COMP_PARTICLES, {}, {"systems/post_part.cpp"}});
    specs.push_back({"post_audio",      "agent_14", GEAI_PHASE_POST_PHYSICS, GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY, GEAI_COMP_AUDIO, {}, {"systems/post_audio.cpp"}});

    // Phase RENDER (4 agents)
    specs.push_back({"ren_lights",      "agent_15", GEAI_PHASE_RENDER, GEAI_COMP_TRANSFORM, GEAI_COMP_LIGHT, {}, {"systems/ren_lights.cpp"}});
    specs.push_back({"ren_camera",      "agent_16", GEAI_PHASE_RENDER, GEAI_COMP_TRANSFORM, GEAI_COMP_CAMERA, {}, {"systems/ren_cam.cpp"}});
    specs.push_back({"ren_sprites",     "agent_17", GEAI_PHASE_RENDER, GEAI_COMP_TRANSFORM | GEAI_COMP_LIGHT, 0, {"ren_lights", "ren_camera"}, {"systems/ren_sprites.cpp"}});
    specs.push_back({"ren_postfx",      "agent_18", GEAI_PHASE_RENDER, GEAI_COMP_LIGHT | GEAI_COMP_PARTICLES, 0, {"ren_sprites"}, {"systems/ren_postfx.cpp"}});

    // Phase UI (2 agents)
    specs.push_back({"ui_hud",          "agent_19", GEAI_PHASE_UI, GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY, GEAI_COMP_UI, {}, {"systems/ui_hud.cpp"}});
    specs.push_back({"ui_minimap",      "agent_20", GEAI_PHASE_UI, GEAI_COMP_TRANSFORM, GEAI_COMP_UI, {"ui_hud"}, {"systems/ui_map.cpp"}});

    const ConflictReport r1 = geai::conflict::analyze_systems(specs);
    CHECK(r1.ok);
    CHECK(r1.hazards.empty());
    CHECK(r1.execution_order.size() == 20u);

    // Reverse input order and confirm determinism.
    std::reverse(specs.begin(), specs.end());
    const ConflictReport r2 = geai::conflict::analyze_systems(specs);
    CHECK(r2.ok);
    CHECK(r2.execution_order == r1.execution_order);

    // Check JSON output parses cleanly.
    const std::string json_str = r1.to_json();
    geai::json::Value doc;
    geai::json::ParseError err;
    CHECK(geai::json::parse(json_str, doc, err));
    CHECK(doc.is_object());
    CHECK(doc.find("ok") != nullptr && doc.find("ok")->as_bool() == true);
    CHECK(doc.find("execution_order") != nullptr && doc.find("execution_order")->size() == 20u);
    CHECK(doc.find("hazards") != nullptr && doc.find("hazards")->size() == 0u);
}

void test_write_write_and_read_write_hazards() {
    // WriteWrite in same phase without dependency
    {
        std::vector<AgentSystemSpec> specs = {
            {"sys_a", "agent_a", GEAI_PHASE_PHYSICS, 0, GEAI_COMP_TRANSFORM, {}, {}},
            {"sys_b", "agent_b", GEAI_PHASE_PHYSICS, 0, GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY, {}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::WriteWrite));
    }

    // Transitive ordering eliminates WriteWrite hazard
    {
        std::vector<AgentSystemSpec> specs = {
            {"sys_a", "agent_a", GEAI_PHASE_PHYSICS, 0, GEAI_COMP_TRANSFORM, {}, {}},
            {"sys_mid", "agent_m", GEAI_PHASE_PHYSICS, 0, 0, {"sys_a"}, {}},
            {"sys_b", "agent_b", GEAI_PHASE_PHYSICS, 0, GEAI_COMP_TRANSFORM, {"sys_mid"}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(r.ok);
        CHECK(r.hazards.empty());
    }

    // ReadWrite in same phase without dependency
    {
        std::vector<AgentSystemSpec> specs = {
            {"writer", "agent_w", GEAI_PHASE_SIMULATION, 0, GEAI_COMP_HEALTH, {}, {}},
            {"reader", "agent_r", GEAI_PHASE_SIMULATION, GEAI_COMP_HEALTH, GEAI_COMP_UI, {}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::ReadWrite));
    }

    // ReadWrite across different phases is safe
    {
        std::vector<AgentSystemSpec> specs = {
            {"writer", "agent_w", GEAI_PHASE_SIMULATION, 0, GEAI_COMP_HEALTH, {}, {}},
            {"reader", "agent_r", GEAI_PHASE_UI, GEAI_COMP_HEALTH, GEAI_COMP_UI, {}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(r.ok);
    }
}

void test_cycles_duplicates_unknown_deps_and_file_collisions() {
    // Cycle detection (2-node)
    {
        std::vector<AgentSystemSpec> specs = {
            {"a", "agent_1", GEAI_PHASE_SIMULATION, 0, 0, {"b"}, {}},
            {"b", "agent_2", GEAI_PHASE_SIMULATION, 0, 0, {"a"}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::DependencyCycle));
    }

    // Self-cycle detection: MUST be reported exactly ONCE (no duplicate).
    {
        std::vector<AgentSystemSpec> specs = {
            {"solo", "agent_1", GEAI_PHASE_SIMULATION, 0, 0, {"solo"}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(count_hazard(r, HazardKind::DependencyCycle) == 1u);
    }

    // Unknown dependency
    {
        std::vector<AgentSystemSpec> specs = {
            {"a", "agent_1", GEAI_PHASE_SIMULATION, 0, 0, {"ghost_sys"}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::UnknownDependency));
    }

    // Cross-phase backwards dependency (earlier phase depending on later phase)
    {
        std::vector<AgentSystemSpec> specs = {
            {"early", "agent_1", GEAI_PHASE_INPUT, 0, 0, {"late"}, {}},
            {"late",  "agent_2", GEAI_PHASE_RENDER, 0, 0, {}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::CrossPhaseDependency));
    }

    // Duplicate system
    {
        std::vector<AgentSystemSpec> specs = {
            {"dup", "agent_1", GEAI_PHASE_SIMULATION, 0, 0, {}, {}},
            {"dup", "agent_2", GEAI_PHASE_PHYSICS, 0, 0, {}, {}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::DuplicateSystem));
    }

    // File ownership collision (normalized case, slashes, leading ./)
    {
        std::vector<AgentSystemSpec> specs = {
            {"a", "agent_1", GEAI_PHASE_INPUT, 0, 0, {}, {"./Systems\\Movement.cpp"}},
            {"b", "agent_2", GEAI_PHASE_UI, 0, 0, {}, {"systems/movement.cpp"}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::FileOwnershipCollision));
    }

    // Path traversal normalization collision: games/a/../b/foo.cpp == games/b/foo.cpp
    {
        std::vector<AgentSystemSpec> specs = {
            {"a", "agent_1", GEAI_PHASE_INPUT, 0, 0, {}, {"games/a/../b/foo.cpp"}},
            {"b", "agent_2", GEAI_PHASE_UI, 0, 0, {}, {"games/b/foo.cpp"}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::FileOwnershipCollision));
    }

    // Path traversal escape & absolute path rejection
    {
        std::vector<AgentSystemSpec> specs = {
            {"esc", "agent_1", GEAI_PHASE_INPUT, 0, 0, {}, {"../escape.cpp", "/etc/passwd", "C:\\Windows\\System32\\cmd.exe"}},
        };
        const ConflictReport r = geai::conflict::analyze_systems(specs);
        CHECK(!r.ok);
        CHECK(count_hazard(r, HazardKind::InvalidOwnedFilePath) == 3u);
    }

    // Out-of-range phase enum
    {
        AgentSystemSpec bad;
        bad.name = "bad_phase";
        bad.owner_agent = "agent_bp";
        bad.phase = static_cast<GeaiSystemPhase>(99);
        const ConflictReport r = geai::conflict::analyze_systems({bad});
        CHECK(!r.ok);
        CHECK(has_hazard(r, HazardKind::InvalidPhase));
    }
}

void test_analyze_manifests_c_abi() {
    const GeaiSystemManifest manifests[2] = {
        {
            "physics_step",
            "agent_phys",
            GEAI_PHASE_PHYSICS,
            GEAI_COMP_VELOCITY,
            GEAI_COMP_TRANSFORM,
            nullptr,
            "src/phys.cpp, src/phys.hpp",
            nullptr,
        },
        {
            "collision_resolve",
            "agent_col",
            GEAI_PHASE_PHYSICS,
            GEAI_COMP_COLLIDER,
            GEAI_COMP_TRANSFORM,
            "physics_step",
            "src/col.cpp",
            nullptr,
        },
    };

    const ConflictReport r = geai::conflict::analyze_manifests(manifests, 2u);
    CHECK(r.ok);
    CHECK(r.execution_order.size() == 2u);
    CHECK(r.execution_order[0] == "physics_step");
    CHECK(r.execution_order[1] == "collision_resolve");
}

void test_load_manifest_directory_and_strict_validation() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "geai_test_manifests_v3";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir / "nested", ec);
    CHECK(!ec);

    {
        std::ofstream f(tmp_dir / "a.manifest.json");
        f << R"({
            "name": "input_sys",
            "owner_agent": "agent_in",
            "phase": "INPUT",
            "reads": [],
            "writes": ["tag"],
            "owned_files": ["src/input.cpp"]
        })";
    }
    {
        // Put in nested subdirectory to verify recursive_directory_iterator.
        std::ofstream f(tmp_dir / "nested" / "b.manifest.json");
        f << R"({
            "systems": [
                {
                    "name": "phys_sys",
                    "owner_agent": "agent_ph",
                    "phase": "PHYSICS",
                    "reads_mask": ["velocity", "collider"],
                    "writes_mask": ["transform"],
                    "after": ["input_sys"],
                    "owned_files": ["src/phys.cpp"]
                }
            ]
        })";
    }
    {
        std::ofstream f(tmp_dir / "ignore_me.json");
        f << "{ not valid json";
    }

    std::vector<AgentSystemSpec> loaded;
    std::string err;
    const bool ok = geai::conflict::load_manifest_directory(tmp_dir.string(), loaded, err);
    CHECK(ok);
    CHECK(err.empty());
    CHECK(loaded.size() == 2u);

    ConflictReport r = geai::conflict::analyze_systems(loaded);
    CHECK(r.ok);
    CHECK(r.execution_order.size() == 2u);
    CHECK(r.execution_order[0] == "input_sys");
    CHECK(r.execution_order[1] == "phys_sys");

    // Verify missing owned files check catches both missing files.
    const bool exists_ok = geai::conflict::verify_owned_files_exist(loaded, tmp_dir.string(), r);
    CHECK(!exists_ok);
    CHECK(!r.ok);
    CHECK(count_hazard(r, HazardKind::MissingOwnedFile) == 2u);

    // Create the owned files and confirm verify_owned_files_exist succeeds.
    std::filesystem::create_directories(tmp_dir / "src", ec);
    {
        std::ofstream f1(tmp_dir / "src" / "input.cpp");
        f1 << "// input\n";
        std::ofstream f2(tmp_dir / "src" / "phys.cpp");
        f2 << "// phys\n";
    }
    ConflictReport r_clean = geai::conflict::analyze_systems(loaded);
    CHECK(geai::conflict::verify_owned_files_exist(loaded, tmp_dir.string(), r_clean));
    CHECK(r_clean.ok);

    // Test strict unknown component and invalid phase reporting via JSON.
    const std::filesystem::path bad_dir =
        std::filesystem::temp_directory_path() / "geai_test_manifests_v3_bad";
    std::filesystem::remove_all(bad_dir, ec);
    std::filesystem::create_directories(bad_dir, ec);
    {
        std::ofstream f(bad_dir / "bad.manifest.json");
        f << R"({
            "name": "bad_sys",
            "owner_agent": "agent_bad",
            "phase": "NOT_A_PHASE",
            "reads": ["velocity", "telepathy"],
            "writes": ["warp_drive"]
        })";
    }
    std::vector<AgentSystemSpec> bad_loaded;
    CHECK(geai::conflict::load_manifest_directory(bad_dir.string(), bad_loaded, err));
    const ConflictReport bad_report = geai::conflict::analyze_systems(bad_loaded);
    CHECK(!bad_report.ok);
    CHECK(has_hazard(bad_report, HazardKind::InvalidPhase));
    CHECK(count_hazard(bad_report, HazardKind::InvalidComponent) == 2u);

    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::remove_all(bad_dir, ec);
}

void test_module_host_and_orchestrator() {
    geai::module::ModuleHost host;
    CHECK(!host.is_loaded());
    CHECK(host.exports() == nullptr);
    CHECK(host.reload_count() == 0u);
    CHECK(host.manifests().empty());
    CHECK(host.shadow_path().empty());

    std::string err;
    CHECK(!host.load("", err));
    CHECK(!err.empty());

    CHECK(!host.load("nonexistent_module_12345.dll", err));
    CHECK(!err.empty());
    CHECK(!host.is_loaded());

    // Safe no-op calls on unloaded host.
    CHECK(!host.check_and_reload(nullptr, err));
    CHECK(err.empty());
    host.unload(nullptr);
    CHECK(!host.is_loaded());

    // MultiModuleOrchestrator empty schedule lifecycle.
    geai::module::MultiModuleOrchestrator orch;
    CHECK(orch.module_count() == 0u);
    CHECK(orch.finalize_schedule(err));
    CHECK(err.empty());
    CHECK(orch.schedule_report().ok);
    CHECK(orch.schedule().empty());

    GeaiHostContext ctx{};
    ctx.api_version = GEAI_MODULE_API_VERSION;
    ctx.dt = 1.0f / 60.0f;
    CHECK(orch.init_all(ctx) == 0);
    CHECK(orch.tick_all(ctx) == 0);
    CHECK(orch.check_and_reload_all(ctx, err) == 0u);
    CHECK(err.empty());
    (void)orch.combined_state_hash(ctx);
    orch.unload_all(&ctx);
    CHECK(orch.module_count() == 0u);

    // Confirm load_module rejects invalid path cleanly.
    CHECK(!orch.load_module("nonexistent_module_12345.dll", 1024u, err));
    CHECK(!err.empty());
    CHECK(orch.module_count() == 0u);
}

}  // namespace

int main() {
    test_clean_20_agent_schedule();
    test_write_write_and_read_write_hazards();
    test_cycles_duplicates_unknown_deps_and_file_collisions();
    test_analyze_manifests_c_abi();
    test_load_manifest_directory_and_strict_validation();
    test_module_host_and_orchestrator();
    return test::finish("test_module_v2");
}
