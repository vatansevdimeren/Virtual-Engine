#include "test_support.hpp"

#include "geai/conflict_checker.hpp"
#include "geai/json.hpp"
#include "geai/module_api.h"
#include "geai/module_host.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
            "collision",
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
            nullptr,
            "collision",
        },
    };

    const ConflictReport r = geai::conflict::analyze_manifests(manifests, 2u);
    CHECK(r.ok);
    CHECK(r.execution_order.size() == 2u);
    CHECK(r.execution_order[0] == "physics_step");
    CHECK(r.execution_order[1] == "collision_resolve");
    CHECK(r.event_edges.size() == 1u);
    CHECK(r.event_edges[0].event_name == "collision");
    CHECK(r.event_edges[0].publisher == "physics_step");
    CHECK(r.event_edges[0].subscriber == "collision_resolve");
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
    CHECK(!host.last_crash().crashed);
    CHECK(host.last_crash().exception_code == 0u);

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
    ctx.struct_size = static_cast<uint32_t>(sizeof(GeaiHostContext));
    ctx.abi_minor = GEAI_MODULE_ABI_MINOR;
    ctx.dt = 1.0f / 60.0f;
    static_assert(GEAI_MODULE_API_VERSION == 5u, "Expected ABI v5");
    static_assert(GEAI_MODULE_ABI_MINOR == 0u, "Expected ABI minor 0");
    CHECK(GEAI_HOST_HAS(&ctx, struct_size));
    CHECK(GEAI_HOST_HAS(&ctx, abi_minor));
    CHECK(GEAI_HOST_HAS(&ctx, get_last_error));
    {
        GeaiHostContext small_ctx = ctx;
        small_ctx.struct_size = static_cast<uint32_t>(offsetof(GeaiHostContext, abi_minor));
        CHECK(GEAI_HOST_HAS(&small_ctx, struct_size));
        CHECK(!GEAI_HOST_HAS(&small_ctx, abi_minor));
    }

    // Unfinalized orchestrator must reject tick_all and tick_all_parallel.
    {
        geai::module::MultiModuleOrchestrator unfinalized;
        geai::jobs::JobSystem jobs;
        CHECK(jobs.init(2u));
        CHECK(unfinalized.tick_all(ctx) == -1);
        CHECK(unfinalized.tick_all_parallel(ctx, jobs) == -1);
        jobs.shutdown();
    }

    CHECK(orch.init_all(ctx) == 0);
    CHECK(!orch.last_crash().crashed);
    CHECK(orch.tick_all(ctx) == 0);
    CHECK(!orch.last_crash().crashed);
    CHECK(orch.check_and_reload_all(ctx, err) == 0u);
    CHECK(err.empty());
    CHECK(!orch.last_crash().crashed);
    (void)orch.combined_state_hash(ctx);
    orch.unload_all(&ctx);
    CHECK(orch.module_count() == 0u);
    CHECK(!orch.last_crash().crashed);

    // Confirm load_module rejects invalid path cleanly.
    CHECK(!orch.load_module("nonexistent_module_12345.dll", 1024u, err));
    CHECK(!err.empty());
    CHECK(orch.module_count() == 0u);

    // Event bus cap (1024) and clearing behavior.
    GeaiEvent ev{};
    ev.type_id = 7u;
    for (size_t i = 0; i < geai::module::MultiModuleOrchestrator::kMaxEventsPerTick; ++i) {
        ev.payload = static_cast<uint64_t>(i);
        CHECK(orch.publish_event(ev) == 0);
    }
    CHECK(orch.events().size() == geai::module::MultiModuleOrchestrator::kMaxEventsPerTick);
    CHECK(orch.publish_event(ev) != 0);
    // unload_all() above invalidated the schedule; re-finalize before tick_all().
    CHECK(orch.tick_all(ctx) == -1);
    CHECK(orch.finalize_schedule(err));
    CHECK(orch.tick_all(ctx) == 0);
    CHECK(orch.events().empty());
    CHECK(orch.compute_parallel_batches().empty());
}

void test_event_edges_json_and_manifests() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "geai_test_event_edges_v4";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    CHECK(!ec);

    {
        std::ofstream f(tmp_dir / "pub.manifest.json");
        f << R"({
            "name": "combat_sys",
            "owner_agent": "agent_combat",
            "phase": "SIMULATION",
            "reads": ["transform"],
            "writes": ["health"],
            "events_published": ["hit", "death"]
        })";
    }
    {
        std::ofstream f(tmp_dir / "sub.manifest.json");
        f << R"({
            "name": "audio_sys",
            "owner_agent": "agent_audio",
            "phase": "POST_PHYSICS",
            "reads": ["health"],
            "writes": ["audio"],
            "events_subscribed": ["hit", "death"]
        })";
    }

    std::vector<AgentSystemSpec> specs;
    std::string err;
    CHECK(geai::conflict::load_manifest_directory(tmp_dir.string(), specs, err));
    CHECK(specs.size() == 2u);

    const ConflictReport r = geai::conflict::analyze_systems(specs);
    CHECK(r.ok);
    CHECK(r.event_edges.size() == 2u);
    CHECK(r.event_edges[0].event_name == "death");
    CHECK(r.event_edges[0].publisher == "combat_sys");
    CHECK(r.event_edges[0].subscriber == "audio_sys");
    CHECK(r.event_edges[1].event_name == "hit");
    CHECK(r.event_edges[1].publisher == "combat_sys");
    CHECK(r.event_edges[1].subscriber == "audio_sys");

    const std::string json_str = r.to_json();
    geai::json::Value doc;
    geai::json::ParseError perr;
    CHECK(geai::json::parse(json_str, doc, perr));
    const auto* edges = doc.find("event_edges");
    CHECK(edges != nullptr && edges->is_array() && edges->size() == 2u);
    CHECK(edges->items()[0].string_at("event") == "death");
    CHECK(edges->items()[1].string_at("event") == "hit");

    std::filesystem::remove_all(tmp_dir, ec);
}

#if defined(GEAI_TEST_MOD_A_PATH) && defined(GEAI_TEST_MOD_B_PATH)
void test_two_dll_integration_snapshot_and_hot_reload() {
    struct ModAStateMirror {
        uint32_t magic;
        uint32_t tick_count;
        uint32_t reload_count;
        uint32_t events_sent;
        float pos_x;
        float vel_x;
    };
    struct ModBStateMirror {
        uint32_t magic;
        uint32_t tick_count;
        uint32_t received_count;
        uint32_t reload_count;
        uint64_t last_payload;
        float accumulated_a;
        float reserved_pad;
    };

    // 1. Load BOTH test_mod_a.dll and test_mod_b.dll into MultiModuleOrchestrator.
    geai::module::MultiModuleOrchestrator orch;
    std::string err;
    CHECK(orch.load_module(GEAI_TEST_MOD_B_PATH, 256u, err));
    CHECK(err.empty());
    CHECK(orch.load_module(GEAI_TEST_MOD_A_PATH, 256u, err));
    CHECK(err.empty());
    CHECK(orch.module_count() == 2u);

    // 2. Verify global topological schedule (mod_a_sim in SIMULATION before mod_b_post in POST_PHYSICS).
    CHECK(orch.finalize_schedule(err));
    CHECK(err.empty());
    CHECK(orch.schedule().size() == 2u);
    CHECK(orch.schedule()[0].name == "mod_a_sim");
    CHECK(orch.schedule()[0].phase == GEAI_PHASE_SIMULATION);
    CHECK(orch.schedule()[0].events_published.size() == 1u);
    CHECK(orch.schedule()[0].events_published[0] == "hit");
    CHECK(orch.schedule()[0].events_subscribed.empty());
    CHECK(orch.schedule()[1].name == "mod_b_post");
    CHECK(orch.schedule()[1].phase == GEAI_PHASE_POST_PHYSICS);
    CHECK(orch.schedule()[1].events_published.empty());
    CHECK(orch.schedule()[1].events_subscribed.size() == 1u);
    CHECK(orch.schedule()[1].events_subscribed[0] == "hit");

    // Verify event edges summary.
    CHECK(orch.schedule_report().event_edges.size() == 1u);
    CHECK(orch.schedule_report().event_edges[0].event_name == "hit");
    CHECK(orch.schedule_report().event_edges[0].publisher == "mod_a_sim");
    CHECK(orch.schedule_report().event_edges[0].subscriber == "mod_b_post");

    // Verify parallel batch computation.
    const auto batches = orch.compute_parallel_batches();
    CHECK(batches.size() == 2u);
    CHECK(batches[0].phase == GEAI_PHASE_SIMULATION);
    CHECK(batches[0].schedule_indices.size() == 1u);
    CHECK(batches[1].phase == GEAI_PHASE_POST_PHYSICS);
    CHECK(batches[1].schedule_indices.size() == 1u);

    // 3. Init and step 20 ticks, verifying cross-DLL event bus delivery.
    GeaiHostContext ctx{};
    ctx.api_version = GEAI_MODULE_API_VERSION;
    ctx.struct_size = static_cast<uint32_t>(sizeof(GeaiHostContext));
    ctx.abi_minor = GEAI_MODULE_ABI_MINOR;
    ctx.dt = 1.0f / 60.0f;
    CHECK(orch.init_all(ctx) == 0);
    CHECK(!orch.last_crash().crashed);

    for (uint64_t t = 1u; t <= 20u; ++t) {
        ctx.tick = t;
        CHECK(orch.tick_all(ctx) == 0);
        CHECK(!orch.last_crash().crashed);
        CHECK(orch.events().size() == 1u);
        CHECK(orch.events()[0].type_id == 1u);
        CHECK(orch.events()[0].payload == t);
    }

    // 4. Snapshot at tick 20 and verify ModB received all 20 events from ModA.
    geai::module::MultiModuleSnapshot snap20;
    CHECK(orch.save_all_snapshots(snap20));
    CHECK(snap20.modules.size() == 2u);
    CHECK(snap20.events.size() == 1u);
    CHECK(snap20.modules[0].bytes.size() >= sizeof(ModBStateMirror));
    CHECK(snap20.modules[1].bytes.size() >= sizeof(ModAStateMirror));

    ModBStateMirror mod_b_state{};
    std::memcpy(&mod_b_state, snap20.modules[0].bytes.data(), sizeof(ModBStateMirror));
    CHECK(mod_b_state.tick_count == 20u);
    CHECK(mod_b_state.received_count == 20u);
    CHECK(mod_b_state.last_payload == 20u);

    ModAStateMirror mod_a_state{};
    std::memcpy(&mod_a_state, snap20.modules[1].bytes.data(), sizeof(ModAStateMirror));
    CHECK(mod_a_state.tick_count == 20u);
    CHECK(mod_a_state.events_sent == 20u);

    const uint64_t hash20 = orch.combined_state_hash(ctx);
    CHECK(hash20 != 0ULL);

    // 5. Step 10 more ticks -> record hash -> restore snapshot -> step 10 ticks -> bit-exact match.
    for (uint64_t t = 21u; t <= 30u; ++t) {
        ctx.tick = t;
        CHECK(orch.tick_all(ctx) == 0);
    }
    const uint64_t hash30_run1 = orch.combined_state_hash(ctx);
    CHECK(hash30_run1 != hash20);

    CHECK(orch.restore_all_snapshots(snap20));
    CHECK(orch.combined_state_hash(ctx) == hash20);
    CHECK(orch.events().size() == 1u);

    for (uint64_t t = 21u; t <= 30u; ++t) {
        ctx.tick = t;
        CHECK(orch.tick_all(ctx) == 0);
    }
    const uint64_t hash30_run2 = orch.combined_state_hash(ctx);
    CHECK(hash30_run1 == hash30_run2);

    orch.unload_all(&ctx);
    CHECK(orch.module_count() == 0u);

    // 6. Real live atomic hot-reload test with corrupt-DLL rollback.
    std::error_code ec;
    const std::filesystem::path src_dll(GEAI_TEST_MOD_A_PATH);
    const std::filesystem::path tmp_dll =
        std::filesystem::temp_directory_path(ec) / "geai_live_hot_reload_test_a.dll";
    CHECK(!ec);
    std::filesystem::copy_file(src_dll, tmp_dll, std::filesystem::copy_options::overwrite_existing, ec);
    CHECK(!ec);

    geai::module::ModuleHost host;
    CHECK(host.load(tmp_dll.string(), err));
    CHECK(err.empty());
    CHECK(host.is_loaded());
    CHECK(host.reload_count() == 0u);

    alignas(64) uint8_t state_buf[256]{};
    GeaiHostContext hr_ctx{};
    hr_ctx.api_version = GEAI_MODULE_API_VERSION;
    hr_ctx.dt = 1.0f / 60.0f;
    hr_ctx.persistent_state = state_buf;
    hr_ctx.persistent_capacity = sizeof(state_buf);

    CHECK(host.exports()->on_init(&hr_ctx) == 0);
    hr_ctx.tick = 1u;
    CHECK(host.exports()->on_tick(&hr_ctx) == 0);

    // Overwrite temp DLL with corrupt bytes and advance mtime so reload triggers.
    const auto base_mtime = std::filesystem::last_write_time(tmp_dll, ec);
    CHECK(!ec);
    {
        std::ofstream corrupt(tmp_dll, std::ios::binary | std::ios::trunc);
        corrupt << "THIS_IS_NOT_A_VALID_PE_DLL_IMAGE_CORRUPT_BYTES";
    }
    std::filesystem::last_write_time(tmp_dll, base_mtime + std::chrono::seconds(2), ec);
    CHECK(!ec);

    CHECK(!host.check_and_reload(&hr_ctx, err));
    CHECK(!err.empty());
    CHECK(host.is_loaded());
    CHECK(host.reload_count() == 0u);

    // Live module must still function cleanly after failed reload rollback.
    hr_ctx.tick = 2u;
    CHECK(host.exports()->on_tick(&hr_ctx) == 0);

    // Restore valid DLL and advance mtime further -> atomic reload must succeed!
    std::filesystem::copy_file(src_dll, tmp_dll, std::filesystem::copy_options::overwrite_existing, ec);
    CHECK(!ec);
    std::filesystem::last_write_time(tmp_dll, base_mtime + std::chrono::seconds(5), ec);
    CHECK(!ec);

    CHECK(host.check_and_reload(&hr_ctx, err));
    CHECK(err.empty());
    CHECK(host.reload_count() == 1u);
    CHECK(!host.last_crash().crashed);

    // Verify persistent_state survived reload (tick_count == 2, reload_count == 1).
    ModAStateMirror preserved{};
    std::memcpy(&preserved, state_buf, sizeof(ModAStateMirror));
    CHECK(preserved.tick_count == 2u);
    CHECK(preserved.reload_count == 1u);

    host.unload(&hr_ctx);
    CHECK(!host.last_crash().crashed);
    std::filesystem::remove(tmp_dll, ec);

    // 7. Parallel execution parity & late-loaded module persistent_state slice.
    {
        geai::jobs::JobSystem jobs;
        CHECK(jobs.init(2u));

        geai::module::MultiModuleOrchestrator seq_orch;
        geai::module::MultiModuleOrchestrator par_orch;
        CHECK(seq_orch.load_module(GEAI_TEST_MOD_A_PATH, 256u, err));
        CHECK(seq_orch.load_module(GEAI_TEST_MOD_B_PATH, 256u, err));
        CHECK(seq_orch.finalize_schedule(err));
        CHECK(par_orch.load_module(GEAI_TEST_MOD_A_PATH, 256u, err));
        CHECK(par_orch.load_module(GEAI_TEST_MOD_B_PATH, 256u, err));
        CHECK(par_orch.finalize_schedule(err));

        // Verify no parallel batch mixes two systems from the same module_index.
        for (const auto& batch : par_orch.compute_parallel_batches()) {
            std::vector<geai::usize> seen_mods;
            for (geai::usize idx : batch.schedule_indices) {
                const geai::usize mi = par_orch.schedule()[idx].module_index;
                CHECK(std::find(seen_mods.begin(), seen_mods.end(), mi) == seen_mods.end());
                seen_mods.push_back(mi);
            }
        }

        GeaiHostContext pctx{};
        pctx.api_version = GEAI_MODULE_API_VERSION;
        pctx.struct_size = static_cast<uint32_t>(sizeof(GeaiHostContext));
        pctx.abi_minor = GEAI_MODULE_ABI_MINOR;
        pctx.dt = 1.0f / 60.0f;
        CHECK(seq_orch.init_all(pctx) == 0);
        CHECK(par_orch.init_all(pctx) == 0);
        for (uint64_t t = 1u; t <= 10u; ++t) {
            pctx.tick = t;
            CHECK(seq_orch.tick_all(pctx) == 0);
            CHECK(par_orch.tick_all_parallel(pctx, jobs) == 0);
            CHECK(seq_orch.events().size() == par_orch.events().size());
        }
        CHECK(seq_orch.combined_state_hash(pctx) == par_orch.combined_state_hash(pctx));
        seq_orch.unload_all(&pctx);
        par_orch.unload_all(&pctx);

        // Late-loaded module gets its own valid persistent_state slice in init_all().
        geai::module::MultiModuleOrchestrator late_orch;
        CHECK(late_orch.load_module(GEAI_TEST_MOD_A_PATH, 256u, err));
        CHECK(late_orch.finalize_schedule(err));
        CHECK(late_orch.init_all(pctx) == 0);
        CHECK(late_orch.load_module(GEAI_TEST_MOD_B_PATH, 256u, err));
        CHECK(late_orch.finalize_schedule(err));
        CHECK(late_orch.init_all(pctx) == 0);
        pctx.tick = 1u;
        CHECK(late_orch.tick_all(pctx) == 0);
        geai::module::MultiModuleSnapshot late_snap;
        CHECK(late_orch.save_all_snapshots(late_snap));
        CHECK(late_snap.modules.size() == 2u);
        CHECK(late_snap.modules[0].bytes.size() == 256u);
        CHECK(late_snap.modules[1].bytes.size() == 256u);
        ModBStateMirror late_b{};
        std::memcpy(&late_b, late_snap.modules[1].bytes.data(), sizeof(ModBStateMirror));
        CHECK(late_b.tick_count == 1u);
        late_orch.unload_all(&pctx);

        jobs.shutdown();
    }
}
#endif

}  // namespace

int main() {
    test_clean_20_agent_schedule();
    test_write_write_and_read_write_hazards();
    test_cycles_duplicates_unknown_deps_and_file_collisions();
    test_analyze_manifests_c_abi();
    test_load_manifest_directory_and_strict_validation();
    test_module_host_and_orchestrator();
    test_event_edges_json_and_manifests();
#if defined(GEAI_TEST_MOD_A_PATH) && defined(GEAI_TEST_MOD_B_PATH)
    test_two_dll_integration_snapshot_and_hot_reload();
#endif
    return test::finish("test_module_v2");
}
