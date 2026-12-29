#include "test_support.hpp"

#include "geai/game_templates.hpp"
#include "geai/json.hpp"
#include "geai/sequencer_qa.hpp"
#include "geai/style.hpp"

#include <string>

int main() {
    using namespace geai::templates;

    // 1. Template name validation and parsing
    CHECK(is_valid_template("topdown"));
    CHECK(is_valid_template("platformer"));
    CHECK(is_valid_template("fps3d"));
    CHECK(is_valid_template("racing3d"));
    CHECK(!is_valid_template("unknown_genre"));
    CHECK(!is_valid_template(""));

    CHECK(parse_template_name("topdown") == GenreTemplate::TopDown);
    CHECK(parse_template_name("platformer") == GenreTemplate::Platformer);
    CHECK(parse_template_name("fps3d") == GenreTemplate::Fps3D);
    CHECK(parse_template_name("racing3d") == GenreTemplate::Racing3D);
    CHECK(parse_template_name("fallback") == GenreTemplate::TopDown);

    struct Case {
        const char* name;
        GenreTemplate genre;
        const char* preset;
        const char* rel_path;
        bool is_3d;
    };

    const Case cases[] = {
        {"neon_topdown", GenreTemplate::TopDown, "cyberpunk", "games/neon_topdown/systems/neon_topdown_module.cpp", false},
        {"sunlit_hop", GenreTemplate::Platformer, "cozy_pastel", "games/sunlit_hop/systems/sunlit_hop_module.cpp", false},
        {"noir_breach", GenreTemplate::Fps3D, "noir", "games/noir_breach/systems/noir_breach_module.cpp", true},
        {"apex_drift", GenreTemplate::Racing3D, "tactical_clean", "games/apex_drift/systems/apex_drift_module.cpp", true},
    };

    for (const Case& c : cases) {
        const GeneratedGameFiles files = generate_game_template(c.name, c.genre, c.preset, c.rel_path);

        // style.json must parse cleanly with style::parse_style_json
        geai::style::StyleProfile sp{};
        std::string style_err;
        CHECK(geai::style::parse_style_json(files.style_json, sp, style_err));
        CHECK(sp.preset == c.preset);
        if (c.is_3d) {
            CHECK(sp.fog_enabled);
        }

        // state_hpp checks
        CHECK(!files.state_hpp.empty());
        CHECK(files.state_hpp.find("struct State") != std::string::npos);
        CHECK(files.state_hpp.find("fnv1a_bytes") != std::string::npos);
        CHECK(files.state_hpp.find("hash_state") != std::string::npos);

        // module_cpp checks (ABI v4.1 + art_style + lighting/audio/HUD)
        CHECK(!files.module_cpp.empty());
        CHECK(files.module_cpp.find("GEAI_MODULE_API_VERSION") != std::string::npos);
        CHECK(files.module_cpp.find("ctx->art_style") != std::string::npos);
        CHECK(files.module_cpp.find("geai_module_exports") != std::string::npos);
        CHECK(files.module_cpp.find("emit_sfx") != std::string::npos);
        CHECK(files.module_cpp.find("emit_text") != std::string::npos);
        if (c.is_3d) {
            CHECK(files.module_cpp.find("set_camera_3d") != std::string::npos);
            CHECK(files.module_cpp.find("emit_mesh_3d") != std::string::npos);
            CHECK(files.module_cpp.find("emit_light_3d") != std::string::npos);
            CHECK(files.module_cpp.find("set_fog_3d") != std::string::npos);
        } else {
            CHECK(files.module_cpp.find("set_camera_2d") != std::string::npos);
            CHECK(files.module_cpp.find("emit_light") != std::string::npos);
            CHECK(files.module_cpp.find("emit_occluder_2d") != std::string::npos);
        }

        // manifest_json must be valid JSON with expected fields
        geai::json::Value mroot;
        geai::json::ParseError merr{};
        CHECK(geai::json::parse(files.manifest_json, mroot, merr));
        CHECK(mroot.is_object());
        CHECK(mroot.find("name") != nullptr && mroot.find("name")->is_string());
        CHECK(mroot.find("owner_agent") != nullptr && mroot.find("owner_agent")->is_string());
        CHECK(mroot.find("phase") != nullptr && mroot.find("phase")->as_string() == "simulation");
        CHECK(mroot.find("reads") != nullptr && mroot.find("reads")->is_array());
        CHECK(mroot.find("writes") != nullptr && mroot.find("writes")->is_array());
        const geai::json::Value* owned = mroot.find("owned_files");
        CHECK(owned != nullptr && owned->is_array() && owned->size() == 1u);
        if (owned && owned->is_array() && owned->size() == 1u) {
            CHECK((*owned)[0u].as_string() == c.rel_path);
        }

        // scenario_json must parse cleanly with sequencer::parse_scenario_json
        geai::sequencer::ScenarioSpec scen{};
        std::string scen_err;
        CHECK(geai::sequencer::parse_scenario_json(files.scenario_json, scen, scen_err));
        CHECK(scen.ticks > 0u);
        CHECK(!scen.steps.empty());
        CHECK(scen.assertions.require_state_change);
        CHECK(scen.assertions.require_deterministic);
        CHECK(scen.assertions.min_lights >= 1u);
        CHECK(scen.assertions.min_sfx >= 1u);
        if (c.is_3d) {
            CHECK(scen.assertions.min_meshes_3d >= 4u);
        } else {
            CHECK(scen.assertions.min_quads >= 4u);
        }

        // #31: CMakeLists includes systems/*.cpp glob, empty PREFIX, static CRT, and strict FP flags
        CHECK(files.cmake_lists.find("systems/*.cpp") != std::string::npos);
        CHECK(files.cmake_lists.find("PREFIX \"\"") != std::string::npos);
        CHECK(files.cmake_lists.find("CMAKE_MSVC_RUNTIME_LIBRARY") != std::string::npos);
        CHECK(files.cmake_lists.find("-fno-fast-math -ffp-contract=off") != std::string::npos);

        // #31: +Y UP coordinates & Racing3D car_z wrapping
        if (c.genre == GenreTemplate::TopDown) {
            CHECK(files.module_cpp.find("move_up\", GEAI_BTN_UP))       my += 1.0f;") != std::string::npos);
            CHECK(files.module_cpp.find("move_down\", GEAI_BTN_DOWN))   my -= 1.0f;") != std::string::npos);
        } else if (c.genre == GenreTemplate::Platformer) {
            CHECK(files.state_hpp.find("float player_y = -40.0f;") != std::string::npos);
            CHECK(files.module_cpp.find("s->player_vy = 340.0f;") != std::string::npos);
            CHECK(files.module_cpp.find("s->player_y <= -100.0f") != std::string::npos);
        } else if (c.genre == GenreTemplate::Racing3D) {
            CHECK(files.module_cpp.find("s->car_z = s->track_progress;") != std::string::npos);
        }
    }

    return ::test::finish("test_game_templates");
}
