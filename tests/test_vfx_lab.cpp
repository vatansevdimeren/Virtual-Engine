#include "geai/vfx_lab.hpp"

#include <cmath>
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
    // 1. All 5 built-in presets must parse and validate cleanly
    const char* presets[] = {"fire", "explosion", "magic_portal", "sparks", "smoke"};
    for (const char* name : presets) {
        std::string json_text;
        CHECK(geai::vfx::build_preset_json(name, json_text));
        CHECK(!json_text.empty());

        geai::vfx::VfxRecipe recipe{};
        std::vector<std::string> parse_errs;
        CHECK(geai::vfx::parse_vfx_json(json_text, recipe, parse_errs));
        CHECK(parse_errs.empty());

        const auto rep = geai::vfx::validate_vfx(recipe);
        CHECK(rep.ok);
        CHECK(rep.emitter_count >= 2u);
        CHECK(rep.estimated_peak_particles > 0u);
    }

    std::string missing;
    CHECK(!geai::vfx::build_preset_json("nonexistent_preset", missing));

    // 2. Invalid recipes must fail validation
    {
        const char* bad_empty = R"({"name":"empty","duration_sec":1.0,"emitters":[]})";
        geai::vfx::VfxRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::vfx::parse_vfx_json(bad_empty, r, errs));
        CHECK(!geai::vfx::validate_vfx(r).ok);
    }
    {
        const char* bad_duration = R"({
          "name": "neg",
          "duration_sec": -2.0,
          "emitters": [{"name": "e0"}]
        })";
        geai::vfx::VfxRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::vfx::parse_vfx_json(bad_duration, r, errs));
        CHECK(!geai::vfx::validate_vfx(r).ok);
    }
    {
        const char* bad_life = R"({
          "name": "life",
          "duration_sec": 1.0,
          "emitters": [{"name": "e0", "life_min": 2.0, "life_max": 1.0}]
        })";
        geai::vfx::VfxRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::vfx::parse_vfx_json(bad_life, r, errs));
        CHECK(!geai::vfx::validate_vfx(r).ok);
    }
    {
        const char* bad_mesh = R"({
          "name": "mesh",
          "duration_sec": 1.0,
          "emitters": [{"name": "e0", "mesh_kind": "teapot"}]
        })";
        geai::vfx::VfxRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::vfx::parse_vfx_json(bad_mesh, r, errs));
        CHECK(!geai::vfx::validate_vfx(r).ok);
    }
    {
        const char* bad_backdrop = R"({
          "name": "bd",
          "duration_sec": 1.0,
          "backdrop": "underwater_disco",
          "emitters": [{"name": "e0"}]
        })";
        geai::vfx::VfxRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::vfx::parse_vfx_json(bad_backdrop, r, errs));
        CHECK(!geai::vfx::validate_vfx(r).ok);
    }

    // 3. Deterministic simulation: identical seeds must match bit-exact
    {
        std::string json_text;
        CHECK(geai::vfx::build_preset_json("explosion", json_text));
        geai::vfx::VfxRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::vfx::parse_vfx_json(json_text, r, errs));

        geai::vfx::VfxSimulation sim_a, sim_b;
        sim_a.init(r);
        sim_b.init(r);
        constexpr geai::f32 kDt = 1.0f / 60.0f;
        for (int i = 0; i < 90; ++i) {
            sim_a.step(kDt);
            sim_b.step(kDt);
        }
        CHECK(sim_a.state_hash() == sim_b.state_hash());
        CHECK(sim_a.peak_particles() == sim_b.peak_particles());
        CHECK(sim_a.peak_particles() > 50u);

        // Changing seed must change state hash
        r.seed = 99999u;
        geai::vfx::VfxSimulation sim_c;
        sim_c.init(r);
        for (int i = 0; i < 90; ++i) {
            sim_c.step(kDt);
        }
        CHECK(sim_c.state_hash() != sim_a.state_hash());
    }

    // 4. Delayed burst & particle expiration
    {
        const char* burst_json = R"({
          "name": "burst_test",
          "duration_sec": 1.0,
          "seed": 7,
          "emitters": [{
            "name": "b0",
            "mesh_kind": "billboard",
            "life_min": 0.2,
            "life_max": 0.2,
            "emit_rate": 0.0,
            "burst_count": 15,
            "burst_time_sec": 0.1
          }]
        })";
        geai::vfx::VfxRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::vfx::parse_vfx_json(burst_json, r, errs));
        CHECK(geai::vfx::validate_vfx(r).ok);

        geai::vfx::VfxSimulation sim;
        sim.init(r);
        sim.step(0.05f);
        CHECK(sim.particles().empty());
        sim.step(0.06f);  // t = 0.11s >= 0.10s -> burst fires
        CHECK(sim.particles().size() == 15u);
        for (int i = 0; i < 20; ++i) {
            sim.step(0.02f);  // +0.40s -> all 0.2s particles expired
        }
        CHECK(sim.particles().empty());
    }

    // 5. ABI v5.6 GeaiParticleEmitter3DDesc bridge
    {
        geai::vfx::VfxEmitterSpec spec{};
        spec.pos[0] = 1.0f; spec.pos[1] = 2.0f; spec.pos[2] = 3.0f;
        spec.dir[0] = 0.0f; spec.dir[1] = 1.0f; spec.dir[2] = 0.0f;
        spec.spread_deg = 90.0f;
        spec.gravity_y = -9.8f;
        spec.additive = true;
        spec.emit_rate = 33.0f;

        const auto desc = geai::vfx::to_abi_emitter_desc(spec, 7u, 0xFFFFFFFFu);
        CHECK(std::fabs(desc.x - 1.0f) < 1e-5f);
        CHECK(std::fabs(desc.y - 2.0f) < 1e-5f);
        CHECK(std::fabs(desc.z - 3.0f) < 1e-5f);
        CHECK(std::fabs(desc.spread_rad - (geai::vfx::kPi * 0.5f)) < 1e-4f);
        CHECK(std::fabs(desc.gravity_y - (-9.8f)) < 1e-5f);
        CHECK(desc.blend_mode == static_cast<geai::u32>(GEAI_BLEND_ADDITIVE));
        CHECK(desc.texture_id == 7u);
        CHECK(desc.mesh_id == 0xFFFFFFFFu);
        CHECK(std::fabs(desc.emit_rate - 33.0f) < 1e-5f);
    }

    if (g_failures == 0) {
        std::printf("test_vfx_lab: ALL PASSED\n");
        return 0;
    }
    return 1;
}
