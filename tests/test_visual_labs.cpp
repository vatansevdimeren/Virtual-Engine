#include "geai/material_lab.hpp"
#include "geai/postfx_lab.hpp"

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
    // ------------------------------------------------------------------------
    // 1. Material / PBR Shaderball Lab
    // ------------------------------------------------------------------------
    const char* mat_presets[] = {
        "brushed_steel", "obsidian_stone", "neon_emissive",
        "toon_hero", "gold_alloy", "matte_wood"
    };
    for (const char* name : mat_presets) {
        std::string txt;
        CHECK(geai::matlab::build_preset_json(name, txt));
        geai::matlab::MaterialRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::matlab::parse_material_json(txt, r, errs));
        CHECK(errs.empty());
        const auto rep = geai::matlab::validate_material(r);
        CHECK(rep.ok);
    }

    // Invalid material checks
    {
        geai::matlab::MaterialRecipe bad{};
        bad.roughness = 1.5f;
        CHECK(!geai::matlab::validate_material(bad).ok);
    }
    {
        geai::matlab::MaterialRecipe bad{};
        bad.shading_mode = "raymarch_magic";
        CHECK(!geai::matlab::validate_material(bad).ok);
    }
    {
        geai::matlab::MaterialRecipe bad{};
        bad.pattern = "voronoi_cheese";
        CHECK(!geai::matlab::validate_material(bad).ok);
    }
    {
        geai::matlab::MaterialRecipe bad{};
        bad.backdrop = "mars_noon";
        CHECK(!geai::matlab::validate_material(bad).ok);
    }

    // Procedural pattern texture generation
    const char* patterns[] = {"checker", "brushed", "stone", "wood", "grid"};
    for (const char* pat : patterns) {
        std::vector<geai::u8> rgba;
        CHECK(geai::matlab::generate_pattern_rgba8(pat, 0.5f, rgba, 64u));
        CHECK(rgba.size() == 64u * 64u * 4u);
    }
    {
        std::vector<geai::u8> empty;
        CHECK(!geai::matlab::generate_pattern_rgba8("none", 0.5f, empty));
    }

    // to_gpu_material conversion
    {
        geai::matlab::MaterialRecipe r{};
        r.shading_mode = "toon";
        r.outline_width = 0.04f;
        r.uv_scale[0] = 3.0f;
        r.uv_scale[1] = 2.0f;
        r.metallic = 0.7f;
        r.roughness = 0.3f;
        const auto gm = geai::matlab::to_gpu_material(r, 11u);
        CHECK(gm.shading_mode == geai::gpu::ShadingMode3D::Toon);
        CHECK(gm.albedo_tex_id == 11u);
        CHECK(std::fabs(gm.outline_width - 0.04f) < 1e-5f);
        CHECK(std::fabs(gm.uv_scale_x - 3.0f) < 1e-5f);
        CHECK(std::fabs(gm.uv_scale_y - 2.0f) < 1e-5f);
    }

    // ------------------------------------------------------------------------
    // 2. Post-FX / Shader Lab
    // ------------------------------------------------------------------------
    const char* fx_presets[] = {
        "cinematic_agx", "cyberpunk_bloom", "noir_contrast",
        "retro_warm", "clean_tactical"
    };
    for (const char* name : fx_presets) {
        std::string txt;
        CHECK(geai::fxlab::build_preset_json(name, txt));
        geai::fxlab::PostFxRecipe r{};
        std::vector<std::string> errs;
        CHECK(geai::fxlab::parse_postfx_json(txt, r, errs));
        CHECK(errs.empty());
        const auto rep = geai::fxlab::validate_postfx(r);
        CHECK(rep.ok);
    }

    // Invalid post-fx checks
    {
        geai::fxlab::PostFxRecipe bad{};
        bad.exposure = 0.0f;
        CHECK(!geai::fxlab::validate_postfx(bad).ok);
    }
    {
        geai::fxlab::PostFxRecipe bad{};
        bad.tonemap_mode = "filmic_beta";
        CHECK(!geai::fxlab::validate_postfx(bad).ok);
    }
    {
        geai::fxlab::PostFxRecipe bad{};
        bad.saturation = 9.0f;
        CHECK(!geai::fxlab::validate_postfx(bad).ok);
    }
    {
        geai::fxlab::PostFxRecipe bad{};
        bad.contrast = 0.05f;
        CHECK(!geai::fxlab::validate_postfx(bad).ok);
    }

    // to_gpu_post_process conversion
    {
        geai::fxlab::PostFxRecipe r{};
        r.tonemap_mode = "agx";
        r.enable_bloom = true;
        r.bloom_intensity = 0.9f;
        r.ssr_intensity = 0.4f;
        r.god_rays_intensity = 0.3f;
        const auto pp = geai::fxlab::to_gpu_post_process(r);
        CHECK(pp.tonemap_mode == geai::gpu::TonemapMode::Agx);
        CHECK(pp.enable_bloom);
        CHECK(std::fabs(pp.bloom_intensity - 0.9f) < 1e-5f);
        CHECK(std::fabs(pp.ssr_intensity - 0.4f) < 1e-5f);
        CHECK(std::fabs(pp.god_rays_intensity - 0.3f) < 1e-5f);
    }

    if (g_failures == 0) {
        std::printf("test_visual_labs: ALL PASSED\n");
        return 0;
    }
    return 1;
}
