#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace geai::fxlab {

// ============================================================================
// Declarative Post-FX / Shader Look-Dev Lab (*.fx.json)
// ============================================================================
// Pure C++20, zero third-party dependencies.
// Maps 1-to-1 to geai::gpu::PostProcessConfig (+ optional ps_5_0 HLSL shader).
// ============================================================================

inline bool is_valid_backdrop(std::string_view name) noexcept {
    return name == "dark_studio" ||
           name == "neutral_studio" ||
           name == "outdoor_day" ||
           name == "neon_night";
}

inline bool is_valid_tonemap(std::string_view name) noexcept {
    return name == "aces" || name == "agx" || name == "neutral";
}

struct PostFxRecipe {
    std::string name = "untitled_postfx";
    std::string backdrop = "dark_studio";
    bool enable_bloom = true;
    f32 bloom_threshold = 0.80f;
    f32 bloom_intensity = 0.62f;
    f32 exposure = 1.12f;
    f32 vignette = 0.24f;
    f32 ssao_strength = 0.32f;
    f32 saturation = 1.0f;
    f32 contrast = 1.0f;
    f32 temperature = 0.0f;
    f32 chromatic_aberration = 0.0f;
    f32 film_grain = 0.0f;
    f32 sharpen_strength = 0.22f;
    std::string tonemap_mode = "aces"; // "aces" | "agx" | "neutral"
    f32 dof_focus_dist = 0.0f;
    f32 dof_aperture = 0.0f;
    f32 god_rays_intensity = 0.0f;
    f32 ssr_intensity = 0.0f;
    std::string custom_hlsl;
};

struct ValidationReport {
    bool ok = false;
    std::vector<std::string> warnings;
    std::vector<std::string> errors;
};

inline geai::gpu::PostProcessConfig to_gpu_post_process(const PostFxRecipe& spec) noexcept {
    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = spec.enable_bloom;
    pp.bloom_threshold = spec.bloom_threshold;
    pp.bloom_intensity = spec.bloom_intensity;
    pp.exposure = spec.exposure;
    pp.vignette = spec.vignette;
    pp.ssao_strength = spec.ssao_strength;
    pp.saturation = spec.saturation;
    pp.contrast = spec.contrast;
    pp.temperature = spec.temperature;
    pp.chromatic_aberration = spec.chromatic_aberration;
    pp.film_grain = spec.film_grain;
    pp.sharpen_strength = spec.sharpen_strength;
    if (spec.tonemap_mode == "agx") {
        pp.tonemap_mode = geai::gpu::TonemapMode::Agx;
    } else if (spec.tonemap_mode == "neutral") {
        pp.tonemap_mode = geai::gpu::TonemapMode::Neutral;
    } else {
        pp.tonemap_mode = geai::gpu::TonemapMode::Aces;
    }
    pp.dof_focus_dist = spec.dof_focus_dist;
    pp.dof_aperture = spec.dof_aperture;
    pp.god_rays_intensity = spec.god_rays_intensity;
    pp.ssr_intensity = spec.ssr_intensity;
    return pp;
}

namespace detail {

inline bool read_f32(const json::Value& v, f32& out) noexcept {
    if (!v.is_number()) return false;
    const f64 d = v.as_number();
    if (!std::isfinite(d)) return false;
    out = static_cast<f32>(d);
    return true;
}

inline void read_opt_f32(const json::Value& obj,
                         std::string_view key,
                         f32& out,
                         std::vector<std::string>& errs) {
    const auto* v = obj.find(key);
    if (!v) return;
    if (!read_f32(*v, out)) {
        errs.push_back("'" + std::string(key) + "' must be a finite number");
    }
}

inline void read_opt_bool(const json::Value& obj,
                          std::string_view key,
                          bool& out,
                          std::vector<std::string>& errs) {
    const auto* v = obj.find(key);
    if (!v) return;
    if (!v->is_bool()) {
        errs.push_back("'" + std::string(key) + "' must be a boolean");
        return;
    }
    out = v->as_bool();
}

inline void read_opt_str(const json::Value& obj,
                         std::string_view key,
                         std::string& out,
                         std::vector<std::string>& errs) {
    const auto* v = obj.find(key);
    if (!v) return;
    if (!v->is_string()) {
        errs.push_back("'" + std::string(key) + "' must be a string");
        return;
    }
    out = std::string(v->as_string());
}

}  // namespace detail

inline bool parse_postfx_json(std::string_view text,
                              PostFxRecipe& out,
                              std::vector<std::string>& out_errors) {
    out = PostFxRecipe{};
    out_errors.clear();

    json::Value root;
    json::ParseError perr{};
    if (!json::parse(text, root, perr)) {
        out_errors.push_back(perr.message.empty() ? "Invalid JSON" : perr.message);
        return false;
    }
    if (!root.is_object()) {
        out_errors.push_back("Post-FX recipe must be a JSON object");
        return false;
    }

    detail::read_opt_str(root, "name", out.name, out_errors);
    detail::read_opt_str(root, "backdrop", out.backdrop, out_errors);
    detail::read_opt_bool(root, "enable_bloom", out.enable_bloom, out_errors);
    detail::read_opt_f32(root, "bloom_threshold", out.bloom_threshold, out_errors);
    detail::read_opt_f32(root, "bloom_intensity", out.bloom_intensity, out_errors);
    detail::read_opt_f32(root, "exposure", out.exposure, out_errors);
    detail::read_opt_f32(root, "vignette", out.vignette, out_errors);
    detail::read_opt_f32(root, "ssao_strength", out.ssao_strength, out_errors);
    detail::read_opt_f32(root, "saturation", out.saturation, out_errors);
    detail::read_opt_f32(root, "contrast", out.contrast, out_errors);
    detail::read_opt_f32(root, "temperature", out.temperature, out_errors);
    detail::read_opt_f32(root, "chromatic_aberration", out.chromatic_aberration, out_errors);
    detail::read_opt_f32(root, "film_grain", out.film_grain, out_errors);
    detail::read_opt_f32(root, "sharpen_strength", out.sharpen_strength, out_errors);
    detail::read_opt_str(root, "tonemap_mode", out.tonemap_mode, out_errors);
    detail::read_opt_f32(root, "dof_focus_dist", out.dof_focus_dist, out_errors);
    detail::read_opt_f32(root, "dof_aperture", out.dof_aperture, out_errors);
    detail::read_opt_f32(root, "god_rays_intensity", out.god_rays_intensity, out_errors);
    detail::read_opt_f32(root, "ssr_intensity", out.ssr_intensity, out_errors);
    detail::read_opt_str(root, "custom_hlsl", out.custom_hlsl, out_errors);

    return out_errors.empty();
}

inline ValidationReport validate_postfx(const PostFxRecipe& spec) {
    ValidationReport rep{};

    if (!is_valid_backdrop(spec.backdrop)) {
        rep.errors.push_back("backdrop must be one of: dark_studio, neutral_studio, outdoor_day, neon_night");
    }
    if (!is_valid_tonemap(spec.tonemap_mode)) {
        rep.errors.push_back("tonemap_mode must be one of: aces, agx, neutral");
    }
    if (!std::isfinite(spec.exposure) || spec.exposure <= 0.0f || spec.exposure > 8.0f) {
        rep.errors.push_back("exposure must be in (0, 8]");
    }
    if (!std::isfinite(spec.bloom_threshold) || spec.bloom_threshold < 0.0f || spec.bloom_threshold > 10.0f) {
        rep.errors.push_back("bloom_threshold must be in [0, 10]");
    }
    if (!std::isfinite(spec.bloom_intensity) || spec.bloom_intensity < 0.0f || spec.bloom_intensity > 4.0f) {
        rep.errors.push_back("bloom_intensity must be in [0, 4]");
    }
    if (!std::isfinite(spec.vignette) || spec.vignette < 0.0f || spec.vignette > 1.5f) {
        rep.errors.push_back("vignette must be in [0, 1.5]");
    }
    if (!std::isfinite(spec.ssao_strength) || spec.ssao_strength < 0.0f || spec.ssao_strength > 2.0f) {
        rep.errors.push_back("ssao_strength must be in [0, 2]");
    }
    if (!std::isfinite(spec.saturation) || spec.saturation < 0.0f || spec.saturation > 3.0f) {
        rep.errors.push_back("saturation must be in [0, 3]");
    }
    if (!std::isfinite(spec.contrast) || spec.contrast < 0.2f || spec.contrast > 3.0f) {
        rep.errors.push_back("contrast must be in [0.2, 3]");
    }
    if (!std::isfinite(spec.temperature) || spec.temperature < -1.0f || spec.temperature > 1.0f) {
        rep.errors.push_back("temperature must be in [-1, 1]");
    }
    if (!std::isfinite(spec.chromatic_aberration) || spec.chromatic_aberration < 0.0f || spec.chromatic_aberration > 1.0f) {
        rep.errors.push_back("chromatic_aberration must be in [0, 1]");
    }
    if (!std::isfinite(spec.film_grain) || spec.film_grain < 0.0f || spec.film_grain > 1.0f) {
        rep.errors.push_back("film_grain must be in [0, 1]");
    }
    if (!std::isfinite(spec.sharpen_strength) || spec.sharpen_strength < 0.0f || spec.sharpen_strength > 1.0f) {
        rep.errors.push_back("sharpen_strength must be in [0, 1]");
    }
    if (!std::isfinite(spec.dof_focus_dist) || spec.dof_focus_dist < 0.0f) {
        rep.errors.push_back("dof_focus_dist must be >= 0");
    }
    if (!std::isfinite(spec.dof_aperture) || spec.dof_aperture < 0.0f || spec.dof_aperture > 1.0f) {
        rep.errors.push_back("dof_aperture must be in [0, 1]");
    }
    if (!std::isfinite(spec.god_rays_intensity) || spec.god_rays_intensity < 0.0f || spec.god_rays_intensity > 1.0f) {
        rep.errors.push_back("god_rays_intensity must be in [0, 1]");
    }
    if (!std::isfinite(spec.ssr_intensity) || spec.ssr_intensity < 0.0f || spec.ssr_intensity > 1.0f) {
        rep.errors.push_back("ssr_intensity must be in [0, 1]");
    }
    if (spec.dof_aperture > 0.0f && spec.dof_focus_dist <= 0.0f) {
        rep.warnings.push_back("dof_aperture > 0 has no effect when dof_focus_dist <= 0");
    }

    rep.ok = rep.errors.empty();
    return rep;
}

inline bool build_preset_json(std::string_view preset_name, std::string& out_json) {
    if (preset_name == "cinematic_agx") {
        out_json = R"({
  "name": "cinematic_agx",
  "backdrop": "outdoor_day",
  "enable_bloom": true,
  "bloom_threshold": 0.85,
  "bloom_intensity": 0.55,
  "exposure": 1.18,
  "vignette": 0.28,
  "ssao_strength": 0.45,
  "saturation": 1.10,
  "contrast": 1.14,
  "temperature": 0.12,
  "chromatic_aberration": 0.06,
  "film_grain": 0.06,
  "sharpen_strength": 0.28,
  "tonemap_mode": "agx",
  "god_rays_intensity": 0.35,
  "ssr_intensity": 0.25
}
)";
        return true;
    }

    if (preset_name == "cyberpunk_bloom") {
        out_json = R"({
  "name": "cyberpunk_bloom",
  "backdrop": "neon_night",
  "enable_bloom": true,
  "bloom_threshold": 0.62,
  "bloom_intensity": 1.10,
  "exposure": 1.24,
  "vignette": 0.38,
  "ssao_strength": 0.36,
  "saturation": 1.38,
  "contrast": 1.22,
  "temperature": -0.22,
  "chromatic_aberration": 0.18,
  "film_grain": 0.08,
  "sharpen_strength": 0.32,
  "tonemap_mode": "aces",
  "ssr_intensity": 0.48
}
)";
        return true;
    }

    if (preset_name == "noir_contrast") {
        out_json = R"({
  "name": "noir_contrast",
  "backdrop": "dark_studio",
  "enable_bloom": true,
  "bloom_threshold": 0.88,
  "bloom_intensity": 0.42,
  "exposure": 1.12,
  "vignette": 0.56,
  "ssao_strength": 0.52,
  "saturation": 0.06,
  "contrast": 1.32,
  "temperature": -0.08,
  "chromatic_aberration": 0.04,
  "film_grain": 0.14,
  "sharpen_strength": 0.36,
  "tonemap_mode": "agx"
}
)";
        return true;
    }

    if (preset_name == "retro_warm") {
        out_json = R"({
  "name": "retro_warm",
  "backdrop": "neutral_studio",
  "enable_bloom": true,
  "bloom_threshold": 0.72,
  "bloom_intensity": 0.68,
  "exposure": 1.16,
  "vignette": 0.46,
  "ssao_strength": 0.30,
  "saturation": 1.24,
  "contrast": 1.08,
  "temperature": 0.48,
  "chromatic_aberration": 0.12,
  "film_grain": 0.18,
  "sharpen_strength": 0.10,
  "tonemap_mode": "neutral"
}
)";
        return true;
    }

    if (preset_name == "clean_tactical") {
        out_json = R"({
  "name": "clean_tactical",
  "backdrop": "neutral_studio",
  "enable_bloom": true,
  "bloom_threshold": 0.92,
  "bloom_intensity": 0.32,
  "exposure": 1.08,
  "vignette": 0.14,
  "ssao_strength": 0.42,
  "saturation": 1.04,
  "contrast": 1.08,
  "temperature": 0.0,
  "chromatic_aberration": 0.0,
  "film_grain": 0.0,
  "sharpen_strength": 0.36,
  "tonemap_mode": "aces"
}
)";
        return true;
    }

    out_json.clear();
    return false;
}

}  // namespace geai::fxlab
