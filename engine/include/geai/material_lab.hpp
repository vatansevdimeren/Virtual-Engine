#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace geai::matlab {

// ============================================================================
// Declarative Material / PBR Shaderball Lab (*.mat.json)
// ============================================================================
// Pure C++20, zero third-party dependencies, deterministic pattern generator.
// Maps 1-to-1 to geai::gpu::Material3D so look-dev materials drop directly
// into live games with identical DX11 shading.
// ============================================================================

inline constexpr u32 kPatternTexSize = 128u;

inline bool is_valid_backdrop(std::string_view name) noexcept {
    return name == "dark_studio" ||
           name == "neutral_studio" ||
           name == "outdoor_day" ||
           name == "neon_night";
}

inline bool is_valid_shading_mode(std::string_view name) noexcept {
    return name == "pbr" || name == "toon" || name == "unlit";
}

inline bool is_valid_pattern(std::string_view name) noexcept {
    return name == "none" ||
           name == "checker" ||
           name == "brushed" ||
           name == "stone" ||
           name == "wood" ||
           name == "grid";
}

struct MaterialRecipe {
    std::string name = "untitled_material";
    std::string backdrop = "neutral_studio";
    f32 base_color[4] = {0.72f, 0.74f, 0.78f, 1.0f};
    f32 roughness = 0.35f;
    f32 metallic = 0.2f;
    f32 emissive = 0.0f;
    std::string shading_mode = "pbr"; // "pbr" | "toon" | "unlit"
    f32 outline_width = 0.0f;
    f32 outline_color[3] = {0.03f, 0.025f, 0.035f};
    f32 uv_scale[2] = {1.0f, 1.0f};
    std::string pattern = "none"; // "none" | "checker" | "brushed" | "stone" | "wood" | "grid"
    f32 pattern_contrast = 0.32f;
    bool double_sided = false;
};

struct ValidationReport {
    bool ok = false;
    std::vector<std::string> warnings;
    std::vector<std::string> errors;
};

inline geai::gpu::Material3D to_gpu_material(const MaterialRecipe& spec, u32 albedo_tex_id = 0u) noexcept {
    geai::gpu::Material3D mat{};
    mat.roughness = std::clamp(spec.roughness, 0.0f, 1.0f);
    mat.metallic = std::clamp(spec.metallic, 0.0f, 1.0f);
    mat.emissive = std::max(0.0f, spec.emissive);
    mat.albedo_tex_id = albedo_tex_id;
    mat.double_sided = spec.double_sided;
    mat.uv_scale_x = spec.uv_scale[0];
    mat.uv_scale_y = spec.uv_scale[1];
    mat.outline_width = std::max(0.0f, spec.outline_width);
    if (spec.shading_mode == "toon") {
        mat.shading_mode = geai::gpu::ShadingMode3D::Toon;
    } else if (spec.shading_mode == "unlit") {
        mat.shading_mode = geai::gpu::ShadingMode3D::Unlit;
    } else {
        mat.shading_mode = geai::gpu::ShadingMode3D::Pbr;
    }
    if (spec.base_color[3] < 0.99f) {
        mat.alpha_mode = geai::gpu::AlphaMode3D::Blend;
    }
    return mat;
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

template <usize N>
inline void read_vec(const json::Value& obj,
                     std::string_view key,
                     f32 (&out)[N],
                     std::vector<std::string>& errs) {
    const auto* v = obj.find(key);
    if (!v) return;
    if (!v->is_array() || v->size() != N) {
        errs.push_back("'" + std::string(key) + "' must be array of " + std::to_string(N) + " numbers");
        return;
    }
    for (usize i = 0u; i < N; ++i) {
        if (!read_f32((*v)[i], out[i])) {
            errs.push_back("'" + std::string(key) + "' contains non-finite value");
            return;
        }
    }
}

inline f32 hash2d(u32 x, u32 y) noexcept {
    u32 n = x * 374761393u + y * 668265263u;
    n = (n ^ (n >> 13u)) * 1274126177u;
    return static_cast<f32>((n ^ (n >> 16u)) & 0xFFFFu) / 65535.0f;
}

}  // namespace detail

inline bool parse_material_json(std::string_view text,
                                MaterialRecipe& out,
                                std::vector<std::string>& out_errors) {
    out = MaterialRecipe{};
    out_errors.clear();

    json::Value root;
    json::ParseError perr{};
    if (!json::parse(text, root, perr)) {
        out_errors.push_back(perr.message.empty() ? "Invalid JSON" : perr.message);
        return false;
    }
    if (!root.is_object()) {
        out_errors.push_back("Material recipe must be a JSON object");
        return false;
    }

    detail::read_opt_str(root, "name", out.name, out_errors);
    detail::read_opt_str(root, "backdrop", out.backdrop, out_errors);
    detail::read_vec(root, "base_color", out.base_color, out_errors);
    detail::read_opt_f32(root, "roughness", out.roughness, out_errors);
    detail::read_opt_f32(root, "metallic", out.metallic, out_errors);
    detail::read_opt_f32(root, "emissive", out.emissive, out_errors);
    detail::read_opt_str(root, "shading_mode", out.shading_mode, out_errors);
    detail::read_opt_f32(root, "outline_width", out.outline_width, out_errors);
    detail::read_vec(root, "outline_color", out.outline_color, out_errors);
    detail::read_vec(root, "uv_scale", out.uv_scale, out_errors);
    detail::read_opt_str(root, "pattern", out.pattern, out_errors);
    detail::read_opt_f32(root, "pattern_contrast", out.pattern_contrast, out_errors);
    detail::read_opt_bool(root, "double_sided", out.double_sided, out_errors);

    return out_errors.empty();
}

inline ValidationReport validate_material(const MaterialRecipe& spec) {
    ValidationReport rep{};

    if (!is_valid_backdrop(spec.backdrop)) {
        rep.errors.push_back("backdrop must be one of: dark_studio, neutral_studio, outdoor_day, neon_night");
    }
    if (!is_valid_shading_mode(spec.shading_mode)) {
        rep.errors.push_back("shading_mode must be one of: pbr, toon, unlit");
    }
    if (!is_valid_pattern(spec.pattern)) {
        rep.errors.push_back("pattern must be one of: none, checker, brushed, stone, wood, grid");
    }
    for (usize i = 0u; i < 4u; ++i) {
        if (!std::isfinite(spec.base_color[i]) || spec.base_color[i] < 0.0f || spec.base_color[i] > 1.0f) {
            rep.errors.push_back("base_color components must be finite and in [0, 1]");
            break;
        }
    }
    for (usize i = 0u; i < 3u; ++i) {
        if (!std::isfinite(spec.outline_color[i]) || spec.outline_color[i] < 0.0f || spec.outline_color[i] > 1.0f) {
            rep.errors.push_back("outline_color components must be finite and in [0, 1]");
            break;
        }
    }
    if (!std::isfinite(spec.roughness) || spec.roughness < 0.0f || spec.roughness > 1.0f) {
        rep.errors.push_back("roughness must be in [0, 1]");
    }
    if (!std::isfinite(spec.metallic) || spec.metallic < 0.0f || spec.metallic > 1.0f) {
        rep.errors.push_back("metallic must be in [0, 1]");
    }
    if (!std::isfinite(spec.emissive) || spec.emissive < 0.0f || spec.emissive > 10.0f) {
        rep.errors.push_back("emissive must be in [0, 10]");
    }
    if (!std::isfinite(spec.outline_width) || spec.outline_width < 0.0f || spec.outline_width > 0.2f) {
        rep.errors.push_back("outline_width must be in [0, 0.2]");
    }
    if (!std::isfinite(spec.uv_scale[0]) || !std::isfinite(spec.uv_scale[1]) ||
        spec.uv_scale[0] <= 0.0f || spec.uv_scale[1] <= 0.0f) {
        rep.errors.push_back("uv_scale components must be > 0");
    }
    if (!std::isfinite(spec.pattern_contrast) || spec.pattern_contrast < 0.0f || spec.pattern_contrast > 1.0f) {
        rep.errors.push_back("pattern_contrast must be in [0, 1]");
    }
    if (spec.shading_mode == "toon" && spec.outline_width <= 0.0f) {
        rep.warnings.push_back("toon shading without outline_width > 0 will omit inverted-hull ink outline");
    }

    rep.ok = rep.errors.empty();
    return rep;
}

// Deterministic 128x128 RGBA8 procedural albedo pattern texture modulated around white.
inline bool generate_pattern_rgba8(std::string_view pattern,
                                   f32 contrast,
                                   std::vector<u8>& out_rgba,
                                   u32 size = kPatternTexSize) {
    if (pattern == "none" || size == 0u || size > 1024u) {
        out_rgba.clear();
        return false;
    }
    const f32 c = std::clamp(contrast, 0.0f, 1.0f);
    out_rgba.resize(static_cast<usize>(size) * static_cast<usize>(size) * 4u, 255u);

    for (u32 y = 0u; y < size; ++y) {
        for (u32 x = 0u; x < size; ++x) {
            f32 lum = 1.0f;
            if (pattern == "checker") {
                const bool flip = (((x / 16u) + (y / 16u)) & 1u) != 0u;
                lum = flip ? (1.0f - c * 0.72f) : 1.0f;
            } else if (pattern == "brushed") {
                const f32 streak = detail::hash2d(x / 12u, y) * 0.7f + detail::hash2d(x / 4u, y) * 0.3f;
                lum = 1.0f - c * (0.55f * (1.0f - streak));
            } else if (pattern == "stone") {
                const f32 n0 = detail::hash2d(x / 8u, y / 8u);
                const f32 n1 = detail::hash2d(x / 2u, y / 2u);
                const f32 mix = n0 * 0.65f + n1 * 0.35f;
                lum = 1.0f - c * (0.75f * (1.0f - mix));
            } else if (pattern == "wood") {
                const f32 fx = static_cast<f32>(x) / static_cast<f32>(size);
                const f32 fy = static_cast<f32>(y) / static_cast<f32>(size);
                const f32 warp = std::sin(fx * 12.566f + detail::hash2d(x / 16u, y / 4u) * 1.4f);
                const f32 ring = 0.5f + 0.5f * std::sin((fy * 10.0f + warp * 0.25f) * 6.283f);
                lum = 1.0f - c * (0.65f * ring);
            } else if (pattern == "grid") {
                const bool line = (x % 16u) < 2u || (y % 16u) < 2u;
                lum = line ? (1.0f - c * 0.85f) : 1.0f;
            } else {
                out_rgba.clear();
                return false;
            }

            const u8 v = static_cast<u8>(std::clamp(lum, 0.05f, 1.0f) * 255.0f);
            const usize off = (static_cast<usize>(y) * static_cast<usize>(size) + static_cast<usize>(x)) * 4u;
            out_rgba[off + 0u] = v;
            out_rgba[off + 1u] = v;
            out_rgba[off + 2u] = v;
            out_rgba[off + 3u] = 255u;
        }
    }
    return true;
}

inline bool build_preset_json(std::string_view preset_name, std::string& out_json) {
    if (preset_name == "brushed_steel") {
        out_json = R"({
  "name": "brushed_steel",
  "backdrop": "neutral_studio",
  "base_color": [0.76, 0.79, 0.84, 1.0],
  "roughness": 0.24,
  "metallic": 0.92,
  "emissive": 0.0,
  "shading_mode": "pbr",
  "uv_scale": [2.0, 2.0],
  "pattern": "brushed",
  "pattern_contrast": 0.42
}
)";
        return true;
    }

    if (preset_name == "obsidian_stone") {
        out_json = R"({
  "name": "obsidian_stone",
  "backdrop": "dark_studio",
  "base_color": [0.24, 0.26, 0.31, 1.0],
  "roughness": 0.78,
  "metallic": 0.08,
  "emissive": 0.0,
  "shading_mode": "pbr",
  "uv_scale": [2.0, 2.0],
  "pattern": "stone",
  "pattern_contrast": 0.60
}
)";
        return true;
    }

    if (preset_name == "neon_emissive") {
        out_json = R"({
  "name": "neon_emissive",
  "backdrop": "neon_night",
  "base_color": [0.14, 0.92, 1.0, 1.0],
  "roughness": 0.18,
  "metallic": 0.35,
  "emissive": 1.35,
  "shading_mode": "pbr",
  "uv_scale": [3.0, 3.0],
  "pattern": "grid",
  "pattern_contrast": 0.55
}
)";
        return true;
    }

    if (preset_name == "toon_hero") {
        out_json = R"({
  "name": "toon_hero",
  "backdrop": "outdoor_day",
  "base_color": [0.96, 0.46, 0.24, 1.0],
  "roughness": 0.55,
  "metallic": 0.05,
  "emissive": 0.0,
  "shading_mode": "toon",
  "outline_width": 0.032,
  "outline_color": [0.06, 0.04, 0.08],
  "uv_scale": [2.0, 2.0],
  "pattern": "checker",
  "pattern_contrast": 0.22
}
)";
        return true;
    }

    if (preset_name == "gold_alloy") {
        out_json = R"({
  "name": "gold_alloy",
  "backdrop": "dark_studio",
  "base_color": [0.96, 0.76, 0.28, 1.0],
  "roughness": 0.20,
  "metallic": 0.96,
  "emissive": 0.0,
  "shading_mode": "pbr",
  "uv_scale": [2.0, 2.0],
  "pattern": "brushed",
  "pattern_contrast": 0.30
}
)";
        return true;
    }

    if (preset_name == "matte_wood") {
        out_json = R"({
  "name": "matte_wood",
  "backdrop": "outdoor_day",
  "base_color": [0.64, 0.42, 0.24, 1.0],
  "roughness": 0.84,
  "metallic": 0.02,
  "emissive": 0.0,
  "shading_mode": "pbr",
  "uv_scale": [2.0, 2.0],
  "pattern": "wood",
  "pattern_contrast": 0.52
}
)";
        return true;
    }

    out_json.clear();
    return false;
}

}  // namespace geai::matlab
