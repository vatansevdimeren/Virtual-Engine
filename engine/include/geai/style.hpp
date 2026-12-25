#pragma once

#include "geai/json.hpp"
#include "geai/module_api.h"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <string_view>

namespace geai::style {

// ============================================================================
// User-Configurable Art Direction, Game Feel & Anti-Slop Quality Contract
// ============================================================================

struct Color3 {
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
};

struct QualityGate {
    u32 min_unique_colors = 12u;
    f32 max_dominant_color_ratio = 0.88f;
    f32 min_luminance_stddev = 12.0f;
    f32 min_edge_density = 0.012f;
    f32 min_motion_pct = 0.10f;
    bool require_textures = false;
};

struct StyleProfile {
    std::string preset = "tactical_clean";
    std::string art_direction = "Crisp HD silhouettes, anti-aliased vector art, readable contrast, zero pixel-slop";
    bool pixel_art = false;

    // 5-slot user-authored palette
    Color3 bg{0.06f, 0.08f, 0.11f};
    Color3 primary{0.20f, 0.78f, 0.72f};
    Color3 secondary{0.85f, 0.88f, 0.92f};
    Color3 accent{0.96f, 0.68f, 0.22f};
    Color3 danger{0.92f, 0.26f, 0.30f};

    // Lighting & Post-FX
    f32 ambient = 0.24f;
    bool enable_bloom = true;
    f32 bloom_threshold = 0.90f;
    f32 bloom_intensity = 0.35f;
    f32 exposure = 1.08f;
    f32 vignette = 0.20f;

    // 3D Atmosphere
    bool fog_enabled = false;
    f32 fog_start = 16.0f;
    f32 fog_end = 60.0f;

    // Game Feel / Juice (user-tunable)
    f32 screen_shake_scale = 1.0f;
    f32 hitstop_ms = 35.0f;
    f32 particle_density = 1.0f;
    f32 camera_smoothing = 8.0f;

    // Anti-slop visual QA contract
    QualityGate qa{};
};

inline f32 clamp01(f32 v) noexcept {
    if (!std::isfinite(v)) return 0.0f;
    return std::clamp(v, 0.0f, 1.0f);
}

inline f32 clamp_range(f32 v, f32 lo, f32 hi) noexcept {
    if (!std::isfinite(v)) return lo;
    return std::clamp(v, lo, hi);
}

inline bool is_valid_preset(std::string_view name) noexcept {
    return name == "tactical_clean" ||
           name == "pixel_art" ||
           name == "noir" ||
           name == "cozy_pastel" ||
           name == "retro_crt" ||
           name == "cyberpunk" ||
           name == "custom";
}

inline StyleProfile make_preset(std::string_view preset_name) {
    StyleProfile s{};
    if (preset_name == "pixel_art") {
        s.preset = "pixel_art";
        s.art_direction = "Handcrafted 16-bit pixel art, crisp nearest filtering, warm-cool palette contrast";
        s.pixel_art = true;
        s.bg = {0.09f, 0.08f, 0.14f};
        s.primary = {0.30f, 0.82f, 0.54f};
        s.secondary = {0.92f, 0.87f, 0.74f};
        s.accent = {0.98f, 0.74f, 0.24f};
        s.danger = {0.90f, 0.24f, 0.34f};
        s.ambient = 0.32f;
        s.enable_bloom = false;
        s.bloom_threshold = 1.10f;
        s.bloom_intensity = 0.15f;
        s.exposure = 1.05f;
        s.vignette = 0.14f;
        s.screen_shake_scale = 0.85f;
        s.hitstop_ms = 40.0f;
        s.particle_density = 1.0f;
        s.qa.require_textures = true;
    } else if (preset_name == "noir") {
        s.preset = "noir";
        s.art_direction = "High-contrast monochrome noir with dramatic shadows and crimson focal accents";
        s.pixel_art = false;
        s.bg = {0.03f, 0.03f, 0.04f};
        s.primary = {0.86f, 0.86f, 0.88f};
        s.secondary = {0.50f, 0.52f, 0.56f};
        s.accent = {0.95f, 0.82f, 0.45f};
        s.danger = {0.94f, 0.14f, 0.18f};
        s.ambient = 0.14f;
        s.enable_bloom = true;
        s.bloom_threshold = 0.88f;
        s.bloom_intensity = 0.30f;
        s.exposure = 1.12f;
        s.vignette = 0.42f;
        s.fog_enabled = true;
        s.fog_start = 12.0f;
        s.fog_end = 42.0f;
        s.screen_shake_scale = 0.75f;
        s.hitstop_ms = 50.0f;
    } else if (preset_name == "cozy_pastel") {
        s.preset = "cozy_pastel";
        s.art_direction = "Warm sunlit pastel storybook tones, soft shading, gentle motion";
        s.pixel_art = false;
        s.bg = {0.16f, 0.21f, 0.24f};
        s.primary = {0.48f, 0.84f, 0.68f};
        s.secondary = {0.97f, 0.91f, 0.80f};
        s.accent = {0.99f, 0.76f, 0.44f};
        s.danger = {0.92f, 0.42f, 0.46f};
        s.ambient = 0.45f;
        s.enable_bloom = true;
        s.bloom_threshold = 0.95f;
        s.bloom_intensity = 0.22f;
        s.exposure = 1.04f;
        s.vignette = 0.10f;
        s.screen_shake_scale = 0.45f;
        s.hitstop_ms = 20.0f;
        s.particle_density = 0.80f;
    } else if (preset_name == "retro_crt") {
        s.preset = "retro_crt";
        s.art_direction = "Arcade CRT vibrancy, sharp pixel silhouettes, punchy feedback";
        s.pixel_art = true;
        s.bg = {0.05f, 0.04f, 0.10f};
        s.primary = {0.25f, 0.92f, 0.78f};
        s.secondary = {0.96f, 0.94f, 0.86f};
        s.accent = {1.00f, 0.82f, 0.18f};
        s.danger = {1.00f, 0.24f, 0.40f};
        s.ambient = 0.28f;
        s.enable_bloom = true;
        s.bloom_threshold = 0.82f;
        s.bloom_intensity = 0.45f;
        s.exposure = 1.10f;
        s.vignette = 0.34f;
        s.screen_shake_scale = 1.15f;
        s.hitstop_ms = 45.0f;
    } else if (preset_name == "cyberpunk") {
        s.preset = "cyberpunk";
        s.art_direction = "Rain-slicked cyan/magenta cyber-noir with HDR bloom and deep shadows";
        s.pixel_art = true;
        s.bg = {0.03f, 0.04f, 0.08f};
        s.primary = {0.10f, 0.92f, 1.00f};
        s.secondary = {0.72f, 0.80f, 0.96f};
        s.accent = {1.00f, 0.68f, 0.16f};
        s.danger = {1.00f, 0.16f, 0.62f};
        s.ambient = 0.18f;
        s.enable_bloom = true;
        s.bloom_threshold = 0.82f;
        s.bloom_intensity = 0.62f;
        s.exposure = 1.15f;
        s.vignette = 0.25f;
        s.fog_enabled = true;
        s.fog_start = 14.0f;
        s.fog_end = 55.0f;
        s.screen_shake_scale = 1.0f;
        s.hitstop_ms = 35.0f;
    } else {
        // Default: tactical_clean (clean, readable, non-slop)
        s.preset = (preset_name == "custom") ? "custom" : "tactical_clean";
    }
    return s;
}

inline GeaiArtStyle to_c_art_style(const StyleProfile& s) noexcept {
    GeaiArtStyle out{};
    out.pixel_art = s.pixel_art ? 1u : 0u;
    out.bg_r = clamp01(s.bg.r);
    out.bg_g = clamp01(s.bg.g);
    out.bg_b = clamp01(s.bg.b);
    out.primary_r = clamp01(s.primary.r);
    out.primary_g = clamp01(s.primary.g);
    out.primary_b = clamp01(s.primary.b);
    out.secondary_r = clamp01(s.secondary.r);
    out.secondary_g = clamp01(s.secondary.g);
    out.secondary_b = clamp01(s.secondary.b);
    out.accent_r = clamp01(s.accent.r);
    out.accent_g = clamp01(s.accent.g);
    out.accent_b = clamp01(s.accent.b);
    out.danger_r = clamp01(s.danger.r);
    out.danger_g = clamp01(s.danger.g);
    out.danger_b = clamp01(s.danger.b);
    out.ambient = clamp01(s.ambient);
    out.bloom_intensity = clamp_range(s.bloom_intensity, 0.0f, 2.5f);
    out.exposure = clamp_range(s.exposure, 0.2f, 3.0f);
    out.vignette = clamp_range(s.vignette, 0.0f, 1.0f);
    out.screen_shake_scale = clamp_range(s.screen_shake_scale, 0.0f, 3.0f);
    out.hitstop_ms = clamp_range(s.hitstop_ms, 0.0f, 250.0f);
    out.particle_density = clamp_range(s.particle_density, 0.0f, 3.0f);
    out.camera_smoothing = clamp_range(s.camera_smoothing, 0.5f, 30.0f);
    return out;
}

namespace detail {

inline bool read_color3(const json::Value* obj, std::string_view key, Color3& dst) {
    if (!obj || !obj->is_object()) return false;
    const json::Value* arr = obj->find(key);
    if (!arr || !arr->is_array() || arr->size() != 3u) return false;
    const json::Value& c0 = (*arr)[0u];
    const json::Value& c1 = (*arr)[1u];
    const json::Value& c2 = (*arr)[2u];
    if (!c0.is_number() || !c1.is_number() || !c2.is_number()) return false;
    dst.r = clamp01(static_cast<f32>(c0.as_number()));
    dst.g = clamp01(static_cast<f32>(c1.as_number()));
    dst.b = clamp01(static_cast<f32>(c2.as_number()));
    return true;
}

inline void read_f32(const json::Value* obj, std::string_view key, f32& dst, f32 lo, f32 hi) {
    if (!obj || !obj->is_object()) return;
    if (const json::Value* v = obj->find(key); v && v->is_number()) {
        dst = clamp_range(static_cast<f32>(v->as_number()), lo, hi);
    }
}

inline void read_bool(const json::Value* obj, std::string_view key, bool& dst) {
    if (!obj || !obj->is_object()) return;
    if (const json::Value* v = obj->find(key); v && v->is_bool()) {
        dst = v->as_bool();
    }
}

inline std::string fmt_f32(f32 v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", static_cast<double>(std::isfinite(v) ? v : 0.0f));
    return std::string(buf);
}

inline std::string fmt_color3(const Color3& c) {
    return "[" + fmt_f32(c.r) + ", " + fmt_f32(c.g) + ", " + fmt_f32(c.b) + "]";
}

inline std::string escape_json_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch >= 0x20u) out.push_back(static_cast<char>(ch));
                break;
        }
    }
    return out;
}

}  // namespace detail

inline bool parse_style_json(std::string_view text, StyleProfile& out, std::string& out_error) {
    json::Value root;
    json::ParseError jerr{};
    if (!json::parse(text, root, jerr)) {
        out_error = "Invalid style JSON at line " + std::to_string(jerr.line) + ": " + jerr.message;
        return false;
    }
    if (!root.is_object()) {
        out_error = "Style JSON root must be an object";
        return false;
    }

    // Start from declared preset (if any) so partial overrides stay coherent.
    std::string preset_name = "tactical_clean";
    if (const json::Value* pv = root.find("preset"); pv && pv->is_string()) {
        preset_name = pv->as_string();
        if (!is_valid_preset(preset_name)) {
            out_error = "Unknown style preset: " + preset_name +
                        " (valid: tactical_clean, pixel_art, noir, cozy_pastel, retro_crt, cyberpunk, custom)";
            return false;
        }
    }
    out = make_preset(preset_name);

    if (const json::Value* ad = root.find("art_direction"); ad && ad->is_string()) {
        out.art_direction = ad->as_string();
    }
    detail::read_bool(&root, "pixel_art", out.pixel_art);

    if (const json::Value* pal = root.find("palette"); pal && pal->is_object()) {
        detail::read_color3(pal, "bg", out.bg);
        detail::read_color3(pal, "primary", out.primary);
        detail::read_color3(pal, "secondary", out.secondary);
        detail::read_color3(pal, "accent", out.accent);
        detail::read_color3(pal, "danger", out.danger);
    }

    if (const json::Value* post = root.find("post_process"); post && post->is_object()) {
        detail::read_f32(post, "ambient", out.ambient, 0.0f, 1.0f);
        detail::read_bool(post, "enable_bloom", out.enable_bloom);
        detail::read_f32(post, "bloom_threshold", out.bloom_threshold, 0.1f, 4.0f);
        detail::read_f32(post, "bloom_intensity", out.bloom_intensity, 0.0f, 2.5f);
        detail::read_f32(post, "exposure", out.exposure, 0.2f, 3.0f);
        detail::read_f32(post, "vignette", out.vignette, 0.0f, 1.0f);
        detail::read_bool(post, "fog_enabled", out.fog_enabled);
        detail::read_f32(post, "fog_start", out.fog_start, 0.5f, 200.0f);
        detail::read_f32(post, "fog_end", out.fog_end, 1.0f, 500.0f);
    }

    if (const json::Value* feel = root.find("game_feel"); feel && feel->is_object()) {
        detail::read_f32(feel, "screen_shake_scale", out.screen_shake_scale, 0.0f, 3.0f);
        detail::read_f32(feel, "hitstop_ms", out.hitstop_ms, 0.0f, 250.0f);
        detail::read_f32(feel, "particle_density", out.particle_density, 0.0f, 3.0f);
        detail::read_f32(feel, "camera_smoothing", out.camera_smoothing, 0.5f, 30.0f);
    }

    if (const json::Value* qa = root.find("quality_gate"); qa && qa->is_object()) {
        if (const json::Value* v = qa->find("min_unique_colors"); v && v->is_number()) {
            out.qa.min_unique_colors = static_cast<u32>(std::clamp(v->as_number(), 1.0, 4096.0));
        }
        detail::read_f32(qa, "max_dominant_color_ratio", out.qa.max_dominant_color_ratio, 0.10f, 1.0f);
        detail::read_f32(qa, "min_luminance_stddev", out.qa.min_luminance_stddev, 0.0f, 128.0f);
        detail::read_f32(qa, "min_edge_density", out.qa.min_edge_density, 0.0f, 1.0f);
        detail::read_f32(qa, "min_motion_pct", out.qa.min_motion_pct, 0.0f, 100.0f);
        detail::read_bool(qa, "require_textures", out.qa.require_textures);
    }

    return true;
}

inline std::string serialize_style_json(const StyleProfile& s) {
    std::ostringstream os;
    os << "{\n"
       << "  \"schema\": \"geai.style/1\",\n"
       << "  \"preset\": \"" << detail::escape_json_str(s.preset) << "\",\n"
       << "  \"art_direction\": \"" << detail::escape_json_str(s.art_direction) << "\",\n"
       << "  \"pixel_art\": " << (s.pixel_art ? "true" : "false") << ",\n"
       << "  \"palette\": {\n"
       << "    \"bg\": " << detail::fmt_color3(s.bg) << ",\n"
       << "    \"primary\": " << detail::fmt_color3(s.primary) << ",\n"
       << "    \"secondary\": " << detail::fmt_color3(s.secondary) << ",\n"
       << "    \"accent\": " << detail::fmt_color3(s.accent) << ",\n"
       << "    \"danger\": " << detail::fmt_color3(s.danger) << "\n"
       << "  },\n"
       << "  \"post_process\": {\n"
       << "    \"ambient\": " << detail::fmt_f32(s.ambient) << ",\n"
       << "    \"enable_bloom\": " << (s.enable_bloom ? "true" : "false") << ",\n"
       << "    \"bloom_threshold\": " << detail::fmt_f32(s.bloom_threshold) << ",\n"
       << "    \"bloom_intensity\": " << detail::fmt_f32(s.bloom_intensity) << ",\n"
       << "    \"exposure\": " << detail::fmt_f32(s.exposure) << ",\n"
       << "    \"vignette\": " << detail::fmt_f32(s.vignette) << ",\n"
       << "    \"fog_enabled\": " << (s.fog_enabled ? "true" : "false") << ",\n"
       << "    \"fog_start\": " << detail::fmt_f32(s.fog_start) << ",\n"
       << "    \"fog_end\": " << detail::fmt_f32(s.fog_end) << "\n"
       << "  },\n"
       << "  \"game_feel\": {\n"
       << "    \"screen_shake_scale\": " << detail::fmt_f32(s.screen_shake_scale) << ",\n"
       << "    \"hitstop_ms\": " << detail::fmt_f32(s.hitstop_ms) << ",\n"
       << "    \"particle_density\": " << detail::fmt_f32(s.particle_density) << ",\n"
       << "    \"camera_smoothing\": " << detail::fmt_f32(s.camera_smoothing) << "\n"
       << "  },\n"
       << "  \"quality_gate\": {\n"
       << "    \"min_unique_colors\": " << s.qa.min_unique_colors << ",\n"
       << "    \"max_dominant_color_ratio\": " << detail::fmt_f32(s.qa.max_dominant_color_ratio) << ",\n"
       << "    \"min_luminance_stddev\": " << detail::fmt_f32(s.qa.min_luminance_stddev) << ",\n"
       << "    \"min_edge_density\": " << detail::fmt_f32(s.qa.min_edge_density) << ",\n"
       << "    \"min_motion_pct\": " << detail::fmt_f32(s.qa.min_motion_pct) << ",\n"
       << "    \"require_textures\": " << (s.qa.require_textures ? "true" : "false") << "\n"
       << "  }\n"
       << "}\n";
    return os.str();
}

}  // namespace geai::style
