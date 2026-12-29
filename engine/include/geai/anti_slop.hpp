#pragma once

#include "geai/image.hpp"
#include "geai/procgen.hpp"
#include "geai/sprite_atlas.hpp"
#include "geai/style.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace geai::qa {

// ============================================================================
// Deterministic Anti-Slop Visual QA Auditor (Zero External Dependencies)
// ============================================================================

struct VisualAuditReport {
    u32 width = 0u;
    u32 height = 0u;
    u32 frames = 1u;
    u32 unique_color_buckets = 0u;
    f32 dominant_color_ratio = 1.0f;
    f32 luminance_mean = 0.0f;
    f32 luminance_stddev = 0.0f;
    f32 edge_density = 0.0f;
    f32 inter_frame_motion_pct = 0.0f;
    u32 quality_score = 0u;  // 0..100
    bool pass = false;
    std::vector<std::string> slop_flags;
};

inline VisualAuditReport audit_rgba8_strip(const u8* rgba,
                                           u32 width,
                                           u32 height,
                                           u32 frames,
                                           const style::QualityGate& gate) {
    VisualAuditReport rep{};
    rep.width = width;
    rep.height = height;
    rep.frames = std::max(1u, frames);

    if (!rgba || width == 0u || height == 0u) {
        rep.slop_flags.emplace_back("EMPTY_IMAGE");
        rep.quality_score = 0u;
        rep.pass = false;
        return rep;
    }

    const usize total_pixels = static_cast<usize>(width) * static_cast<usize>(height);

    // 1. 4-bit-per-channel quantized color histogram (4096 buckets) + luminance stats
    std::array<u32, 4096> hist{};
    double lum_sum = 0.0;
    double lum_sq_sum = 0.0;

    for (usize i = 0u; i < total_pixels; ++i) {
        const u8 r = rgba[i * 4u + 0u];
        const u8 g = rgba[i * 4u + 1u];
        const u8 b = rgba[i * 4u + 2u];
        const u32 bucket = (static_cast<u32>(r >> 4) << 8) |
                           (static_cast<u32>(g >> 4) << 4) |
                           static_cast<u32>(b >> 4);
        ++hist[bucket];

        const double lum = 0.2126 * static_cast<double>(r) +
                           0.7152 * static_cast<double>(g) +
                           0.0722 * static_cast<double>(b);
        lum_sum += lum;
        lum_sq_sum += lum * lum;
    }

    u32 unique_buckets = 0u;
    u32 max_bucket = 0u;
    for (u32 count : hist) {
        if (count > 0u) {
            ++unique_buckets;
            if (count > max_bucket) {
                max_bucket = count;
            }
        }
    }

    const double mean = lum_sum / static_cast<double>(total_pixels);
    const double variance = std::max(0.0, (lum_sq_sum / static_cast<double>(total_pixels)) - mean * mean);
    const double stddev = std::sqrt(variance);

    rep.unique_color_buckets = unique_buckets;
    rep.dominant_color_ratio = static_cast<f32>(static_cast<double>(max_bucket) / static_cast<double>(total_pixels));
    rep.luminance_mean = static_cast<f32>(mean);
    rep.luminance_stddev = static_cast<f32>(stddev);

    // 2. Gradient / Edge density (Sobel-like 4-neighbor luminance gradient)
    u64 strong_edges = 0u;
    u64 interior_pixels = 0u;
    if (width >= 3u && height >= 3u) {
        auto lum_at = [&](u32 x, u32 y) noexcept -> f32 {
            const usize idx = (static_cast<usize>(y) * width + x) * 4u;
            return 0.2126f * static_cast<f32>(rgba[idx]) +
                   0.7152f * static_cast<f32>(rgba[idx + 1u]) +
                   0.0722f * static_cast<f32>(rgba[idx + 2u]);
        };
        for (u32 y = 1u; y + 1u < height; ++y) {
            for (u32 x = 1u; x + 1u < width; ++x) {
                const f32 gx = std::fabs(lum_at(x + 1u, y) - lum_at(x - 1u, y));
                const f32 gy = std::fabs(lum_at(x, y + 1u) - lum_at(x, y - 1u));
                if ((gx + gy) >= 24.0f) {
                    ++strong_edges;
                }
                ++interior_pixels;
            }
        }
    }
    rep.edge_density = (interior_pixels > 0u)
                           ? static_cast<f32>(static_cast<double>(strong_edges) / static_cast<double>(interior_pixels))
                           : 0.0f;

    // 3. Inter-frame motion percentage for multi-frame contact strips
    // Supports both packed strips (divider=0) and KeyframeStrip divider bars (e.g. 2px separator).
    if (rep.frames > 1u && width >= rep.frames) {
        u32 divider = 0u;
        u32 fw = 0u;
        const u32 gaps = rep.frames - 1u;
        auto has_keyframe_divider = [&](u32 d, u32 frame_w) noexcept -> bool {
            if (d == 0u || frame_w == 0u) {
                return false;
            }
            const u32 st = frame_w + d;
            for (u32 g = 0u; g < gaps; ++g) {
                const u32 gx0 = (g + 1u) * frame_w + g * d;
                for (u32 dx = 0u; dx < d; ++dx) {
                    const u32 col = gx0 + dx;
                    if (col >= width || col >= (g + 1u) * st) {
                        return false;
                    }
                    for (u32 y = 0u; y < height; ++y) {
                        const usize idx = (static_cast<usize>(y) * width + col) * 4u;
                        if (rgba[idx + 0u] != 16u || rgba[idx + 1u] != 18u || rgba[idx + 2u] != 24u) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        if (width > 2u * gaps && ((width - 2u * gaps) % rep.frames) == 0u &&
            has_keyframe_divider(2u, (width - 2u * gaps) / rep.frames)) {
            divider = 2u;
            fw = (width - 2u * gaps) / rep.frames;
        } else {
            const u32 candidate_dividers[] = {0u, 2u, 1u, 4u};
            for (u32 d : candidate_dividers) {
                if (width > d * gaps && ((width - d * gaps) % rep.frames) == 0u) {
                    divider = d;
                    fw = (width - d * gaps) / rep.frames;
                    break;
                }
            }
        }
        if (fw == 0u) {
            fw = width / rep.frames;
            divider = (width - fw * rep.frames) / gaps;
        }
        const u32 stride = fw + divider;
        u64 changed_pixels = 0u;
        u64 compared_pixels = 0u;
        for (u32 f = 1u; f < rep.frames; ++f) {
            const u32 x_prev = (f - 1u) * stride;
            const u32 x_curr = f * stride;
            if (x_curr + fw > width) break;
            for (u32 y = 0u; y < height; ++y) {
                for (u32 x = 0u; x < fw; ++x) {
                    const usize i0 = (static_cast<usize>(y) * width + (x_prev + x)) * 4u;
                    const usize i1 = (static_cast<usize>(y) * width + (x_curr + x)) * 4u;
                    const int dr = std::abs(static_cast<int>(rgba[i1 + 0u]) - static_cast<int>(rgba[i0 + 0u]));
                    const int dg = std::abs(static_cast<int>(rgba[i1 + 1u]) - static_cast<int>(rgba[i0 + 1u]));
                    const int db = std::abs(static_cast<int>(rgba[i1 + 2u]) - static_cast<int>(rgba[i0 + 2u]));
                    if (dr + dg + db >= 18) {
                        ++changed_pixels;
                    }
                    ++compared_pixels;
                }
            }
        }
        rep.inter_frame_motion_pct = (compared_pixels > 0u)
                                         ? static_cast<f32>(100.0 * static_cast<double>(changed_pixels) /
                                                            static_cast<double>(compared_pixels))
                                         : 0.0f;
    }

    // 4. Evaluate anti-slop quality gates
    int score = 100;
    if (rep.luminance_mean < 2.5f && rep.luminance_stddev < 2.5f) {
        rep.slop_flags.emplace_back("BLACK_SCREEN");
        score -= 70;
    }
    if (rep.unique_color_buckets < gate.min_unique_colors) {
        rep.slop_flags.emplace_back("LOW_COLOR_VARIETY");
        score -= 22;
    }
    if (rep.dominant_color_ratio > gate.max_dominant_color_ratio) {
        rep.slop_flags.emplace_back("MONOCHROME_SLOP");
        score -= 25;
    }
    if (rep.luminance_stddev < gate.min_luminance_stddev) {
        rep.slop_flags.emplace_back("LOW_CONTRAST");
        score -= 20;
    }
    if (rep.edge_density < gate.min_edge_density) {
        rep.slop_flags.emplace_back("LOW_DETAIL_PRIMITIVES");
        score -= 20;
    }
    if (rep.frames > 1u && rep.inter_frame_motion_pct < gate.min_motion_pct) {
        rep.slop_flags.emplace_back("FROZEN_FRAMES");
        score -= 25;
    }

    rep.quality_score = static_cast<u32>(std::clamp(score, 0, 100));
    rep.pass = rep.slop_flags.empty();
    return rep;
}

}  // namespace geai::qa

namespace geai::assets {

// ============================================================================
// Deterministic Procedural Texture & Pixel-Art Sprite Sheet Generator
// ============================================================================

inline u8 f32_to_u8(f32 v) noexcept {
    const f32 c = std::clamp(std::isfinite(v) ? v : 0.0f, 0.0f, 1.0f);
    return static_cast<u8>(std::lround(c * 255.0f));
}

inline style::Color3 lerp_c3(const style::Color3& a, const style::Color3& b, f32 t) noexcept {
    const f32 u = std::clamp(t, 0.0f, 1.0f);
    return {a.r + (b.r - a.r) * u, a.g + (b.g - a.g) * u, a.b + (b.b - a.b) * u};
}

inline style::Color3 scale_c3(const style::Color3& c, f32 k) noexcept {
    return {std::clamp(c.r * k, 0.0f, 1.0f),
            std::clamp(c.g * k, 0.0f, 1.0f),
            std::clamp(c.b * k, 0.0f, 1.0f)};
}

inline bool is_valid_asset_kind(std::string_view kind) noexcept {
    return kind == "brick" ||
           kind == "metal" ||
           kind == "wood" ||
           kind == "grass" ||
           kind == "water" ||
           kind == "grid" ||
           kind == "hero_sheet" ||
           kind == "enemy_sheet";
}

// Generates a deterministic RGBA8 texture or 4-frame sprite sheet driven by the user's StyleProfile.
inline bool generate_procedural_rgba8(std::string_view kind,
                                      u32 size,
                                      u32 seed,
                                      const style::StyleProfile& style_profile,
                                      u32& out_w,
                                      u32& out_h,
                                      std::vector<u8>& out_rgba) {
    if (!is_valid_asset_kind(kind)) {
        return false;
    }
    const u32 s = std::clamp(size, 16u, 512u);

    auto write_px = [&](u32 x, u32 y, u32 w, const style::Color3& c, u8 alpha = 255u) noexcept {
        const usize idx = (static_cast<usize>(y) * w + x) * 4u;
        out_rgba[idx + 0u] = f32_to_u8(c.r);
        out_rgba[idx + 1u] = f32_to_u8(c.g);
        out_rgba[idx + 2u] = f32_to_u8(c.b);
        out_rgba[idx + 3u] = alpha;
    };

    if (kind == "hero_sheet" || kind == "enemy_sheet") {
        // 4-frame animated 16x16 pixel-art sprite sheet scaled cleanly to (4*s x s)
        const bool is_hero = (kind == "hero_sheet");
        const style::Color3 main_c = is_hero ? style_profile.primary : style_profile.danger;
        const style::Color3 trim_c = is_hero ? style_profile.secondary : style_profile.accent;
        const style::Color3 dark_c = scale_c3(main_c, 0.35f);
        const style::Color3 hi_c = lerp_c3(main_c, {1.0f, 1.0f, 1.0f}, 0.45f);
        const style::Color3 eye_c = is_hero ? style_profile.accent : style_profile.secondary;

        static constexpr const char* kHeroFrames[4][16] = {
            {
                "......DDDD......",
                ".....DHHHHd.....",
                "....DMMMMMMd....",
                "....DMEEEMMd....",
                "....DMMMMMMd....",
                ".....DTTTTd.....",
                "...DDMMMMMMdd...",
                "..DMMTMMMMTMMd..",
                "..DMMTMMMMTMMd..",
                "...DDMMMMMMdd...",
                ".....DMMMMd.....",
                "....DMMddMMd....",
                "....DMM..MMd....",
                "....DTT..TTd....",
                "....DDD..DDd....",
                "................"
            },
            {
                "................",
                "......DDDD......",
                ".....DHHHHd.....",
                "....DMMMMMMd....",
                "....DMEEEMMd....",
                "....DMMMMMMd....",
                "...DDTTTTTTdd...",
                "..DMMTMMMMTMMd..",
                "...DDMMMMMMdd...",
                ".....DMMMMd.....",
                "....DMMddMMd....",
                "...DMM....MMd...",
                "...DTT....TTd...",
                "...DDD....DDd...",
                "................",
                "................"
            },
            {
                "......DDDD......",
                ".....DHHHHd.....",
                "....DMMMMMMd....",
                "....DMEEEMMd....",
                "....DMMMMMMd....",
                ".....DTTTTd.....",
                "...DDMMMMMMdd...",
                "..DMMTMMMMTMMd..",
                "..DMMTMMMMTMMd..",
                "...DDMMMMMMdd...",
                ".....DMMMMd.....",
                ".....DMMdMMd....",
                ".....DMM.MMd....",
                ".....DTT.TTd....",
                ".....DDD.DDd....",
                "................"
            },
            {
                "......DDDD......",
                ".....DHHHHd.....",
                "....DMMMMMMd....",
                "....DMEEEMMd....",
                "....DMMMMMMd....",
                "....DDTTTTdd....",
                "..DMMTMMMMTMMd..",
                "..DMMTMMMMTMMd..",
                "...DDMMMMMMdd...",
                ".....DMMMMd.....",
                "....DMM..MMd....",
                "...DMM....MMd...",
                "...DTT....TTd...",
                "...DDD....DDd...",
                "................",
                "................"
            }
        };

        static constexpr const char* kEnemyFrames[4][16] = {
            {
                "....DD....DD....",
                "...DTTD..DTTd...",
                "...DMMMMMMMMd...",
                "..DMMHHHHHHMMd..",
                "..DMMMEEEMMMMd..",
                "..DMMMMMMMMMMd..",
                ".DDMMTTTTTTMMdd.",
                ".DMMMMMMMMMMMMd.",
                "..DDMMMMMMMMdd..",
                "...DMMdDDdMMd...",
                "..DMMd....dMMd..",
                "..DTTd....dTTd..",
                "...DD......DD...",
                "................",
                "................",
                "................"
            },
            {
                "................",
                "...DDD....DDD...",
                "..DTTD....DTTd..",
                "..DMMMMMMMMMMd..",
                ".DMMHHHHHHHHMMd.",
                ".DMMMEE..EEMMMd.",
                ".DMMMMMMMMMMMMd.",
                "..DMMTTTTTTMMd..",
                "..DDMMMMMMMMdd..",
                "...DMMdDDdMMd...",
                "....DMM..MMd....",
                "....DTT..TTd....",
                "....DDD..DDd....",
                "................",
                "................",
                "................"
            },
            {
                "....DD....DD....",
                "...DTTD..DTTd...",
                "...DMMMMMMMMd...",
                "..DMMHHHHHHMMd..",
                "..DMMEE..EEMMd..",
                "..DMMMMMMMMMMd..",
                ".DDMMTTTTTTMMdd.",
                ".DMMMMMMMMMMMMd.",
                "..DDMMMMMMMMdd..",
                "...DMMdDDdMMd...",
                "..DMMd....dMMd..",
                ".DTTd......dTTd.",
                "..DD........DD..",
                "................",
                "................",
                "................"
            },
            {
                ".....DD..DD.....",
                "....DTTDDTTd....",
                "...DMMMMMMMMd...",
                "..DMMHHHHHHMMd..",
                "..DMMMEEEMMMMd..",
                "..DMMMMMMMMMMd..",
                "..DMMTTTTTTMMd..",
                "...DDMMMMMMdd...",
                "...DMMdDDdMMd...",
                "..DMMd....dMMd..",
                "..DTTd....dTTd..",
                "...DD......DD...",
                "................",
                "................",
                "................",
                "................"
            }
        };

        out_w = s * 4u;
        out_h = s;
        out_rgba.assign(static_cast<usize>(out_w) * static_cast<usize>(out_h) * 4u, 0u);

        for (u32 f = 0u; f < 4u; ++f) {
            const char* const* rows = is_hero ? kHeroFrames[f] : kEnemyFrames[f];
            for (u32 y = 0u; y < s; ++y) {
                const u32 sy = (y * 16u) / s;
                for (u32 x = 0u; x < s; ++x) {
                    const u32 sx = (x * 16u) / s;
                    const char ch = rows[sy][sx];
                    if (ch == '.') continue;
                    style::Color3 c = main_c;
                    if (ch == 'D' || ch == 'd') c = dark_c;
                    else if (ch == 'H') c = hi_c;
                    else if (ch == 'T') c = trim_c;
                    else if (ch == 'E') c = eye_c;
                    write_px(f * s + x, y, out_w, c, 255u);
                }
            }
        }
        return true;
    }

    out_w = s;
    out_h = s;
    out_rgba.assign(static_cast<usize>(out_w) * static_cast<usize>(out_h) * 4u, 255u);

    const f32 inv_s = 1.0f / static_cast<f32>(s);
    for (u32 y = 0u; y < s; ++y) {
        for (u32 x = 0u; x < s; ++x) {
            const f32 u = static_cast<f32>(x) * inv_s;
            const f32 v = static_cast<f32>(y) * inv_s;
            const f32 n1 = procgen::fbm_2d(u * 8.0f, v * 8.0f, seed, 3u);
            const f32 n2 = procgen::value_noise_2d(u * 24.0f, v * 24.0f, seed ^ 0x9E3779B9u);

            style::Color3 c{};
            if (kind == "brick") {
                const u32 rows = 4u;
                const u32 cols = 2u;
                const f32 fy = v * static_cast<f32>(rows);
                const u32 row = static_cast<u32>(fy);
                const f32 fx = std::fmod(u * static_cast<f32>(cols) + ((row & 1u) ? 0.5f : 0.0f), static_cast<f32>(cols));
                const f32 ly = fy - std::floor(fy);
                const f32 lx = fx - std::floor(fx);
                const bool mortar = (ly < 0.10f || lx < 0.06f);
                const style::Color3 stone_a = lerp_c3(style_profile.bg, style_profile.secondary, 0.32f);
                const style::Color3 stone_b = lerp_c3(style_profile.bg, style_profile.primary, 0.24f);
                const style::Color3 mortar_c = scale_c3(style_profile.bg, 0.70f);
                if (mortar) {
                    c = scale_c3(mortar_c, 0.85f + 0.30f * n2);
                } else {
                    const f32 bevel = (ly < 0.22f || lx < 0.14f) ? 1.16f : ((ly > 0.88f) ? 0.78f : 1.0f);
                    c = scale_c3(lerp_c3(stone_a, stone_b, n1), bevel * (0.88f + 0.24f * n2));
                }
            } else if (kind == "metal") {
                const f32 brush = procgen::fbm_2d(u * 4.0f, v * 28.0f, seed, 3u);
                const bool seam = (x == 0u || y == 0u || x == s / 2u || y == s / 2u);
                const bool rivet = ((x == 3u || x == s - 4u) && (y == 3u || y == s - 4u));
                const style::Color3 base = lerp_c3(style_profile.bg, style_profile.secondary, 0.45f);
                c = scale_c3(base, 0.78f + 0.38f * brush);
                if (seam) c = scale_c3(c, 0.55f);
                if (rivet) c = lerp_c3(c, style_profile.accent, 0.65f);
            } else if (kind == "wood") {
                const f32 ring = std::sin((u * 14.0f + n1 * 2.8f) * 3.14159265f) * 0.5f + 0.5f;
                const style::Color3 dark_w = lerp_c3(style_profile.bg, style_profile.accent, 0.28f);
                const style::Color3 light_w = lerp_c3(style_profile.bg, style_profile.accent, 0.55f);
                c = lerp_c3(dark_w, light_w, ring * 0.75f + n2 * 0.25f);
                if (y == 0u || y == s / 2u) c = scale_c3(c, 0.60f);
            } else if (kind == "grass") {
                const style::Color3 g_dark = lerp_c3(style_profile.bg, style_profile.primary, 0.38f);
                const style::Color3 g_hi = lerp_c3(style_profile.primary, style_profile.accent, 0.22f);
                const f32 blade = procgen::value_noise_2d(u * 20.0f, v * 10.0f, seed + 17u);
                c = lerp_c3(g_dark, g_hi, n1 * 0.65f + blade * 0.35f);
            } else if (kind == "water") {
                const f32 wave = std::sin((u * 6.0f + v * 3.0f + n1 * 1.8f) * 6.2831853f) * 0.5f + 0.5f;
                const style::Color3 deep = lerp_c3(style_profile.bg, style_profile.primary, 0.35f);
                const style::Color3 foam = lerp_c3(style_profile.primary, style_profile.secondary, 0.65f);
                c = lerp_c3(deep, foam, wave * 0.55f + n2 * 0.20f);
            } else {
                // "grid" — clean tactical floor tile with subtle noise & accent corner
                const bool border = (x == 0u || y == 0u || x + 1u == s || y + 1u == s);
                const bool sub = (x == s / 2u || y == s / 2u);
                const style::Color3 floor_c = lerp_c3(style_profile.bg, style_profile.secondary, 0.14f);
                c = scale_c3(floor_c, 0.90f + 0.20f * n1);
                if (sub) c = lerp_c3(c, style_profile.primary, 0.22f);
                if (border) c = lerp_c3(c, style_profile.primary, 0.45f);
            }

            write_px(x, y, out_w, c, 255u);
        }
    }
    return true;
}

}  // namespace geai::assets
