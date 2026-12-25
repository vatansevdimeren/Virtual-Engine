#pragma once

#include "geai/json.hpp"
#include "geai/style.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace geai::art {

// ============================================================================
// Zero-Dependency 4x Supersampled (SSAA) HD Vector / SDF Art Rasterizer
//
// Produces smooth, crisp, anti-aliased high-resolution RGBA8 sprites and
// textures (128x128 - 512x512) so AI agents never have to emit blocky ASCII
// pixel grids unless the user explicitly asks for pixel_art.
// ============================================================================

struct RgbaF {
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
};

inline RgbaF from_c3(const style::Color3& c, f32 a = 1.0f) noexcept {
    return {c.r, c.g, c.b, a};
}

inline RgbaF shade_rgb(const RgbaF& c, f32 factor) noexcept {
    return {std::clamp(c.r * factor, 0.0f, 1.0f),
            std::clamp(c.g * factor, 0.0f, 1.0f),
            std::clamp(c.b * factor, 0.0f, 1.0f),
            c.a};
}

inline RgbaF mix_rgba(const RgbaF& a, const RgbaF& b, f32 t) noexcept {
    const f32 u = std::clamp(t, 0.0f, 1.0f);
    return {a.r + (b.r - a.r) * u,
            a.g + (b.g - a.g) * u,
            a.b + (b.b - a.b) * u,
            a.a + (b.a - a.a) * u};
}

inline f32 smoothstep_f(f32 e0, f32 e1, f32 x) noexcept {
    const f32 span = e1 - e0;
    if (std::fabs(span) < 1e-6f) return (x >= e1) ? 1.0f : 0.0f;
    const f32 t = std::clamp((x - e0) / span, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Signed Distance Functions in normalized [0..1] canvas coordinates
inline f32 sd_circle(f32 px, f32 py, f32 cx, f32 cy, f32 r) noexcept {
    const f32 dx = px - cx;
    const f32 dy = py - cy;
    return std::sqrt(dx * dx + dy * dy) - r;
}

inline f32 sd_ellipse(f32 px, f32 py, f32 cx, f32 cy, f32 rx, f32 ry) noexcept {
    const f32 arx = std::max(rx, 1e-4f);
    const f32 ary = std::max(ry, 1e-4f);
    const f32 nx = (px - cx) / arx;
    const f32 ny = (py - cy) / ary;
    const f32 d = std::sqrt(nx * nx + ny * ny);
    const f32 scale = std::min(arx, ary);
    return (d - 1.0f) * scale;
}

inline f32 sd_rounded_box(f32 px, f32 py, f32 cx, f32 cy, f32 hw, f32 hh, f32 radius) noexcept {
    const f32 r = std::clamp(radius, 0.0f, std::min(hw, hh));
    const f32 qx = std::fabs(px - cx) - (hw - r);
    const f32 qy = std::fabs(py - cy) - (hh - r);
    const f32 out_x = std::max(qx, 0.0f);
    const f32 out_y = std::max(qy, 0.0f);
    return std::sqrt(out_x * out_x + out_y * out_y) + std::min(std::max(qx, qy), 0.0f) - r;
}

inline f32 sd_capsule(f32 px, f32 py, f32 ax, f32 ay, f32 bx, f32 by, f32 r) noexcept {
    const f32 pax = px - ax;
    const f32 pay = py - ay;
    const f32 bax = bx - ax;
    const f32 bay = by - ay;
    const f32 denom = bax * bax + bay * bay;
    const f32 h = (denom > 1e-8f) ? std::clamp((pax * bax + pay * bay) / denom, 0.0f, 1.0f) : 0.0f;
    const f32 dx = pax - bax * h;
    const f32 dy = pay - bay * h;
    return std::sqrt(dx * dx + dy * dy) - r;
}

inline f32 sd_regular_polygon(f32 px, f32 py, f32 cx, f32 cy, f32 r, u32 sides, f32 rot) noexcept {
    const u32 n = std::max(3u, sides);
    const f32 dx = px - cx;
    const f32 dy = py - cy;
    const f32 ang = std::atan2(dy, dx) - rot;
    const f32 sector = 6.283185307f / static_cast<f32>(n);
    const f32 local = std::fmod(ang + 6.283185307f * 4.0f, sector) - sector * 0.5f;
    const f32 dist = std::sqrt(dx * dx + dy * dy);
    return dist * std::cos(local) - r * std::cos(sector * 0.5f);
}

class VectorCanvas {
public:
    VectorCanvas(u32 width, u32 height)
        : w_(std::clamp(width, 16u, 1024u))
        , h_(std::clamp(height, 16u, 1024u))
        , buf_(static_cast<usize>(w_) * static_cast<usize>(h_) * 4u, 0.0f) {}

    u32 width() const noexcept { return w_; }
    u32 height() const noexcept { return h_; }

    void clear(const RgbaF& c = {0.0f, 0.0f, 0.0f, 0.0f}) noexcept {
        for (usize i = 0u; i < static_cast<usize>(w_) * static_cast<usize>(h_); ++i) {
            buf_[i * 4u + 0u] = c.r;
            buf_[i * 4u + 1u] = c.g;
            buf_[i * 4u + 2u] = c.b;
            buf_[i * 4u + 3u] = c.a;
        }
    }

    // Blends a generic SDF shape with 2x2 supersampled anti-aliasing, vertical gradient shading,
    // soft drop shadow, and crisp outline stroke.
    template <typename SdfFn>
    void draw_sdf(SdfFn&& sdf,
                  const RgbaF& fill_top,
                  const RgbaF& fill_bot,
                  f32 stroke_width = 0.0f,
                  const RgbaF& stroke_color = {0.05f, 0.06f, 0.09f, 1.0f},
                  f32 soft_shadow = 0.0f) {
        const f32 inv_w = 1.0f / static_cast<f32>(w_);
        const f32 inv_h = 1.0f / static_cast<f32>(h_);
        const f32 aa = 1.15f * std::max(inv_w, inv_h);

        // 2x2 rotated-grid subpixel offsets (4x SSAA per pixel)
        static constexpr f32 kOff[4][2] = {
            {0.25f, 0.35f},
            {0.75f, 0.25f},
            {0.35f, 0.75f},
            {0.75f, 0.65f},
        };

        for (u32 y = 0u; y < h_; ++y) {
            for (u32 x = 0u; x < w_; ++x) {
                f32 acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, acc_a = 0.0f;

                for (int s = 0; s < 4; ++s) {
                    const f32 u = (static_cast<f32>(x) + kOff[s][0]) * inv_w;
                    const f32 v = (static_cast<f32>(y) + kOff[s][1]) * inv_h;
                    const f32 d = sdf(u, v);

                    RgbaF sample{0.0f, 0.0f, 0.0f, 0.0f};
                    if (soft_shadow > 0.0f && d > 0.0f && d < soft_shadow) {
                        const f32 sh = (1.0f - smoothstep_f(0.0f, soft_shadow, d)) * 0.38f;
                        sample = {0.02f, 0.02f, 0.04f, sh};
                    }

                    const f32 fill_cov = 1.0f - smoothstep_f(-aa, aa, d);
                    if (fill_cov > 0.001f) {
                        const RgbaF grad = mix_rgba(fill_top, fill_bot, v);
                        const RgbaF fg{grad.r, grad.g, grad.b, grad.a * fill_cov};
                        sample = over(fg, sample);
                    }

                    if (stroke_width > 0.0f) {
                        const f32 half_st = stroke_width * 0.5f;
                        const f32 st_d = std::fabs(d) - half_st;
                        const f32 st_cov = 1.0f - smoothstep_f(-aa, aa, st_d);
                        if (st_cov > 0.001f) {
                            const RgbaF st{stroke_color.r, stroke_color.g, stroke_color.b, stroke_color.a * st_cov};
                            sample = over(st, sample);
                        }
                    }

                    acc_r += sample.r * sample.a;
                    acc_g += sample.g * sample.a;
                    acc_b += sample.b * sample.a;
                    acc_a += sample.a;
                }

                const f32 out_a = acc_a * 0.25f;
                if (out_a > 0.001f) {
                    const RgbaF src{acc_r / acc_a, acc_g / acc_a, acc_b / acc_a, out_a};
                    const usize idx = (static_cast<usize>(y) * w_ + x) * 4u;
                    const RgbaF dst{buf_[idx], buf_[idx + 1u], buf_[idx + 2u], buf_[idx + 3u]};
                    const RgbaF res = over(src, dst);
                    buf_[idx + 0u] = res.r;
                    buf_[idx + 1u] = res.g;
                    buf_[idx + 2u] = res.b;
                    buf_[idx + 3u] = res.a;
                }
            }
        }
    }

    void to_rgba8(std::vector<u8>& out) const {
        const usize n = static_cast<usize>(w_) * static_cast<usize>(h_);
        out.resize(n * 4u);
        for (usize i = 0u; i < n * 4u; ++i) {
            const f32 v = std::clamp(buf_[i], 0.0f, 1.0f);
            out[i] = static_cast<u8>(std::lround(v * 255.0f));
        }
    }

private:
    static RgbaF over(const RgbaF& src, const RgbaF& dst) noexcept {
        const f32 oa = src.a + dst.a * (1.0f - src.a);
        if (oa <= 1e-6f) return {0.0f, 0.0f, 0.0f, 0.0f};
        return {
            (src.r * src.a + dst.r * dst.a * (1.0f - src.a)) / oa,
            (src.g * src.a + dst.g * dst.a * (1.0f - src.a)) / oa,
            (src.b * src.a + dst.b * dst.a * (1.0f - src.a)) / oa,
            oa,
        };
    }

    u32 w_ = 0u;
    u32 h_ = 0u;
    std::vector<f32> buf_;
};

// ============================================================================
// Declarative Vector Art JSON Rasterizer (AI Agents Author Smooth HD Art!)
// Format: { "bg": [r,g,b,a], "shapes": [ { "type": "circle|ellipse|rounded_rect|capsule|polygon", ... } ] }
// ============================================================================

inline RgbaF parse_rgba_field(const json::Value* obj, std::string_view key, const RgbaF& fallback) {
    if (!obj || !obj->is_object()) return fallback;
    const json::Value* arr = obj->find(key);
    if (!arr || !arr->is_array() || arr->size() < 3u) return fallback;
    RgbaF c = fallback;
    c.r = std::clamp(static_cast<f32>((*arr)[0u].as_number(c.r)), 0.0f, 1.0f);
    c.g = std::clamp(static_cast<f32>((*arr)[1u].as_number(c.g)), 0.0f, 1.0f);
    c.b = std::clamp(static_cast<f32>((*arr)[2u].as_number(c.b)), 0.0f, 1.0f);
    if (arr->size() >= 4u) {
        c.a = std::clamp(static_cast<f32>((*arr)[3u].as_number(c.a)), 0.0f, 1.0f);
    }
    return c;
}

inline f32 parse_num_field(const json::Value* obj, std::string_view key, f32 fallback) {
    if (!obj || !obj->is_object()) return fallback;
    if (const json::Value* v = obj->find(key); v && v->is_number()) {
        return static_cast<f32>(v->as_number(fallback));
    }
    return fallback;
}

inline bool rasterize_vector_json(std::string_view json_text,
                                  u32 size,
                                  u32& out_w,
                                  u32& out_h,
                                  std::vector<u8>& out_rgba,
                                  std::string& out_error) {
    json::Value root;
    json::ParseError jerr{};
    if (!json::parse(json_text, root, jerr) || !root.is_object()) {
        out_error = "Invalid vector art JSON: " + jerr.message;
        return false;
    }

    const u32 s = std::clamp(size, 32u, 1024u);
    VectorCanvas canvas(s, s);
    canvas.clear(parse_rgba_field(&root, "bg", {0.0f, 0.0f, 0.0f, 0.0f}));

    const json::Value* shapes = root.find("shapes");
    if (!shapes || !shapes->is_array()) {
        out_error = "Vector art JSON must contain a 'shapes' array";
        return false;
    }

    for (usize i = 0u; i < shapes->size(); ++i) {
        const json::Value& sh = (*shapes)[i];
        if (!sh.is_object()) continue;
        const std::string_view type = sh.string_at("type");
        const RgbaF fill = parse_rgba_field(&sh, "fill", {0.8f, 0.8f, 0.85f, 1.0f});
        const RgbaF fill_bot = parse_rgba_field(&sh, "fill_bottom", shade_rgb(fill, 0.72f));
        const RgbaF stroke_c = parse_rgba_field(&sh, "stroke", {0.05f, 0.06f, 0.09f, 1.0f});
        const f32 stroke_w = std::clamp(parse_num_field(&sh, "stroke_width", 0.0f), 0.0f, 0.25f);
        const f32 shadow = std::clamp(parse_num_field(&sh, "shadow", 0.0f), 0.0f, 0.25f);

        if (type == "circle") {
            const f32 cx = parse_num_field(&sh, "cx", 0.5f);
            const f32 cy = parse_num_field(&sh, "cy", 0.5f);
            const f32 r = parse_num_field(&sh, "r", 0.25f);
            canvas.draw_sdf([=](f32 u, f32 v) { return sd_circle(u, v, cx, cy, r); },
                            fill, fill_bot, stroke_w, stroke_c, shadow);
        } else if (type == "ellipse") {
            const f32 cx = parse_num_field(&sh, "cx", 0.5f);
            const f32 cy = parse_num_field(&sh, "cy", 0.5f);
            const f32 rx = parse_num_field(&sh, "rx", 0.25f);
            const f32 ry = parse_num_field(&sh, "ry", 0.18f);
            canvas.draw_sdf([=](f32 u, f32 v) { return sd_ellipse(u, v, cx, cy, rx, ry); },
                            fill, fill_bot, stroke_w, stroke_c, shadow);
        } else if (type == "rounded_rect") {
            const f32 cx = parse_num_field(&sh, "cx", 0.5f);
            const f32 cy = parse_num_field(&sh, "cy", 0.5f);
            const f32 hw = parse_num_field(&sh, "hw", 0.25f);
            const f32 hh = parse_num_field(&sh, "hh", 0.25f);
            const f32 r = parse_num_field(&sh, "r", 0.05f);
            canvas.draw_sdf([=](f32 u, f32 v) { return sd_rounded_box(u, v, cx, cy, hw, hh, r); },
                            fill, fill_bot, stroke_w, stroke_c, shadow);
        } else if (type == "capsule") {
            const f32 ax = parse_num_field(&sh, "ax", 0.35f);
            const f32 ay = parse_num_field(&sh, "ay", 0.5f);
            const f32 bx = parse_num_field(&sh, "bx", 0.65f);
            const f32 by = parse_num_field(&sh, "by", 0.5f);
            const f32 r = parse_num_field(&sh, "r", 0.08f);
            canvas.draw_sdf([=](f32 u, f32 v) { return sd_capsule(u, v, ax, ay, bx, by, r); },
                            fill, fill_bot, stroke_w, stroke_c, shadow);
        } else if (type == "polygon") {
            const f32 cx = parse_num_field(&sh, "cx", 0.5f);
            const f32 cy = parse_num_field(&sh, "cy", 0.5f);
            const f32 r = parse_num_field(&sh, "r", 0.25f);
            const u32 sides = static_cast<u32>(std::clamp(parse_num_field(&sh, "sides", 6.0f), 3.0f, 16.0f));
            const f32 rot = parse_num_field(&sh, "rot", 0.0f);
            canvas.draw_sdf([=](f32 u, f32 v) { return sd_regular_polygon(u, v, cx, cy, r, sides, rot); },
                            fill, fill_bot, stroke_w, stroke_c, shadow);
        }
    }

    out_w = s;
    out_h = s;
    canvas.to_rgba8(out_rgba);
    return true;
}

// ============================================================================
// Built-in Smooth HD Vector Art Presets (Anti-Pixelated, 4x SSAA)
// ============================================================================

inline bool is_valid_hd_kind(std::string_view kind) noexcept {
    return kind == "hd_hero" || kind == "hd_enemy" || kind == "hd_orb" ||
           kind == "hd_tile" || kind == "hd_crate";
}

inline bool generate_hd_vector_rgba8(std::string_view kind,
                                     u32 size,
                                     const style::StyleProfile& st,
                                     u32& out_w,
                                     u32& out_h,
                                     std::vector<u8>& out_rgba) {
    if (!is_valid_hd_kind(kind)) return false;
    const u32 s = std::clamp(size, 64u, 1024u);
    VectorCanvas c(s, s);
    c.clear({0.0f, 0.0f, 0.0f, 0.0f});

    const RgbaF prim = from_c3(st.primary);
    const RgbaF sec = from_c3(st.secondary);
    const RgbaF acc = from_c3(st.accent);
    const RgbaF dng = from_c3(st.danger);
    const RgbaF bg = from_c3(st.bg);
    const RgbaF ink{0.04f, 0.05f, 0.08f, 1.0f};

    if (kind == "hd_hero") {
        // Sleek armored vanguard character: smooth cape, torso, pauldrons, visor helmet, specular sheen
        c.draw_sdf([](f32 u, f32 v) { return sd_ellipse(u, v, 0.50f, 0.88f, 0.24f, 0.06f); },
                   {0.0f, 0.0f, 0.0f, 0.45f}, {0.0f, 0.0f, 0.0f, 0.45f});
        c.draw_sdf([](f32 u, f32 v) { return sd_rounded_box(u, v, 0.50f, 0.62f, 0.22f, 0.22f, 0.08f); },
                   shade_rgb(prim, 0.72f), shade_rgb(prim, 0.38f), 0.024f, ink, 0.03f);
        // Pauldrons
        c.draw_sdf([](f32 u, f32 v) { return sd_circle(u, v, 0.28f, 0.50f, 0.10f); },
                   sec, shade_rgb(sec, 0.62f), 0.022f, ink);
        c.draw_sdf([](f32 u, f32 v) { return sd_circle(u, v, 0.72f, 0.50f, 0.10f); },
                   sec, shade_rgb(sec, 0.62f), 0.022f, ink);
        // Chest core
        c.draw_sdf([](f32 u, f32 v) { return sd_regular_polygon(u, v, 0.50f, 0.56f, 0.08f, 6u, 0.52f); },
                   acc, shade_rgb(acc, 0.68f), 0.016f, ink);
        // Helmet
        c.draw_sdf([](f32 u, f32 v) { return sd_circle(u, v, 0.50f, 0.30f, 0.19f); },
                   mix_rgba(prim, {1.0f, 1.0f, 1.0f, 1.0f}, 0.28f), shade_rgb(prim, 0.60f), 0.026f, ink, 0.025f);
        // Glowing visor
        c.draw_sdf([](f32 u, f32 v) { return sd_capsule(u, v, 0.40f, 0.31f, 0.60f, 0.31f, 0.045f); },
                   mix_rgba(acc, {1.0f, 1.0f, 1.0f, 1.0f}, 0.40f), acc, 0.014f, ink);
        // Specular helmet highlight
        c.draw_sdf([](f32 u, f32 v) { return sd_ellipse(u, v, 0.43f, 0.20f, 0.06f, 0.03f); },
                   {1.0f, 1.0f, 1.0f, 0.65f}, {1.0f, 1.0f, 1.0f, 0.15f});
    } else if (kind == "hd_enemy") {
        // Armored sentinel drone with crystalline outer shell & glowing core
        c.draw_sdf([](f32 u, f32 v) { return sd_regular_polygon(u, v, 0.50f, 0.50f, 0.36f, 8u, 0.39f); },
                   shade_rgb(dng, 0.85f), shade_rgb(dng, 0.40f), 0.028f, ink, 0.04f);
        c.draw_sdf([](f32 u, f32 v) { return sd_regular_polygon(u, v, 0.50f, 0.50f, 0.24f, 6u, 0.0f); },
                   shade_rgb(bg, 1.5f), bg, 0.020f, ink);
        c.draw_sdf([](f32 u, f32 v) { return sd_circle(u, v, 0.50f, 0.50f, 0.12f); },
                   mix_rgba(acc, {1.0f, 1.0f, 1.0f, 1.0f}, 0.45f), dng, 0.014f, ink);
        c.draw_sdf([](f32 u, f32 v) { return sd_circle(u, v, 0.46f, 0.45f, 0.038f); },
                   {1.0f, 1.0f, 1.0f, 0.85f}, {1.0f, 1.0f, 1.0f, 0.35f});
    } else if (kind == "hd_orb") {
        c.draw_sdf([](f32 u, f32 v) { return sd_circle(u, v, 0.50f, 0.50f, 0.38f); },
                   mix_rgba(prim, {1.0f, 1.0f, 1.0f, 1.0f}, 0.35f), shade_rgb(prim, 0.45f), 0.024f, ink, 0.05f);
        c.draw_sdf([](f32 u, f32 v) { return sd_ellipse(u, v, 0.38f, 0.34f, 0.11f, 0.06f); },
                   {1.0f, 1.0f, 1.0f, 0.78f}, {1.0f, 1.0f, 1.0f, 0.10f});
    } else if (kind == "hd_crate") {
        c.draw_sdf([](f32 u, f32 v) { return sd_rounded_box(u, v, 0.50f, 0.50f, 0.42f, 0.42f, 0.06f); },
                   mix_rgba(bg, acc, 0.42f), mix_rgba(bg, acc, 0.22f), 0.026f, ink, 0.03f);
        c.draw_sdf([](f32 u, f32 v) { return sd_rounded_box(u, v, 0.50f, 0.50f, 0.30f, 0.30f, 0.04f); },
                   mix_rgba(bg, acc, 0.55f), mix_rgba(bg, acc, 0.30f), 0.018f, ink);
        c.draw_sdf([](f32 u, f32 v) { return sd_capsule(u, v, 0.24f, 0.24f, 0.76f, 0.76f, 0.035f); },
                   sec, shade_rgb(sec, 0.65f), 0.014f, ink);
    } else {
        // hd_tile: smooth beveled architectural floor panel
        c.clear(mix_rgba(bg, sec, 0.10f));
        c.draw_sdf([](f32 u, f32 v) { return sd_rounded_box(u, v, 0.50f, 0.50f, 0.45f, 0.45f, 0.05f); },
                   mix_rgba(bg, sec, 0.24f), mix_rgba(bg, sec, 0.14f), 0.018f, shade_rgb(bg, 0.55f));
        c.draw_sdf([](f32 u, f32 v) { return sd_rounded_box(u, v, 0.50f, 0.50f, 0.34f, 0.34f, 0.03f); },
                   mix_rgba(bg, prim, 0.14f), mix_rgba(bg, sec, 0.10f), 0.010f, mix_rgba(bg, prim, 0.35f));
    }

    out_w = s;
    out_h = s;
    c.to_rgba8(out_rgba);
    return true;
}

}  // namespace geai::art
