#pragma once

#include "../bastion_cove_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bastion_cove {

namespace cove_models_detail {

// ============================================================================
// Math & Color Helpers (Strict /W4 /WX /permissive- /fp:precise, NOMINMAX-safe)
// ============================================================================

inline float minf(float a, float b) noexcept { return (a < b) ? a : b; }
inline float maxf(float a, float b) noexcept { return (a > b) ? a : b; }
inline float satf(float v) noexcept { return minf(maxf(v, 0.0f), 1.0f); }
inline float smoothstepf(float e0, float e1, float x) noexcept {
    const float t = satf((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

struct Vec3 {
    float x, y, z;
};

struct Color4 {
    float r, g, b, a;
};

inline Vec3 v3_add(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 v3_sub(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 v3_scale(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 v3_lerp(Vec3 a, Vec3 b, float t) noexcept {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}
inline float v3_dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 v3_cross(Vec3 a, Vec3 b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
inline float v3_len(Vec3 a) noexcept { return std::sqrt(v3_dot(a, a)); }
inline Vec3 v3_norm(Vec3 a, Vec3 fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const float l = v3_len(a);
    return (l > 1e-6f) ? v3_scale(a, 1.0f / l) : fallback;
}
inline Vec3 v3_rot_x(Vec3 v, float rad) noexcept {
    const float c = std::cos(rad), s = std::sin(rad);
    return {v.x, v.y * c - v.z * s, v.y * s + v.z * c};
}
inline Vec3 v3_rot_y(Vec3 v, float rad) noexcept {
    const float c = std::cos(rad), s = std::sin(rad);
    return {v.x * c + v.z * s, v.y, -v.x * s + v.z * c};
}
inline Vec3 v3_rot_z(Vec3 v, float rad) noexcept {
    const float c = std::cos(rad), s = std::sin(rad);
    return {v.x * c - v.y * s, v.x * s + v.y * c, v.z};
}
inline Vec3 v3_rot_euler(Vec3 v, float rx, float ry, float rz) noexcept {
    return v3_rot_y(v3_rot_x(v3_rot_z(v, rz), rx), ry);
}
inline Color4 col_tint(Color4 c, float k) noexcept {
    return {satf(c.r * k), satf(c.g * k), satf(c.b * k), c.a};
}
inline Color4 col_lerp(Color4 a, Color4 b, float t) noexcept {
    return {
        a.r + (b.r - a.r) * t,
        a.g + (b.g - a.g) * t,
        a.b + (b.b - a.b) * t,
        a.a + (b.a - a.a) * t
    };
}
inline uint8_t to_u8(float v) noexcept {
    const float c = satf(v) * 255.0f + 0.5f;
    return static_cast<uint8_t>(minf(maxf(c, 0.0f), 255.0f));
}
inline uint32_t hash_u32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}
inline float hash_f01(int32_t x, int32_t y, uint32_t seed) noexcept {
    const uint32_t h = hash_u32(static_cast<uint32_t>(x) * 374761393u +
                                static_cast<uint32_t>(y) * 668265263u + seed * 1442695041u);
    return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}
inline float tile_noise(float u, float v, uint32_t period, uint32_t seed) noexcept {
    const float fx = u * static_cast<float>(period);
    const float fy = v * static_cast<float>(period);
    const int32_t x0 = static_cast<int32_t>(std::floor(fx));
    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float sx = tx * tx * (3.0f - 2.0f * tx);
    const float sy = ty * ty * (3.0f - 2.0f * ty);
    const int32_t p = static_cast<int32_t>(period);
    const int32_t wx0 = ((x0 % p) + p) % p;
    const int32_t wy0 = ((y0 % p) + p) % p;
    const int32_t wx1 = (wx0 + 1) % p;
    const int32_t wy1 = (wy0 + 1) % p;
    const float c00 = hash_f01(wx0, wy0, seed);
    const float c10 = hash_f01(wx1, wy0, seed);
    const float c01 = hash_f01(wx0, wy1, seed);
    const float c11 = hash_f01(wx1, wy1, seed);
    const float a = c00 + (c10 - c00) * sx;
    const float b = c01 + (c11 - c01) * sx;
    return a + (b - a) * sy;
}

// ============================================================================
// Procedural 2D Texture Canvas (RGBA8, row 0 = top v=0)
// ============================================================================

struct TexBuf {
    uint32_t w = 0u;
    uint32_t h = 0u;
    std::vector<uint8_t> rgba;

    TexBuf(uint32_t width, uint32_t height, uint8_t r = 0u, uint8_t g = 0u, uint8_t b = 0u, uint8_t a = 255u)
        : w(width), h(height), rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u) {
        for (uint32_t i = 0u; i < width * height; ++i) {
            rgba[i * 4u + 0u] = r;
            rgba[i * 4u + 1u] = g;
            rgba[i * 4u + 2u] = b;
            rgba[i * 4u + 3u] = a;
        }
    }

    void set(uint32_t x, uint32_t y, float r, float g, float b, float a = 1.0f) noexcept {
        if (x >= w || y >= h) return;
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
        rgba[idx + 0u] = to_u8(r);
        rgba[idx + 1u] = to_u8(g);
        rgba[idx + 2u] = to_u8(b);
        rgba[idx + 3u] = to_u8(a);
    }

    void blend(uint32_t x, uint32_t y, float r, float g, float b, float a) noexcept {
        if (x >= w || y >= h) return;
        const float sa = satf(a);
        if (sa <= 0.0f) return;
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
        const float dr = static_cast<float>(rgba[idx + 0u]) / 255.0f;
        const float dg = static_cast<float>(rgba[idx + 1u]) / 255.0f;
        const float db = static_cast<float>(rgba[idx + 2u]) / 255.0f;
        const float da = static_cast<float>(rgba[idx + 3u]) / 255.0f;
        const float oa = sa + da * (1.0f - sa);
        if (oa > 1e-5f) {
            rgba[idx + 0u] = to_u8((r * sa + dr * da * (1.0f - sa)) / oa);
            rgba[idx + 1u] = to_u8((g * sa + dg * da * (1.0f - sa)) / oa);
            rgba[idx + 2u] = to_u8((b * sa + db * da * (1.0f - sa)) / oa);
        }
        rgba[idx + 3u] = to_u8(oa);
    }

    void bleed_transparent_rgb(uint8_t br, uint8_t bg, uint8_t bb) noexcept {
        for (uint32_t i = 0u; i < w * h; ++i) {
            if (rgba[i * 4u + 3u] == 0u) {
                rgba[i * 4u + 0u] = br;
                rgba[i * 4u + 1u] = bg;
                rgba[i * 4u + 2u] = bb;
            }
        }
    }

    uint32_t upload(GeaiHostContext* ctx) const noexcept {
        if (!GEAI_HOST_HAS(ctx, create_texture_rgba8) || ctx->create_texture_rgba8 == nullptr) {
            return 0u;
        }
        return ctx->create_texture_rgba8(ctx->render_user, w, h, rgba.data(), 0u);
    }
};

inline float sd_segment(float px, float py, float ax, float ay, float bx, float by) noexcept {
    const float pax = px - ax, pay = py - ay;
    const float bax = bx - ax, bay = by - ay;
    const float denom = maxf(bax * bax + bay * bay, 1e-6f);
    const float h = satf((pax * bax + pay * bay) / denom);
    const float dx = pax - bax * h;
    const float dy = pay - bay * h;
    return std::sqrt(dx * dx + dy * dy);
}

inline float sd_round_box(float px, float py, float bx, float by, float r) noexcept {
    const float dx = std::fabs(px) - bx;
    const float dy = std::fabs(py) - by;
    const float ox = maxf(dx, 0.0f);
    const float oy = maxf(dy, 0.0f);
    return std::sqrt(ox * ox + oy * oy) + minf(maxf(dx, dy), 0.0f) - r;
}

inline float sd_circle(float px, float py, float cx, float cy, float r) noexcept {
    const float dx = px - cx, dy = py - cy;
    return std::sqrt(dx * dx + dy * dy) - r;
}

// ============================================================================
// Procedural Texture Builders (All 14 Textures)
// ============================================================================

inline uint32_t build_tex_sand(GeaiHostContext* ctx) {
    TexBuf tb(64u, 64u);
    for (uint32_t y = 0u; y < 64u; ++y) {
        const float v = static_cast<float>(y) / 64.0f;
        for (uint32_t x = 0u; x < 64u; ++x) {
            const float u = static_cast<float>(x) / 64.0f;
            const float n1 = tile_noise(u, v, 8u, 11u);
            const float n2 = tile_noise(u, v, 16u, 23u);
            const float ripple = std::sin((v * 5.0f + n1 * 0.65f) * 2.0f * kPi);
            const float shade = 0.89f + 0.07f * ripple + (n2 - 0.5f) * 0.08f;
            float r = 0.94f * shade;
            float g = 0.83f * shade;
            float b = 0.56f * shade;
            const float speck = hash_f01(static_cast<int32_t>(x), static_cast<int32_t>(y), 91u);
            if (speck > 0.975f) {
                r = 0.99f; g = 0.96f; b = 0.88f; // tiny sun-bleached shell glint
            } else if (speck < 0.03f) {
                r *= 0.84f; g *= 0.78f; b *= 0.70f; // coral grain
            }
            tb.set(x, y, r, g, b, 1.0f);
        }
    }
    return tb.upload(ctx);
}

inline uint32_t build_tex_cobble(GeaiHostContext* ctx) {
    TexBuf tb(64u, 64u);
    constexpr uint32_t kRows = 4u;
    constexpr uint32_t kCols = 4u;
    for (uint32_t y = 0u; y < 64u; ++y) {
        const float v = static_cast<float>(y) / 64.0f;
        const float rf = v * static_cast<float>(kRows);
        const uint32_t row = static_cast<uint32_t>(rf);
        const float rv = rf - static_cast<float>(row);
        const float offset = (row & 1u) ? 0.5f : 0.0f;
        for (uint32_t x = 0u; x < 64u; ++x) {
            const float u = static_cast<float>(x) / 64.0f;
            const float cf = u * static_cast<float>(kCols) + offset;
            const uint32_t col = static_cast<uint32_t>(cf) % kCols;
            const float cu = cf - std::floor(cf);
            const float edge = minf(minf(cu, 1.0f - cu), minf(rv, 1.0f - rv));
            const float n = tile_noise(u, v, 16u, 37u);
            const float stone_var = 0.86f + 0.16f * hash_f01(static_cast<int32_t>(col), static_cast<int32_t>(row), 103u);
            const float warp = (n - 0.5f) * 0.06f;
            if (edge + warp < 0.09f) {
                // Mortar with coastal moss flecks
                const float moss = tile_noise(u, v, 12u, 211u);
                if (moss > 0.62f) {
                    tb.set(x, y, 0.31f, 0.42f, 0.24f, 1.0f);
                } else {
                    tb.set(x, y, 0.42f, 0.40f, 0.35f, 1.0f);
                }
            } else {
                const float bevel = smoothstepf(0.08f, 0.18f, edge + warp);
                const float s = (0.76f + 0.24f * bevel) * stone_var + (n - 0.5f) * 0.09f;
                tb.set(x, y, 0.78f * s, 0.74f * s, 0.65f * s, 1.0f);
            }
        }
    }
    return tb.upload(ctx);
}

inline uint32_t build_tex_wood_plank(GeaiHostContext* ctx) {
    TexBuf tb(64u, 64u);
    constexpr uint32_t kPlanks = 4u;
    for (uint32_t y = 0u; y < 64u; ++y) {
        const float v = static_cast<float>(y) / 64.0f;
        const float pf = v * static_cast<float>(kPlanks);
        const uint32_t pi = static_cast<uint32_t>(pf);
        const float pv = pf - static_cast<float>(pi);
        const float seam_off = (pi & 1u) ? 0.48f : 0.12f;
        const float plank_tint = 0.88f + 0.18f * hash_f01(static_cast<int32_t>(pi), 3, 51u);
        for (uint32_t x = 0u; x < 64u; ++x) {
            const float u = static_cast<float>(x) / 64.0f;
            float su = u - seam_off;
            if (su < 0.0f) su += 1.0f;
            const float grain = std::sin((pv * 8.0f + tile_noise(u, v, 8u, 71u) * 1.4f) * 2.0f * kPi);
            const float bevel = minf(pv, 1.0f - pv);
            const float vseam = minf(su, 1.0f - su);
            float r = (0.68f + 0.05f * grain) * plank_tint;
            float g = (0.45f + 0.04f * grain) * plank_tint;
            float b = (0.24f + 0.02f * grain) * plank_tint;
            if (bevel < 0.07f || vseam < 0.025f) {
                r *= 0.42f; g *= 0.40f; b *= 0.38f;
            } else if (bevel < 0.13f) {
                r *= 0.80f; g *= 0.78f; b *= 0.76f;
            }
            // Iron nail heads near plank butt seam
            const float d1 = sd_circle(su, pv, 0.075f, 0.28f, 0.04f);
            const float d2 = sd_circle(su, pv, 0.075f, 0.72f, 0.04f);
            const float d3 = sd_circle(su, pv, 0.925f, 0.28f, 0.04f);
            const float d4 = sd_circle(su, pv, 0.925f, 0.72f, 0.04f);
            if (minf(minf(d1, d2), minf(d3, d4)) < 0.0f) {
                r = 0.20f; g = 0.20f; b = 0.23f;
            }
            tb.set(x, y, r, g, b, 1.0f);
        }
    }
    return tb.upload(ctx);
}

inline uint32_t build_tex_stone_wall(GeaiHostContext* ctx) {
    TexBuf tb(64u, 64u);
    constexpr uint32_t kRows = 4u;
    constexpr uint32_t kCols = 2u;
    for (uint32_t y = 0u; y < 64u; ++y) {
        const float v = static_cast<float>(y) / 64.0f;
        const float rf = v * static_cast<float>(kRows);
        const uint32_t row = static_cast<uint32_t>(rf);
        const float rv = rf - static_cast<float>(row);
        const float off = (row & 1u) ? 0.5f : 0.0f;
        for (uint32_t x = 0u; x < 64u; ++x) {
            const float u = static_cast<float>(x) / 64.0f;
            const float cf = u * static_cast<float>(kCols) + off;
            const uint32_t col = static_cast<uint32_t>(cf) % kCols;
            const float cu = cf - std::floor(cf);
            const float n = tile_noise(u, v, 16u, 149u);
            const float bvar = 0.90f + 0.14f * hash_f01(static_cast<int32_t>(col), static_cast<int32_t>(row), 193u);
            const float h_edge = minf(rv, 1.0f - rv);
            const float v_edge = minf(cu, 1.0f - cu);
            if (h_edge < 0.085f || v_edge < 0.045f) {
                tb.set(x, y, 0.49f, 0.45f, 0.37f, 1.0f);
            } else {
                const float bev = smoothstepf(0.085f, 0.17f, h_edge) * smoothstepf(0.045f, 0.10f, v_edge);
                const float top_hi = (rv < 0.25f) ? 1.06f : (rv > 0.78f ? 0.88f : 1.0f);
                const float s = (0.79f + 0.21f * bev) * bvar * top_hi + (n - 0.5f) * 0.07f;
                tb.set(x, y, 0.86f * s, 0.78f * s, 0.62f * s, 1.0f);
            }
        }
    }
    return tb.upload(ctx);
}

inline uint32_t build_tex_keg_wood(GeaiHostContext* ctx) {
    TexBuf tb(64u, 64u);
    constexpr uint32_t kStaves = 8u;
    for (uint32_t y = 0u; y < 64u; ++y) {
        const float v = static_cast<float>(y) / 64.0f;
        const bool is_hoop = (y >= 4u && y <= 9u) || (y >= 19u && y <= 22u) ||
                             (y >= 41u && y <= 44u) || (y >= 54u && y <= 59u);
        const bool is_danger = (y >= 26u && y <= 37u);
        for (uint32_t x = 0u; x < 64u; ++x) {
            const float u = static_cast<float>(x) / 64.0f;
            const float sf = u * static_cast<float>(kStaves);
            const uint32_t si = static_cast<uint32_t>(sf);
            const float su = sf - static_cast<float>(si);
            const float stave_var = 0.85f + 0.20f * hash_f01(static_cast<int32_t>(si), 0, 277u);
            const float grain = tile_noise(u, v, 16u, 313u);
            const float seam = minf(su, 1.0f - su);
            float r = 0.45f * stave_var + (grain - 0.5f) * 0.07f;
            float g = 0.27f * stave_var + (grain - 0.5f) * 0.04f;
            float b = 0.14f * stave_var + (grain - 0.5f) * 0.02f;
            if (is_danger) {
                r = 0.86f + (grain - 0.5f) * 0.08f;
                g = 0.14f + (grain - 0.5f) * 0.04f;
                b = 0.11f;
            }
            if (seam < 0.07f) {
                r *= 0.45f; g *= 0.45f; b *= 0.45f;
            }
            if (is_hoop) {
                const float hi = (y == 5u || y == 20u || y == 42u || y == 55u) ? 1.45f : 1.0f;
                r = 0.14f * hi; g = 0.14f * hi; b = 0.16f * hi;
                if (su > 0.40f && su < 0.60f && (y == 6u || y == 20u || y == 42u || y == 56u)) {
                    r = 0.36f; g = 0.36f; b = 0.39f; // rivet highlight
                }
            }
            tb.set(x, y, r, g, b, 1.0f);
        }
    }
    return tb.upload(ctx);
}

inline uint32_t build_tex_scorch_decal(GeaiHostContext* ctx) {
    TexBuf tb(64u, 64u, 18u, 14u, 12u, 0u);
    for (uint32_t y = 0u; y < 64u; ++y) {
        const float py = (static_cast<float>(y) + 0.5f) / 32.0f - 1.0f;
        for (uint32_t x = 0u; x < 64u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 32.0f - 1.0f;
            const float r = std::sqrt(px * px + py * py);
            const float ang = std::atan2(py, px);
            const float rays = 0.5f + 0.5f * std::sin(ang * 11.0f + std::sin(ang * 5.0f) * 1.4f);
            const float n = tile_noise((px + 1.0f) * 0.5f, (py + 1.0f) * 0.5f, 8u, 401u);
            const float edge = 0.72f + 0.22f * rays + (n - 0.5f) * 0.22f;
            const float a = satf(1.0f - smoothstepf(0.18f, edge, r));
            const float core = satf(1.0f - smoothstepf(0.0f, 0.38f, r));
            const float cr = 0.08f + 0.14f * (1.0f - core);
            const float cg = 0.06f + 0.09f * (1.0f - core);
            const float cb = 0.05f + 0.06f * (1.0f - core);
            tb.set(x, y, cr, cg, cb, a * 0.90f);
        }
    }
    tb.bleed_transparent_rgb(20u, 15u, 13u);
    return tb.upload(ctx);
}

inline uint32_t build_tex_particle_smoke(GeaiHostContext* ctx) {
    TexBuf tb(32u, 32u, 220u, 215u, 208u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        const float py = (static_cast<float>(y) + 0.5f) / 16.0f - 1.0f;
        for (uint32_t x = 0u; x < 32u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 16.0f - 1.0f;
            const float r = std::sqrt(px * px + py * py);
            const float n = tile_noise((px + 1.0f) * 0.5f, (py + 1.0f) * 0.5f, 6u, 509u);
            const float puff = 1.0f - smoothstepf(0.15f, 0.90f + (n - 0.5f) * 0.24f, r);
            const float shade = 0.78f + 0.22f * satf(-py * 0.6f + 0.5f);
            tb.set(x, y, shade, shade * 0.98f, shade * 0.95f, puff * puff * 0.92f);
        }
    }
    tb.bleed_transparent_rgb(210u, 205u, 198u);
    return tb.upload(ctx);
}

inline uint32_t build_tex_particle_spark(GeaiHostContext* ctx) {
    TexBuf tb(32u, 32u, 255u, 210u, 90u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        const float py = (static_cast<float>(y) + 0.5f) / 16.0f - 1.0f;
        for (uint32_t x = 0u; x < 32u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 16.0f - 1.0f;
            const float r = std::sqrt(px * px + py * py);
            const float core = std::exp(-r * r * 9.0f);
            const float h_ray = std::exp(-std::fabs(py) * 9.5f) * satf(1.0f - std::fabs(px));
            const float v_ray = std::exp(-std::fabs(px) * 9.5f) * satf(1.0f - std::fabs(py));
            const float d1 = std::exp(-std::fabs(px - py) * 11.0f) * satf(1.0f - r * 1.15f);
            const float d2 = std::exp(-std::fabs(px + py) * 11.0f) * satf(1.0f - r * 1.15f);
            const float a = satf(core * 1.25f + (h_ray + v_ray) * 0.65f + (d1 + d2) * 0.35f);
            const float cr = 1.0f;
            const float cg = satf(0.55f + 0.45f * core);
            const float cb = satf(0.15f + 0.85f * core);
            tb.set(x, y, cr, cg, cb, a);
        }
    }
    tb.bleed_transparent_rgb(255u, 190u, 60u);
    return tb.upload(ctx);
}

inline uint32_t build_tex_ui_heart(GeaiHostContext* ctx) {
    TexBuf tb(32u, 32u, 35u, 10u, 12u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        const float py = 1.0f - (static_cast<float>(y) + 0.5f) / 16.0f; // +1 top, -1 bottom
        for (uint32_t x = 0u; x < 32u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 16.0f - 1.0f;
            const float ax = std::fabs(px) * 1.08f;
            const float hy = (py + 0.08f) * 1.12f;
            // Smooth heart implicit SDF approximation
            const float t = hy - std::sqrt(maxf(ax, 0.0001f)) * 0.58f;
            const float d = std::sqrt(ax * ax + t * t) - 0.62f;
            const float outline = 1.0f - smoothstepf(0.06f, 0.14f, d);
            const float fill = 1.0f - smoothstepf(-0.04f, 0.03f, d);
            if (outline > 0.01f) {
                float r = 0.16f, g = 0.04f, b = 0.05f;
                if (fill > 0.01f) {
                    const float grad = satf(0.45f + py * 0.55f - px * 0.18f);
                    float fr = 0.80f + 0.20f * grad;
                    float fg = 0.08f + 0.14f * grad * grad;
                    float fb = 0.12f + 0.12f * grad;
                    const float shine = 1.0f - smoothstepf(0.04f, 0.22f, sd_circle(px, py, -0.30f, 0.28f, 0.08f));
                    fr = fr + (1.0f - fr) * shine * 0.85f;
                    fg = fg + (1.0f - fg) * shine * 0.85f;
                    fb = fb + (1.0f - fb) * shine * 0.85f;
                    r = r + (fr - r) * fill;
                    g = g + (fg - g) * fill;
                    b = b + (fb - b) * fill;
                }
                tb.set(x, y, r, g, b, outline);
            }
        }
    }
    tb.bleed_transparent_rgb(40u, 10u, 14u);
    return tb.upload(ctx);
}

inline uint32_t build_tex_ui_cannon(GeaiHostContext* ctx) {
    TexBuf tb(32u, 32u, 22u, 18u, 16u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        const float py = (static_cast<float>(y) + 0.5f) / 16.0f - 1.0f; // -1 top, +1 bottom
        for (uint32_t x = 0u; x < 32u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 16.0f - 1.0f;
            // Barrel tilted upward right
            const float db = sd_segment(px, py, -0.58f, 0.10f, 0.58f, -0.44f);
            const float t_b = satf(((px + 0.58f) * 1.16f + (py - 0.10f) * -0.54f) / (1.16f * 1.16f + 0.54f * 0.54f));
            const float b_rad = 0.25f - 0.08f * t_b + ((t_b > 0.86f) ? 0.06f : 0.0f);
            const float d_barrel = db - b_rad;
            const float d_knob = sd_circle(px, py, -0.68f, 0.16f, 0.11f);
            const float d_carr = sd_round_box(px + 0.20f, py - 0.25f, 0.36f, 0.16f, 0.06f);
            const float d_wheel = sd_circle(px, py, -0.10f, 0.44f, 0.33f);
            const float d_all = minf(minf(d_barrel, d_knob), minf(d_carr, d_wheel));
            const float out_a = 1.0f - smoothstepf(0.03f, 0.11f, d_all);
            if (out_a <= 0.01f) continue;

            float r = 0.10f, g = 0.08f, b = 0.07f;
            if (d_carr < 0.0f) {
                r = 0.56f; g = 0.33f; b = 0.15f;
            }
            if (d_barrel < 0.0f || d_knob < 0.0f) {
                const float hi = satf(0.55f - py * 0.7f);
                if (t_b > 0.84f || (t_b > 0.42f && t_b < 0.50f) || d_knob < 0.0f) {
                    r = 0.90f * (0.65f + 0.35f * hi);
                    g = 0.68f * (0.65f + 0.35f * hi);
                    b = 0.22f * (0.65f + 0.35f * hi);
                } else {
                    r = 0.24f + 0.24f * hi;
                    g = 0.26f + 0.24f * hi;
                    b = 0.30f + 0.24f * hi;
                }
            }
            if (d_wheel < 0.0f) {
                const float wr = std::sqrt((px + 0.10f) * (px + 0.10f) + (py - 0.44f) * (py - 0.44f));
                if (wr > 0.22f) {
                    r = 0.78f; g = 0.54f; b = 0.20f;
                } else if (wr < 0.10f) {
                    r = 0.92f; g = 0.72f; b = 0.28f;
                } else {
                    r = 0.40f; g = 0.23f; b = 0.11f;
                }
            }
            tb.set(x, y, r, g, b, out_a);
        }
    }
    tb.bleed_transparent_rgb(24u, 20u, 18u);
    return tb.upload(ctx);
}

inline uint32_t build_tex_ui_doubloon(GeaiHostContext* ctx) {
    TexBuf tb(32u, 32u, 48u, 30u, 8u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        const float py = (static_cast<float>(y) + 0.5f) / 16.0f - 1.0f;
        for (uint32_t x = 0u; x < 32u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 16.0f - 1.0f;
            const float r_dist = std::sqrt(px * px + py * py);
            const float out_a = 1.0f - smoothstepf(0.80f, 0.90f, r_dist);
            if (out_a <= 0.01f) continue;

            float r = 0.22f, g = 0.12f, b = 0.03f;
            if (r_dist < 0.76f) {
                const float rim = (r_dist > 0.60f) ? 1.12f : 0.96f;
                const float inner_groove = (r_dist > 0.56f && r_dist <= 0.60f) ? 0.68f : 1.0f;
                const float shine = satf(0.65f - (px + py) * 0.45f);
                const float glint = std::exp(-((px + py + 0.35f) * (px + py + 0.35f)) * 28.0f);
                r = (0.86f + 0.14f * shine) * rim * inner_groove;
                g = (0.62f + 0.22f * shine) * rim * inner_groove;
                b = (0.10f + 0.18f * shine) * rim * inner_groove;
                // Embossed 4-point nautical star in center
                const float s1 = maxf(std::fabs(px) * 1.4f + std::fabs(py) * 0.45f,
                                      std::fabs(py) * 1.4f + std::fabs(px) * 0.45f);
                if (s1 < 0.42f && r_dist < 0.52f) {
                    r = 1.0f; g = 0.90f; b = 0.42f;
                }
                r = satf(r + glint * 0.45f);
                g = satf(g + glint * 0.45f);
                b = satf(b + glint * 0.35f);
            }
            tb.set(x, y, r, g, b, out_a);
        }
    }
    tb.bleed_transparent_rgb(56u, 34u, 8u);
    return tb.upload(ctx);
}

inline uint32_t build_tex_ui_skull(GeaiHostContext* ctx) {
    TexBuf tb(32u, 32u, 22u, 18u, 18u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        const float py = (static_cast<float>(y) + 0.5f) / 16.0f - 1.0f; // -1 top, +1 bottom
        for (uint32_t x = 0u; x < 32u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 16.0f - 1.0f;
            const float d_cran = sd_circle(px, py + 0.14f, 0.0f, 0.0f, 0.62f);
            const float d_jaw = sd_round_box(px, py - 0.50f, 0.32f, 0.22f, 0.09f);
            const float d_all = minf(d_cran, d_jaw);
            const float out_a = 1.0f - smoothstepf(0.05f, 0.13f, d_all);
            if (out_a <= 0.01f) continue;

            float r = 0.10f, g = 0.08f, b = 0.09f;
            if (d_all < 0.0f) {
                const float shade = satf(0.84f - py * 0.18f - std::fabs(px) * 0.20f);
                r = 0.96f * shade;
                g = 0.93f * shade;
                b = 0.85f * shade;
                // Eye sockets
                const float e_l = sd_circle(px, py, -0.24f, -0.02f, 0.18f);
                const float e_r = sd_circle(px, py,  0.24f, -0.02f, 0.18f);
                if (minf(e_l, e_r) < 0.0f) {
                    r = 0.10f; g = 0.09f; b = 0.11f;
                }
                // Nose triangle cutout
                if (py > 0.15f && py < 0.36f && std::fabs(px) < (py - 0.13f) * 0.52f) {
                    r = 0.12f; g = 0.10f; b = 0.11f;
                }
                // Teeth vertical slits
                if (py > 0.49f && py < 0.70f &&
                    (std::fabs(px) < 0.03f || std::fabs(std::fabs(px) - 0.16f) < 0.028f)) {
                    r = 0.18f; g = 0.16f; b = 0.16f;
                }
            }
            tb.set(x, y, r, g, b, out_a);
        }
    }
    tb.bleed_transparent_rgb(24u, 20u, 20u);
    return tb.upload(ctx);
}

inline uint32_t build_tex_ui_lighthouse(GeaiHostContext* ctx) {
    TexBuf tb(32u, 32u, 20u, 20u, 24u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        const float py = (static_cast<float>(y) + 0.5f) / 16.0f - 1.0f; // -1 top, +1 bottom
        for (uint32_t x = 0u; x < 32u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 16.0f - 1.0f;
            const float t_h = satf((py + 0.42f) / 1.24f);
            const float half_w = 0.22f + 0.20f * t_h;
            const float d_tower = (py >= -0.42f && py <= 0.84f) ? (std::fabs(px) - half_w) : 1.0f;
            const float d_base = sd_round_box(px, py - 0.82f, 0.52f, 0.09f, 0.04f);
            const float d_gall = sd_round_box(px, py + 0.42f, 0.34f, 0.06f, 0.03f);
            const float d_lamp = sd_round_box(px, py + 0.58f, 0.20f, 0.13f, 0.03f);
            const float d_roof = (py >= -0.90f && py <= -0.68f) ? (std::fabs(px) - (0.04f + (py + 0.90f) * 1.15f)) : 1.0f;
            const float d_all = minf(minf(d_tower, d_base), minf(minf(d_gall, d_lamp), d_roof));
            const float out_a = 1.0f - smoothstepf(0.03f, 0.11f, d_all);
            if (out_a <= 0.01f) {
                // Soft golden glow around beacon
                const float gdist = std::sqrt(px * px + (py + 0.58f) * (py + 0.58f));
                const float glow = std::exp(-gdist * gdist * 9.0f) * 0.55f;
                if (glow > 0.04f) {
                    tb.set(x, y, 1.0f, 0.88f, 0.32f, glow);
                }
                continue;
            }
            float r = 0.10f, g = 0.10f, b = 0.12f;
            if (d_tower < 0.0f) {
                const int32_t band = static_cast<int32_t>((py + 0.42f) / 0.25f);
                const float shade = 1.05f - std::fabs(px / maxf(half_w, 0.1f)) * 0.28f;
                if ((band & 1) == 0) {
                    r = 0.94f * shade; g = 0.92f * shade; b = 0.86f * shade;
                } else {
                    r = 0.88f * shade; g = 0.20f * shade; b = 0.14f * shade;
                }
            }
            if (d_base < 0.0f) {
                r = 0.60f; g = 0.57f; b = 0.52f;
            }
            if (d_gall < 0.0f) {
                r = 0.22f; g = 0.22f; b = 0.26f;
            }
            if (d_lamp < 0.0f) {
                r = 1.0f; g = 0.92f; b = 0.40f;
            }
            if (d_roof < 0.0f) {
                r = 0.82f; g = 0.18f; b = 0.14f;
            }
            tb.set(x, y, r, g, b, out_a);
        }
    }
    tb.bleed_transparent_rgb(24u, 22u, 22u);
    return tb.upload(ctx);
}

inline uint32_t build_tex_ui_parchment(GeaiHostContext* ctx) {
    TexBuf tb(64u, 32u, 62u, 38u, 18u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        const float py = (static_cast<float>(y) + 0.5f) / 16.0f - 1.0f;
        for (uint32_t x = 0u; x < 64u; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) / 16.0f - 2.0f; // [-2..+2]
            const float d = sd_round_box(px, py, 1.72f, 0.72f, 0.22f);
            const float out_a = 1.0f - smoothstepf(-0.02f, 0.06f, d);
            if (out_a <= 0.01f) continue;

            const float n = tile_noise(static_cast<float>(x) / 64.0f, static_cast<float>(y) / 32.0f, 8u, 701u);
            float r = 0.22f, g = 0.12f, b = 0.06f;
            if (d < -0.05f && d >= -0.17f) {
                // Carved wooden frame rim
                const float grain = (n - 0.5f) * 0.10f;
                const float bev = 0.85f + 0.20f * satf(-py);
                r = (0.48f + grain) * bev;
                g = (0.29f + grain * 0.7f) * bev;
                b = (0.14f + grain * 0.4f) * bev;
                // Brass corner rivets
                const float rv = minf(
                    minf(sd_circle(px, py, -1.72f, -0.70f, 0.07f), sd_circle(px, py, 1.72f, -0.70f, 0.07f)),
                    minf(sd_circle(px, py, -1.72f,  0.70f, 0.07f), sd_circle(px, py, 1.72f,  0.70f, 0.07f)));
                if (rv < 0.0f) {
                    r = 0.94f; g = 0.76f; b = 0.24f;
                }
            } else if (d < -0.17f) {
                // Aged sunlit parchment face
                const float edge_burn = smoothstepf(-0.36f, -0.16f, d);
                const float pshade = (0.94f - 0.18f * edge_burn) + (n - 0.5f) * 0.06f;
                r = 0.94f * pshade;
                g = 0.84f * pshade;
                b = 0.61f * pshade;
            }
            tb.set(x, y, r, g, b, out_a);
        }
    }
    tb.bleed_transparent_rgb(56u, 34u, 16u);
    return tb.upload(ctx);
}

// ============================================================================
// Left-Handed CW Mesh Builders (Static & GPU-Skinned)
// ============================================================================

struct StaticMeshBuf {
    std::vector<float> pos;
    std::vector<float> norm;
    std::vector<float> uv;
    std::vector<float> col;
    std::vector<uint32_t> idx;

    uint32_t push_v(Vec3 p, Vec3 n, Color4 c, float u = 0.0f, float v = 0.0f) {
        const uint32_t id = static_cast<uint32_t>(pos.size() / 3u);
        pos.push_back(p.x); pos.push_back(p.y); pos.push_back(p.z);
        const Vec3 nn = v3_norm(n);
        norm.push_back(nn.x); norm.push_back(nn.y); norm.push_back(nn.z);
        uv.push_back(u); uv.push_back(v);
        col.push_back(satf(c.r)); col.push_back(satf(c.g));
        col.push_back(satf(c.b)); col.push_back(satf(c.a));
        return id;
    }

    // Guarantees D3D11 left-handed CW winding matching desired outward normal ref_n.
    void add_tri_oriented(uint32_t i0, uint32_t i1, uint32_t i2, Vec3 ref_n) {
        const Vec3 a = {pos[i0 * 3u], pos[i0 * 3u + 1u], pos[i0 * 3u + 2u]};
        const Vec3 b = {pos[i1 * 3u], pos[i1 * 3u + 1u], pos[i1 * 3u + 2u]};
        const Vec3 c = {pos[i2 * 3u], pos[i2 * 3u + 1u], pos[i2 * 3u + 2u]};
        const Vec3 fn = v3_cross(v3_sub(b, a), v3_sub(c, a));
        idx.push_back(i0);
        if (v3_dot(fn, ref_n) >= 0.0f) {
            idx.push_back(i1);
            idx.push_back(i2);
        } else {
            idx.push_back(i2);
            idx.push_back(i1);
        }
    }

    void add_quad_flat(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 ref_n, Color4 c,
                       float u0 = 0.0f, float v0 = 1.0f, float u1 = 1.0f, float v1 = 0.0f) {
        const Vec3 geo = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
        Vec3 n = (v3_len(geo) > 1e-6f) ? v3_norm(geo) : v3_norm(ref_n);
        if (v3_dot(n, ref_n) < 0.0f) n = v3_scale(n, -1.0f);
        const uint32_t a = push_v(p0, n, c, u0, v0);
        const uint32_t b = push_v(p1, n, c, u0, v1);
        const uint32_t d = push_v(p2, n, c, u1, v1);
        const uint32_t e = push_v(p3, n, c, u1, v0);
        add_tri_oriented(a, b, d, ref_n);
        add_tri_oriented(a, d, e, ref_n);
    }

    void add_quad_smooth(Vec3 p0, Vec3 n0, Color4 c0, float u0, float v0,
                         Vec3 p1, Vec3 n1, Color4 c1, float u1, float v1,
                         Vec3 p2, Vec3 n2, Color4 c2, float u2, float v2,
                         Vec3 p3, Vec3 n3, Color4 c3, float u3, float v3,
                         Vec3 ref_n) {
        const uint32_t a = push_v(p0, n0, c0, u0, v0);
        const uint32_t b = push_v(p1, n1, c1, u1, v1);
        const uint32_t d = push_v(p2, n2, c2, u2, v2);
        const uint32_t e = push_v(p3, n3, c3, u3, v3);
        add_tri_oriented(a, b, d, ref_n);
        add_tri_oriented(a, d, e, ref_n);
    }

    void add_quad_double(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 ref_n, Color4 front_c, Color4 back_c) {
        const Vec3 n = v3_norm(ref_n);
        add_quad_flat(p0, p1, p2, p3, n, front_c);
        add_quad_flat(p0, p3, p2, p1, v3_scale(n, -1.0f), back_c);
    }

    void add_box_xform(Vec3 center, Vec3 half_ext, Vec3 euler, Color4 c, float uv_scale = 1.0f) {
        const float hx = half_ext.x, hy = half_ext.y, hz = half_ext.z;
        const Vec3 corners[8] = {
            {-hx, -hy, -hz}, {-hx,  hy, -hz}, { hx,  hy, -hz}, { hx, -hy, -hz},
            {-hx, -hy,  hz}, {-hx,  hy,  hz}, { hx,  hy,  hz}, { hx, -hy,  hz}
        };
        Vec3 wc[8]{};
        for (uint32_t i = 0u; i < 8u; ++i) {
            wc[i] = v3_add(center, v3_rot_euler(corners[i], euler.x, euler.y, euler.z));
        }
        struct Face { uint32_t i0, i1, i2, i3; Vec3 n; float shade; float uw, vh; };
        const Face faces[6] = {
            {0u, 1u, 2u, 3u, { 0.0f,  0.0f, -1.0f}, 0.92f, hx * 2.0f, hy * 2.0f},
            {7u, 6u, 5u, 4u, { 0.0f,  0.0f,  1.0f}, 0.96f, hx * 2.0f, hy * 2.0f},
            {4u, 5u, 1u, 0u, {-1.0f,  0.0f,  0.0f}, 0.86f, hz * 2.0f, hy * 2.0f},
            {3u, 2u, 6u, 7u, { 1.0f,  0.0f,  0.0f}, 0.90f, hz * 2.0f, hy * 2.0f},
            {1u, 5u, 6u, 2u, { 0.0f,  1.0f,  0.0f}, 1.06f, hx * 2.0f, hz * 2.0f},
            {4u, 0u, 3u, 7u, { 0.0f, -1.0f,  0.0f}, 0.72f, hx * 2.0f, hz * 2.0f}
        };
        for (const Face& f : faces) {
            const Vec3 rn = v3_rot_euler(f.n, euler.x, euler.y, euler.z);
            add_quad_flat(wc[f.i0], wc[f.i1], wc[f.i2], wc[f.i3], rn, col_tint(c, f.shade),
                          0.0f, f.vh * uv_scale, f.uw * uv_scale, 0.0f);
        }
    }

    void add_box(Vec3 center, Vec3 half_ext, Vec3 euler, Color4 c, float uv_scale = 1.0f) {
        add_box_xform(center, half_ext, euler, c, uv_scale);
    }

    // Tapered frustum box (great for battered fortress walls, roofs, ship cabins)
    void add_frustum_box(Vec3 base_center, float bx, float bz, float tx, float tz, float h,
                         Vec3 euler, Color4 c_side, Color4 c_top, Color4 c_bot) {
        const Vec3 local[8] = {
            {-bx, 0.0f, -bz}, {-tx, h, -tz}, { tx, h, -tz}, { bx, 0.0f, -bz},
            {-bx, 0.0f,  bz}, {-tx, h,  tz}, { tx, h,  tz}, { bx, 0.0f,  bz}
        };
        Vec3 wc[8]{};
        for (uint32_t i = 0u; i < 8u; ++i) {
            wc[i] = v3_add(base_center, v3_rot_euler(local[i], euler.x, euler.y, euler.z));
        }
        const struct { uint32_t i0, i1, i2, i3; Vec3 rn; Color4 c; } faces[6] = {
            {0u, 1u, 2u, 3u, { 0.0f, 0.2f, -1.0f}, col_tint(c_side, 0.94f)},
            {7u, 6u, 5u, 4u, { 0.0f, 0.2f,  1.0f}, col_tint(c_side, 0.98f)},
            {4u, 5u, 1u, 0u, {-1.0f, 0.2f,  0.0f}, col_tint(c_side, 0.87f)},
            {3u, 2u, 6u, 7u, { 1.0f, 0.2f,  0.0f}, col_tint(c_side, 0.91f)},
            {1u, 5u, 6u, 2u, { 0.0f, 1.0f,  0.0f}, c_top},
            {4u, 0u, 3u, 7u, { 0.0f, -1.0f, 0.0f}, c_bot}
        };
        for (const auto& f : faces) {
            const Vec3 rn = v3_rot_euler(f.rn, euler.x, euler.y, euler.z);
            add_quad_flat(wc[f.i0], wc[f.i1], wc[f.i2], wc[f.i3], rn, f.c);
        }
    }

    // Tapered prism/cylinder along +Y starting at base_center (euler rotates around base_center)
    void add_prism_y(Vec3 base_center, float r_bot, float r_top, float h, uint32_t sides,
                     Vec3 euler, Color4 c_bot, Color4 c_top,
                     bool cap_bot = true, bool cap_top = true,
                     bool smooth = true, float phase_rad = 0.0f) {
        const float slope = (r_bot - r_top) / maxf(h, 1e-4f);
        for (uint32_t i = 0u; i < sides; ++i) {
            const float u0 = static_cast<float>(i) / static_cast<float>(sides);
            const float u1 = static_cast<float>(i + 1u) / static_cast<float>(sides);
            const float a0 = phase_rad + u0 * 2.0f * kPi;
            const float a1 = phase_rad + u1 * 2.0f * kPi;
            const float ca0 = std::cos(a0), sa0 = std::sin(a0);
            const float ca1 = std::cos(a1), sa1 = std::sin(a1);
            const Vec3 p0 = v3_add(base_center, v3_rot_euler({ca0 * r_bot, 0.0f, sa0 * r_bot}, euler.x, euler.y, euler.z));
            const Vec3 p1 = v3_add(base_center, v3_rot_euler({ca0 * r_top, h,    sa0 * r_top}, euler.x, euler.y, euler.z));
            const Vec3 p2 = v3_add(base_center, v3_rot_euler({ca1 * r_top, h,    sa1 * r_top}, euler.x, euler.y, euler.z));
            const Vec3 p3 = v3_add(base_center, v3_rot_euler({ca1 * r_bot, 0.0f, sa1 * r_bot}, euler.x, euler.y, euler.z));
            const float am = 0.5f * (a0 + a1);
            const Vec3 rn = v3_rot_euler(v3_norm({std::cos(am), slope, std::sin(am)}), euler.x, euler.y, euler.z);
            if (smooth) {
                const Vec3 n0 = v3_rot_euler(v3_norm({ca0, slope, sa0}), euler.x, euler.y, euler.z);
                const Vec3 n1 = v3_rot_euler(v3_norm({ca1, slope, sa1}), euler.x, euler.y, euler.z);
                add_quad_smooth(p0, n0, c_bot, u0, 1.0f,
                                p1, n0, c_top, u0, 0.0f,
                                p2, n1, c_top, u1, 0.0f,
                                p3, n1, c_bot, u1, 1.0f, rn);
            } else {
                add_quad_flat(p0, p1, p2, p3, rn, col_lerp(c_bot, c_top, 0.5f), u0, 1.0f, u1, 0.0f);
            }
            if (cap_top && r_top > 1e-4f) {
                const Vec3 tn = v3_rot_euler({0.0f, 1.0f, 0.0f}, euler.x, euler.y, euler.z);
                const Vec3 tc = v3_add(base_center, v3_rot_euler({0.0f, h, 0.0f}, euler.x, euler.y, euler.z));
                const uint32_t vc = push_v(tc, tn, c_top, 0.5f, 0.5f);
                const uint32_t va = push_v(p1, tn, c_top, 0.5f + 0.5f * ca0, 0.5f + 0.5f * sa0);
                const uint32_t vb = push_v(p2, tn, c_top, 0.5f + 0.5f * ca1, 0.5f + 0.5f * sa1);
                add_tri_oriented(vc, va, vb, tn);
            }
            if (cap_bot && r_bot > 1e-4f) {
                const Vec3 bn = v3_rot_euler({0.0f, -1.0f, 0.0f}, euler.x, euler.y, euler.z);
                const uint32_t vc = push_v(base_center, bn, c_bot, 0.5f, 0.5f);
                const uint32_t va = push_v(p3, bn, c_bot, 0.5f + 0.5f * ca1, 0.5f + 0.5f * sa1);
                const uint32_t vb = push_v(p0, bn, c_bot, 0.5f + 0.5f * ca0, 0.5f + 0.5f * sa0);
                add_tri_oriented(vc, va, vb, bn);
            }
        }
    }

    // Cylinder segment connecting arbitrary points a -> b
    void add_beam(Vec3 a, Vec3 b, float r0, float r1, uint32_t sides, Color4 c0, Color4 c1,
                  bool cap_a = true, bool cap_b = true) {
        const Vec3 dir = v3_sub(b, a);
        const float len = v3_len(dir);
        if (len < 1e-5f) return;
        const Vec3 ax = v3_scale(dir, 1.0f / len);
        const Vec3 ref = (std::fabs(ax.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
        const Vec3 u = v3_norm(v3_cross(ref, ax));
        const Vec3 v = v3_cross(ax, u);
        for (uint32_t i = 0u; i < sides; ++i) {
            const float a0 = (static_cast<float>(i) / static_cast<float>(sides)) * 2.0f * kPi;
            const float a1 = (static_cast<float>(i + 1u) / static_cast<float>(sides)) * 2.0f * kPi;
            const Vec3 d0 = v3_add(v3_scale(u, std::cos(a0)), v3_scale(v, std::sin(a0)));
            const Vec3 d1 = v3_add(v3_scale(u, std::cos(a1)), v3_scale(v, std::sin(a1)));
            const Vec3 p0 = v3_add(a, v3_scale(d0, r0));
            const Vec3 p1 = v3_add(b, v3_scale(d0, r1));
            const Vec3 p2 = v3_add(b, v3_scale(d1, r1));
            const Vec3 p3 = v3_add(a, v3_scale(d1, r0));
            const Vec3 rn = v3_norm(v3_add(d0, d1));
            add_quad_smooth(p0, d0, c0, 0.0f, 1.0f,
                            p1, d0, c1, 0.0f, 0.0f,
                            p2, d1, c1, 1.0f, 0.0f,
                            p3, d1, c0, 1.0f, 1.0f, rn);
            if (cap_b && r1 > 1e-4f) {
                const uint32_t vc = push_v(b, ax, c1);
                const uint32_t v1 = push_v(p1, ax, c1);
                const uint32_t v2 = push_v(p2, ax, c1);
                add_tri_oriented(vc, v1, v2, ax);
            }
            if (cap_a && r0 > 1e-4f) {
                const Vec3 na = v3_scale(ax, -1.0f);
                const uint32_t vc = push_v(a, na, c0);
                const uint32_t v1 = push_v(p3, na, c0);
                const uint32_t v2 = push_v(p0, na, c0);
                add_tri_oriented(vc, v1, v2, na);
            }
        }
    }

    // Ellipsoid puff/dome/knob (can flatten or dome via y_min/y_max phi range)
    void add_ellipsoid(Vec3 center, Vec3 rad, uint32_t rings, uint32_t sectors,
                       Color4 c_bot, Color4 c_top, bool smooth = true,
                       float phi_start = 0.0f, float phi_end = kPi) {
        for (uint32_t ri = 0u; ri < rings; ++ri) {
            const float t0 = static_cast<float>(ri) / static_cast<float>(rings);
            const float t1 = static_cast<float>(ri + 1u) / static_cast<float>(rings);
            const float p0 = phi_start + (phi_end - phi_start) * t0;
            const float p1 = phi_start + (phi_end - phi_start) * t1;
            const float sp0 = std::sin(p0), cp0 = std::cos(p0);
            const float sp1 = std::sin(p1), cp1 = std::cos(p1);
            const Color4 cc0 = col_lerp(c_top, c_bot, t0);
            const Color4 cc1 = col_lerp(c_top, c_bot, t1);
            for (uint32_t si = 0u; si < sectors; ++si) {
                const float th0 = (static_cast<float>(si) / static_cast<float>(sectors)) * 2.0f * kPi;
                const float th1 = (static_cast<float>(si + 1u) / static_cast<float>(sectors)) * 2.0f * kPi;
                const Vec3 d00 = {sp0 * std::cos(th0), cp0, sp0 * std::sin(th0)};
                const Vec3 d10 = {sp1 * std::cos(th0), cp1, sp1 * std::sin(th0)};
                const Vec3 d11 = {sp1 * std::cos(th1), cp1, sp1 * std::sin(th1)};
                const Vec3 d01 = {sp0 * std::cos(th1), cp0, sp0 * std::sin(th1)};
                const Vec3 v00 = {center.x + d00.x * rad.x, center.y + d00.y * rad.y, center.z + d00.z * rad.z};
                const Vec3 v10 = {center.x + d10.x * rad.x, center.y + d10.y * rad.y, center.z + d10.z * rad.z};
                const Vec3 v11 = {center.x + d11.x * rad.x, center.y + d11.y * rad.y, center.z + d11.z * rad.z};
                const Vec3 v01 = {center.x + d01.x * rad.x, center.y + d01.y * rad.y, center.z + d01.z * rad.z};
                const Vec3 n00 = v3_norm({d00.x / maxf(rad.x, 1e-4f), d00.y / maxf(rad.y, 1e-4f), d00.z / maxf(rad.z, 1e-4f)});
                const Vec3 n10 = v3_norm({d10.x / maxf(rad.x, 1e-4f), d10.y / maxf(rad.y, 1e-4f), d10.z / maxf(rad.z, 1e-4f)});
                const Vec3 n11 = v3_norm({d11.x / maxf(rad.x, 1e-4f), d11.y / maxf(rad.y, 1e-4f), d11.z / maxf(rad.z, 1e-4f)});
                const Vec3 n01 = v3_norm({d01.x / maxf(rad.x, 1e-4f), d01.y / maxf(rad.y, 1e-4f), d01.z / maxf(rad.z, 1e-4f)});
                const Vec3 rn = v3_norm(v3_add(v3_add(n00, n10), v3_add(n11, n01)));
                if (smooth) {
                    add_quad_smooth(v10, n10, cc1, 0.0f, t1,
                                    v00, n00, cc0, 0.0f, t0,
                                    v01, n01, cc0, 1.0f, t0,
                                    v11, n11, cc1, 1.0f, t1, rn);
                } else {
                    add_quad_flat(v10, v00, v01, v11, rn, col_lerp(cc0, cc1, 0.5f));
                }
            }
        }
    }

    uint32_t upload(GeaiHostContext* ctx) const noexcept {
        if (!GEAI_HOST_HAS(ctx, create_mesh_3d) || ctx->create_mesh_3d == nullptr) {
            return 0u;
        }
        const uint32_t vc = static_cast<uint32_t>(pos.size() / 3u);
        const uint32_t ic = static_cast<uint32_t>(idx.size());
        if (vc == 0u || ic < 3u) return 0u;
        return ctx->create_mesh_3d(ctx->render_user,
                                   pos.data(), norm.data(), uv.data(), col.data(),
                                   vc, idx.data(), ic);
    }
};

struct SkinnedMeshBuf {
    std::vector<float> pos;
    std::vector<float> norm;
    std::vector<float> uv;
    std::vector<float> col;
    std::vector<uint32_t> bone_idx;
    std::vector<float> bone_w;
    std::vector<uint32_t> idx;

    uint32_t cur_b0 = 0u, cur_b1 = 0u;
    float cur_w0 = 1.0f, cur_w1 = 0.0f;

    void set_bone(uint32_t b) noexcept {
        cur_b0 = b; cur_b1 = 0u; cur_w0 = 1.0f; cur_w1 = 0.0f;
    }
    void set_bone2(uint32_t b0, float w0, uint32_t b1, float w1) noexcept {
        const float sum = maxf(w0 + w1, 1e-5f);
        cur_b0 = b0; cur_b1 = b1; cur_w0 = w0 / sum; cur_w1 = w1 / sum;
    }

    uint32_t push_v(Vec3 p, Vec3 n, Color4 c, float u = 0.0f, float v = 0.0f) {
        const uint32_t id = static_cast<uint32_t>(pos.size() / 3u);
        pos.push_back(p.x); pos.push_back(p.y); pos.push_back(p.z);
        const Vec3 nn = v3_norm(n);
        norm.push_back(nn.x); norm.push_back(nn.y); norm.push_back(nn.z);
        uv.push_back(u); uv.push_back(v);
        col.push_back(satf(c.r)); col.push_back(satf(c.g));
        col.push_back(satf(c.b)); col.push_back(satf(c.a));
        bone_idx.push_back(cur_b0); bone_idx.push_back(cur_b1);
        bone_idx.push_back(0u);     bone_idx.push_back(0u);
        bone_w.push_back(cur_w0); bone_w.push_back(cur_w1);
        bone_w.push_back(0.0f);   bone_w.push_back(0.0f);
        return id;
    }

    void add_tri_oriented(uint32_t i0, uint32_t i1, uint32_t i2, Vec3 ref_n) {
        const Vec3 a = {pos[i0 * 3u], pos[i0 * 3u + 1u], pos[i0 * 3u + 2u]};
        const Vec3 b = {pos[i1 * 3u], pos[i1 * 3u + 1u], pos[i1 * 3u + 2u]};
        const Vec3 c = {pos[i2 * 3u], pos[i2 * 3u + 1u], pos[i2 * 3u + 2u]};
        const Vec3 fn = v3_cross(v3_sub(b, a), v3_sub(c, a));
        idx.push_back(i0);
        if (v3_dot(fn, ref_n) >= 0.0f) {
            idx.push_back(i1); idx.push_back(i2);
        } else {
            idx.push_back(i2); idx.push_back(i1);
        }
    }

    void add_quad_flat(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 ref_n, Color4 c) {
        const Vec3 geo = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0));
        Vec3 n = (v3_len(geo) > 1e-6f) ? v3_norm(geo) : v3_norm(ref_n);
        if (v3_dot(n, ref_n) < 0.0f) n = v3_scale(n, -1.0f);
        const uint32_t a = push_v(p0, n, c, 0.0f, 1.0f);
        const uint32_t b = push_v(p1, n, c, 0.0f, 0.0f);
        const uint32_t d = push_v(p2, n, c, 1.0f, 0.0f);
        const uint32_t e = push_v(p3, n, c, 1.0f, 1.0f);
        add_tri_oriented(a, b, d, ref_n);
        add_tri_oriented(a, d, e, ref_n);
    }

    void add_quad_smooth(Vec3 p0, Vec3 n0, Color4 c0,
                         Vec3 p1, Vec3 n1, Color4 c1,
                         Vec3 p2, Vec3 n2, Color4 c2,
                         Vec3 p3, Vec3 n3, Color4 c3,
                         Vec3 ref_n) {
        const uint32_t a = push_v(p0, n0, c0);
        const uint32_t b = push_v(p1, n1, c1);
        const uint32_t d = push_v(p2, n2, c2);
        const uint32_t e = push_v(p3, n3, c3);
        add_tri_oriented(a, b, d, ref_n);
        add_tri_oriented(a, d, e, ref_n);
    }

    void add_quad_double(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 ref_n, Color4 c_front, Color4 c_back) {
        const Vec3 n = v3_norm(ref_n);
        add_quad_flat(p0, p1, p2, p3, n, c_front);
        add_quad_flat(p0, p3, p2, p1, v3_scale(n, -1.0f), c_back);
    }

    void add_box(Vec3 center, Vec3 half_ext, Vec3 euler, Color4 c) {
        const float hx = half_ext.x, hy = half_ext.y, hz = half_ext.z;
        const Vec3 corners[8] = {
            {-hx, -hy, -hz}, {-hx,  hy, -hz}, { hx,  hy, -hz}, { hx, -hy, -hz},
            {-hx, -hy,  hz}, {-hx,  hy,  hz}, { hx,  hy,  hz}, { hx, -hy,  hz}
        };
        Vec3 wc[8]{};
        for (uint32_t i = 0u; i < 8u; ++i) {
            wc[i] = v3_add(center, v3_rot_euler(corners[i], euler.x, euler.y, euler.z));
        }
        const struct { uint32_t i0, i1, i2, i3; Vec3 n; float s; } faces[6] = {
            {0u, 1u, 2u, 3u, { 0.0f,  0.0f, -1.0f}, 0.90f},
            {7u, 6u, 5u, 4u, { 0.0f,  0.0f,  1.0f}, 0.98f},
            {4u, 5u, 1u, 0u, {-1.0f,  0.0f,  0.0f}, 0.87f},
            {3u, 2u, 6u, 7u, { 1.0f,  0.0f,  0.0f}, 0.92f},
            {1u, 5u, 6u, 2u, { 0.0f,  1.0f,  0.0f}, 1.06f},
            {4u, 0u, 3u, 7u, { 0.0f, -1.0f,  0.0f}, 0.74f}
        };
        for (const auto& f : faces) {
            add_quad_flat(wc[f.i0], wc[f.i1], wc[f.i2], wc[f.i3],
                          v3_rot_euler(f.n, euler.x, euler.y, euler.z), col_tint(c, f.s));
        }
    }

    void add_beam(Vec3 a, Vec3 b, float r0, float r1, uint32_t sides, Color4 c0, Color4 c1,
                  bool cap_a = true, bool cap_b = true) {
        const Vec3 dir = v3_sub(b, a);
        const float len = v3_len(dir);
        if (len < 1e-5f) return;
        const Vec3 ax = v3_scale(dir, 1.0f / len);
        const Vec3 ref = (std::fabs(ax.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
        const Vec3 u = v3_norm(v3_cross(ref, ax));
        const Vec3 v = v3_cross(ax, u);
        for (uint32_t i = 0u; i < sides; ++i) {
            const float a0 = (static_cast<float>(i) / static_cast<float>(sides)) * 2.0f * kPi;
            const float a1 = (static_cast<float>(i + 1u) / static_cast<float>(sides)) * 2.0f * kPi;
            const Vec3 d0 = v3_add(v3_scale(u, std::cos(a0)), v3_scale(v, std::sin(a0)));
            const Vec3 d1 = v3_add(v3_scale(u, std::cos(a1)), v3_scale(v, std::sin(a1)));
            const Vec3 p0 = v3_add(a, v3_scale(d0, r0));
            const Vec3 p1 = v3_add(b, v3_scale(d0, r1));
            const Vec3 p2 = v3_add(b, v3_scale(d1, r1));
            const Vec3 p3 = v3_add(a, v3_scale(d1, r0));
            add_quad_smooth(p0, d0, c0, p1, d0, c1, p2, d1, c1, p3, d1, c0, v3_norm(v3_add(d0, d1)));
            if (cap_b && r1 > 1e-4f) {
                const uint32_t vc = push_v(b, ax, c1);
                const uint32_t v1 = push_v(p1, ax, c1);
                const uint32_t v2 = push_v(p2, ax, c1);
                add_tri_oriented(vc, v1, v2, ax);
            }
            if (cap_a && r0 > 1e-4f) {
                const Vec3 na = v3_scale(ax, -1.0f);
                const uint32_t vc = push_v(a, na, c0);
                const uint32_t v1 = push_v(p3, na, c0);
                const uint32_t v2 = push_v(p0, na, c0);
                add_tri_oriented(vc, v1, v2, na);
            }
        }
    }

    void add_prism_ellip(Vec3 base_center, float rx0, float rz0, float rx1, float rz1, float h,
                         uint32_t sides, Color4 c_bot, Color4 c_top,
                         bool cap_bot = true, bool cap_top = true) {
        for (uint32_t i = 0u; i < sides; ++i) {
            const float a0 = (static_cast<float>(i) / static_cast<float>(sides)) * 2.0f * kPi;
            const float a1 = (static_cast<float>(i + 1u) / static_cast<float>(sides)) * 2.0f * kPi;
            const float ca0 = std::cos(a0), sa0 = std::sin(a0);
            const float ca1 = std::cos(a1), sa1 = std::sin(a1);
            const Vec3 p0 = {base_center.x + ca0 * rx0, base_center.y,     base_center.z + sa0 * rz0};
            const Vec3 p1 = {base_center.x + ca0 * rx1, base_center.y + h, base_center.z + sa0 * rz1};
            const Vec3 p2 = {base_center.x + ca1 * rx1, base_center.y + h, base_center.z + sa1 * rz1};
            const Vec3 p3 = {base_center.x + ca1 * rx0, base_center.y,     base_center.z + sa1 * rz0};
            const Vec3 n0 = v3_norm({ca0 / maxf(rx0 + rx1, 0.01f), 0.1f, sa0 / maxf(rz0 + rz1, 0.01f)});
            const Vec3 n1 = v3_norm({ca1 / maxf(rx0 + rx1, 0.01f), 0.1f, sa1 / maxf(rz0 + rz1, 0.01f)});
            add_quad_smooth(p0, n0, c_bot, p1, n0, c_top, p2, n1, c_top, p3, n1, c_bot, v3_norm(v3_add(n0, n1)));
            if (cap_top) {
                const Vec3 tn = {0.0f, 1.0f, 0.0f};
                const Vec3 tc = {base_center.x, base_center.y + h, base_center.z};
                const uint32_t vc = push_v(tc, tn, c_top);
                const uint32_t va = push_v(p1, tn, c_top);
                const uint32_t vb = push_v(p2, tn, c_top);
                add_tri_oriented(vc, va, vb, tn);
            }
            if (cap_bot) {
                const Vec3 bn = {0.0f, -1.0f, 0.0f};
                const uint32_t vc = push_v(base_center, bn, c_bot);
                const uint32_t va = push_v(p3, bn, c_bot);
                const uint32_t vb = push_v(p0, bn, c_bot);
                add_tri_oriented(vc, va, vb, bn);
            }
        }
    }

    void add_ellipsoid(Vec3 center, Vec3 rad, uint32_t rings, uint32_t sectors,
                       Color4 c_bot, Color4 c_top, bool smooth = true) {
        for (uint32_t ri = 0u; ri < rings; ++ri) {
            const float t0 = static_cast<float>(ri) / static_cast<float>(rings);
            const float t1 = static_cast<float>(ri + 1u) / static_cast<float>(rings);
            const float p0 = kPi * t0, p1 = kPi * t1;
            const float sp0 = std::sin(p0), cp0 = std::cos(p0);
            const float sp1 = std::sin(p1), cp1 = std::cos(p1);
            const Color4 cc0 = col_lerp(c_top, c_bot, t0);
            const Color4 cc1 = col_lerp(c_top, c_bot, t1);
            for (uint32_t si = 0u; si < sectors; ++si) {
                const float th0 = (static_cast<float>(si) / static_cast<float>(sectors)) * 2.0f * kPi;
                const float th1 = (static_cast<float>(si + 1u) / static_cast<float>(sectors)) * 2.0f * kPi;
                const Vec3 d00 = {sp0 * std::cos(th0), cp0, sp0 * std::sin(th0)};
                const Vec3 d10 = {sp1 * std::cos(th0), cp1, sp1 * std::sin(th0)};
                const Vec3 d11 = {sp1 * std::cos(th1), cp1, sp1 * std::sin(th1)};
                const Vec3 d01 = {sp0 * std::cos(th1), cp0, sp0 * std::sin(th1)};
                const Vec3 v00 = {center.x + d00.x * rad.x, center.y + d00.y * rad.y, center.z + d00.z * rad.z};
                const Vec3 v10 = {center.x + d10.x * rad.x, center.y + d10.y * rad.y, center.z + d10.z * rad.z};
                const Vec3 v11 = {center.x + d11.x * rad.x, center.y + d11.y * rad.y, center.z + d11.z * rad.z};
                const Vec3 v01 = {center.x + d01.x * rad.x, center.y + d01.y * rad.y, center.z + d01.z * rad.z};
                const Vec3 n00 = v3_norm({d00.x / maxf(rad.x, 1e-4f), d00.y / maxf(rad.y, 1e-4f), d00.z / maxf(rad.z, 1e-4f)});
                const Vec3 n10 = v3_norm({d10.x / maxf(rad.x, 1e-4f), d10.y / maxf(rad.y, 1e-4f), d10.z / maxf(rad.z, 1e-4f)});
                const Vec3 n11 = v3_norm({d11.x / maxf(rad.x, 1e-4f), d11.y / maxf(rad.y, 1e-4f), d11.z / maxf(rad.z, 1e-4f)});
                const Vec3 n01 = v3_norm({d01.x / maxf(rad.x, 1e-4f), d01.y / maxf(rad.y, 1e-4f), d01.z / maxf(rad.z, 1e-4f)});
                const Vec3 rn = v3_norm(v3_add(v3_add(n00, n10), v3_add(n11, n01)));
                if (smooth) {
                    add_quad_smooth(v10, n10, cc1, v00, n00, cc0, v01, n01, cc0, v11, n11, cc1, rn);
                } else {
                    add_quad_flat(v10, v00, v01, v11, rn, col_lerp(cc0, cc1, 0.5f));
                }
            }
        }
    }

    uint32_t upload(GeaiHostContext* ctx) const noexcept {
        if (!GEAI_HOST_HAS(ctx, create_skinned_mesh_3d) || ctx->create_skinned_mesh_3d == nullptr) {
            return 0u;
        }
        const uint32_t vc = static_cast<uint32_t>(pos.size() / 3u);
        const uint32_t ic = static_cast<uint32_t>(idx.size());
        if (vc == 0u || ic < 3u) return 0u;
        return ctx->create_skinned_mesh_3d(ctx->render_user,
                                           pos.data(), norm.data(), uv.data(), col.data(),
                                           bone_idx.data(), bone_w.data(),
                                           vc, idx.data(), ic);
    }
};

// ============================================================================
// 1. Corsair Captain Hero (8-bone GPU-Skinned, feet y=0, facing +Z, height ~1.92m)
//    Bone 0: Torso/Coat/Sash/Baldric   pivot ( 0.00, 0.90, 0.00)
//    Bone 1: Head/Beard/Tricorn/Plume  pivot ( 0.00, 1.38, 0.00)
//    Bone 2: Left Upper Arm/Pauldron   pivot (-0.30, 1.24, 0.00)
//    Bone 3: Left Forearm/Cutlass      pivot (-0.33, 1.01, 0.02)
//    Bone 4: Right Upper Arm/Pauldron  pivot ( 0.30, 1.24, 0.00)
//    Bone 5: Right Forearm/Blunderbuss pivot ( 0.33, 1.01, 0.04)
//    Bone 6: Left Leg/Boot             pivot (-0.13, 0.72, 0.00)
//    Bone 7: Right Leg/Boot            pivot ( 0.13, 0.72, 0.00)
// ============================================================================

inline uint32_t build_mesh_hero_skinned(GeaiHostContext* ctx) {
    SkinnedMeshBuf m;
    const Color4 c_navy     {0.10f, 0.17f, 0.34f, 1.0f};
    const Color4 c_navy_hi  {0.15f, 0.24f, 0.46f, 1.0f};
    const Color4 c_crimson  {0.84f, 0.16f, 0.14f, 1.0f};
    const Color4 c_cream    {0.93f, 0.90f, 0.80f, 1.0f};
    const Color4 c_gold     {0.96f, 0.76f, 0.20f, 1.0f};
    const Color4 c_leather  {0.34f, 0.20f, 0.10f, 1.0f};
    const Color4 c_boot     {0.18f, 0.12f, 0.08f, 1.0f};
    const Color4 c_breeches {0.16f, 0.18f, 0.24f, 1.0f};
    const Color4 c_skin     {0.88f, 0.65f, 0.49f, 1.0f};
    const Color4 c_beard    {0.26f, 0.16f, 0.10f, 1.0f};
    const Color4 c_hat      {0.12f, 0.11f, 0.14f, 1.0f};
    const Color4 c_steel    {0.78f, 0.82f, 0.88f, 1.0f};
    const Color4 c_iron     {0.22f, 0.24f, 0.27f, 1.0f};
    const Color4 c_brass    {0.92f, 0.68f, 0.22f, 1.0f};
    const Color4 c_walnut   {0.40f, 0.22f, 0.10f, 1.0f};

    // --- Bone 0: Torso, Captain Frock Coat, Crimson Sash, Leather Baldric ---
    m.set_bone(0u);
    m.add_prism_ellip({0.0f, 0.70f, 0.0f}, 0.22f, 0.15f, 0.20f, 0.13f, 0.16f, 10u, c_breeches, c_breeches);
    // Main coat chest & waistcoat core
    m.add_prism_ellip({0.0f, 0.85f, 0.0f}, 0.21f, 0.15f, 0.29f, 0.18f, 0.47f, 12u, c_navy, c_navy_hi);
    // Open crimson waistcoat & cream ruffled shirt down center (+Z)
    m.add_box({0.0f, 1.07f, 0.135f}, {0.095f, 0.20f, 0.048f}, {0.0f, 0.0f, 0.0f}, c_crimson);
    m.add_box({0.0f, 1.24f, 0.152f}, {0.055f, 0.08f, 0.036f}, {0.0f, 0.0f, 0.0f}, c_cream);
    // Gold lapels framing front chest
    m.add_box({-0.115f, 1.13f, 0.150f}, {0.028f, 0.19f, 0.034f}, {0.0f, 0.18f, -0.14f}, c_gold);
    m.add_box({ 0.115f, 1.13f, 0.150f}, {0.028f, 0.19f, 0.034f}, {0.0f, -0.18f, 0.14f}, c_gold);
    // Double row brass buttons on coat chest
    for (uint32_t bi = 0u; bi < 3u; ++bi) {
        const float by = 0.99f + static_cast<float>(bi) * 0.105f;
        m.add_ellipsoid({-0.085f, by, 0.182f}, {0.020f, 0.020f, 0.015f}, 4u, 6u, c_gold, c_gold);
        m.add_ellipsoid({ 0.085f, by, 0.182f}, {0.020f, 0.020f, 0.015f}, 4u, 6u, c_gold, c_gold);
    }
    // High flared captain coat collar
    m.add_prism_ellip({0.0f, 1.29f, -0.02f}, 0.14f, 0.12f, 0.17f, 0.14f, 0.085f, 10u, c_navy_hi, c_gold, false, true);
    // Flared coat skirts / split coattails (back & sides open at front)
    m.add_box({ 0.00f, 0.69f, -0.14f}, {0.22f, 0.19f, 0.045f}, { 0.16f, 0.0f, 0.0f}, c_navy);
    m.add_box({-0.21f, 0.70f, -0.02f}, {0.045f, 0.18f, 0.14f}, { 0.0f, 0.0f, -0.18f}, c_navy);
    m.add_box({ 0.21f, 0.70f, -0.02f}, {0.045f, 0.18f, 0.14f}, { 0.0f, 0.0f,  0.18f}, c_navy);
    // Gold coat skirt trim
    m.add_box({ 0.00f, 0.52f, -0.175f}, {0.23f, 0.022f, 0.048f}, {0.16f, 0.0f, 0.0f}, c_gold);
    // Broad crimson waist sash + gold buckle + hanging side knot tails
    m.add_prism_ellip({0.0f, 0.80f, 0.0f}, 0.225f, 0.165f, 0.22f, 0.16f, 0.095f, 12u, c_crimson, col_tint(c_crimson, 1.12f));
    m.add_box({0.0f, 0.85f, 0.175f}, {0.055f, 0.050f, 0.022f}, {0.0f, 0.0f, 0.0f}, c_gold);
    m.add_box({-0.23f, 0.72f, 0.04f}, {0.036f, 0.11f, 0.030f}, {0.08f, 0.0f, -0.22f}, c_crimson);
    m.add_box({-0.25f, 0.67f, -0.01f}, {0.030f, 0.10f, 0.026f}, {-0.12f, 0.0f, -0.28f}, col_tint(c_crimson, 0.88f));
    // Diagonal brown leather baldric strap across chest + brass buckle
    m.add_beam({-0.19f, 1.30f, 0.12f}, {0.21f, 0.86f, 0.15f}, 0.038f, 0.038f, 6u, c_leather, c_leather);
    m.add_beam({-0.19f, 1.30f, -0.12f}, {0.21f, 0.86f, -0.14f}, 0.036f, 0.036f, 6u, c_leather, c_leather);
    m.add_box({0.01f, 1.09f, 0.185f}, {0.035f, 0.035f, 0.018f}, {0.0f, 0.0f, -0.78f}, c_gold);

    // --- Bone 1: Head, Beard, Tricorn Hat & Crimson Feather ---
    m.set_bone(1u);
    m.add_beam({0.0f, 1.31f, 0.0f}, {0.0f, 1.43f, 0.01f}, 0.072f, 0.068f, 8u, c_skin, c_skin);
    // Head sphere
    m.add_ellipsoid({0.0f, 1.50f, 0.02f}, {0.132f, 0.145f, 0.142f}, 8u, 12u, col_tint(c_skin, 0.90f), c_skin);
    // Nose & ears
    m.add_box({0.0f, 1.49f, 0.168f}, {0.024f, 0.034f, 0.032f}, {-0.22f, 0.0f, 0.0f}, col_tint(c_skin, 0.95f));
    m.add_ellipsoid({-0.132f, 1.50f, 0.0f}, {0.020f, 0.034f, 0.025f}, 4u, 6u, c_skin, c_skin);
    m.add_ellipsoid({ 0.132f, 1.50f, 0.0f}, {0.020f, 0.034f, 0.025f}, 4u, 6u, c_skin, c_skin);
    // Golden pirate hoop earring
    m.add_ellipsoid({-0.140f, 1.455f, 0.0f}, {0.012f, 0.024f, 0.024f}, 4u, 6u, c_gold, c_gold);
    // Dark determined eyes & brows
    m.add_box({-0.048f, 1.525f, 0.146f}, {0.018f, 0.014f, 0.012f}, {0.0f, 0.0f, 0.0f}, {0.06f, 0.05f, 0.06f, 1.0f});
    m.add_box({ 0.048f, 1.525f, 0.146f}, {0.018f, 0.014f, 0.012f}, {0.0f, 0.0f, 0.0f}, {0.06f, 0.05f, 0.06f, 1.0f});
    m.add_box({-0.050f, 1.552f, 0.150f}, {0.028f, 0.010f, 0.014f}, {0.0f, 0.0f, -0.18f}, c_beard);
    m.add_box({ 0.050f, 1.552f, 0.150f}, {0.028f, 0.010f, 0.014f}, {0.0f, 0.0f,  0.18f}, c_beard);
    // Sculpted beard & swept mustache
    m.add_ellipsoid({0.0f, 1.41f, 0.095f}, {0.112f, 0.092f, 0.088f}, 6u, 10u, col_tint(c_beard, 0.85f), c_beard);
    m.add_box({-0.048f, 1.456f, 0.154f}, {0.046f, 0.016f, 0.022f}, {0.0f, -0.25f, 0.16f}, c_beard);
    m.add_box({ 0.048f, 1.456f, 0.154f}, {0.046f, 0.016f, 0.022f}, {0.0f,  0.25f, -0.16f}, c_beard);
    // Tricorn hat crown + golden band
    m.add_prism_ellip({0.0f, 1.595f, 0.0f}, 0.165f, 0.175f, 0.145f, 0.155f, 0.135f, 10u, c_hat, col_tint(c_hat, 1.25f));
    m.add_prism_ellip({0.0f, 1.598f, 0.0f}, 0.168f, 0.178f, 0.162f, 0.172f, 0.028f, 10u, c_gold, c_gold, false, false);
    // Swept 3-cornered upturned tricorn brim
    m.add_box({ 0.00f, 1.650f,  0.19f}, {0.20f, 0.070f, 0.024f}, { 0.48f,  0.00f,  0.00f}, c_hat);
    m.add_box({-0.21f, 1.660f, -0.04f}, {0.024f, 0.075f, 0.22f}, { 0.00f, -0.45f, -0.52f}, c_hat);
    m.add_box({ 0.21f, 1.660f, -0.04f}, {0.024f, 0.075f, 0.22f}, { 0.00f,  0.45f,  0.52f}, c_hat);
    // Gold brim edge trims & front brass hat buckle
    m.add_box({ 0.00f, 1.715f,  0.225f}, {0.19f, 0.015f, 0.018f}, { 0.48f,  0.00f,  0.00f}, c_gold);
    m.add_box({-0.245f, 1.720f, -0.04f}, {0.016f, 0.015f, 0.21f}, { 0.00f, -0.45f, -0.52f}, c_gold);
    m.add_box({ 0.245f, 1.720f, -0.04f}, {0.016f, 0.015f, 0.21f}, { 0.00f,  0.45f,  0.52f}, c_gold);
    m.add_box({ 0.00f, 1.655f,  0.22f}, {0.044f, 0.036f, 0.016f}, { 0.48f,  0.00f,  0.00f}, c_gold);
    // Sweeping curved crimson plume feather arching off left side up to ~1.93m!
    {
        Vec3 prev = {-0.15f, 1.67f, 0.05f};
        for (uint32_t fi = 1u; fi <= 6u; ++fi) {
            const float ft = static_cast<float>(fi) / 6.0f;
            const Vec3 cur = {
                -0.15f - ft * 0.14f - std::sin(ft * kPi) * 0.04f,
                1.67f + std::sin(ft * kPi * 0.65f) * 0.26f,
                0.05f - ft * 0.28f
            };
            const float fw = 0.045f * std::sin(maxf(ft, 0.08f) * kPi * 0.92f) + 0.010f;
            const Color4 fc = col_lerp(c_crimson, {1.0f, 0.34f, 0.24f, 1.0f}, ft);
            m.add_quad_double(
                {prev.x - fw * 0.2f, prev.y - fw, prev.z},
                {prev.x + fw * 0.2f, prev.y + fw, prev.z},
                {cur.x  + fw * 0.2f, cur.y  + fw, cur.z},
                {cur.x  - fw * 0.2f, cur.y  - fw, cur.z},
                {-1.0f, 0.2f, 0.0f}, fc, col_tint(fc, 0.85f));
            prev = cur;
        }
    }

    // --- Bone 2: Left Upper Arm & Gold-Trimmed Pauldron ---
    m.set_bone(2u);
    m.add_ellipsoid({-0.31f, 1.26f, 0.0f}, {0.105f, 0.082f, 0.108f}, 5u, 8u, c_navy, c_gold);
    m.add_beam({-0.29f, 1.24f, 0.0f}, {-0.33f, 1.01f, 0.02f}, 0.074f, 0.064f, 8u, c_navy_hi, c_navy);

    // --- Bone 3: Left Forearm, Cuff & Brass-Hilted Cutlass ---
    m.set_bone(3u);
    m.add_beam({-0.33f, 1.01f, 0.02f}, {-0.34f, 0.88f, 0.24f}, 0.062f, 0.056f, 8u, c_navy, c_navy_hi);
    // Flared cuff + gold braid + ruffled shirt edge
    m.add_beam({-0.335f, 0.92f, 0.17f}, {-0.342f, 0.875f, 0.255f}, 0.074f, 0.084f, 8u, c_gold, c_navy_hi);
    m.add_ellipsoid({-0.345f, 0.865f, 0.275f}, {0.048f, 0.046f, 0.052f}, 5u, 8u, col_tint(c_skin, 0.92f), c_skin);
    // Brass-hilted Cutlass angled cleanly forward-outward (+Z)
    {
        const Vec3 grip_a = {-0.345f, 0.81f, 0.25f};
        const Vec3 grip_b = {-0.345f, 0.91f, 0.31f};
        m.add_beam(grip_a, grip_b, 0.022f, 0.024f, 6u, c_leather, c_leather);
        m.add_ellipsoid({-0.345f, 0.79f, 0.24f}, {0.032f, 0.032f, 0.032f}, 4u, 6u, c_gold, c_gold); // pommel
        m.add_box({-0.345f, 0.91f, 0.315f}, {0.058f, 0.022f, 0.056f}, {0.42f, 0.0f, 0.0f}, c_gold); // guard
        m.add_beam({-0.345f, 0.84f, 0.33f}, {-0.345f, 0.90f, 0.37f}, 0.012f, 0.012f, 5u, c_gold, c_gold); // knuckle bow
        // Curved steel blade (6 segments)
        Vec3 p_sp = {-0.345f, 0.92f, 0.33f};
        Vec3 p_ed = {-0.345f, 0.90f, 0.365f};
        for (uint32_t si = 1u; si <= 6u; ++si) {
            const float st = static_cast<float>(si) / 6.0f;
            const float curve = st * st * 0.14f;
            const float w = (si == 6u) ? 0.004f : (0.046f * (1.0f - st * 0.35f));
            const Vec3 c_sp = {-0.345f - st * 0.06f, 0.92f + st * 0.22f + curve * 0.4f, 0.33f + st * 0.66f};
            const Vec3 c_ed = {c_sp.x, c_sp.y - w * 0.85f, c_sp.z + w * 0.32f};
            m.add_quad_double(p_ed, p_sp, c_sp, c_ed, {-1.0f, 0.0f, 0.0f}, c_steel, col_tint(c_steel, 0.82f));
            p_sp = c_sp; p_ed = c_ed;
        }
    }

    // --- Bone 4: Right Upper Arm & Gold-Trimmed Pauldron ---
    m.set_bone(4u);
    m.add_ellipsoid({0.31f, 1.26f, 0.0f}, {0.105f, 0.082f, 0.108f}, 5u, 8u, c_navy, c_gold);
    m.add_beam({0.29f, 1.24f, 0.0f}, {0.33f, 1.01f, 0.04f}, 0.074f, 0.064f, 8u, c_navy_hi, c_navy);

    // --- Bone 5: Right Forearm, Cuff & Flared Brass Hand-Cannon / Blunderbuss ---
    m.set_bone(5u);
    m.add_beam({0.33f, 1.01f, 0.04f}, {0.34f, 0.99f, 0.29f}, 0.062f, 0.056f, 8u, c_navy, c_navy_hi);
    m.add_beam({0.336f, 0.996f, 0.21f}, {0.342f, 0.990f, 0.305f}, 0.074f, 0.086f, 8u, c_gold, c_navy_hi);
    m.add_ellipsoid({0.345f, 0.990f, 0.325f}, {0.048f, 0.048f, 0.052f}, 5u, 8u, col_tint(c_skin, 0.92f), c_skin);
    // Blunderbuss / Hand-Cannon pointing straight +Z!
    {
        // Carved walnut stock & grip
        m.add_box({0.345f, 0.975f, 0.23f}, {0.032f, 0.044f, 0.14f}, {0.20f, 0.0f, 0.0f}, c_walnut);
        m.add_box({0.345f, 1.015f, 0.42f}, {0.034f, 0.032f, 0.13f}, {0.0f, 0.0f, 0.0f}, c_walnut);
        // Iron flintlock plate & trigger guard
        m.add_box({0.378f, 1.035f, 0.36f}, {0.010f, 0.024f, 0.055f}, {0.0f, 0.0f, 0.0f}, c_iron);
        m.add_box({0.345f, 0.960f, 0.36f}, {0.012f, 0.022f, 0.042f}, {0.0f, 0.0f, 0.0f}, c_brass);
        // Ribbed heavy brass barrel + flared trumpet-bell muzzle
        m.add_beam({0.345f, 1.050f, 0.32f}, {0.345f, 1.050f, 0.56f}, 0.048f, 0.042f, 10u, c_brass, col_tint(c_brass, 1.06f));
        m.add_beam({0.345f, 1.050f, 0.44f}, {0.345f, 1.050f, 0.46f}, 0.052f, 0.052f, 10u, c_gold, c_gold);
        m.add_beam({0.345f, 1.050f, 0.56f}, {0.345f, 1.050f, 0.72f}, 0.042f, 0.088f, 12u, c_brass, c_gold);
        // Dark recessed bore face on trumpet muzzle
        m.add_beam({0.345f, 1.050f, 0.715f}, {0.345f, 1.050f, 0.725f}, 0.062f, 0.062f, 10u,
                   {0.05f, 0.04f, 0.04f, 1.0f}, {0.05f, 0.04f, 0.04f, 1.0f}, false, true);
    }

    // --- Bone 6: Left Leg & Cuffed Sea-Boot (sole at y=0.0) ---
    m.set_bone(6u);
    m.add_beam({-0.13f, 0.74f, 0.0f}, {-0.135f, 0.42f, 0.0f}, 0.088f, 0.072f, 8u, c_breeches, c_breeches);
    m.add_beam({-0.135f, 0.44f, 0.0f}, {-0.135f, 0.08f, -0.01f}, 0.082f, 0.068f, 8u, c_boot, col_tint(c_boot, 0.90f));
    // Rolled flared boot cuff & brass buckle strap
    m.add_beam({-0.135f, 0.46f, 0.0f}, {-0.135f, 0.38f, 0.0f}, 0.098f, 0.086f, 8u, c_leather, c_boot);
    m.add_box({-0.135f, 0.32f, 0.074f}, {0.026f, 0.022f, 0.012f}, {0.0f, 0.0f, 0.0f}, c_gold);
    // Boot foot + flat heel (bottom exactly y=0.0)
    m.add_box({-0.135f, 0.048f, 0.055f}, {0.068f, 0.048f, 0.135f}, {0.0f, 0.0f, 0.0f}, c_boot);

    // --- Bone 7: Right Leg & Cuffed Sea-Boot (sole at y=0.0) ---
    m.set_bone(7u);
    m.add_beam({0.13f, 0.74f, 0.0f}, {0.135f, 0.42f, 0.0f}, 0.088f, 0.072f, 8u, c_breeches, c_breeches);
    m.add_beam({0.135f, 0.44f, 0.0f}, {0.135f, 0.08f, -0.01f}, 0.082f, 0.068f, 8u, c_boot, col_tint(c_boot, 0.90f));
    m.add_beam({0.135f, 0.46f, 0.0f}, {0.135f, 0.38f, 0.0f}, 0.098f, 0.086f, 8u, c_leather, c_boot);
    m.add_box({0.135f, 0.32f, 0.074f}, {0.026f, 0.022f, 0.012f}, {0.0f, 0.0f, 0.0f}, c_gold);
    m.add_box({0.135f, 0.048f, 0.055f}, {0.068f, 0.048f, 0.135f}, {0.0f, 0.0f, 0.0f}, c_boot);

    return m.upload(ctx);
}

// ============================================================================
// 2. Skeleton Pirate Raider (6-bone GPU-Skinned, feet y=0, facing +Z, height ~1.76m)
//    Bone 0: Pelvis/Ribcage/Tattered Vest pivot ( 0.00, 0.85, 0.00)
//    Bone 1: Skull & Crimson Bandana      pivot ( 0.00, 1.32, 0.00)
//    Bone 2: Left Arm & Iron Hook         pivot (-0.27, 1.22, 0.00)
//    Bone 3: Right Arm & Curved Cutlass   pivot ( 0.27, 1.22, 0.00)
//    Bone 4: Left Leg & Dark Boot         pivot (-0.12, 0.72, 0.00)
//    Bone 5: Right Leg & Dark Boot        pivot ( 0.12, 0.72, 0.00)
// ============================================================================

inline uint32_t build_mesh_raider_skinned(GeaiHostContext* ctx) {
    SkinnedMeshBuf m;
    const Color4 c_bone     {0.89f, 0.84f, 0.70f, 1.0f};
    const Color4 c_bone_dk  {0.68f, 0.62f, 0.50f, 1.0f};
    const Color4 c_socket   {0.08f, 0.06f, 0.07f, 1.0f};
    const Color4 c_bandana  {0.84f, 0.12f, 0.12f, 1.0f};
    const Color4 c_vest     {0.26f, 0.15f, 0.12f, 1.0f};
    const Color4 c_rags     {0.14f, 0.34f, 0.36f, 1.0f};
    const Color4 c_belt     {0.32f, 0.18f, 0.09f, 1.0f};
    const Color4 c_iron     {0.34f, 0.36f, 0.40f, 1.0f};
    const Color4 c_steel    {0.76f, 0.80f, 0.86f, 1.0f};
    const Color4 c_brass    {0.86f, 0.64f, 0.20f, 1.0f};
    const Color4 c_boot     {0.16f, 0.11f, 0.08f, 1.0f};

    // --- Bone 0: Pelvis, Spine, Ribcage & Tattered Vest ---
    m.set_bone(0u);
    m.add_prism_ellip({0.0f, 0.72f, 0.0f}, 0.15f, 0.10f, 0.18f, 0.11f, 0.12f, 8u, c_bone_dk, c_bone);
    // Belt & iron buckle + tattered loin sash
    m.add_prism_ellip({0.0f, 0.78f, 0.0f}, 0.19f, 0.125f, 0.19f, 0.125f, 0.07f, 10u, c_belt, c_belt);
    m.add_box({0.0f, 0.815f, 0.13f}, {0.045f, 0.042f, 0.018f}, {0.0f, 0.0f, 0.0f}, c_iron);
    m.add_box({0.02f, 0.68f, 0.105f}, {0.10f, 0.11f, 0.024f}, {0.10f, 0.0f, 0.05f}, c_rags);
    m.add_box({-0.01f, 0.69f, -0.105f}, {0.11f, 0.10f, 0.024f}, {-0.10f, 0.0f, -0.04f}, col_tint(c_rags, 0.85f));
    // Segmented spine vertebrae
    for (uint32_t vi = 0u; vi < 6u; ++vi) {
        const float vy = 0.84f + static_cast<float>(vi) * 0.078f;
        m.add_box({0.0f, vy, -0.04f}, {0.036f, 0.028f, 0.036f}, {0.0f, 0.0f, 0.0f}, c_bone_dk);
    }
    // Curved sculpted ribs (4 pairs arching around chest)
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        const float ry = 0.96f + static_cast<float>(ri) * 0.072f;
        const float rw = 0.135f + (ri == 2u ? 0.038f : (ri == 1u ? 0.024f : (ri == 3u ? 0.020f : 0.0f)));
        const float rz = 0.095f + (ri == 2u ? 0.022f : 0.0f);
        m.add_beam({-rw * 0.85f, ry, -0.03f}, {-rw, ry, rz * 0.6f}, 0.020f, 0.018f, 5u, c_bone_dk, c_bone);
        m.add_beam({-rw, ry, rz * 0.6f}, {-0.025f, ry - 0.015f, rz}, 0.018f, 0.016f, 5u, c_bone, c_bone);
        m.add_beam({ rw * 0.85f, ry, -0.03f}, { rw, ry, rz * 0.6f}, 0.020f, 0.018f, 5u, c_bone_dk, c_bone);
        m.add_beam({ rw, ry, rz * 0.6f}, { 0.025f, ry - 0.015f, rz}, 0.018f, 0.016f, 5u, c_bone, c_bone);
    }
    // Sternum + collarbones
    m.add_box({0.0f, 1.07f, 0.105f}, {0.026f, 0.135f, 0.018f}, {0.0f, 0.0f, 0.0f}, c_bone);
    m.add_beam({-0.25f, 1.24f, 0.01f}, {0.25f, 1.24f, 0.01f}, 0.026f, 0.026f, 6u, c_bone, c_bone);
    // Open tattered pirate vest panels
    m.add_box({-0.16f, 1.08f, -0.02f}, {0.072f, 0.19f, 0.12f}, {0.0f, 0.15f, -0.08f}, c_vest);
    m.add_box({ 0.16f, 1.08f, -0.02f}, {0.072f, 0.19f, 0.12f}, {0.0f, -0.15f, 0.08f}, c_vest);
    m.add_box({ 0.00f, 1.10f, -0.125f}, {0.19f, 0.18f, 0.028f}, {0.06f, 0.0f, 0.0f}, col_tint(c_vest, 0.88f));

    // --- Bone 1: Ivory Skull & Crimson Pirate Bandana ---
    m.set_bone(1u);
    m.add_beam({0.0f, 1.24f, -0.02f}, {0.0f, 1.38f, 0.01f}, 0.038f, 0.036f, 6u, c_bone_dk, c_bone);
    // Cranium + cheekbones + jaw
    m.add_ellipsoid({0.0f, 1.50f, 0.02f}, {0.138f, 0.148f, 0.150f}, 8u, 10u, c_bone_dk, c_bone);
    m.add_box({0.0f, 1.385f, 0.085f}, {0.086f, 0.056f, 0.075f}, {0.0f, 0.0f, 0.0f}, c_bone);
    // Dark recessed eye sockets + tiny eerie amber glints
    m.add_ellipsoid({-0.052f, 1.49f, 0.145f}, {0.036f, 0.034f, 0.024f}, 5u, 6u, c_socket, c_socket);
    m.add_ellipsoid({ 0.052f, 1.49f, 0.145f}, {0.036f, 0.034f, 0.024f}, 5u, 6u, c_socket, c_socket);
    m.add_ellipsoid({-0.052f, 1.49f, 0.165f}, {0.012f, 0.012f, 0.008f}, 3u, 5u, {1.0f, 0.55f, 0.12f, 1.0f}, {1.0f, 0.85f, 0.25f, 1.0f});
    m.add_ellipsoid({ 0.052f, 1.49f, 0.165f}, {0.012f, 0.012f, 0.008f}, 3u, 5u, {1.0f, 0.55f, 0.12f, 1.0f}, {1.0f, 0.85f, 0.25f, 1.0f});
    // Nasal cavity + teeth slits
    m.add_box({0.0f, 1.44f, 0.162f}, {0.018f, 0.024f, 0.014f}, {0.0f, 0.0f, 0.0f}, c_socket);
    m.add_box({0.0f, 1.375f, 0.158f}, {0.068f, 0.014f, 0.012f}, {0.0f, 0.0f, 0.0f}, c_socket);
    // Bright crimson pirate bandana crown cap + folded brow band + trailing tails
    m.add_ellipsoid({0.0f, 1.565f, 0.005f}, {0.146f, 0.118f, 0.158f}, 6u, 10u, col_tint(c_bandana, 0.85f), col_tint(c_bandana, 1.12f));
    m.add_prism_ellip({0.0f, 1.53f, 0.015f}, 0.150f, 0.160f, 0.152f, 0.162f, 0.048f, 10u, c_bandana, col_tint(c_bandana, 1.10f), false, false);
    m.add_ellipsoid({-0.06f, 1.56f, -0.155f}, {0.045f, 0.042f, 0.045f}, 4u, 6u, c_bandana, c_bandana);
    m.add_quad_double({-0.06f, 1.57f, -0.17f}, {-0.03f, 1.52f, -0.17f},
                      {-0.15f, 1.34f, -0.34f}, {-0.19f, 1.41f, -0.36f},
                      {-0.6f, 0.4f, -0.7f}, c_bandana, col_tint(c_bandana, 0.80f));
    m.add_quad_double({-0.04f, 1.55f, -0.17f}, {-0.08f, 1.51f, -0.17f},
                      {-0.03f, 1.30f, -0.32f}, { 0.03f, 1.35f, -0.35f},
                      {0.4f, 0.3f, -0.8f}, col_tint(c_bandana, 0.92f), col_tint(c_bandana, 0.78f));

    // --- Bone 2: Left Arm & Iron Hook ---
    m.set_bone(2u);
    m.add_ellipsoid({-0.27f, 1.22f, 0.0f}, {0.045f, 0.042f, 0.045f}, 4u, 6u, c_bone_dk, c_bone);
    m.add_beam({-0.27f, 1.22f, 0.0f}, {-0.31f, 0.98f, 0.04f}, 0.028f, 0.024f, 6u, c_bone, c_bone_dk);
    m.add_ellipsoid({-0.31f, 0.97f, 0.045f}, {0.032f, 0.030f, 0.032f}, 4u, 6u, c_bone, c_bone);
    m.add_beam({-0.31f, 0.97f, 0.045f}, {-0.30f, 0.88f, 0.25f}, 0.024f, 0.020f, 6u, c_bone, c_bone_dk);
    m.add_prism_ellip({-0.30f, 0.86f, 0.25f}, 0.048f, 0.048f, 0.056f, 0.056f, 0.055f, 8u, c_belt, c_iron);
    // Curved steel pirate hook
    m.add_beam({-0.30f, 0.88f, 0.29f}, {-0.30f, 0.91f, 0.40f}, 0.015f, 0.013f, 6u, c_steel, c_steel);
    m.add_beam({-0.30f, 0.91f, 0.40f}, {-0.30f, 0.99f, 0.42f}, 0.013f, 0.010f, 6u, c_steel, c_steel);
    m.add_beam({-0.30f, 0.99f, 0.42f}, {-0.30f, 1.03f, 0.35f}, 0.010f, 0.004f, 5u, c_steel, c_steel);

    // --- Bone 3: Right Arm & Curved Cutlass ---
    m.set_bone(3u);
    m.add_ellipsoid({0.27f, 1.22f, 0.0f}, {0.045f, 0.042f, 0.045f}, 4u, 6u, c_bone_dk, c_bone);
    m.add_beam({0.27f, 1.22f, 0.0f}, {0.31f, 0.98f, 0.05f}, 0.028f, 0.024f, 6u, c_bone, c_bone_dk);
    m.add_ellipsoid({0.31f, 0.97f, 0.055f}, {0.032f, 0.030f, 0.032f}, 4u, 6u, c_bone, c_bone);
    m.add_beam({0.31f, 0.97f, 0.055f}, {0.31f, 0.89f, 0.26f}, 0.024f, 0.020f, 6u, c_bone, c_bone_dk);
    m.add_ellipsoid({0.31f, 0.885f, 0.275f}, {0.038f, 0.036f, 0.040f}, 4u, 6u, c_bone_dk, c_bone);
    // Raider cutlass pointing +Z
    m.add_beam({0.31f, 0.82f, 0.25f}, {0.31f, 0.93f, 0.30f}, 0.018f, 0.020f, 6u, c_belt, c_belt);
    m.add_box({0.31f, 0.92f, 0.31f}, {0.046f, 0.020f, 0.046f}, {0.38f, 0.0f, 0.0f}, c_brass);
    {
        Vec3 p0 = {0.31f, 0.93f, 0.32f};
        Vec3 p1 = {0.31f, 0.90f, 0.355f};
        for (uint32_t si = 1u; si <= 5u; ++si) {
            const float st = static_cast<float>(si) / 5.0f;
            const float w = (si == 5u) ? 0.004f : (0.042f * (1.0f - st * 0.25f));
            const Vec3 c0 = {0.31f, 0.93f + st * 0.22f + st * st * 0.09f, 0.32f + st * 0.58f};
            const Vec3 c1 = {0.31f, c0.y - w, c0.z + w * 0.30f};
            m.add_quad_double(p1, p0, c0, c1, {1.0f, 0.0f, 0.0f}, c_steel, col_tint(c_steel, 0.80f));
            p0 = c0; p1 = c1;
        }
    }

    // --- Bone 4: Left Leg & Dark Boot (sole at y=0.0) ---
    m.set_bone(4u);
    m.add_beam({-0.12f, 0.72f, 0.0f}, {-0.125f, 0.44f, 0.0f}, 0.032f, 0.026f, 6u, c_bone, c_bone_dk);
    m.add_prism_ellip({-0.125f, 0.38f, 0.0f}, 0.068f, 0.068f, 0.072f, 0.072f, 0.14f, 8u, c_rags, col_tint(c_rags, 0.88f));
    m.add_beam({-0.125f, 0.40f, 0.0f}, {-0.125f, 0.07f, -0.01f}, 0.068f, 0.060f, 8u, c_boot, col_tint(c_boot, 0.88f));
    m.add_box({-0.125f, 0.044f, 0.050f}, {0.062f, 0.044f, 0.125f}, {0.0f, 0.0f, 0.0f}, c_boot);

    // --- Bone 5: Right Leg & Dark Boot (sole at y=0.0) ---
    m.set_bone(5u);
    m.add_beam({0.12f, 0.72f, 0.0f}, {0.125f, 0.44f, 0.0f}, 0.032f, 0.026f, 6u, c_bone, c_bone_dk);
    m.add_prism_ellip({0.125f, 0.38f, 0.0f}, 0.068f, 0.068f, 0.072f, 0.072f, 0.14f, 8u, c_rags, col_tint(c_rags, 0.88f));
    m.add_beam({0.125f, 0.40f, 0.0f}, {0.125f, 0.07f, -0.01f}, 0.068f, 0.060f, 8u, c_boot, col_tint(c_boot, 0.88f));
    m.add_box({0.125f, 0.044f, 0.050f}, {0.062f, 0.044f, 0.125f}, {0.0f, 0.0f, 0.0f}, c_boot);

    return m.upload(ctx);
}

// ============================================================================
// 3. Island Terrain (Beach plateau y=0.0, X[-17..17], Z[-15..5] + fortress rocky base)
// ============================================================================

inline uint32_t build_mesh_island_terrain(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    // Grid covering X [-20..20], Z [-17..20] with smooth sandy shoreline & carved rocky sea-cliff underside.
    constexpr uint32_t kNx = 36u;
    constexpr uint32_t kNz = 36u;
    constexpr float kMinX = -20.0f, kMaxX = 20.0f;
    constexpr float kMinZ = -17.0f, kMaxZ = 20.0f;

    auto height_at = [](float x, float z) noexcept -> float {
        // Core walkable beach plateau strictly at y = 0.0 (X[-15.4..15.4], Z[-13.8..5.5])
        // plus flat rock pad under fortress courtyard (X[-12.5..12.5], Z[5.0..17.0])
        const float dx_b = maxf(std::fabs(x) - 15.2f, 0.0f);
        const float dz_b = (z < -13.6f) ? (-13.6f - z) : ((z > 16.4f) ? (z - 16.4f) : 0.0f);
        float d_edge = std::sqrt(dx_b * dx_b + dz_b * dz_b);
        if (z > 6.0f && std::fabs(x) > 12.6f) {
            // Gently taper flanks behind the fortress so the island wraps into a dramatic headland
            const float back_t = satf((z - 6.0f) / 10.0f);
            const float lim_x = lerpf(15.2f, 12.8f, back_t);
            const float dx_f = maxf(std::fabs(x) - lim_x, 0.0f);
            d_edge = maxf(d_edge, dx_f);
        }
        const float wave = 0.45f * std::sin(x * 0.27f + z * 0.21f) + 0.28f * std::cos(x * 0.43f - z * 0.35f);
        const float d_eff = maxf(d_edge - wave * 0.35f, 0.0f);
        if (d_eff <= 0.01f) {
            return 0.0f;
        }
        // Smooth beach slope on front/sides, steeper carved sea-cliff on rear (Z > 15)
        const float steep = (z > 14.5f) ? 2.1f : 1.0f;
        const float drop = smoothstepf(0.0f, 3.8f / steep, d_eff);
        float y = -2.25f * drop;
        if (d_eff > 0.4f && z < 4.5f) {
            y += 0.08f * std::sin(x * 0.7f + z * 0.5f) * (1.0f - drop);
        }
        return y;
    };

    auto color_at = [](float x, float z, float y) noexcept -> Color4 {
        const float grass_zone = smoothstepf(6.5f, 11.5f, std::fabs(x) - 4.0f) * smoothstepf(2.0f, 7.0f, z);
        // Warm sunlit cream-gold sand (kept bright so binding tex_sand never double-darkens!)
        const Color4 c_dry_sand {0.98f, 0.93f, 0.80f, 1.0f};
        const Color4 c_wet_sand {0.82f, 0.69f, 0.46f, 1.0f};
        const Color4 c_grass    {0.34f, 0.58f, 0.24f, 1.0f};
        const Color4 c_cliff    {0.46f, 0.43f, 0.38f, 1.0f};
        const Color4 c_deep     {0.26f, 0.28f, 0.27f, 1.0f};

        if (y >= -0.02f) {
            Color4 c = col_lerp(c_dry_sand, c_grass, grass_zone * 0.78f);
            // Subtle sunlit micro-variation on plateau
            const float n = 0.96f + 0.04f * std::sin(x * 0.5f) * std::cos(z * 0.4f);
            return col_tint(c, n);
        }
        if (y > -0.70f) {
            const float t = satf((-y) / 0.70f);
            if (z > 13.5f) return col_lerp(c_grass, c_cliff, t);
            return col_lerp(c_dry_sand, c_wet_sand, t);
        }
        const float t = satf((-y - 0.70f) / 1.55f);
        return col_lerp((z > 13.5f) ? c_cliff : col_lerp(c_wet_sand, c_cliff, 0.7f), c_deep, t);
    };

    float hs[kNz + 1u][kNx + 1u]{};
    Vec3 ns[kNz + 1u][kNx + 1u]{};
    for (uint32_t iz = 0u; iz <= kNz; ++iz) {
        const float z = lerpf(kMinZ, kMaxZ, static_cast<float>(iz) / static_cast<float>(kNz));
        for (uint32_t ix = 0u; ix <= kNx; ++ix) {
            const float x = lerpf(kMinX, kMaxX, static_cast<float>(ix) / static_cast<float>(kNx));
            hs[iz][ix] = height_at(x, z);
        }
    }
    const float dx = (kMaxX - kMinX) / static_cast<float>(kNx);
    const float dz = (kMaxZ - kMinZ) / static_cast<float>(kNz);
    for (uint32_t iz = 0u; iz <= kNz; ++iz) {
        for (uint32_t ix = 0u; ix <= kNx; ++ix) {
            const uint32_t xm = (ix > 0u) ? ix - 1u : ix;
            const uint32_t xp = (ix < kNx) ? ix + 1u : ix;
            const uint32_t zm = (iz > 0u) ? iz - 1u : iz;
            const uint32_t zp = (iz < kNz) ? iz + 1u : iz;
            const float dhdx = (hs[iz][xp] - hs[iz][xm]) / (dx * static_cast<float>(xp - xm));
            const float dhdz = (hs[zp][ix] - hs[zm][ix]) / (dz * static_cast<float>(zp - zm));
            ns[iz][ix] = v3_norm({-dhdx, 1.0f, -dhdz});
        }
    }

    for (uint32_t iz = 0u; iz < kNz; ++iz) {
        const float z0 = lerpf(kMinZ, kMaxZ, static_cast<float>(iz) / static_cast<float>(kNz));
        const float z1 = lerpf(kMinZ, kMaxZ, static_cast<float>(iz + 1u) / static_cast<float>(kNz));
        for (uint32_t ix = 0u; ix < kNx; ++ix) {
            const float x0 = lerpf(kMinX, kMaxX, static_cast<float>(ix) / static_cast<float>(kNx));
            const float x1 = lerpf(kMinX, kMaxX, static_cast<float>(ix + 1u) / static_cast<float>(kNx));
            const Vec3 p00 = {x0, hs[iz][ix], z0};
            const Vec3 p01 = {x0, hs[iz + 1u][ix], z1};
            const Vec3 p11 = {x1, hs[iz + 1u][ix + 1u], z1};
            const Vec3 p10 = {x1, hs[iz][ix + 1u], z0};
            m.add_quad_smooth(
                p00, ns[iz][ix],           color_at(x0, z0, p00.y), x0 * 0.22f, z0 * 0.22f,
                p01, ns[iz + 1u][ix],      color_at(x0, z1, p01.y), x0 * 0.22f, z1 * 0.22f,
                p11, ns[iz + 1u][ix + 1u], color_at(x1, z1, p11.y), x1 * 0.22f, z1 * 0.22f,
                p10, ns[iz][ix + 1u],      color_at(x1, z0, p10.y), x1 * 0.22f, z0 * 0.22f,
                {0.0f, 1.0f, 0.0f});
        }
    }

    // Add carved limestone coastal cliff outcrops outside the walkable zone flanking the fortress
    const Color4 c_rock_hi {0.58f, 0.54f, 0.46f, 1.0f};
    const Color4 c_rock_lo {0.35f, 0.34f, 0.31f, 1.0f};
    m.add_frustum_box({-14.2f, -0.6f, 10.6f}, 2.4f, 3.2f, 1.4f, 2.0f, 2.3f, {0.05f, 0.20f, -0.08f}, c_rock_lo, c_rock_hi, c_rock_lo);
    m.add_frustum_box({ 14.2f, -0.6f, 10.8f}, 2.5f, 3.0f, 1.5f, 1.9f, 2.5f, {-0.04f, -0.22f, 0.09f}, c_rock_lo, c_rock_hi, c_rock_lo);
    m.add_frustum_box({-13.2f, -0.8f, 16.0f}, 2.6f, 2.1f, 1.3f, 1.2f, 3.1f, {0.08f, 0.40f, -0.06f}, c_rock_lo, c_rock_hi, c_rock_lo);
    m.add_frustum_box({ 13.2f, -0.8f, 16.0f}, 2.6f, 2.1f, 1.4f, 1.1f, 2.9f, {0.06f, -0.35f, 0.08f}, c_rock_lo, c_rock_hi, c_rock_lo);
    return m.upload(ctx);
}

// ============================================================================
// 4. Fortress Courtyard (top y=1.8, X[-11.5..11.5], Z[5.5..16.5], ramp X[-4..4], Z[0..5.5])
// ============================================================================

inline uint32_t build_mesh_fortress_courtyard(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_top    {0.96f, 0.94f, 0.89f, 1.0f}; // bright neutral so tex_cobble multiplies cleanly!
    const Color4 c_wall   {0.84f, 0.77f, 0.63f, 1.0f};
    const Color4 c_wall_d {0.66f, 0.60f, 0.49f, 1.0f};
    const Color4 c_trim   {0.90f, 0.84f, 0.71f, 1.0f};

    constexpr float kTopY = kCourtyardY; // 1.8f
    constexpr float kBotY = -0.85f;
    constexpr float kX0 = -11.5f, kX1 = 11.5f;
    constexpr float kZ0 = 5.5f, kZ1 = 16.5f;

    // Courtyard top deck (tileable cobble UVs)
    m.add_quad_flat({kX0, kTopY, kZ0}, {kX0, kTopY, kZ1}, {kX1, kTopY, kZ1}, {kX1, kTopY, kZ0},
                    {0.0f, 1.0f, 0.0f}, c_top, kX0 * 0.25f, kZ0 * 0.25f, kX1 * 0.25f, kZ1 * 0.25f);
    // Retaining battered masonry walls (front left, front right, sides, back)
    const float batter = 0.55f;
    // Front Left (-Z)
    m.add_quad_flat({kX0 - batter, kBotY, kZ0 - batter}, {kX0, kTopY, kZ0}, {-4.0f, kTopY, kZ0}, {-4.0f, kBotY, kZ0 - batter},
                    {0.0f, 0.15f, -1.0f}, c_wall, 0.0f, 1.0f, 2.0f, 0.0f);
    // Front Right (-Z)
    m.add_quad_flat({4.0f, kBotY, kZ0 - batter}, {4.0f, kTopY, kZ0}, {kX1, kTopY, kZ0}, {kX1 + batter, kBotY, kZ0 - batter},
                    {0.0f, 0.15f, -1.0f}, c_wall, 0.0f, 1.0f, 2.0f, 0.0f);
    // Left wall (-X)
    m.add_quad_flat({kX0 - batter, kBotY, kZ1 + batter}, {kX0, kTopY, kZ1}, {kX0, kTopY, kZ0}, {kX0 - batter, kBotY, kZ0 - batter},
                    {-1.0f, 0.15f, 0.0f}, col_tint(c_wall, 0.90f), 0.0f, 1.0f, 3.0f, 0.0f);
    // Right wall (+X)
    m.add_quad_flat({kX1 + batter, kBotY, kZ0 - batter}, {kX1, kTopY, kZ0}, {kX1, kTopY, kZ1}, {kX1 + batter, kBotY, kZ1 + batter},
                    {1.0f, 0.15f, 0.0f}, col_tint(c_wall, 0.94f), 0.0f, 1.0f, 3.0f, 0.0f);
    // Back wall (+Z)
    m.add_quad_flat({kX1 + batter, kBotY, kZ1 + batter}, {kX1, kTopY, kZ1}, {kX0, kTopY, kZ1}, {kX0 - batter, kBotY, kZ1 + batter},
                    {0.0f, 0.15f, 1.0f}, col_tint(c_wall, 0.85f), 0.0f, 1.0f, 5.5f, 0.0f);

    // Carved projecting stone string-course cornice lip around deck perimeter
    m.add_box({-7.85f, kTopY - 0.16f, kZ0 - 0.10f}, {3.85f, 0.16f, 0.22f}, {0.0f, 0.0f, 0.0f}, c_trim);
    m.add_box({ 7.85f, kTopY - 0.16f, kZ0 - 0.10f}, {3.85f, 0.16f, 0.22f}, {0.0f, 0.0f, 0.0f}, c_trim);
    m.add_box({kX0 - 0.10f, kTopY - 0.16f, 11.0f}, {0.22f, 0.16f, 5.7f}, {0.0f, 0.0f, 0.0f}, c_trim);
    m.add_box({kX1 + 0.10f, kTopY - 0.16f, 11.0f}, {0.22f, 0.16f, 5.7f}, {0.0f, 0.0f, 0.0f}, c_trim);
    m.add_box({0.0f, kTopY - 0.16f, kZ1 + 0.10f}, {11.7f, 0.16f, 0.22f}, {0.0f, 0.0f, 0.0f}, c_trim);

    // Low perimeter curb along outer flanks & rear (front z=5.5 kept open for merlons & ramp)
    m.add_box({kX0 + 0.24f, kTopY + 0.20f, 11.0f}, {0.26f, 0.20f, 5.5f}, {0.0f, 0.0f, 0.0f}, c_trim);
    m.add_box({kX1 - 0.24f, kTopY + 0.20f, 11.0f}, {0.26f, 0.20f, 5.5f}, {0.0f, 0.0f, 0.0f}, c_trim);
    m.add_box({0.0f, kTopY + 0.22f, kZ1 - 0.24f}, {11.5f, 0.22f, 0.26f}, {0.0f, 0.0f, 0.0f}, c_trim);

    // Sloped masonry buttresses flanking retaining walls
    const float front_bx[4] = {-11.0f, -6.6f, 6.6f, 11.0f};
    for (float bx : front_bx) {
        m.add_frustum_box({bx, kBotY, kZ0 - 0.48f}, 0.72f, 0.85f, 0.56f, 0.46f, kTopY - kBotY - 0.12f,
                          {0.0f, 0.0f, 0.0f}, c_wall_d, c_trim, c_wall_d);
    }
    const float side_bz[3] = {7.5f, 11.2f, 14.9f};
    for (float bz : side_bz) {
        m.add_frustum_box({kX0 - 0.48f, kBotY, bz}, 0.85f, 0.72f, 0.46f, 0.56f, kTopY - kBotY - 0.12f,
                          {0.0f, 0.0f, 0.0f}, c_wall_d, c_trim, c_wall_d);
        m.add_frustum_box({kX1 + 0.48f, kBotY, bz}, 0.85f, 0.72f, 0.46f, 0.56f, kTopY - kBotY - 0.12f,
                          {0.0f, 0.0f, 0.0f}, c_wall_d, c_trim, c_wall_d);
    }
    const float back_bx[3] = {-6.5f, 0.0f, 6.5f};
    for (float bx : back_bx) {
        m.add_frustum_box({bx, kBotY, kZ1 + 0.48f}, 0.75f, 0.85f, 0.55f, 0.46f, kTopY - kBotY - 0.12f,
                          {0.0f, 0.0f, 0.0f}, c_wall_d, c_trim, c_wall_d);
    }

    // Sloped stone entry ramp: X[-4..4], Z[0..5.5], Y slopes 0.0 -> 1.8
    const Vec3 r_n = v3_norm({0.0f, kRampEndZ - kRampStartZ, -kTopY});
    m.add_quad_flat({-kRampHalfW, 0.0f, kRampStartZ}, {-kRampHalfW, kTopY, kRampEndZ},
                    { kRampHalfW, kTopY, kRampEndZ},  { kRampHalfW, 0.0f, kRampStartZ},
                    r_n, c_top, -kRampHalfW * 0.25f, 0.0f, kRampHalfW * 0.25f, 1.5f);
    // Solid ramp cheek-walls + stepped side parapet curbs + front entry gate bollards
    for (int side = -1; side <= 1; side += 2) {
        const float sx = static_cast<float>(side);
        const float x_in = sx * kRampHalfW;
        const float x_out = sx * (kRampHalfW + 0.56f);
        // Inner cheek vertical face (full curb height so zero hollow gap)
        m.add_quad_flat({x_in, kBotY, kRampStartZ}, {x_in, 0.44f, kRampStartZ},
                        {x_in, kTopY + 0.44f, kRampEndZ}, {x_in, kBotY, kRampEndZ},
                        {-sx, 0.0f, 0.0f}, c_wall_d);
        // Outer cheek face
        m.add_quad_flat({x_out, kBotY, kRampEndZ},   {x_out, kTopY + 0.44f, kRampEndZ},
                        {x_out, 0.44f, kRampStartZ}, {x_out, kBotY, kRampStartZ},
                        {sx, 0.0f, 0.0f}, c_wall);
        // Cheek front (-Z) & back (+Z) end caps
        m.add_quad_flat({minf(x_in, x_out), kBotY, kRampStartZ}, {minf(x_in, x_out), 0.44f, kRampStartZ},
                        {maxf(x_in, x_out), 0.44f, kRampStartZ}, {maxf(x_in, x_out), kBotY, kRampStartZ},
                        {0.0f, 0.0f, -1.0f}, c_wall);
        m.add_quad_flat({maxf(x_in, x_out), kBotY, kRampEndZ}, {maxf(x_in, x_out), kTopY + 0.44f, kRampEndZ},
                        {minf(x_in, x_out), kTopY + 0.44f, kRampEndZ}, {minf(x_in, x_out), kBotY, kRampEndZ},
                        {0.0f, 0.0f, 1.0f}, c_wall_d);
        // Top sloped coping cap
        m.add_quad_flat({minf(x_in, x_out), 0.44f, kRampStartZ},
                        {minf(x_in, x_out), kTopY + 0.44f, kRampEndZ},
                        {maxf(x_in, x_out), kTopY + 0.44f, kRampEndZ},
                        {maxf(x_in, x_out), 0.44f, kRampStartZ},
                        r_n, c_trim);
        // Entry gate stone pillar at ramp foot
        const float px = sx * (kRampHalfW + 0.36f);
        m.add_frustum_box({px, -0.35f, 0.20f}, 0.58f, 0.58f, 0.50f, 0.50f, 1.55f,
                          {0.0f, 0.0f, 0.0f}, c_wall, c_trim, c_wall_d);
        m.add_frustum_box({px, 1.20f, 0.20f}, 0.62f, 0.62f, 0.14f, 0.14f, 0.38f,
                          {0.0f, 0.0f, 0.0f}, c_trim, c_trim, c_wall_d);
    }
    return m.upload(ctx);
}

// ============================================================================
// 5. Octagonal Striped Lighthouse (base y=0, lantern mount at y=8.42m)
// ============================================================================

inline uint32_t build_mesh_lighthouse(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_plinth {0.66f, 0.63f, 0.56f, 1.0f};
    const Color4 c_trim   {0.82f, 0.78f, 0.68f, 1.0f};
    const Color4 c_white  {0.96f, 0.94f, 0.89f, 1.0f};
    const Color4 c_red    {0.84f, 0.17f, 0.14f, 1.0f};
    const Color4 c_iron   {0.18f, 0.20f, 0.24f, 1.0f};
    const Color4 c_wood   {0.40f, 0.23f, 0.11f, 1.0f};
    const Color4 c_glass  {0.14f, 0.20f, 0.28f, 1.0f};
    const Color4 c_gold   {0.94f, 0.74f, 0.22f, 1.0f};

    constexpr uint32_t kOct = 8u;
    constexpr float kPhase = kPi / 8.0f;

    // Stepped octagonal cut-stone plinth
    m.add_prism_y({0.0f, 0.0f, 0.0f}, 2.42f, 2.26f, 0.45f, kOct, {0.0f, 0.0f, 0.0f}, col_tint(c_plinth, 0.88f), c_plinth, true, true, false, kPhase);
    m.add_prism_y({0.0f, 0.45f, 0.0f}, 2.16f, 1.98f, 0.90f, kOct, {0.0f, 0.0f, 0.0f}, c_plinth, c_trim, false, true, false, kPhase);
    // Stone entry steps & recessed arched wooden door facing -Z
    m.add_box({0.0f, 0.14f, -2.35f}, {0.82f, 0.14f, 0.36f}, {0.0f, 0.0f, 0.0f}, c_plinth);
    m.add_box({0.0f, 0.36f, -2.14f}, {0.72f, 0.12f, 0.24f}, {0.0f, 0.0f, 0.0f}, c_trim);
    m.add_box({0.0f, 1.15f, -1.86f}, {0.58f, 0.76f, 0.18f}, {0.0f, 0.0f, 0.0f}, c_trim);
    m.add_box({0.0f, 1.12f, -1.94f}, {0.42f, 0.68f, 0.10f}, {0.0f, 0.0f, 0.0f}, c_wood);
    m.add_box({0.0f, 1.88f, -1.90f}, {0.60f, 0.18f, 0.18f}, {0.0f, 0.0f, 0.0f}, c_trim);
    // Iron hinges & brass door ring
    m.add_box({-0.22f, 1.36f, -2.01f}, {0.16f, 0.032f, 0.015f}, {0.0f, 0.0f, 0.0f}, c_iron);
    m.add_box({-0.22f, 0.86f, -2.01f}, {0.16f, 0.032f, 0.015f}, {0.0f, 0.0f, 0.0f}, c_iron);
    m.add_ellipsoid({0.20f, 1.10f, -2.02f}, {0.045f, 0.045f, 0.025f}, 4u, 6u, c_gold, c_gold);

    // 5 alternating red-and-white tapered octagonal bands (y=1.35..8.00m)
    const uint32_t kBands = 5u;
    const float y_start = 1.35f;
    const float band_h = 1.33f;
    for (uint32_t bi = 0u; bi < kBands; ++bi) {
        const float t0 = static_cast<float>(bi) / static_cast<float>(kBands);
        const float t1 = static_cast<float>(bi + 1u) / static_cast<float>(kBands);
        const float r0 = lerpf(1.90f, 1.18f, t0);
        const float r1 = lerpf(1.90f, 1.18f, t1);
        const float yb = y_start + static_cast<float>(bi) * band_h;
        const Color4 c = (bi & 1u) ? c_red : c_white;
        m.add_prism_y({0.0f, yb, 0.0f}, r0, r1, band_h, kOct, {0.0f, 0.0f, 0.0f},
                      col_tint(c, 0.94f), col_tint(c, 1.03f), false, false, false, kPhase);
        // Tiny arched recessed windows spiraling across all 4 cardinal faces
        if (bi < 4u) {
            const float wang = static_cast<float>(bi) * (kPi * 0.5f) - kPi * 0.5f;
            const float rm = 0.5f * (r0 + r1) * 0.91f;
            const float wx = std::cos(wang) * rm;
            const float wz = std::sin(wang) * rm;
            const float wy = yb + band_h * 0.52f;
            const float yaw = -wang + kPi * 0.5f;
            m.add_box({wx, wy, wz}, {0.22f, 0.30f, 0.14f}, {0.0f, yaw, 0.0f}, c_trim);
            m.add_box({wx * 1.03f, wy, wz * 1.03f}, {0.13f, 0.22f, 0.15f}, {0.0f, yaw, 0.0f}, c_glass);
        }
    }

    // Corbelled stone cornice supporting wrap-around iron balcony gallery (y=8.00..8.42m)
    m.add_prism_y({0.0f, 7.82f, 0.0f}, 1.21f, 1.56f, 0.34f, kOct, {0.0f, 0.0f, 0.0f}, c_plinth, c_trim, false, true, false, kPhase);
    m.add_prism_y({0.0f, 8.16f, 0.0f}, 1.84f, 1.86f, 0.26f, 12u, {0.0f, 0.0f, 0.0f}, col_tint(c_iron, 0.9f), c_iron);

    // Wrap-around iron balcony guardrail + 16 balusters (y=8.42..9.26m)
    constexpr uint32_t kBal = 16u;
    constexpr float kRailR = 1.78f;
    for (uint32_t i = 0u; i < kBal; ++i) {
        const float a0 = (static_cast<float>(i) / static_cast<float>(kBal)) * 2.0f * kPi;
        const float a1 = (static_cast<float>(i + 1u) / static_cast<float>(kBal)) * 2.0f * kPi;
        const float x0 = std::cos(a0) * kRailR, z0 = std::sin(a0) * kRailR;
        const float x1 = std::cos(a1) * kRailR, z1 = std::sin(a1) * kRailR;
        const float pr = (i & 1u) ? 0.032f : 0.048f;
        m.add_beam({x0, 8.40f, z0}, {x0, 9.26f, z0}, pr, pr, 5u, c_iron, c_iron);
        m.add_beam({x0, 9.24f, z0}, {x1, 9.24f, z1}, 0.048f, 0.048f, 6u, c_iron, col_tint(c_iron, 1.25f));
        m.add_beam({x0, 8.82f, z0}, {x1, 8.82f, z1}, 0.026f, 0.026f, 5u, c_iron, c_iron);
    }

    // Center pedestal socket for rotatable lantern at y=8.42m
    m.add_prism_y({0.0f, 8.42f, 0.0f}, 1.08f, 1.08f, 0.04f, 12u, {0.0f, 0.0f, 0.0f}, c_iron, c_iron);
    return m.upload(ctx);
}

// ============================================================================
// 6. Rotatable Lighthouse Lantern Dome & Golden Beacon (mount at y=8.42m, beam +Z)
// ============================================================================

inline uint32_t build_mesh_lighthouse_lantern(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_brass  {0.92f, 0.70f, 0.22f, 1.0f};
    const Color4 c_red    {0.84f, 0.16f, 0.13f, 1.0f};
    const Color4 c_glow   {1.00f, 0.96f, 0.62f, 1.0f};
    const Color4 c_gold   {1.00f, 0.84f, 0.24f, 1.0f};
    const Color4 c_iron   {0.20f, 0.22f, 0.26f, 1.0f};

    // Brass base ring
    m.add_prism_y({0.0f, 0.0f, 0.0f}, 1.06f, 1.00f, 0.22f, 12u, {0.0f, 0.0f, 0.0f}, c_iron, c_brass);
    // 8 slim brass glass-frame mullions
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float a = (static_cast<float>(i) / 8.0f) * 2.0f * kPi + kPi / 8.0f;
        const float cx = std::cos(a) * 0.92f, cz = std::sin(a) * 0.92f;
        m.add_beam({cx, 0.20f, cz}, {cx, 1.24f, cz}, 0.042f, 0.038f, 6u, c_brass, c_gold);
    }
    // Bright golden rotating beacon core + forward (+Z) parabolic reflector dish & Fresnel lens!
    m.add_ellipsoid({0.0f, 0.72f, 0.0f}, {0.42f, 0.44f, 0.42f}, 6u, 10u, c_gold, c_glow);
    m.add_prism_y({0.0f, 0.72f, 0.10f}, 0.28f, 0.62f, 0.56f, 10u, {kPi * 0.5f, 0.0f, 0.0f}, c_gold, c_glow, false, true);
    m.add_prism_y({0.0f, 0.72f, -0.10f}, 0.30f, 0.58f, 0.38f, 10u, {-kPi * 0.5f, 0.0f, 0.0f}, c_brass, c_iron, false, true);

    // Ribbed crimson-and-brass domed cupola roof (y=1.22..1.90m)
    m.add_prism_y({0.0f, 1.20f, 0.0f}, 1.08f, 1.12f, 0.14f, 12u, {0.0f, 0.0f, 0.0f}, c_brass, c_gold);
    m.add_ellipsoid({0.0f, 1.32f, 0.0f}, {1.06f, 0.60f, 1.06f}, 6u, 12u, col_tint(c_red, 0.88f), c_red, true, 0.0f, kPi * 0.52f);
    // Lightning rod finial & brass ball
    m.add_beam({0.0f, 1.88f, 0.0f}, {0.0f, 2.26f, 0.0f}, 0.045f, 0.014f, 6u, c_brass, c_gold);
    m.add_ellipsoid({0.0f, 1.98f, 0.0f}, {0.10f, 0.10f, 0.10f}, 5u, 8u, c_brass, c_gold);
    return m.upload(ctx);
}

// ============================================================================
// 7. Coastal Watchtower (base y=0, total height ~6.45m)
// ============================================================================

inline uint32_t build_mesh_watchtower(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_stone   {0.78f, 0.72f, 0.59f, 1.0f};
    const Color4 c_stone_d {0.58f, 0.53f, 0.44f, 1.0f};
    const Color4 c_trim    {0.88f, 0.82f, 0.68f, 1.0f};
    const Color4 c_wood    {0.46f, 0.28f, 0.14f, 1.0f};
    const Color4 c_wood_d  {0.31f, 0.18f, 0.09f, 1.0f};
    const Color4 c_roof    {0.82f, 0.30f, 0.16f, 1.0f};
    const Color4 c_roof_d  {0.62f, 0.20f, 0.10f, 1.0f};
    const Color4 c_slit    {0.10f, 0.10f, 0.13f, 1.0f};
    const Color4 c_crimson {0.82f, 0.17f, 0.14f, 1.0f};
    const Color4 c_gold    {0.94f, 0.74f, 0.20f, 1.0f};

    // Battered stone foundation + 4 corner buttresses
    m.add_frustum_box({0.0f, 0.0f, 0.0f}, 1.66f, 1.66f, 1.38f, 1.38f, 1.35f, {0.0f, 0.0f, 0.0f}, c_stone_d, c_trim, c_stone_d);
    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sz = -1; sz <= 1; sz += 2) {
            m.add_frustum_box({static_cast<float>(sx) * 1.48f, 0.0f, static_cast<float>(sz) * 1.48f},
                              0.44f, 0.44f, 0.28f, 0.28f, 1.85f, {0.0f, 0.0f, 0.0f}, c_stone_d, c_trim, c_stone_d);
        }
    }
    // Tapered stone tower shaft (y=1.35..3.95m)
    m.add_frustum_box({0.0f, 1.35f, 0.0f}, 1.34f, 1.34f, 1.18f, 1.18f, 2.60f, {0.0f, 0.0f, 0.0f}, c_stone, c_trim, c_stone_d);
    // Recessed wooden door on -Z + dark arrow-slit windows
    m.add_box({0.0f, 0.72f, -1.48f}, {0.42f, 0.62f, 0.14f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
    m.add_box({0.0f, 1.36f, -1.44f}, {0.52f, 0.10f, 0.18f}, {0.0f, 0.0f, 0.0f}, c_trim);
    for (uint32_t fi = 0u; fi < 4u; ++fi) {
        const float a = static_cast<float>(fi) * (kPi * 0.5f);
        const Vec3 wp = v3_rot_y({0.0f, 2.65f, -1.24f}, a);
        m.add_box(wp, {0.10f, 0.34f, 0.10f}, {0.0f, a, 0.0f}, c_slit);
        m.add_box(v3_rot_y({0.0f, 2.65f, -1.22f}, a), {0.22f, 0.08f, 0.10f}, {0.0f, a, 0.0f}, c_slit);
    }
    // Timber corbel beams + overhanging lookout gallery deck (y=3.95..4.18m)
    for (int i = -1; i <= 1; ++i) {
        const float off = static_cast<float>(i) * 0.78f;
        m.add_box({off, 3.84f, 0.0f}, {0.10f, 0.12f, 1.56f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
        m.add_box({0.0f, 3.84f, off}, {1.56f, 0.12f, 0.10f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
    }
    m.add_box({0.0f, 4.06f, 0.0f}, {1.76f, 0.12f, 1.76f}, {0.0f, 0.0f, 0.0f}, c_wood);
    // Timber waist-high railings + hanging bastion shields + 4 tall corner posts
    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sz = -1; sz <= 1; sz += 2) {
            const float px = static_cast<float>(sx) * 1.58f;
            const float pz = static_cast<float>(sz) * 1.58f;
            m.add_box({px, 4.78f, pz}, {0.11f, 0.68f, 0.11f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
        }
    }
    m.add_box({0.0f, 4.46f, -1.62f}, {1.62f, 0.30f, 0.07f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
    m.add_box({0.0f, 4.46f,  1.62f}, {1.62f, 0.30f, 0.07f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
    m.add_box({-1.62f, 4.46f, 0.0f}, {0.07f, 0.30f, 1.62f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
    m.add_box({ 1.62f, 4.46f, 0.0f}, {0.07f, 0.30f, 1.62f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
    // Decorative round fortress crest shields on gallery sides
    for (uint32_t fi = 0u; fi < 4u; ++fi) {
        const float a = static_cast<float>(fi) * (kPi * 0.5f);
        const Vec3 sp = v3_rot_y({0.0f, 4.46f, -1.72f}, a);
        m.add_ellipsoid(sp, {0.26f, 0.26f, 0.06f}, 4u, 8u, c_crimson, c_crimson);
        m.add_ellipsoid(v3_rot_y({0.0f, 4.46f, -1.76f}, a), {0.10f, 0.10f, 0.04f}, 4u, 6u, c_gold, c_gold);
    }
    // Overhanging pitched pyramidal terracotta tile roof (y=5.32..6.36m)
    m.add_frustum_box({0.0f, 5.26f, 0.0f}, 2.18f, 2.18f, 1.38f, 1.38f, 0.44f, {0.0f, 0.0f, 0.0f}, c_roof_d, c_roof, c_wood_d);
    m.add_frustum_box({0.0f, 5.66f, 0.0f}, 1.48f, 1.48f, 0.68f, 0.68f, 0.44f, {0.0f, 0.0f, 0.0f}, c_roof, col_tint(c_roof, 1.06f), c_roof_d);
    m.add_frustum_box({0.0f, 6.06f, 0.0f}, 0.78f, 0.78f, 0.06f, 0.06f, 0.38f, {0.0f, 0.0f, 0.0f}, c_roof, c_gold, c_roof_d);
    // Brass peak ball finial
    m.add_ellipsoid({0.0f, 6.46f, 0.0f}, {0.14f, 0.14f, 0.14f}, 5u, 8u, c_gold, c_gold);
    return m.upload(ctx);
}

// ============================================================================
// 8. Wooden Pier (centered at origin, deck top y=0.15m, W=4.2m, Z[-5.25..5.25])
//    Place at (0.0f, 0.0f, -18.75f) -> world Z[-13.5..-24.0]
// ============================================================================

inline uint32_t build_mesh_wooden_pier(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_plank_a {0.82f, 0.66f, 0.44f, 1.0f}; // bright warm oak (plays nicely with or without tex_wood_plank)
    const Color4 c_plank_b {0.72f, 0.56f, 0.36f, 1.0f};
    const Color4 c_beam    {0.44f, 0.28f, 0.15f, 1.0f};
    const Color4 c_piling  {0.34f, 0.22f, 0.12f, 1.0f};
    const Color4 c_iron    {0.18f, 0.19f, 0.22f, 1.0f};
    const Color4 c_rope    {0.82f, 0.73f, 0.50f, 1.0f};

    // Longitudinal oak stringers supporting deck
    m.add_box({-1.65f, -0.06f, 0.0f}, {0.18f, 0.12f, 5.20f}, {0.0f, 0.0f, 0.0f}, c_beam);
    m.add_box({ 0.00f, -0.06f, 0.0f}, {0.18f, 0.12f, 5.20f}, {0.0f, 0.0f, 0.0f}, c_beam);
    m.add_box({ 1.65f, -0.06f, 0.0f}, {0.18f, 0.12f, 5.20f}, {0.0f, 0.0f, 0.0f}, c_beam);

    // 22 chamfered cross-planks, top strictly at y = 0.15f
    constexpr uint32_t kPlanks = 22u;
    const float total_len = 10.50f;
    const float pitch = total_len / static_cast<float>(kPlanks);
    for (uint32_t i = 0u; i < kPlanks; ++i) {
        const float zc = -5.25f + (static_cast<float>(i) + 0.5f) * pitch;
        const float var = 0.92f + 0.12f * hash_f01(static_cast<int32_t>(i), 5, 811u);
        const float hw = 2.08f + ((i % 3u == 0u) ? 0.04f : -0.02f);
        const Color4 c = col_tint((i & 1u) ? c_plank_a : c_plank_b, var);
        m.add_box_xform({0.0f, 0.095f, zc}, {hw, 0.055f, pitch * 0.44f}, {0.0f, 0.0f, 0.0f}, c, 0.40f);
    }

    // Side edge curb rails
    m.add_box_xform({-1.98f, 0.18f, 0.0f}, {0.11f, 0.055f, 5.20f}, {0.0f, 0.0f, 0.0f}, c_beam, 0.35f);
    m.add_box_xform({ 1.98f, 0.18f, 0.0f}, {0.11f, 0.055f, 5.20f}, {0.0f, 0.0f, 0.0f}, c_beam, 0.35f);

    // 5 pairs of vertical round pilings dipping to y=-2.2m & rising as mooring bollards (y=0.92m)
    const float pz[5] = {-4.90f, -2.45f, 0.0f, 2.45f, 4.90f};
    for (uint32_t i = 0u; i < 5u; ++i) {
        for (int s = -1; s <= 1; s += 2) {
            const float px = static_cast<float>(s) * 1.92f;
            m.add_prism_y({px, -2.20f, pz[i]}, 0.22f, 0.20f, 3.08f, 10u, {0.0f, 0.0f, 0.0f},
                          col_tint(c_piling, 0.65f), c_piling);
            // Rounded bollard cap + iron band + hemp mooring rope coil
            m.add_prism_y({px, 0.72f, pz[i]}, 0.215f, 0.215f, 0.08f, 10u, {0.0f, 0.0f, 0.0f}, c_iron, c_iron);
            m.add_ellipsoid({px, 0.88f, pz[i]}, {0.20f, 0.09f, 0.20f}, 4u, 10u, c_piling, c_beam);
            if (i == 0u || i == 2u) {
                m.add_prism_y({px, 0.44f, pz[i]}, 0.235f, 0.235f, 0.14f, 10u, {0.0f, 0.0f, 0.0f}, c_rope, col_tint(c_rope, 1.06f));
            }
        }
        // Underwater cross-brace & timber diagonal struts
        m.add_beam({-1.92f, -0.55f, pz[i]}, {1.92f, -0.55f, pz[i]}, 0.10f, 0.10f, 6u, c_piling, c_piling);
        m.add_beam({-1.92f, -0.95f, pz[i]}, {0.0f, -0.10f, pz[i]}, 0.08f, 0.08f, 6u, c_beam, c_beam);
        m.add_beam({ 1.92f, -0.95f, pz[i]}, {0.0f, -0.10f, pz[i]}, 0.08f, 0.08f, 6u, c_beam, c_beam);
    }

    // Sagging catenary hemp rope railings between side bollards (sea end & shore end left open)
    for (int s = -1; s <= 1; s += 2) {
        const float px = static_cast<float>(s) * 1.92f;
        for (uint32_t i = 0u; i < 4u; ++i) {
            Vec3 prev = {px, 0.72f, pz[i]};
            for (uint32_t seg = 1u; seg <= 4u; ++seg) {
                const float t = static_cast<float>(seg) / 4.0f;
                const Vec3 cur = {px, 0.72f - 0.16f * std::sin(t * kPi), lerpf(pz[i], pz[i + 1u], t)};
                m.add_beam(prev, cur, 0.042f, 0.042f, 5u, c_rope, col_tint(c_rope, 1.06f));
                prev = cur;
            }
        }
    }
    return m.upload(ctx);
}

// ============================================================================
// 9. Sculpted Pirate Galleon Ship
//    EXACT ORIENTATION: Bow/Bowsprit faces +Z, Stern Castle at -Z, Port -X, Starboard +X
//    Waterline sits at local y = 0.0 (keel at y=-1.45, mainmast top y=10.6m, length ~14.8m)
// ============================================================================

inline uint32_t build_mesh_galleon_ship(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_hull_dk {0.26f, 0.15f, 0.08f, 1.0f};
    const Color4 c_hull    {0.44f, 0.25f, 0.12f, 1.0f};
    const Color4 c_hull_hi {0.56f, 0.34f, 0.16f, 1.0f};
    const Color4 c_deck    {0.64f, 0.44f, 0.24f, 1.0f};
    const Color4 c_gold    {0.96f, 0.76f, 0.20f, 1.0f};
    const Color4 c_crimson {0.82f, 0.15f, 0.13f, 1.0f};
    const Color4 c_mast    {0.50f, 0.32f, 0.16f, 1.0f};
    const Color4 c_sail    {0.96f, 0.92f, 0.80f, 1.0f};
    const Color4 c_sail_sh {0.84f, 0.78f, 0.65f, 1.0f};
    const Color4 c_win     {1.00f, 0.86f, 0.36f, 1.0f};
    const Color4 c_brass   {0.90f, 0.68f, 0.22f, 1.0f};
    const Color4 c_rope    {0.72f, 0.60f, 0.38f, 1.0f};
    const Color4 c_iron    {0.18f, 0.19f, 0.22f, 1.0f};

    // 10 longitudinal loft stations from stern (-6.0) to sharp bow (+5.8)
    struct Station { float z; float beam_top; float beam_wl; float y_gun; float y_keel; };
    const Station st[10] = {
        {-6.0f, 1.85f, 1.35f, 3.05f, -0.70f}, // wide transom stern
        {-4.6f, 2.15f, 1.78f, 2.85f, -1.15f},
        {-2.8f, 2.40f, 2.12f, 2.40f, -1.42f},
        {-1.0f, 2.50f, 2.24f, 1.92f, -1.45f}, // midships waist
        { 0.8f, 2.48f, 2.20f, 1.88f, -1.45f},
        { 2.4f, 2.30f, 1.96f, 2.12f, -1.35f},
        { 3.8f, 1.78f, 1.40f, 2.42f, -1.10f},
        { 4.9f, 1.02f, 0.70f, 2.60f, -0.72f},
        { 5.6f, 0.34f, 0.18f, 2.72f, -0.25f},
        { 6.0f, 0.04f, 0.02f, 2.78f,  0.10f}  // sharp prow stem
    };

    for (uint32_t i = 0u; i < 9u; ++i) {
        const Station& a = st[i];
        const Station& b = st[i + 1u];
        const float y_deck_a = a.y_gun - 0.52f;
        const float y_deck_b = b.y_gun - 0.52f;
        const float y_mid_a = 0.0f;
        const float y_mid_b = 0.0f;
        for (int side = -1; side <= 1; side += 2) {
            const float s = static_cast<float>(side);
            // Underwater lower hull (keel -> waterline)
            m.add_quad_flat({s * 0.16f, a.y_keel, a.z}, {s * a.beam_wl, y_mid_a, a.z},
                            {s * b.beam_wl, y_mid_b, b.z}, {s * 0.16f, b.y_keel, b.z},
                            {s * 0.7f, -0.7f, 0.0f}, c_hull_dk);
            // Mid hull oak strake (waterline -> gunwale)
            m.add_quad_flat({s * a.beam_wl, y_mid_a, a.z}, {s * a.beam_top, a.y_gun, a.z},
                            {s * b.beam_top, b.y_gun, b.z}, {s * b.beam_wl, y_mid_b, b.z},
                            {s, 0.15f, 0.0f}, (i & 1u) ? c_hull : col_tint(c_hull, 0.92f));
            // Inner bulwark wall (facing inboard)
            m.add_quad_flat({s * a.beam_top, a.y_gun, a.z}, {s * (a.beam_top - 0.22f), y_deck_a, a.z},
                            {s * (b.beam_top - 0.22f), y_deck_b, b.z}, {s * b.beam_top, b.y_gun, b.z},
                            {-s, 0.2f, 0.0f}, c_hull_dk);
            // Gold decorative wales/rub-rail stripe along outer hull
            m.add_beam({s * (a.beam_wl + 0.08f), a.y_gun - 0.78f, a.z},
                       {s * (b.beam_wl + 0.08f), b.y_gun - 0.78f, b.z}, 0.065f, 0.065f, 5u, c_gold, c_gold);
            m.add_beam({s * (a.beam_top + 0.04f), a.y_gun + 0.04f, a.z},
                       {s * (b.beam_top + 0.04f), b.y_gun + 0.04f, b.z}, 0.085f, 0.085f, 6u, c_hull_hi, c_hull_hi);
        }
        // Main weathered deck planking
        m.add_quad_flat({-(a.beam_top - 0.18f), y_deck_a, a.z}, {-(b.beam_top - 0.18f), y_deck_b, b.z},
                        { (b.beam_top - 0.18f), y_deck_b, b.z}, { (a.beam_top - 0.18f), y_deck_a, a.z},
                        {0.0f, 1.0f, 0.0f}, (i & 1u) ? c_deck : col_tint(c_deck, 0.94f));
    }

    // Solid transom stern panel closing -Z
    m.add_quad_flat({-1.35f, 0.0f, -6.0f}, {1.35f, 0.0f, -6.0f},
                    { 1.85f, 3.05f, -6.0f}, {-1.85f, 3.05f, -6.0f}, {0.0f, 0.0f, -1.0f}, c_hull);
    m.add_quad_flat({-0.2f, -0.70f, -6.0f}, {0.2f, -0.70f, -6.0f},
                    { 1.35f, 0.0f, -6.0f}, {-1.35f, 0.0f, -6.0f}, {0.0f, -0.4f, -1.0f}, c_hull_dk);

    // Ornate Stern Castle / Quarterdeck cabin (z=-6.0..-2.3, rising to y=3.95m)
    m.add_frustum_box({0.0f, 2.30f, -4.25f}, 2.10f, 1.72f, 1.92f, 1.56f, 1.52f, {0.0f, 0.0f, 0.0f}, c_hull, c_deck, c_hull_dk);
    // Gold molding + upper stern taffrail
    m.add_box({0.0f, 3.88f, -5.78f}, {1.98f, 0.16f, 0.10f}, {0.0f, 0.0f, 0.0f}, c_gold);
    m.add_box({-1.92f, 3.88f, -4.25f}, {0.10f, 0.16f, 1.60f}, {0.0f, 0.0f, 0.0f}, c_gold);
    m.add_box({ 1.92f, 3.88f, -4.25f}, {0.10f, 0.16f, 1.60f}, {0.0f, 0.0f, 0.0f}, c_gold);
    // 3 glowing warm-amber stern cabin gallery windows (-Z) + quarter-gallery side windows
    for (int wx = -1; wx <= 1; ++wx) {
        const float px = static_cast<float>(wx) * 0.96f;
        m.add_box({px, 3.08f, -5.88f}, {0.34f, 0.44f, 0.10f}, {0.0f, 0.0f, 0.0f}, c_gold);
        m.add_box({px, 3.08f, -5.94f}, {0.26f, 0.36f, 0.06f}, {0.0f, 0.0f, 0.0f}, c_win);
    }
    for (int s = -1; s <= 1; s += 2) {
        const float sx = static_cast<float>(s);
        m.add_box({sx * 2.02f, 3.10f, -4.65f}, {0.08f, 0.32f, 0.28f}, {0.0f, 0.0f, 0.0f}, c_win);
        m.add_box({sx * 2.02f, 3.10f, -3.75f}, {0.08f, 0.32f, 0.28f}, {0.0f, 0.0f, 0.0f}, c_win);
        // Glowing brass stern taffrail lanterns
        m.add_prism_y({sx * 1.45f, 3.96f, -5.78f}, 0.14f, 0.18f, 0.36f, 6u, {0.0f, 0.0f, 0.0f}, c_brass, c_win);
        m.add_prism_y({sx * 1.45f, 4.32f, -5.78f}, 0.20f, 0.04f, 0.18f, 6u, {0.0f, 0.0f, 0.0f}, c_brass, c_gold);
    }

    // Raised Forecastle deck + carved golden figurehead at bow (+Z)
    m.add_frustum_box({0.0f, 2.00f, 4.05f}, 1.72f, 1.15f, 1.38f, 0.96f, 0.65f, {0.0f, 0.0f, 0.0f}, c_hull_hi, c_deck, c_hull);
    m.add_beam({-0.30f, 2.18f, 5.75f}, {0.30f, 2.18f, 5.75f}, 0.18f, 0.18f, 6u, c_gold, c_gold);
    m.add_ellipsoid({0.0f, 2.38f, 6.08f}, {0.22f, 0.34f, 0.30f}, 5u, 8u, c_brass, c_gold);

    // 6 Broadside Gun Ports + Protruding Brass Cannon Muzzles (3 port, 3 starboard)
    const float gz[3] = {-1.8f, 0.0f, 1.8f};
    for (int s = -1; s <= 1; s += 2) {
        const float sx = static_cast<float>(s);
        for (float pz : gz) {
            m.add_box({sx * 2.32f, 1.12f, pz}, {0.10f, 0.24f, 0.26f}, {0.0f, 0.0f, 0.0f}, c_crimson);
            m.add_beam({sx * 2.28f, 1.12f, pz}, {sx * 2.86f, 1.16f, pz}, 0.13f, 0.10f, 8u, c_iron, c_brass);
        }
    }

    // Forward Bowsprit Spar (+Z)
    m.add_beam({0.0f, 2.15f, 4.85f}, {0.0f, 3.80f, 8.65f}, 0.16f, 0.07f, 8u, c_mast, col_tint(c_mast, 0.9f));

    // Helper: billowing curved double-sided canvas square sail
    auto add_square_sail = [&](float cz, float y_top, float y_bot, float half_w, float belly, Color4 main_c, bool red_stripe) {
        constexpr uint32_t kCols = 6u;
        constexpr uint32_t kRows = 5u;
        for (uint32_t r = 0u; r < kRows; ++r) {
            const float v0 = static_cast<float>(r) / static_cast<float>(kRows);
            const float v1 = static_cast<float>(r + 1u) / static_cast<float>(kRows);
            const float y0 = lerpf(y_top, y_bot, v0);
            const float y1 = lerpf(y_top, y_bot, v1);
            const float bz0 = belly * std::sin(v0 * kPi);
            const float bz1 = belly * std::sin(v1 * kPi);
            const bool stripe = red_stripe && (r == 2u);
            for (uint32_t c = 0u; c < kCols; ++c) {
                const float u0 = static_cast<float>(c) / static_cast<float>(kCols);
                const float u1 = static_cast<float>(c + 1u) / static_cast<float>(kCols);
                const float x0 = lerpf(-half_w, half_w, u0);
                const float x1 = lerpf(-half_w, half_w, u1);
                const float bx0 = 0.65f + 0.35f * std::sin(u0 * kPi);
                const float bx1 = 0.65f + 0.35f * std::sin(u1 * kPi);
                const Vec3 p00 = {x0, y0, cz + bz0 * bx0};
                const Vec3 p10 = {x1, y0, cz + bz0 * bx1};
                const Vec3 p11 = {x1, y1, cz + bz1 * bx1};
                const Vec3 p01 = {x0, y1, cz + bz1 * bx0};
                Color4 fc = stripe ? c_crimson : col_lerp(main_c, c_sail_sh, v0 * 0.30f);
                m.add_quad_double(p01, p00, p10, p11, {0.0f, 0.0f, 1.0f}, fc, col_tint(fc, 0.88f));
            }
        }
    };

    // --- 3 Tall Tapered Masts ---
    // Foremast (z = +2.85)
    m.add_prism_y({0.0f, 1.85f, 2.85f}, 0.22f, 0.11f, 6.75f, 8u, {0.0f, 0.0f, 0.0f}, c_mast, col_tint(c_mast, 0.9f));
    m.add_beam({-2.55f, 5.45f, 2.98f}, {2.55f, 5.45f, 2.98f}, 0.09f, 0.07f, 6u, c_mast, c_mast);
    add_square_sail(3.04f, 5.42f, 3.30f, 2.25f, 0.92f, c_sail, false);
    m.add_beam({-1.95f, 7.65f, 2.98f}, {1.95f, 7.65f, 2.98f}, 0.07f, 0.055f, 6u, c_mast, c_mast);
    add_square_sail(3.02f, 7.62f, 5.88f, 1.72f, 0.72f, c_sail, false);

    // Mainmast (z = -0.35, tallest with crow's nest & crimson jolly pennant!)
    m.add_prism_y({0.0f, 1.35f, -0.35f}, 0.27f, 0.12f, 9.25f, 10u, {0.0f, 0.0f, 0.0f}, c_mast, col_tint(c_mast, 0.9f));
    // Crow's nest lookout basket
    m.add_prism_y({0.0f, 6.50f, -0.35f}, 0.56f, 0.72f, 0.62f, 8u, {0.0f, 0.0f, 0.0f}, c_hull_dk, c_hull_hi);
    // Main lower & topsail yards + huge billowing sails (crimson horizontal stripe on mainsail!)
    m.add_beam({-3.25f, 6.10f, -0.18f}, {3.25f, 6.10f, -0.18f}, 0.11f, 0.08f, 6u, c_mast, c_mast);
    add_square_sail(-0.10f, 6.06f, 3.25f, 2.85f, 1.25f, c_sail, true);
    m.add_beam({-2.35f, 8.95f, -0.18f}, {2.35f, 8.95f, -0.18f}, 0.08f, 0.06f, 6u, c_mast, c_mast);
    add_square_sail(-0.12f, 8.92f, 7.22f, 2.08f, 0.85f, c_sail, false);

    // Streaming crimson jolly pennant flag on mainmast peak (flying backward -Z)
    {
        Vec3 pt = {0.0f, 10.45f, -0.35f};
        Vec3 pb = {0.0f, 9.75f,  -0.35f};
        for (uint32_t fi = 1u; fi <= 5u; ++fi) {
            const float ft = static_cast<float>(fi) / 5.0f;
            const float wave_x = std::sin(ft * kPi * 2.0f) * 0.24f;
            const float hw = 0.35f * (1.0f - ft * 0.88f);
            const Vec3 ct = {wave_x, 10.10f + hw, -0.35f - ft * 2.35f};
            const Vec3 cb = {wave_x, 10.10f - hw, -0.35f - ft * 2.35f};
            m.add_quad_double(pb, pt, ct, cb, {1.0f, 0.0f, 0.0f}, c_crimson, col_tint(c_crimson, 0.86f));
            pt = ct; pb = cb;
        }
    }

    // Mizzenmast (z = -3.85) + lateen gaff sail + crimson streamer
    m.add_prism_y({0.0f, 3.60f, -3.85f}, 0.18f, 0.09f, 4.10f, 8u, {0.0f, 0.0f, 0.0f}, c_mast, col_tint(c_mast, 0.9f));
    m.add_beam({-1.85f, 6.20f, -3.70f}, {1.85f, 6.20f, -3.70f}, 0.07f, 0.055f, 6u, c_mast, c_mast);
    add_square_sail(-3.65f, 6.18f, 4.55f, 1.62f, 0.65f, c_sail, false);
    m.add_quad_double({0.0f, 7.35f, -3.85f}, {0.0f, 7.65f, -3.85f}, {0.14f, 7.50f, -5.15f}, {0.10f, 7.38f, -4.95f},
                      {1.0f, 0.0f, 0.0f}, c_crimson, col_tint(c_crimson, 0.85f));

    // Triangular billowing bow jib sail (bowsprit tip -> foremast)
    {
        const Vec3 top = {0.0f, 7.55f, 2.90f};
        const Vec3 bow = {0.0f, 3.85f, 8.40f};
        const Vec3 clew = {0.42f, 3.25f, 4.85f};
        const uint32_t a = m.push_v(bow, {1.0f, 0.1f, 0.0f}, c_sail);
        const uint32_t b = m.push_v(top, {1.0f, 0.1f, 0.0f}, c_sail);
        const uint32_t c = m.push_v(clew, {1.0f, 0.1f, 0.0f}, c_sail_sh);
        m.add_tri_oriented(a, b, c, {1.0f, 0.0f, 0.0f});
        const uint32_t d = m.push_v(bow, {-1.0f, 0.1f, 0.0f}, c_sail_sh);
        const uint32_t e = m.push_v(top, {-1.0f, 0.1f, 0.0f}, c_sail_sh);
        const uint32_t f = m.push_v(clew, {-1.0f, 0.1f, 0.0f}, c_sail);
        m.add_tri_oriented(d, e, f, {-1.0f, 0.0f, 0.0f});
    }

    // Rigging shrouds & stays tying masts together and down to hull rails
    m.add_beam({0.0f, 8.30f, 2.85f}, {0.0f, 3.75f, 8.50f}, 0.025f, 0.025f, 4u, c_rope, c_rope);
    m.add_beam({0.0f, 9.60f, -0.35f}, {0.0f, 7.80f, 2.85f}, 0.025f, 0.025f, 4u, c_rope, c_rope);
    m.add_beam({0.0f, 9.20f, -0.35f}, {0.0f, 7.10f, -3.85f}, 0.025f, 0.025f, 4u, c_rope, c_rope);
    for (int s = -1; s <= 1; s += 2) {
        const float sx = static_cast<float>(s);
        m.add_beam({0.0f, 6.60f, -0.35f}, {sx * 2.40f, 1.95f, -0.85f}, 0.028f, 0.028f, 4u, c_rope, c_rope);
        m.add_beam({0.0f, 6.60f, -0.35f}, {sx * 2.40f, 1.95f,  0.15f}, 0.028f, 0.028f, 4u, c_rope, c_rope);
        m.add_beam({0.0f, 5.45f,  2.85f}, {sx * 2.15f, 2.25f,  2.55f}, 0.026f, 0.026f, 4u, c_rope, c_rope);
        m.add_beam({0.0f, 6.20f, -3.85f}, {sx * 2.00f, 3.15f, -4.10f}, 0.024f, 0.024f, 4u, c_rope, c_rope);
    }

    return m.upload(ctx);
}

// ============================================================================
// 10. Wheeled Brass Naval Cannon (wheels at y=0, barrel pointing +Z)
// ============================================================================

inline uint32_t build_mesh_brass_cannon(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_oak   {0.50f, 0.30f, 0.14f, 1.0f};
    const Color4 c_oak_d {0.34f, 0.19f, 0.09f, 1.0f};
    const Color4 c_iron  {0.20f, 0.22f, 0.25f, 1.0f};
    const Color4 c_brass {0.88f, 0.66f, 0.20f, 1.0f};
    const Color4 c_gold  {0.98f, 0.78f, 0.26f, 1.0f};

    // Stepped oak carriage side cheeks
    for (int s = -1; s <= 1; s += 2) {
        const float sx = static_cast<float>(s) * 0.29f;
        m.add_box({sx, 0.42f, -0.02f}, {0.068f, 0.20f, 0.56f}, {0.0f, 0.0f, 0.0f}, c_oak);
        m.add_box({sx, 0.64f,  0.14f}, {0.068f, 0.11f, 0.36f}, {0.0f, 0.0f, 0.0f}, c_oak);
        m.add_box({sx, 0.56f, -0.26f}, {0.068f, 0.09f, 0.24f}, {0.0f, 0.0f, 0.0f}, c_oak_d);
    }
    // Cross-transom & axles
    m.add_box({0.0f, 0.36f, -0.04f}, {0.26f, 0.10f, 0.44f}, {0.0f, 0.0f, 0.0f}, c_oak_d);
    m.add_beam({-0.52f, 0.24f,  0.34f}, {0.52f, 0.24f,  0.34f}, 0.065f, 0.065f, 6u, c_oak_d, c_oak_d);
    m.add_beam({-0.52f, 0.24f, -0.36f}, {0.52f, 0.24f, -0.36f}, 0.065f, 0.065f, 6u, c_oak_d, c_oak_d);

    // 4 spoked wooden naval wheels (resting cleanly at y=0.0f!)
    const float wz[2] = {-0.36f, 0.34f};
    for (int s = -1; s <= 1; s += 2) {
        const float wx = static_cast<float>(s) * 0.44f;
        for (float pz : wz) {
            // Wheel hub + outer wooden/iron rim + 6 spokes
            m.add_beam({wx - 0.06f, 0.24f, pz}, {wx + 0.06f, 0.24f, pz}, 0.08f, 0.08f, 8u, c_brass, c_brass);
            for (uint32_t k = 0u; k < 10u; ++k) {
                const float a0 = (static_cast<float>(k) / 10.0f) * 2.0f * kPi;
                const float a1 = (static_cast<float>(k + 1u) / 10.0f) * 2.0f * kPi;
                const Vec3 r0 = {wx, 0.24f + std::sin(a0) * 0.21f, pz + std::cos(a0) * 0.21f};
                const Vec3 r1 = {wx, 0.24f + std::sin(a1) * 0.21f, pz + std::cos(a1) * 0.21f};
                m.add_beam(r0, r1, 0.036f, 0.036f, 5u, c_iron, c_oak);
            }
            for (uint32_t k = 0u; k < 6u; ++k) {
                const float a = (static_cast<float>(k) / 6.0f) * 2.0f * kPi;
                m.add_beam({wx, 0.24f, pz},
                           {wx, 0.24f + std::sin(a) * 0.20f, pz + std::cos(a) * 0.20f},
                           0.022f, 0.020f, 5u, c_oak, c_oak_d);
            }
        }
    }

    // Tapered heavy brass-and-iron barrel tilted slightly upward (~7 deg) pointing +Z
    const Vec3 b_rear = {0.0f, 0.68f, -0.60f};
    const Vec3 b_mid  = {0.0f, 0.77f,  0.14f};
    const Vec3 b_tip  = {0.0f, 0.89f,  1.06f};
    m.add_ellipsoid({0.0f, 0.66f, -0.72f}, {0.095f, 0.095f, 0.10f}, 5u, 8u, c_brass, c_gold); // cascabel knob
    m.add_beam(b_rear, b_mid, 0.22f, 0.18f, 12u, c_iron, c_brass);
    m.add_beam(b_mid,  b_tip, 0.18f, 0.14f, 12u, c_brass, c_gold);
    // Decorative reinforcing astragal rings & flared muzzle swell
    m.add_beam({0.0f, 0.70f, -0.44f}, {0.0f, 0.71f, -0.36f}, 0.24f, 0.24f, 12u, c_gold, c_gold);
    m.add_beam({0.0f, 0.77f,  0.12f}, {0.0f, 0.78f,  0.19f}, 0.205f, 0.205f, 12u, c_gold, c_gold);
    m.add_beam({0.0f, 0.875f, 0.94f}, {0.0f, 0.895f, 1.07f}, 0.175f, 0.195f, 12u, c_gold, c_brass);
    // Dark recessed bore inside muzzle
    m.add_beam({0.0f, 0.888f, 1.04f}, {0.0f, 0.892f, 1.075f}, 0.105f, 0.105f, 10u,
               {0.05f, 0.04f, 0.04f, 1.0f}, {0.05f, 0.04f, 0.04f, 1.0f}, false, true);
    // Trunnion bar
    m.add_beam({-0.38f, 0.76f, 0.14f}, {0.38f, 0.76f, 0.14f}, 0.055f, 0.055f, 8u, c_brass, c_brass);
    return m.upload(ctx);
}

// ============================================================================
// 11. Curved Tropical Palm Tree (base y=0, 7 arching V-folded fronds + 3 coconuts)
// ============================================================================

inline uint32_t build_mesh_palm_tree(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_bark_a  {0.46f, 0.30f, 0.16f, 1.0f};
    const Color4 c_bark_b  {0.34f, 0.21f, 0.11f, 1.0f};
    const Color4 c_coco    {0.28f, 0.16f, 0.08f, 1.0f};
    const Color4 c_frond_a {0.22f, 0.62f, 0.18f, 1.0f};
    const Color4 c_frond_b {0.42f, 0.74f, 0.20f, 1.0f};
    const Color4 c_frond_d {0.14f, 0.44f, 0.12f, 1.0f};

    // Curved segmented trunk (10 stacked tapered rings)
    constexpr uint32_t kSegs = 10u;
    Vec3 prev = {0.0f, -0.05f, 0.0f};
    for (uint32_t i = 1u; i <= kSegs; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(kSegs);
        const float t0 = static_cast<float>(i - 1u) / static_cast<float>(kSegs);
        const Vec3 cur = {
            std::sin(t * kPi * 0.55f) * 0.92f,
            t * 5.45f,
            std::sin(t * kPi * 0.50f) * 0.38f
        };
        const float r0 = lerpf(0.38f, 0.16f, t0);
        const float r1 = lerpf(0.38f, 0.16f, t) * 0.86f; // subtle bark collar ridge!
        m.add_beam(prev, cur, r0, r1, 8u, (i & 1u) ? c_bark_a : c_bark_b, c_bark_a);
        prev = cur;
    }
    const Vec3 crown = prev;

    // 3 brown coconuts tucked beneath the frond cluster
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        const float ca = static_cast<float>(ci) * (2.0f * kPi / 3.0f) + 0.4f;
        m.add_ellipsoid({crown.x + std::cos(ca) * 0.21f, crown.y - 0.18f, crown.z + std::sin(ca) * 0.21f},
                        {0.14f, 0.15f, 0.14f}, 5u, 7u, col_tint(c_coco, 0.8f), c_coco);
    }

    // 7 arching V-folded double-sided palm fronds
    constexpr uint32_t kFronds = 7u;
    for (uint32_t fi = 0u; fi < kFronds; ++fi) {
        const float ang = (static_cast<float>(fi) / static_cast<float>(kFronds)) * 2.0f * kPi + 0.25f;
        const float dir_x = std::cos(ang), dir_z = std::sin(ang);
        const float side_x = -dir_z, side_z = dir_x;
        const float len = 2.65f + ((fi & 1u) ? 0.35f : 0.0f);
        const float rise = 0.92f + ((fi % 3u == 0u) ? 0.32f : 0.0f);

        Vec3 sp_prev = crown;
        Vec3 l_prev = crown;
        Vec3 r_prev = crown;
        for (uint32_t s = 1u; s <= 5u; ++s) {
            const float st = static_cast<float>(s) / 5.0f;
            const float dist = st * len;
            const float arch_y = rise * std::sin(st * kPi * 0.72f) - st * st * 1.45f;
            const float half_w = (s == 5u) ? 0.03f : (0.48f * std::sin(st * kPi * 0.90f) + 0.06f);
            const Vec3 sp = {crown.x + dir_x * dist, crown.y + arch_y, crown.z + dir_z * dist};
            const Vec3 lf = {sp.x + side_x * half_w, sp.y - half_w * 0.34f, sp.z + side_z * half_w};
            const Vec3 rf = {sp.x - side_x * half_w, sp.y - half_w * 0.34f, sp.z - side_z * half_w};
            const Color4 fc = col_lerp(c_frond_b, c_frond_a, st);
            const Color4 bc = col_lerp(c_frond_a, c_frond_d, st);
            const Vec3 up = v3_norm({dir_x * 0.15f, 1.0f, dir_z * 0.15f});
            m.add_quad_double(sp_prev, l_prev, lf, sp, up, fc, bc);
            m.add_quad_double(r_prev, sp_prev, sp, rf, up, fc, bc);
            sp_prev = sp; l_prev = lf; r_prev = rf;
        }
    }
    return m.upload(ctx);
}

// ============================================================================
// 12. Framed Wooden Cargo Crate (half-extents 0.55, 0.55, 0.55)
// ============================================================================

inline uint32_t build_mesh_crate(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_panel {0.72f, 0.50f, 0.27f, 1.0f};
    const Color4 c_frame {0.50f, 0.32f, 0.15f, 1.0f};
    const Color4 c_iron  {0.20f, 0.21f, 0.24f, 1.0f};

    // Inner recessed oak plank core
    m.add_box_xform({0.0f, 0.0f, 0.0f}, {0.485f, 0.485f, 0.485f}, {0.0f, 0.0f, 0.0f}, c_panel, 0.90f);

    // 12 outer raised wooden frame rails spanning exact [-0.55..0.55]
    constexpr float kE = 0.495f;
    constexpr float kT = 0.055f;
    for (int a = -1; a <= 1; a += 2) {
        for (int b = -1; b <= 1; b += 2) {
            const float fa = static_cast<float>(a) * kE;
            const float fb = static_cast<float>(b) * kE;
            m.add_box({0.0f, fa, fb}, {0.55f, kT, kT}, {0.0f, 0.0f, 0.0f}, c_frame);
            m.add_box({fa, 0.0f, fb}, {kT, 0.55f, kT}, {0.0f, 0.0f, 0.0f}, c_frame);
            m.add_box({fa, fb, 0.0f}, {kT, kT, 0.55f}, {0.0f, 0.0f, 0.0f}, c_frame);
        }
    }
    // 6 diagonal cross-braces
    m.add_box({0.0f, 0.0f,  0.505f}, {0.58f, 0.055f, 0.032f}, {0.0f, 0.0f,  0.785f}, c_frame);
    m.add_box({0.0f, 0.0f, -0.505f}, {0.58f, 0.055f, 0.032f}, {0.0f, 0.0f, -0.785f}, c_frame);
    m.add_box({ 0.505f, 0.0f, 0.0f}, {0.032f, 0.055f, 0.58f}, { 0.785f, 0.0f, 0.0f}, c_frame);
    m.add_box({-0.505f, 0.0f, 0.0f}, {0.032f, 0.055f, 0.58f}, {-0.785f, 0.0f, 0.0f}, c_frame);
    m.add_box({0.0f,  0.505f, 0.0f}, {0.58f, 0.032f, 0.055f}, {0.0f,  0.785f, 0.0f}, c_frame);
    m.add_box({0.0f, -0.505f, 0.0f}, {0.58f, 0.032f, 0.055f}, {0.0f, -0.785f, 0.0f}, c_frame);

    // 8 dark forged-iron corner bracket caps
    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sy = -1; sy <= 1; sy += 2) {
            for (int sz = -1; sz <= 1; sz += 2) {
                m.add_box({static_cast<float>(sx) * 0.495f,
                           static_cast<float>(sy) * 0.495f,
                           static_cast<float>(sz) * 0.495f},
                          {0.064f, 0.064f, 0.064f}, {0.0f, 0.0f, 0.0f}, c_iron);
            }
        }
    }
    return m.upload(ctx);
}

// ============================================================================
// 13. Bulging 8-Sided Explosive Powder Keg (half-extents 0.45, 0.56, 0.45)
// ============================================================================

inline uint32_t build_mesh_powder_keg(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_oak_a   {0.52f, 0.30f, 0.14f, 1.0f};
    const Color4 c_oak_b   {0.42f, 0.23f, 0.10f, 1.0f};
    const Color4 c_danger  {0.88f, 0.15f, 0.11f, 1.0f};
    const Color4 c_iron    {0.16f, 0.17f, 0.20f, 1.0f};
    const Color4 c_brass   {0.92f, 0.70f, 0.22f, 1.0f};
    const Color4 c_rope    {0.76f, 0.65f, 0.42f, 1.0f};
    const Color4 c_spark   {1.00f, 0.68f, 0.18f, 1.0f};

    constexpr uint32_t kSides = 8u;
    const float ys[7] = {-0.56f, -0.38f, -0.14f, 0.0f, 0.14f, 0.38f, 0.56f};
    const float rs[7] = { 0.35f,  0.415f, 0.445f, 0.45f, 0.445f, 0.415f, 0.35f};

    for (uint32_t b = 0u; b < 6u; ++b) {
        const bool is_red = (b == 2u || b == 3u);
        for (uint32_t i = 0u; i < kSides; ++i) {
            const float u0 = static_cast<float>(i) / static_cast<float>(kSides);
            const float u1 = static_cast<float>(i + 1u) / static_cast<float>(kSides);
            const float a0 = u0 * 2.0f * kPi;
            const float a1 = u1 * 2.0f * kPi;
            const float ca0 = std::cos(a0), sa0 = std::sin(a0);
            const float ca1 = std::cos(a1), sa1 = std::sin(a1);
            const float v0 = (ys[b] + 0.56f) / 1.12f;
            const float v1 = (ys[b + 1u] + 0.56f) / 1.12f;
            const Vec3 p0 = {ca0 * rs[b],     ys[b],     sa0 * rs[b]};
            const Vec3 p1 = {ca0 * rs[b + 1u], ys[b + 1u], sa0 * rs[b + 1u]};
            const Vec3 p2 = {ca1 * rs[b + 1u], ys[b + 1u], sa1 * rs[b + 1u]};
            const Vec3 p3 = {ca1 * rs[b],     ys[b],     sa1 * rs[b]};
            const Vec3 rn = v3_norm({ca0 + ca1, 0.0f, sa0 + sa1});
            const Color4 c = is_red ? ((i & 1u) ? c_danger : col_tint(c_danger, 0.92f))
                                    : ((i & 1u) ? c_oak_a : c_oak_b);
            m.add_quad_flat(p0, p1, p2, p3, rn, c, u0, 1.0f - v0, u1, 1.0f - v1);
        }
    }
    // Recessed top & bottom circular wooden lids + outer lip rims
    m.add_prism_y({0.0f,  0.50f, 0.0f}, 0.34f, 0.34f, 0.025f, kSides, {0.0f, 0.0f, 0.0f}, c_oak_b, c_oak_a);
    m.add_prism_y({0.0f, -0.56f, 0.0f}, 0.34f, 0.34f, 0.04f,  kSides, {0.0f, 0.0f, 0.0f}, c_oak_b, c_oak_b);

    // 4 raised black forged-iron hoops
    const float hy[4] = {-0.50f, -0.20f, 0.14f, 0.44f};
    const float hr[4] = { 0.382f, 0.452f, 0.452f, 0.382f};
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        m.add_prism_y({0.0f, hy[hi], 0.0f}, hr[hi], hr[hi], 0.068f, kSides, {0.0f, 0.0f, 0.0f},
                      c_iron, col_tint(c_iron, 1.25f), false, false, false);
    }

    // Brass bung plug + curled burning spark fuse on top lid!
    m.add_prism_y({0.0f, 0.525f, 0.0f}, 0.055f, 0.045f, 0.045f, 6u, {0.0f, 0.0f, 0.0f}, c_brass, c_brass);
    m.add_beam({0.0f, 0.56f, 0.0f}, {0.04f, 0.67f, 0.04f}, 0.022f, 0.020f, 5u, c_rope, c_rope);
    m.add_beam({0.04f, 0.67f, 0.04f}, {0.14f, 0.72f, 0.00f}, 0.020f, 0.018f, 5u, c_rope, c_rope);
    m.add_ellipsoid({0.15f, 0.72f, 0.00f}, {0.048f, 0.048f, 0.048f}, 4u, 6u, {1.0f, 0.35f, 0.08f, 1.0f}, c_spark);
    return m.upload(ctx);
}

// ============================================================================
// 14. Carved Chamfered Bastion Stone Merlon (half-extents 0.65, 0.55, 0.48)
// ============================================================================

inline uint32_t build_mesh_stone_merlon(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_stone   {0.82f, 0.76f, 0.63f, 1.0f};
    const Color4 c_stone_d {0.62f, 0.57f, 0.47f, 1.0f};
    const Color4 c_cap     {0.92f, 0.87f, 0.75f, 1.0f};

    // Heavy stepped plinth base (y=-0.55..-0.36)
    m.add_frustum_box({0.0f, -0.55f, 0.0f}, 0.65f, 0.48f, 0.61f, 0.44f, 0.19f, {0.0f, 0.0f, 0.0f}, c_stone_d, c_stone, c_stone_d);
    // Slightly battered main ashlar block (y=-0.36..0.34)
    m.add_frustum_box({0.0f, -0.36f, 0.0f}, 0.60f, 0.43f, 0.57f, 0.40f, 0.70f, {0.0f, 0.0f, 0.0f}, c_stone, c_cap, c_stone_d);
    // Raised vertical decorative corner pilasters
    for (int sx = -1; sx <= 1; sx += 2) {
        m.add_box({static_cast<float>(sx) * 0.47f, -0.02f, 0.0f}, {0.10f, 0.34f, 0.435f}, {0.0f, 0.0f, 0.0f}, col_tint(c_stone, 1.05f));
    }
    // Overhanging stepped gabled coping cap (y=0.34..0.55)
    m.add_frustum_box({0.0f, 0.34f, 0.0f}, 0.65f, 0.48f, 0.62f, 0.45f, 0.11f, {0.0f, 0.0f, 0.0f}, c_cap, c_cap, c_stone_d);
    m.add_frustum_box({0.0f, 0.45f, 0.0f}, 0.58f, 0.40f, 0.48f, 0.16f, 0.10f, {0.0f, 0.0f, 0.0f}, c_cap, col_tint(c_cap, 1.04f), c_stone);
    return m.upload(ctx);
}

// ============================================================================
// 15. Domed Pirate Treasure Chest (half-extents 0.58, 0.42, 0.40, lock +Z)
// ============================================================================

inline uint32_t build_mesh_treasure_chest(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_wood   {0.46f, 0.24f, 0.11f, 1.0f};
    const Color4 c_wood_d {0.32f, 0.16f, 0.07f, 1.0f};
    const Color4 c_brass  {0.94f, 0.72f, 0.18f, 1.0f};
    const Color4 c_gold   {1.00f, 0.84f, 0.26f, 1.0f};
    const Color4 c_iron   {0.18f, 0.18f, 0.21f, 1.0f};

    // Base runners & chamfered mahogany box (y=-0.42..0.09)
    m.add_box({-0.44f, -0.39f, 0.0f}, {0.09f, 0.03f, 0.37f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
    m.add_box({ 0.44f, -0.39f, 0.0f}, {0.09f, 0.03f, 0.37f}, {0.0f, 0.0f, 0.0f}, c_wood_d);
    m.add_frustum_box({0.0f, -0.36f, 0.0f}, 0.51f, 0.35f, 0.55f, 0.38f, 0.45f, {0.0f, 0.0f, 0.0f}, c_wood, c_wood_d, c_wood_d);

    // Arched vaulted dome lid (y=0.09..0.42) along X axis
    constexpr uint32_t kSegs = 6u;
    const float lid_w = 0.55f;
    const float lid_r = 0.375f;
    for (uint32_t i = 0u; i < kSegs; ++i) {
        const float a0 = (static_cast<float>(i) / static_cast<float>(kSegs)) * kPi;
        const float a1 = (static_cast<float>(i + 1u) / static_cast<float>(kSegs)) * kPi;
        const float z0 = std::cos(a0) * lid_r, y0 = 0.09f + std::sin(a0) * 0.31f;
        const float z1 = std::cos(a1) * lid_r, y1 = 0.09f + std::sin(a1) * 0.31f;
        const float am = 0.5f * (a0 + a1);
        const Vec3 n = {0.0f, std::sin(am), std::cos(am)};
        m.add_quad_flat({-lid_w, y0, z0}, {-lid_w, y1, z1}, {lid_w, y1, z1}, {lid_w, y0, z0},
                        n, (i & 1u) ? c_wood : col_tint(c_wood, 1.08f));
        // End semicircular caps
        const uint32_t cl = m.push_v({-lid_w, 0.09f, 0.0f}, {-1.0f, 0.0f, 0.0f}, c_wood_d);
        const uint32_t l0 = m.push_v({-lid_w, y0, z0}, {-1.0f, 0.0f, 0.0f}, c_wood_d);
        const uint32_t l1 = m.push_v({-lid_w, y1, z1}, {-1.0f, 0.0f, 0.0f}, c_wood_d);
        m.add_tri_oriented(cl, l0, l1, {-1.0f, 0.0f, 0.0f});

        const uint32_t cr = m.push_v({lid_w, 0.09f, 0.0f}, {1.0f, 0.0f, 0.0f}, c_wood_d);
        const uint32_t r0 = m.push_v({lid_w, y0, z0}, {1.0f, 0.0f, 0.0f}, c_wood_d);
        const uint32_t r1 = m.push_v({lid_w, y1, z1}, {1.0f, 0.0f, 0.0f}, c_wood_d);
        m.add_tri_oriented(cr, r1, r0, {1.0f, 0.0f, 0.0f});
    }

    // 3 raised gleaming brass reinforcing strap bands wrapping around box & curved lid
    const float sx[3] = {-0.46f, 0.0f, 0.46f};
    for (float bx : sx) {
        m.add_box({bx, -0.13f, 0.0f}, {0.048f, 0.24f, 0.398f}, {0.0f, 0.0f, 0.0f}, c_brass);
        for (uint32_t i = 0u; i < kSegs; ++i) {
            const float a0 = (static_cast<float>(i) / static_cast<float>(kSegs)) * kPi;
            const float a1 = (static_cast<float>(i + 1u) / static_cast<float>(kSegs)) * kPi;
            const float z0 = std::cos(a0) * (lid_r + 0.022f), y0 = 0.09f + std::sin(a0) * 0.33f;
            const float z1 = std::cos(a1) * (lid_r + 0.022f), y1 = 0.09f + std::sin(a1) * 0.33f;
            m.add_beam({bx, y0, z0}, {bx, y1, z1}, 0.040f, 0.040f, 5u, c_brass, c_gold);
        }
    }
    // Side iron carrying rings
    m.add_ellipsoid({-0.55f, -0.09f, 0.0f}, {0.03f, 0.09f, 0.09f}, 4u, 6u, c_iron, c_iron);
    m.add_ellipsoid({ 0.55f, -0.09f, 0.0f}, {0.03f, 0.09f, 0.09f}, 4u, 6u, c_iron, c_iron);
    // Ornate golden front lockplate & clasp (+Z)
    m.add_box({0.0f, 0.05f, 0.405f}, {0.115f, 0.125f, 0.028f}, {0.0f, 0.0f, 0.0f}, c_gold);
    m.add_box({0.0f, 0.04f, 0.432f}, {0.026f, 0.044f, 0.010f}, {0.0f, 0.0f, 0.0f}, c_iron);
    return m.upload(ctx);
}

// ============================================================================
// 16. Faceted Cast-Iron Naval Cannonball (radius ~0.26m)
// ============================================================================

inline uint32_t build_mesh_cannonball(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_iron_hi {0.32f, 0.34f, 0.38f, 1.0f};
    const Color4 c_iron_lo {0.14f, 0.15f, 0.18f, 1.0f};
    const Color4 c_brass   {0.86f, 0.64f, 0.22f, 1.0f};

    m.add_ellipsoid({0.0f, 0.0f, 0.0f}, {0.255f, 0.255f, 0.255f}, 6u, 10u, c_iron_lo, c_iron_hi, false);
    // Subtle cast-iron equatorial mold seam collar + brass mortar plug
    m.add_prism_y({0.0f, -0.02f, 0.0f}, 0.266f, 0.266f, 0.04f, 10u, {0.0f, 0.0f, 0.0f}, c_iron_lo, c_iron_hi, false, false, false);
    m.add_prism_y({0.0f, 0.23f, 0.0f}, 0.055f, 0.048f, 0.05f, 6u, {0.0f, 0.0f, 0.0f}, c_brass, c_brass);
    return m.upload(ctx);
}

// ============================================================================
// 17. Forged-Iron Tripod Fortress Brazier (base y=0, glowing embers y~1.05m)
// ============================================================================

inline uint32_t build_mesh_brazier(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_iron   {0.19f, 0.20f, 0.23f, 1.0f};
    const Color4 c_iron_h {0.30f, 0.31f, 0.35f, 1.0f};
    const Color4 c_coal   {0.16f, 0.10f, 0.08f, 1.0f};
    const Color4 c_ember  {1.00f, 0.34f, 0.06f, 1.0f};
    const Color4 c_hot    {1.00f, 0.80f, 0.20f, 1.0f};

    // 3 splayed forged-iron tripod legs + lower cross ring
    for (uint32_t i = 0u; i < 3u; ++i) {
        const float a = (static_cast<float>(i) / 3.0f) * 2.0f * kPi + 0.3f;
        const float ca = std::cos(a), sa = std::sin(a);
        m.add_beam({ca * 0.44f, 0.0f, sa * 0.44f}, {ca * 0.28f, 0.45f, sa * 0.28f}, 0.042f, 0.036f, 6u, c_iron, c_iron_h);
        m.add_beam({ca * 0.28f, 0.45f, sa * 0.28f}, {ca * 0.36f, 0.82f, sa * 0.36f}, 0.036f, 0.038f, 6u, c_iron, c_iron_h);
        m.add_box({ca * 0.46f, 0.03f, sa * 0.46f}, {0.07f, 0.03f, 0.07f}, {0.0f, a, 0.0f}, c_iron_h);
        const float a1 = (static_cast<float>((i + 1u) % 3u) / 3.0f) * 2.0f * kPi + 0.3f;
        m.add_beam({ca * 0.28f, 0.45f, sa * 0.28f},
                   {std::cos(a1) * 0.28f, 0.45f, std::sin(a1) * 0.28f}, 0.025f, 0.025f, 5u, c_iron, c_iron);
    }

    // Flared ribbed forged-iron fire bowl + flanged rim
    m.add_prism_y({0.0f, 0.68f, 0.0f}, 0.20f, 0.48f, 0.32f, 10u, {0.0f, 0.0f, 0.0f}, c_iron, c_iron_h);
    m.add_prism_y({0.0f, 0.98f, 0.0f}, 0.54f, 0.52f, 0.08f, 10u, {0.0f, 0.0f, 0.0f}, c_iron_h, c_iron);
    // Decorative side ring handles
    m.add_ellipsoid({-0.55f, 0.90f, 0.0f}, {0.04f, 0.09f, 0.09f}, 4u, 6u, c_iron_h, c_iron_h);
    m.add_ellipsoid({ 0.55f, 0.90f, 0.0f}, {0.04f, 0.09f, 0.09f}, 4u, 6u, c_iron_h, c_iron_h);

    // Heaped jagged charcoal & glowing ember mound
    m.add_ellipsoid({0.0f, 1.00f, 0.0f}, {0.42f, 0.16f, 0.42f}, 4u, 8u, c_coal, c_ember, false);
    m.add_ellipsoid({0.0f, 1.06f, 0.0f}, {0.26f, 0.15f, 0.26f}, 4u, 7u, c_ember, c_hot, false);
    m.add_box({-0.16f, 1.09f,  0.10f}, {0.10f, 0.08f, 0.09f}, {0.3f, 0.4f, 0.2f}, c_ember);
    m.add_box({ 0.15f, 1.10f, -0.09f}, {0.11f, 0.07f, 0.08f}, {-0.2f, 0.8f, -0.3f}, c_coal);
    m.add_box({ 0.02f, 1.14f,  0.04f}, {0.09f, 0.09f, 0.09f}, {0.4f, 0.2f, 0.5f}, c_hot);
    return m.upload(ctx);
}

// ============================================================================
// 18. Multi-Puff Tropical Cumulus Cloud
// ============================================================================

inline uint32_t build_mesh_cloud(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_top {1.00f, 0.99f, 0.96f, 1.0f};
    const Color4 c_bot {0.82f, 0.88f, 0.96f, 1.0f};

    m.add_ellipsoid({ 0.0f,  0.42f,  0.0f}, {1.65f, 1.08f, 1.28f}, 6u, 10u, c_bot, c_top);
    m.add_ellipsoid({-1.55f, 0.10f,  0.18f}, {1.35f, 0.78f, 1.05f}, 5u, 9u, c_bot, c_top);
    m.add_ellipsoid({ 1.62f, 0.16f, -0.10f}, {1.42f, 0.82f, 1.10f}, 5u, 9u, c_bot, c_top);
    m.add_ellipsoid({-2.65f, -0.18f, -0.06f}, {1.05f, 0.52f, 0.82f}, 5u, 8u, c_bot, c_top);
    m.add_ellipsoid({ 2.72f, -0.15f,  0.16f}, {1.10f, 0.55f, 0.86f}, 5u, 8u, c_bot, c_top);
    m.add_ellipsoid({ 0.55f,  0.78f, -0.25f}, {1.05f, 0.72f, 0.92f}, 5u, 8u, c_bot, c_top);
    m.add_ellipsoid({-0.68f,  0.62f,  0.30f}, {0.98f, 0.68f, 0.88f}, 5u, 8u, c_bot, c_top);
    return m.upload(ctx);
}

// ============================================================================
// 19. Jagged Coastal Sea-Stack Rock Cluster (roots at y=-0.35m, top ~2.35m)
// ============================================================================

inline uint32_t build_mesh_rock_cluster(GeaiHostContext* ctx) {
    StaticMeshBuf m;
    const Color4 c_hi  {0.62f, 0.58f, 0.50f, 1.0f};
    const Color4 c_mid {0.44f, 0.42f, 0.37f, 1.0f};
    const Color4 c_wet {0.26f, 0.29f, 0.25f, 1.0f}; // mossy damp waterline base

    // Tall leaning central spire
    m.add_frustum_box({0.0f, -0.35f, 0.0f}, 0.88f, 0.78f, 0.28f, 0.24f, 2.70f,
                      {0.08f, 0.30f, -0.10f}, c_mid, c_hi, c_wet);
    // Flanking angled shards
    m.add_frustum_box({-0.88f, -0.35f, 0.35f}, 0.68f, 0.60f, 0.22f, 0.20f, 1.85f,
                      {0.14f, 0.85f, 0.22f}, col_tint(c_mid, 0.94f), c_hi, c_wet);
    m.add_frustum_box({0.85f, -0.35f, -0.25f}, 0.72f, 0.56f, 0.24f, 0.22f, 1.65f,
                      {-0.12f, -0.60f, -0.18f}, col_tint(c_mid, 1.04f), c_hi, c_wet);
    m.add_frustum_box({0.35f, -0.35f, 0.78f}, 0.56f, 0.52f, 0.26f, 0.22f, 1.15f,
                      {0.18f, 0.20f, 0.14f}, c_wet, c_mid, c_wet);
    m.add_frustum_box({-0.45f, -0.35f, -0.72f}, 0.60f, 0.54f, 0.32f, 0.26f, 1.25f,
                      {-0.15f, 1.10f, -0.10f}, c_wet, c_mid, c_wet);
    return m.upload(ctx);
}

} // namespace cove_models_detail

// ============================================================================
// Public Entry Point — Idempotent GPU Asset Construction (14 Textures, 19 Meshes)
// ============================================================================

inline void ensure_cove_assets_built(GeaiHostContext* ctx, CoveState& st) noexcept {
    if (!ctx || st.assets_built != 0u) return;

    // 14 Procedural RGBA8 Textures (pixel_art = 0 for smooth mipmapped filtering)
    st.tex_sand           = cove_models_detail::build_tex_sand(ctx);
    st.tex_cobble         = cove_models_detail::build_tex_cobble(ctx);
    st.tex_wood_plank     = cove_models_detail::build_tex_wood_plank(ctx);
    st.tex_stone_wall     = cove_models_detail::build_tex_stone_wall(ctx);
    st.tex_keg_wood       = cove_models_detail::build_tex_keg_wood(ctx);
    st.tex_scorch_decal   = cove_models_detail::build_tex_scorch_decal(ctx);
    st.tex_particle_smoke = cove_models_detail::build_tex_particle_smoke(ctx);
    st.tex_particle_spark = cove_models_detail::build_tex_particle_spark(ctx);
    st.tex_ui_heart       = cove_models_detail::build_tex_ui_heart(ctx);
    st.tex_ui_cannon      = cove_models_detail::build_tex_ui_cannon(ctx);
    st.tex_ui_doubloon    = cove_models_detail::build_tex_ui_doubloon(ctx);
    st.tex_ui_skull       = cove_models_detail::build_tex_ui_skull(ctx);
    st.tex_ui_lighthouse  = cove_models_detail::build_tex_ui_lighthouse(ctx);
    st.tex_ui_parchment   = cove_models_detail::build_tex_ui_parchment(ctx);

    // 19 Sculpted 3D Meshes (2 GPU-Skinned Characters + 17 Multi-Part Static Meshes)
    st.mesh_hero_skinned       = cove_models_detail::build_mesh_hero_skinned(ctx);
    st.mesh_raider_skinned     = cove_models_detail::build_mesh_raider_skinned(ctx);
    st.mesh_island_terrain     = cove_models_detail::build_mesh_island_terrain(ctx);
    st.mesh_fortress_courtyard = cove_models_detail::build_mesh_fortress_courtyard(ctx);
    st.mesh_lighthouse         = cove_models_detail::build_mesh_lighthouse(ctx);
    st.mesh_lighthouse_lantern = cove_models_detail::build_mesh_lighthouse_lantern(ctx);
    st.mesh_watchtower         = cove_models_detail::build_mesh_watchtower(ctx);
    st.mesh_wooden_pier        = cove_models_detail::build_mesh_wooden_pier(ctx);
    st.mesh_galleon_ship       = cove_models_detail::build_mesh_galleon_ship(ctx);
    st.mesh_brass_cannon       = cove_models_detail::build_mesh_brass_cannon(ctx);
    st.mesh_palm_tree          = cove_models_detail::build_mesh_palm_tree(ctx);
    st.mesh_crate              = cove_models_detail::build_mesh_crate(ctx);
    st.mesh_powder_keg         = cove_models_detail::build_mesh_powder_keg(ctx);
    st.mesh_stone_merlon       = cove_models_detail::build_mesh_stone_merlon(ctx);
    st.mesh_treasure_chest     = cove_models_detail::build_mesh_treasure_chest(ctx);
    st.mesh_cannonball         = cove_models_detail::build_mesh_cannonball(ctx);
    st.mesh_brazier            = cove_models_detail::build_mesh_brazier(ctx);
    st.mesh_cloud              = cove_models_detail::build_mesh_cloud(ctx);
    st.mesh_rock_cluster       = cove_models_detail::build_mesh_rock_cluster(ctx);

    st.assets_built = 1u;
}

} // namespace bastion_cove
