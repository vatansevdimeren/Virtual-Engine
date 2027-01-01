#pragma once

#include "../solaris_citadel_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace solaris_models {

/* ============================================================================
 * Small Math / Color Helpers
 * ============================================================================ */

struct V3 {
    float x, y, z;
};

struct Color {
    float r, g, b, a;
};

static inline V3 v3_add(V3 a, V3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
static inline V3 v3_sub(V3 a, V3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
static inline V3 v3_mul(V3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
static inline float v3_dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 v3_cross(V3 a, V3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
static inline float v3_len(V3 a) { return std::sqrt(v3_dot(a, a)); }
static inline V3 v3_norm(V3 a) {
    const float l = v3_len(a);
    return (l > 1e-6f) ? v3_mul(a, 1.0f / l) : V3{ 0.0f, 1.0f, 0.0f };
}
static inline V3 v3_rot_x(V3 v, float a) {
    const float c = std::cos(a), s = std::sin(a);
    return { v.x, v.y * c - v.z * s, v.y * s + v.z * c };
}
static inline V3 v3_rot_y(V3 v, float a) {
    const float c = std::cos(a), s = std::sin(a);
    return { v.x * c + v.z * s, v.y, -v.x * s + v.z * c };
}
static inline V3 v3_rot_z(V3 v, float a) {
    const float c = std::cos(a), s = std::sin(a);
    return { v.x * c - v.y * s, v.x * s + v.y * c, v.z };
}

static inline float clamp01(float v) {
    return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

static inline uint8_t to_u8(float v) {
    return static_cast<uint8_t>(clamp01(v) * 255.0f + 0.5f);
}

static inline Color col_mix(Color a, Color b, float t) {
    return {
        a.r + (b.r - a.r) * t,
        a.g + (b.g - a.g) * t,
        a.b + (b.b - a.b) * t,
        a.a + (b.a - a.a) * t
    };
}

static inline Color col_shade(Color c, float s) {
    return { clamp01(c.r * s), clamp01(c.g * s), clamp01(c.b * s), c.a };
}

/* Sunlit Mediterranean / Alpine Palette */
namespace pal {
constexpr Color kIvoryMarble   = { 0.92f, 0.89f, 0.83f, 1.0f };
constexpr Color kWarmMarble    = { 0.85f, 0.80f, 0.72f, 1.0f };
constexpr Color kCoolMarble    = { 0.76f, 0.76f, 0.75f, 1.0f };
constexpr Color kSandstone     = { 0.82f, 0.69f, 0.50f, 1.0f };
constexpr Color kSandstoneDark = { 0.64f, 0.51f, 0.36f, 1.0f };
constexpr Color kTerracotta    = { 0.76f, 0.36f, 0.24f, 1.0f };
constexpr Color kTerracottaDk  = { 0.56f, 0.23f, 0.16f, 1.0f };
constexpr Color kBronze        = { 0.74f, 0.55f, 0.27f, 1.0f };
constexpr Color kBronzeDark    = { 0.44f, 0.32f, 0.17f, 1.0f };
constexpr Color kGold          = { 0.95f, 0.78f, 0.32f, 1.0f };
constexpr Color kSolarAmber    = { 1.00f, 0.74f, 0.22f, 1.0f };
constexpr Color kSolarCore     = { 1.00f, 0.90f, 0.48f, 1.0f };
constexpr Color kBasalt        = { 0.20f, 0.21f, 0.24f, 1.0f };
constexpr Color kBasaltLight   = { 0.32f, 0.33f, 0.37f, 1.0f };
constexpr Color kObsidian      = { 0.13f, 0.13f, 0.16f, 1.0f };
constexpr Color kIronDark      = { 0.24f, 0.23f, 0.22f, 1.0f };
constexpr Color kWood          = { 0.52f, 0.35f, 0.20f, 1.0f };
constexpr Color kWoodDark      = { 0.34f, 0.22f, 0.13f, 1.0f };
constexpr Color kWoodLight     = { 0.66f, 0.47f, 0.28f, 1.0f };
constexpr Color kBark          = { 0.36f, 0.26f, 0.18f, 1.0f };
constexpr Color kCypressDark   = { 0.12f, 0.29f, 0.16f, 1.0f };
constexpr Color kCypressMid    = { 0.17f, 0.38f, 0.20f, 1.0f };
constexpr Color kOliveDark     = { 0.29f, 0.38f, 0.24f, 1.0f };
constexpr Color kOliveLight    = { 0.42f, 0.51f, 0.33f, 1.0f };
constexpr Color kGranite       = { 0.46f, 0.47f, 0.50f, 1.0f };
constexpr Color kGraniteDark   = { 0.31f, 0.33f, 0.37f, 1.0f };
constexpr Color kSnow          = { 0.94f, 0.95f, 0.97f, 1.0f };
constexpr Color kCloudTop      = { 0.97f, 0.95f, 0.91f, 1.0f };
constexpr Color kCloudBot      = { 0.72f, 0.80f, 0.90f, 1.0f };
constexpr Color kCrimsonCape   = { 0.68f, 0.17f, 0.15f, 1.0f };
constexpr Color kCrimsonDark   = { 0.46f, 0.11f, 0.10f, 1.0f };
constexpr Color kTurquoiseRune = { 0.24f, 0.78f, 0.78f, 1.0f };
constexpr Color kSkinWarm      = { 0.82f, 0.64f, 0.48f, 1.0f };
constexpr Color kCoalGlow      = { 0.98f, 0.44f, 0.14f, 1.0f };
} // namespace pal

/* ============================================================================
 * Deterministic Hash / Value Noise for Procedural Textures
 * ============================================================================ */

static inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static inline float hash2(int ix, int iy, uint32_t seed) {
    const uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 374761393u +
                                static_cast<uint32_t>(iy) * 668265263u + seed);
    return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

static inline float vnoise2(float x, float y, uint32_t seed) {
    const int ix = static_cast<int>(std::floor(x));
    const int iy = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float a = hash2(ix, iy, seed);
    const float b = hash2(ix + 1, iy, seed);
    const float c = hash2(ix, iy + 1, seed);
    const float d = hash2(ix + 1, iy + 1, seed);
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

static inline float tile_noise2(float u, float v, int period, uint32_t seed) {
    const float x = u * static_cast<float>(period);
    const float y = v * static_cast<float>(period);
    const int ix = static_cast<int>(std::floor(x));
    const int iy = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    auto wrap = [period](int k) -> int {
        const int m = k % period;
        return (m < 0) ? (m + period) : m;
    };
    const float a = hash2(wrap(ix), wrap(iy), seed);
    const float b = hash2(wrap(ix + 1), wrap(iy), seed);
    const float c = hash2(wrap(ix), wrap(iy + 1), seed);
    const float d = hash2(wrap(ix + 1), wrap(iy + 1), seed);
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

static inline float fbm_tile(float u, float v, int base_period, uint32_t seed) {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    int p = base_period;
    for (int i = 0; i < 4; ++i) {
        sum += amp * tile_noise2(u, v, p, seed + static_cast<uint32_t>(i) * 97u);
        norm += amp;
        amp *= 0.5f;
        p *= 2;
    }
    return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

/* ============================================================================
 * MeshBuilder (Left-handed Y-up, CW Front Winding, Static & Skinned Support)
 * ============================================================================ */

struct MeshBuilder {
    std::vector<float> pos;
    std::vector<float> norm;
    std::vector<float> uv;
    std::vector<float> col;
    std::vector<uint32_t> bidx;
    std::vector<float> bwgt;
    std::vector<uint32_t> idx;

    bool skinned = false;
    uint32_t cur_bone = 0u;

    void clear(bool is_skinned = false) {
        pos.clear();
        norm.clear();
        uv.clear();
        col.clear();
        bidx.clear();
        bwgt.clear();
        idx.clear();
        skinned = is_skinned;
        cur_bone = 0u;
    }

    uint32_t push_vert(V3 p, V3 n, float u, float v, Color c,
                       uint32_t b0, uint32_t b1, float w0, float w1) {
        const uint32_t id = static_cast<uint32_t>(pos.size() / 3u);
        pos.push_back(p.x);
        pos.push_back(p.y);
        pos.push_back(p.z);
        const V3 nn = v3_norm(n);
        norm.push_back(nn.x);
        norm.push_back(nn.y);
        norm.push_back(nn.z);
        uv.push_back(u);
        uv.push_back(v);
        col.push_back(c.r);
        col.push_back(c.g);
        col.push_back(c.b);
        col.push_back(c.a);
        if (skinned) {
            bidx.push_back(b0);
            bidx.push_back(b1);
            bidx.push_back(0u);
            bidx.push_back(0u);
            const float sum = w0 + w1;
            const float iw = (sum > 1e-6f) ? (1.0f / sum) : 1.0f;
            bwgt.push_back(w0 * iw);
            bwgt.push_back(w1 * iw);
            bwgt.push_back(0.0f);
            bwgt.push_back(0.0f);
        }
        return id;
    }

    uint32_t push_vert(V3 p, V3 n, float u, float v, Color c) {
        return push_vert(p, n, u, v, c, cur_bone, 0u, 1.0f, 0.0f);
    }

    // Left-handed CW front triangle: outward normal = (b - a) x (c - a)
    void add_tri(V3 a, V3 b, V3 c, float ua, float va, float ub, float vb, float uc, float vc, Color color) {
        const V3 n = v3_norm(v3_cross(v3_sub(b, a), v3_sub(c, a)));
        const uint32_t i0 = push_vert(a, n, ua, va, color);
        const uint32_t i1 = push_vert(b, n, ub, vb, color);
        const uint32_t i2 = push_vert(c, n, uc, vc, color);
        idx.push_back(i0);
        idx.push_back(i1);
        idx.push_back(i2);
    }

    void add_tri_oriented(V3 a, V3 b, V3 c, V3 outward_hint, Color color) {
        V3 n = v3_cross(v3_sub(b, a), v3_sub(c, a));
        if (v3_dot(n, outward_hint) < 0.0f) {
            std::swap(b, c);
            n = v3_mul(n, -1.0f);
        }
        n = v3_norm(n);
        const uint32_t i0 = push_vert(a, n, 0.0f, 0.0f, color);
        const uint32_t i1 = push_vert(b, n, 1.0f, 0.0f, color);
        const uint32_t i2 = push_vert(c, n, 0.5f, 1.0f, color);
        idx.push_back(i0);
        idx.push_back(i1);
        idx.push_back(i2);
    }

    void add_quad_oriented(V3 a, V3 b, V3 c, V3 d, V3 outward_hint, Color color,
                           float u0 = 0.0f, float v0 = 0.0f, float u1 = 1.0f, float v1 = 1.0f) {
        V3 n = v3_cross(v3_sub(b, a), v3_sub(c, a));
        if (v3_dot(n, outward_hint) < 0.0f) {
            std::swap(b, d);
            n = v3_cross(v3_sub(b, a), v3_sub(c, a));
        }
        n = v3_norm(n);
        const uint32_t i0 = push_vert(a, n, u0, v1, color);
        const uint32_t i1 = push_vert(b, n, u0, v0, color);
        const uint32_t i2 = push_vert(c, n, u1, v0, color);
        const uint32_t i3 = push_vert(d, n, u1, v1, color);
        idx.push_back(i0);
        idx.push_back(i1);
        idx.push_back(i2);
        idx.push_back(i0);
        idx.push_back(i2);
        idx.push_back(i3);
    }

    void add_quad_idx_oriented(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, V3 outward_hint) {
        const V3 a{ pos[i0 * 3u], pos[i0 * 3u + 1u], pos[i0 * 3u + 2u] };
        const V3 b{ pos[i1 * 3u], pos[i1 * 3u + 1u], pos[i1 * 3u + 2u] };
        const V3 c{ pos[i2 * 3u], pos[i2 * 3u + 1u], pos[i2 * 3u + 2u] };
        const V3 n = v3_cross(v3_sub(b, a), v3_sub(c, a));
        if (v3_dot(n, outward_hint) < 0.0f) {
            idx.push_back(i0); idx.push_back(i2); idx.push_back(i1);
            idx.push_back(i0); idx.push_back(i3); idx.push_back(i2);
        } else {
            idx.push_back(i0); idx.push_back(i1); idx.push_back(i2);
            idx.push_back(i0); idx.push_back(i2); idx.push_back(i3);
        }
    }

    void add_box(V3 center, V3 half, Color color, float uv_scale = 1.0f) {
        const float x0 = center.x - half.x, x1 = center.x + half.x;
        const float y0 = center.y - half.y, y1 = center.y + half.y;
        const float z0 = center.z - half.z, z1 = center.z + half.z;
        const float ux = half.x * 2.0f * uv_scale;
        const float uy = half.y * 2.0f * uv_scale;
        const float uz = half.z * 2.0f * uv_scale;

        // -Z face (south)
        add_quad_oriented({ x0, y0, z0 }, { x0, y1, z0 }, { x1, y1, z0 }, { x1, y0, z0 }, { 0, 0, -1 }, color, 0, 0, ux, uy);
        // +Z face (north)
        add_quad_oriented({ x1, y0, z1 }, { x1, y1, z1 }, { x0, y1, z1 }, { x0, y0, z1 }, { 0, 0, 1 }, color, 0, 0, ux, uy);
        // -X face (west)
        add_quad_oriented({ x0, y0, z1 }, { x0, y1, z1 }, { x0, y1, z0 }, { x0, y0, z0 }, { -1, 0, 0 }, color, 0, 0, uz, uy);
        // +X face (east)
        add_quad_oriented({ x1, y0, z0 }, { x1, y1, z0 }, { x1, y1, z1 }, { x1, y0, z1 }, { 1, 0, 0 }, color, 0, 0, uz, uy);
        // +Y face (top)
        add_quad_oriented({ x0, y1, z0 }, { x0, y1, z1 }, { x1, y1, z1 }, { x1, y1, z0 }, { 0, 1, 0 }, color, 0, 0, ux, uz);
        // -Y face (bottom)
        add_quad_oriented({ x0, y0, z1 }, { x0, y0, z0 }, { x1, y0, z0 }, { x1, y0, z1 }, { 0, -1, 0 }, color, 0, 0, ux, uz);
    }

    void add_box_rot(V3 center, V3 half, float rx, float ry, float rz, Color color) {
        auto xf = [&](float lx, float ly, float lz) -> V3 {
            V3 p{ lx, ly, lz };
            p = v3_rot_z(p, rz);
            p = v3_rot_x(p, rx);
            p = v3_rot_y(p, ry);
            return v3_add(center, p);
        };
        auto nf = [&](float lx, float ly, float lz) -> V3 {
            V3 p{ lx, ly, lz };
            p = v3_rot_z(p, rz);
            p = v3_rot_x(p, rx);
            p = v3_rot_y(p, ry);
            return v3_norm(p);
        };
        const float hx = half.x, hy = half.y, hz = half.z;
        add_quad_oriented(xf(-hx, -hy, -hz), xf(-hx, hy, -hz), xf(hx, hy, -hz), xf(hx, -hy, -hz), nf(0, 0, -1), color);
        add_quad_oriented(xf(hx, -hy, hz), xf(hx, hy, hz), xf(-hx, hy, hz), xf(-hx, -hy, hz), nf(0, 0, 1), color);
        add_quad_oriented(xf(-hx, -hy, hz), xf(-hx, hy, hz), xf(-hx, hy, -hz), xf(-hx, -hy, -hz), nf(-1, 0, 0), color);
        add_quad_oriented(xf(hx, -hy, -hz), xf(hx, hy, -hz), xf(hx, hy, hz), xf(hx, -hy, hz), nf(1, 0, 0), color);
        add_quad_oriented(xf(-hx, hy, -hz), xf(-hx, hy, hz), xf(hx, hy, hz), xf(hx, hy, -hz), nf(0, 1, 0), color);
        add_quad_oriented(xf(-hx, -hy, hz), xf(-hx, -hy, -hz), xf(hx, -hy, -hz), xf(hx, -hy, hz), nf(0, -1, 0), color);
    }

    void add_tapered_box(V3 center, float y_bot, float y_top, float hx_bot, float hz_bot,
                         float hx_top, float hz_top, Color color) {
        const float x0b = center.x - hx_bot, x1b = center.x + hx_bot;
        const float z0b = center.z - hz_bot, z1b = center.z + hz_bot;
        const float x0t = center.x - hx_top, x1t = center.x + hx_top;
        const float z0t = center.z - hz_top, z1t = center.z + hz_top;
        const float yb = center.y + y_bot, yt = center.y + y_top;

        add_quad_oriented({ x0b, yb, z0b }, { x0t, yt, z0t }, { x1t, yt, z0t }, { x1b, yb, z0b }, { 0, 0.2f, -1 }, color);
        add_quad_oriented({ x1b, yb, z1b }, { x1t, yt, z1t }, { x0t, yt, z1t }, { x0b, yb, z1b }, { 0, 0.2f, 1 }, color);
        add_quad_oriented({ x0b, yb, z1b }, { x0t, yt, z1t }, { x0t, yt, z0t }, { x0b, yb, z0b }, { -1, 0.2f, 0 }, color);
        add_quad_oriented({ x1b, yb, z0b }, { x1t, yt, z0t }, { x1t, yt, z1t }, { x1b, yb, z1b }, { 1, 0.2f, 0 }, color);
        add_quad_oriented({ x0t, yt, z0t }, { x0t, yt, z1t }, { x1t, yt, z1t }, { x1t, yt, z0t }, { 0, 1, 0 }, color);
        add_quad_oriented({ x0b, yb, z1b }, { x0b, yb, z0b }, { x1b, yb, z0b }, { x1b, yb, z1b }, { 0, -1, 0 }, color);
    }

    void add_cylinder(V3 base, float r_bot, float r_top, float height, int segs,
                      Color color, bool cap_bot = true, bool cap_top = true, float flute_amp = 0.0f) {
        const float y0 = base.y;
        const float y1 = base.y + height;
        const float slope = (r_bot - r_top) / std::max(height, 0.001f);

        for (int i = 0; i < segs; ++i) {
            const float a0 = solaris::kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
            const float a1 = solaris::kTwoPi * static_cast<float>(i + 1) / static_cast<float>(segs);
            const float f0 = (flute_amp > 0.0f) ? (1.0f - flute_amp * (0.5f + 0.5f * std::cos(a0 * static_cast<float>(segs) * 0.5f))) : 1.0f;
            const float f1 = (flute_amp > 0.0f) ? (1.0f - flute_amp * (0.5f + 0.5f * std::cos(a1 * static_cast<float>(segs) * 0.5f))) : 1.0f;

            const float c0 = std::cos(a0), s0 = std::sin(a0);
            const float c1 = std::cos(a1), s1 = std::sin(a1);
            const V3 p0b{ base.x + c0 * r_bot * f0, y0, base.z + s0 * r_bot * f0 };
            const V3 p0t{ base.x + c0 * r_top * f0, y1, base.z + s0 * r_top * f0 };
            const V3 p1t{ base.x + c1 * r_top * f1, y1, base.z + s1 * r_top * f1 };
            const V3 p1b{ base.x + c1 * r_bot * f1, y0, base.z + s1 * r_bot * f1 };

            const V3 n0 = v3_norm({ c0, slope, s0 });
            const V3 n1 = v3_norm({ c1, slope, s1 });
            const float u0 = static_cast<float>(i) / static_cast<float>(segs);
            const float u1 = static_cast<float>(i + 1) / static_cast<float>(segs);
            const float mid_a = 0.5f * (a0 + a1);
            const V3 hint{ std::cos(mid_a), slope, std::sin(mid_a) };

            const uint32_t i0 = push_vert(p0b, n0, u0, 1.0f, color);
            const uint32_t i1 = push_vert(p0t, n0, u0, 0.0f, color);
            const uint32_t i2 = push_vert(p1t, n1, u1, 0.0f, color);
            const uint32_t i3 = push_vert(p1b, n1, u1, 1.0f, color);
            add_quad_idx_oriented(i0, i1, i2, i3, hint);

            if (cap_top && r_top > 1e-4f) {
                add_tri_oriented({ base.x, y1, base.z }, p0t, p1t, { 0, 1, 0 }, color);
            }
            if (cap_bot && r_bot > 1e-4f) {
                add_tri_oriented({ base.x, y0, base.z }, p1b, p0b, { 0, -1, 0 }, color);
            }
        }
    }

    void add_cone(V3 base, float radius, float height, int segs, Color color, bool cap_bot = true) {
        add_cylinder(base, radius, 0.0f, height, segs, color, cap_bot, false, 0.0f);
    }

    // profile: array of (radius, y) pairs from bottom to top
    void add_lathe(V3 center, const float (*profile)[2], int count, int segs, Color color,
                   bool cap_bot = true, bool cap_top = true) {
        for (int r = 0; r < count - 1; ++r) {
            const float rb = profile[r][0], yb = profile[r][1];
            const float rt = profile[r + 1][0], yt = profile[r + 1][1];
            const float dr = rt - rb;
            const float dy = yt - yb;
            const float v0 = static_cast<float>(r) / static_cast<float>(count - 1);
            const float v1 = static_cast<float>(r + 1) / static_cast<float>(count - 1);

            for (int i = 0; i < segs; ++i) {
                const float a0 = solaris::kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
                const float a1 = solaris::kTwoPi * static_cast<float>(i + 1) / static_cast<float>(segs);
                const float c0 = std::cos(a0), s0 = std::sin(a0);
                const float c1 = std::cos(a1), s1 = std::sin(a1);
                const float u0 = static_cast<float>(i) / static_cast<float>(segs);
                const float u1 = static_cast<float>(i + 1) / static_cast<float>(segs);

                const V3 p0b{ center.x + c0 * rb, center.y + yb, center.z + s0 * rb };
                const V3 p0t{ center.x + c0 * rt, center.y + yt, center.z + s0 * rt };
                const V3 p1t{ center.x + c1 * rt, center.y + yt, center.z + s1 * rt };
                const V3 p1b{ center.x + c1 * rb, center.y + yb, center.z + s1 * rb };

                const V3 n0 = v3_norm({ c0 * dy, -dr, s0 * dy });
                const V3 n1 = v3_norm({ c1 * dy, -dr, s1 * dy });
                const float ma = 0.5f * (a0 + a1);
                const V3 hint{ std::cos(ma) * dy, -dr, std::sin(ma) * dy };

                const uint32_t i0 = push_vert(p0b, n0, u0, v1, color);
                const uint32_t i1 = push_vert(p0t, n0, u0, v0, color);
                const uint32_t i2 = push_vert(p1t, n1, u1, v0, color);
                const uint32_t i3 = push_vert(p1b, n1, u1, v1, color);
                add_quad_idx_oriented(i0, i1, i2, i3, hint);
            }
        }
        if (cap_bot && profile[0][0] > 1e-4f) {
            const float rb = profile[0][0], yb = profile[0][1];
            for (int i = 0; i < segs; ++i) {
                const float a0 = solaris::kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
                const float a1 = solaris::kTwoPi * static_cast<float>(i + 1) / static_cast<float>(segs);
                const V3 p0{ center.x + std::cos(a0) * rb, center.y + yb, center.z + std::sin(a0) * rb };
                const V3 p1{ center.x + std::cos(a1) * rb, center.y + yb, center.z + std::sin(a1) * rb };
                add_tri_oriented({ center.x, center.y + yb, center.z }, p1, p0, { 0, -1, 0 }, color);
            }
        }
        if (cap_top && profile[count - 1][0] > 1e-4f) {
            const float rt = profile[count - 1][0], yt = profile[count - 1][1];
            for (int i = 0; i < segs; ++i) {
                const float a0 = solaris::kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
                const float a1 = solaris::kTwoPi * static_cast<float>(i + 1) / static_cast<float>(segs);
                const V3 p0{ center.x + std::cos(a0) * rt, center.y + yt, center.z + std::sin(a0) * rt };
                const V3 p1{ center.x + std::cos(a1) * rt, center.y + yt, center.z + std::sin(a1) * rt };
                add_tri_oriented({ center.x, center.y + yt, center.z }, p0, p1, { 0, 1, 0 }, color);
            }
        }
    }

    // Torus ring lying in XY plane around center (radius R, tube r)
    void add_torus_ring(V3 center, float R, float r, int major_segs, int minor_segs, Color color,
                        bool horizontal_xz = false) {
        for (int i = 0; i < major_segs; ++i) {
            const float u0 = solaris::kTwoPi * static_cast<float>(i) / static_cast<float>(major_segs);
            const float u1 = solaris::kTwoPi * static_cast<float>(i + 1) / static_cast<float>(major_segs);
            const float cu0 = std::cos(u0), su0 = std::sin(u0);
            const float cu1 = std::cos(u1), su1 = std::sin(u1);
            for (int j = 0; j < minor_segs; ++j) {
                const float v0 = solaris::kTwoPi * static_cast<float>(j) / static_cast<float>(minor_segs);
                const float v1 = solaris::kTwoPi * static_cast<float>(j + 1) / static_cast<float>(minor_segs);
                auto pt = [&](float cu, float su, float v) -> V3 {
                    const float cv = std::cos(v), sv = std::sin(v);
                    const float rad = R + r * cv;
                    if (horizontal_xz) {
                        return { center.x + rad * cu, center.y + r * sv, center.z + rad * su };
                    }
                    return { center.x + rad * cu, center.y + rad * su, center.z + r * sv };
                };
                auto nrm = [&](float cu, float su, float v) -> V3 {
                    const float cv = std::cos(v), sv = std::sin(v);
                    if (horizontal_xz) {
                        return v3_norm({ cv * cu, sv, cv * su });
                    }
                    return v3_norm({ cv * cu, cv * su, sv });
                };
                const V3 p00 = pt(cu0, su0, v0), p01 = pt(cu0, su0, v1);
                const V3 p11 = pt(cu1, su1, v1), p10 = pt(cu1, su1, v0);
                const V3 n00 = nrm(cu0, su0, v0), n01 = nrm(cu0, su0, v1);
                const V3 n11 = nrm(cu1, su1, v1), n10 = nrm(cu1, su1, v0);
                const V3 hint = v3_norm(v3_add(v3_add(n00, n01), v3_add(n11, n10)));
                const uint32_t i0 = push_vert(p00, n00, 0.0f, 0.0f, color);
                const uint32_t i1 = push_vert(p01, n01, 0.0f, 1.0f, color);
                const uint32_t i2 = push_vert(p11, n11, 1.0f, 1.0f, color);
                const uint32_t i3 = push_vert(p10, n10, 1.0f, 0.0f, color);
                add_quad_idx_oriented(i0, i1, i2, i3, hint);
            }
        }
    }

    void add_uv_sphere(V3 center, V3 radii, int stacks, int slices, Color color,
                       float perturb = 0.0f, uint32_t seed = 1u) {
        for (int st = 0; st < stacks; ++st) {
            const float p0 = solaris::kPi * static_cast<float>(st) / static_cast<float>(stacks);
            const float p1 = solaris::kPi * static_cast<float>(st + 1) / static_cast<float>(stacks);
            for (int sl = 0; sl < slices; ++sl) {
                const float t0 = solaris::kTwoPi * static_cast<float>(sl) / static_cast<float>(slices);
                const float t1 = solaris::kTwoPi * static_cast<float>(sl + 1) / static_cast<float>(slices);

                auto sph = [&](float phi, float theta) -> V3 {
                    const float sp = std::sin(phi), cp = std::cos(phi);
                    const float ct = std::cos(theta), stt = std::sin(theta);
                    float disp = 1.0f;
                    if (perturb > 0.0f) {
                        const float n = std::sin(theta * 3.0f + static_cast<float>(seed)) *
                                        std::cos(phi * 2.0f + static_cast<float>(seed) * 0.7f);
                        disp += perturb * n;
                    }
                    return {
                        center.x + sp * ct * radii.x * disp,
                        center.y + cp * radii.y * disp,
                        center.z + sp * stt * radii.z * disp
                    };
                };

                const V3 a = sph(p0, t0);
                const V3 b = sph(p1, t0);
                const V3 c = sph(p1, t1);
                const V3 d = sph(p0, t1);
                const V3 center_dir = v3_norm(v3_sub(v3_mul(v3_add(v3_add(a, b), v3_add(c, d)), 0.25f), center));
                const uint32_t i0 = push_vert(a, v3_norm(v3_sub(a, center)), static_cast<float>(sl) / static_cast<float>(slices), static_cast<float>(st) / static_cast<float>(stacks), color);
                const uint32_t i1 = push_vert(b, v3_norm(v3_sub(b, center)), static_cast<float>(sl) / static_cast<float>(slices), static_cast<float>(st + 1) / static_cast<float>(stacks), color);
                const uint32_t i2 = push_vert(c, v3_norm(v3_sub(c, center)), static_cast<float>(sl + 1) / static_cast<float>(slices), static_cast<float>(st + 1) / static_cast<float>(stacks), color);
                const uint32_t i3 = push_vert(d, v3_norm(v3_sub(d, center)), static_cast<float>(sl + 1) / static_cast<float>(slices), static_cast<float>(st) / static_cast<float>(stacks), color);
                add_quad_idx_oriented(i0, i1, i2, i3, center_dir);
            }
        }
    }

    // Extruded viaduct arch spanning X in [-half_w, +half_w], top at y=0, hanging down to y=-height
    void add_extruded_arch(float half_w, float height, float half_d, float arch_r, int segs,
                           Color stone_col, Color trim_col) {
        const float z0 = -half_d, z1 = half_d;
        const float top_y = 0.0f;
        const float bot_y = -height;
        const float arch_cy = -height + arch_r * 0.22f;

        for (int i = 0; i < segs; ++i) {
            const float t0 = static_cast<float>(i) / static_cast<float>(segs);
            const float t1 = static_cast<float>(i + 1) / static_cast<float>(segs);
            const float a0 = solaris::kPi * (1.0f - t0);
            const float a1 = solaris::kPi * (1.0f - t1);

            const float ix0 = std::cos(a0) * arch_r;
            const float iy0 = std::max(bot_y, arch_cy + std::sin(a0) * arch_r);
            const float ix1 = std::cos(a1) * arch_r;
            const float iy1 = std::max(bot_y, arch_cy + std::sin(a1) * arch_r);

            const float ox0 = -half_w + t0 * (2.0f * half_w);
            const float ox1 = -half_w + t1 * (2.0f * half_w);

            // Front (-Z) spandrel
            add_quad_oriented({ ix0, iy0, z0 }, { ox0, top_y, z0 }, { ox1, top_y, z0 }, { ix1, iy1, z0 }, { 0, 0, -1 }, stone_col);
            // Back (+Z) spandrel
            add_quad_oriented({ ix1, iy1, z1 }, { ox1, top_y, z1 }, { ox0, top_y, z1 }, { ix0, iy0, z1 }, { 0, 0, 1 }, stone_col);
            // Inner arch barrel soffit (facing inward toward origin/bottom)
            const V3 in_hint = v3_norm({ -(ix0 + ix1) * 0.5f, -std::max(0.1f, (iy0 + iy1) * 0.5f - arch_cy), 0.0f });
            add_quad_oriented({ ix0, iy0, z0 }, { ix1, iy1, z0 }, { ix1, iy1, z1 }, { ix0, iy0, z1 }, in_hint, trim_col);
        }
        // Top road deck cap
        add_quad_oriented({ -half_w, top_y, z0 }, { -half_w, top_y, z1 }, { half_w, top_y, z1 }, { half_w, top_y, z0 }, { 0, 1, 0 }, trim_col);
        // Side piers extending down to bot_y
        const float pier_w = std::max(0.55f, half_w - arch_r);
        add_box({ -half_w + pier_w * 0.5f, -height * 0.5f, 0.0f }, { pier_w * 0.5f, height * 0.5f, half_d }, stone_col);
        add_box({ half_w - pier_w * 0.5f, -height * 0.5f, 0.0f }, { pier_w * 0.5f, height * 0.5f, half_d }, stone_col);
        // Subtle keystone trim on both faces
        add_box({ 0.0f, -0.35f, -half_d - 0.08f }, { 0.34f, 0.42f, 0.10f }, trim_col);
        add_box({ 0.0f, -0.35f, half_d + 0.08f }, { 0.34f, 0.42f, 0.10f }, trim_col);
    }

    uint32_t upload_static(GeaiHostContext* ctx) const {
        if (!ctx || !ctx->create_mesh_3d || pos.empty() || idx.empty()) {
            return 0u;
        }
        return ctx->create_mesh_3d(
            ctx->render_user,
            pos.data(),
            norm.data(),
            uv.data(),
            col.data(),
            static_cast<uint32_t>(pos.size() / 3u),
            idx.data(),
            static_cast<uint32_t>(idx.size()));
    }

    uint32_t upload_skinned(GeaiHostContext* ctx) const {
        if (!ctx || !ctx->create_skinned_mesh_3d || pos.empty() || idx.empty()) {
            return 0u;
        }
        return ctx->create_skinned_mesh_3d(
            ctx->render_user,
            pos.data(),
            norm.data(),
            uv.data(),
            col.data(),
            bidx.data(),
            bwgt.data(),
            static_cast<uint32_t>(pos.size() / 3u),
            idx.data(),
            static_cast<uint32_t>(idx.size()));
    }
};

/* ============================================================================
 * 1. Sculpted Skinned Hero (Sun-Knight, 10 bones, feet at y=0, +Z forward)
 * ============================================================================ */

static inline uint32_t build_hero_skinned(GeaiHostContext* ctx) {
    MeshBuilder mb;
    mb.clear(true);

    // Bone 0: Pelvis / Belt / Tassets
    mb.cur_bone = 0u;
    mb.add_tapered_box({ 0.0f, 0.0f, 0.0f }, 0.80f, 1.00f, 0.18f, 0.13f, 0.21f, 0.14f, pal::kBronze);
    mb.add_box({ 0.0f, 0.96f, 0.0f }, { 0.22f, 0.045f, 0.15f }, pal::kGold);
    mb.add_box({ 0.0f, 0.89f, 0.15f }, { 0.08f, 0.07f, 0.03f }, pal::kSolarCore);
    // Front waist tabard
    mb.add_tapered_box({ 0.0f, 0.0f, 0.13f }, 0.44f, 0.88f, 0.11f, 0.02f, 0.09f, 0.02f, pal::kCrimsonCape);
    mb.add_box({ 0.0f, 0.45f, 0.135f }, { 0.11f, 0.03f, 0.025f }, pal::kGold);

    // Bone 1: Torso / Ivory & Gold Cuirass
    mb.cur_bone = 1u;
    mb.add_tapered_box({ 0.0f, 0.0f, 0.0f }, 0.98f, 1.46f, 0.19f, 0.13f, 0.27f, 0.17f, pal::kIvoryMarble);
    mb.add_tapered_box({ 0.0f, 0.0f, 0.11f }, 1.06f, 1.42f, 0.14f, 0.05f, 0.20f, 0.06f, pal::kGold);
    // Sunburst chest emblem
    mb.add_uv_sphere({ 0.0f, 1.28f, 0.18f }, { 0.07f, 0.07f, 0.03f }, 6, 8, pal::kSolarCore);
    // Gorget / collar
    mb.add_cylinder({ 0.0f, 1.44f, 0.0f }, 0.15f, 0.12f, 0.08f, 10, pal::kBronze);

    // Bone 2: Head / Plumed Helmet
    mb.cur_bone = 2u;
    mb.add_uv_sphere({ 0.0f, 1.63f, 0.01f }, { 0.13f, 0.16f, 0.14f }, 8, 10, pal::kGold);
    // Visor slit
    mb.add_box({ 0.0f, 1.62f, 0.12f }, { 0.09f, 0.028f, 0.03f }, pal::kObsidian);
    mb.add_box({ 0.0f, 1.56f, 0.11f }, { 0.06f, 0.045f, 0.04f }, pal::kBronze);
    // Crest & crimson plume
    mb.add_box({ 0.0f, 1.79f, -0.02f }, { 0.03f, 0.07f, 0.15f }, pal::kBronze);
    mb.add_tapered_box({ 0.0f, 0.0f, -0.10f }, 1.76f, 1.94f, 0.04f, 0.18f, 0.03f, 0.06f, pal::kCrimsonCape);
    mb.add_uv_sphere({ 0.0f, 1.76f, -0.22f }, { 0.05f, 0.12f, 0.10f }, 6, 8, pal::kCrimsonDark);

    // Bone 3: Left Arm
    mb.cur_bone = 3u;
    mb.add_cylinder({ -0.34f, 1.06f, 0.0f }, 0.07f, 0.085f, 0.34f, 8, pal::kIvoryMarble);
    mb.add_cylinder({ -0.35f, 0.78f, 0.04f }, 0.055f, 0.07f, 0.30f, 8, pal::kBronze);
    mb.add_uv_sphere({ -0.35f, 0.75f, 0.06f }, { 0.06f, 0.06f, 0.06f }, 6, 6, pal::kBronzeDark);

    // Bone 4: Right Arm + Solar Glaive
    mb.cur_bone = 4u;
    mb.add_cylinder({ 0.34f, 1.06f, 0.0f }, 0.07f, 0.085f, 0.34f, 8, pal::kIvoryMarble);
    mb.add_cylinder({ 0.35f, 0.80f, 0.06f }, 0.055f, 0.07f, 0.30f, 8, pal::kBronze);
    mb.add_uv_sphere({ 0.35f, 0.77f, 0.10f }, { 0.065f, 0.065f, 0.065f }, 6, 6, pal::kBronzeDark);
    // Glaive shaft angled slightly forward
    mb.add_box_rot({ 0.37f, 1.15f, 0.28f }, { 0.025f, 0.88f, 0.025f }, 0.22f, 0.0f, 0.0f, pal::kBronzeDark);
    // Crossguard + pommel
    mb.add_box_rot({ 0.37f, 1.56f, 0.38f }, { 0.11f, 0.03f, 0.04f }, 0.22f, 0.0f, 0.0f, pal::kGold);
    mb.add_uv_sphere({ 0.37f, 0.33f, 0.09f }, { 0.045f, 0.045f, 0.045f }, 6, 6, pal::kGold);
    // Glowing solar blade
    mb.add_box_rot({ 0.37f, 1.84f, 0.44f }, { 0.022f, 0.29f, 0.085f }, 0.22f, 0.0f, 0.0f, pal::kSolarCore);
    mb.add_box_rot({ 0.37f, 2.13f, 0.51f }, { 0.015f, 0.10f, 0.045f }, 0.22f, 0.0f, 0.0f, pal::kSolarAmber);

    // Bone 5: Left Leg
    mb.cur_bone = 5u;
    mb.add_cylinder({ -0.11f, 0.42f, 0.0f }, 0.075f, 0.095f, 0.42f, 8, pal::kWarmMarble);
    mb.add_cylinder({ -0.11f, 0.07f, 0.0f }, 0.068f, 0.078f, 0.36f, 8, pal::kBronze);
    mb.add_box({ -0.11f, 0.045f, 0.055f }, { 0.072f, 0.045f, 0.125f }, pal::kBronzeDark);

    // Bone 6: Right Leg
    mb.cur_bone = 6u;
    mb.add_cylinder({ 0.11f, 0.42f, 0.0f }, 0.075f, 0.095f, 0.42f, 8, pal::kWarmMarble);
    mb.add_cylinder({ 0.11f, 0.07f, 0.0f }, 0.068f, 0.078f, 0.36f, 8, pal::kBronze);
    mb.add_box({ 0.11f, 0.045f, 0.055f }, { 0.072f, 0.045f, 0.125f }, pal::kBronzeDark);

    // Bone 7: Cape Upper
    mb.cur_bone = 7u;
    mb.add_tapered_box({ 0.0f, 0.0f, -0.19f }, 0.86f, 1.44f, 0.29f, 0.025f, 0.24f, 0.03f, pal::kCrimsonCape);

    // Bone 8: Cape Lower
    mb.cur_bone = 8u;
    mb.add_tapered_box({ 0.0f, 0.0f, -0.25f }, 0.24f, 0.88f, 0.35f, 0.022f, 0.28f, 0.025f, pal::kCrimsonDark);
    mb.add_box({ 0.0f, 0.27f, -0.255f }, { 0.34f, 0.03f, 0.028f }, pal::kGold);

    // Pauldrons attached to Torso (Bone 1) so they stay anchored to the shoulders
    mb.cur_bone = 1u;
    mb.add_uv_sphere({ -0.32f, 1.42f, 0.0f }, { 0.14f, 0.11f, 0.15f }, 6, 8, pal::kGold);
    mb.add_uv_sphere({ 0.32f, 1.42f, 0.0f }, { 0.14f, 0.11f, 0.15f }, 6, 8, pal::kGold);
    // Buckler shield attached to Left Arm (Bone 3) facing outward (-X)
    mb.cur_bone = 3u;
    mb.add_box_rot({ -0.44f, 0.96f, 0.07f }, { 0.035f, 0.24f, 0.21f }, 0.0f, 0.18f, 0.0f, pal::kBronze);
    mb.add_uv_sphere({ -0.47f, 0.96f, 0.07f }, { 0.03f, 0.09f, 0.09f }, 6, 8, pal::kSolarAmber);

    return mb.upload_skinned(ctx);
}

/* ============================================================================
 * 2. Sculpted Skinned Obsidian Basalt Golem (8 bones, feet at y=0, ~2.25m)
 * ============================================================================ */

static inline uint32_t build_golem_skinned(GeaiHostContext* ctx) {
    MeshBuilder mb;
    mb.clear(true);

    // Bone 0: Pelvis
    mb.cur_bone = 0u;
    mb.add_tapered_box({ 0.0f, 0.0f, 0.0f }, 0.80f, 1.06f, 0.32f, 0.24f, 0.38f, 0.26f, pal::kObsidian);
    mb.add_box({ 0.0f, 0.92f, 0.24f }, { 0.18f, 0.09f, 0.05f }, pal::kBronzeDark);

    // Bone 1: Heavy Torso + Glowing Amber Rune Core
    mb.cur_bone = 1u;
    mb.add_tapered_box({ 0.0f, 0.0f, 0.0f }, 1.04f, 1.88f, 0.38f, 0.28f, 0.62f, 0.38f, pal::kBasalt);
    // Angled chest armor plates
    mb.add_box_rot({ -0.26f, 1.56f, 0.36f }, { 0.24f, 0.22f, 0.10f }, -0.15f, -0.22f, 0.0f, pal::kBasaltLight);
    mb.add_box_rot({ 0.26f, 1.56f, 0.36f }, { 0.24f, 0.22f, 0.10f }, -0.15f, 0.22f, 0.0f, pal::kBasaltLight);
    // Glowing amber core in center chest
    mb.add_uv_sphere({ 0.0f, 1.50f, 0.39f }, { 0.18f, 0.22f, 0.12f }, 6, 8, pal::kSolarAmber);
    mb.add_uv_sphere({ 0.0f, 1.50f, 0.44f }, { 0.10f, 0.13f, 0.08f }, 6, 6, pal::kSolarCore);

    // Bone 2: Head + Curved Basalt Horns
    mb.cur_bone = 2u;
    mb.add_tapered_box({ 0.0f, 0.0f, 0.10f }, 1.84f, 2.22f, 0.22f, 0.21f, 0.17f, 0.18f, pal::kObsidian);
    // Glowing eyes
    mb.add_box({ -0.09f, 2.06f, 0.30f }, { 0.045f, 0.025f, 0.025f }, pal::kSolarCore);
    mb.add_box({ 0.09f, 2.06f, 0.30f }, { 0.045f, 0.025f, 0.025f }, pal::kSolarCore);
    // Horns
    mb.add_cone({ -0.19f, 2.12f, 0.08f }, 0.065f, 0.26f, 6, pal::kBronzeDark);
    mb.add_cone({ 0.19f, 2.12f, 0.08f }, 0.065f, 0.26f, 6, pal::kBronzeDark);

    // Bone 3: Left Shoulder / Massive Stone Fist
    mb.cur_bone = 3u;
    mb.add_box_rot({ -0.76f, 1.66f, 0.0f }, { 0.26f, 0.22f, 0.26f }, 0.0f, 0.0f, 0.18f, pal::kBasaltLight);
    mb.add_cylinder({ -0.82f, 1.06f, 0.02f }, 0.16f, 0.20f, 0.56f, 7, pal::kBasalt);
    mb.add_box({ -0.86f, 0.80f, 0.08f }, { 0.22f, 0.26f, 0.24f }, pal::kObsidian);
    mb.add_box({ -0.86f, 0.80f, 0.31f }, { 0.16f, 0.07f, 0.04f }, pal::kSolarAmber);

    // Bone 4: Right Shoulder / Massive Stone Fist
    mb.cur_bone = 4u;
    mb.add_box_rot({ 0.76f, 1.66f, 0.0f }, { 0.26f, 0.22f, 0.26f }, 0.0f, 0.0f, -0.18f, pal::kBasaltLight);
    mb.add_cylinder({ 0.82f, 1.06f, 0.02f }, 0.16f, 0.20f, 0.56f, 7, pal::kBasalt);
    mb.add_box({ 0.86f, 0.80f, 0.08f }, { 0.22f, 0.26f, 0.24f }, pal::kObsidian);
    mb.add_box({ 0.86f, 0.80f, 0.31f }, { 0.16f, 0.07f, 0.04f }, pal::kSolarAmber);

    // Bone 5: Left Leg
    mb.cur_bone = 5u;
    mb.add_tapered_box({ -0.26f, 0.0f, 0.0f }, 0.0f, 0.84f, 0.19f, 0.21f, 0.15f, 0.18f, pal::kBasalt);
    mb.add_box({ -0.26f, 0.10f, 0.07f }, { 0.20f, 0.10f, 0.24f }, pal::kObsidian);

    // Bone 6: Right Leg
    mb.cur_bone = 6u;
    mb.add_tapered_box({ 0.26f, 0.0f, 0.0f }, 0.0f, 0.84f, 0.19f, 0.21f, 0.15f, 0.18f, pal::kBasalt);
    mb.add_box({ 0.26f, 0.10f, 0.07f }, { 0.20f, 0.10f, 0.24f }, pal::kObsidian);

    // Bone 7: Dorsal Basalt Spikes
    mb.cur_bone = 7u;
    mb.add_cone({ -0.28f, 1.78f, -0.28f }, 0.09f, 0.42f, 5, pal::kBasaltLight);
    mb.add_cone({ 0.0f, 1.84f, -0.32f }, 0.11f, 0.52f, 5, pal::kObsidian);
    mb.add_cone({ 0.28f, 1.78f, -0.28f }, 0.09f, 0.42f, 5, pal::kBasaltLight);

    return mb.upload_skinned(ctx);
}

/* ============================================================================
 * Static Sculpted 3D Assets (3..23)
 * ============================================================================ */

static inline uint32_t build_drake(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Sleek armored body (+Z forward)
    mb.add_uv_sphere({ 0.0f, 0.0f, 0.0f }, { 0.42f, 0.32f, 0.95f }, 8, 10, pal::kBronze);
    // Chest keel plate
    mb.add_box({ 0.0f, -0.18f, 0.22f }, { 0.24f, 0.10f, 0.55f }, pal::kGold);
    // Neck + crested head
    mb.add_box_rot({ 0.0f, 0.22f, 0.92f }, { 0.19f, 0.17f, 0.42f }, -0.35f, 0.0f, 0.0f, pal::kBronze);
    mb.add_tapered_box({ 0.0f, 0.0f, 1.38f }, 0.22f, 0.48f, 0.20f, 0.30f, 0.11f, 0.18f, pal::kGold);
    // Glowing amber eyes
    mb.add_uv_sphere({ -0.13f, 0.38f, 1.44f }, { 0.045f, 0.045f, 0.045f }, 5, 6, pal::kSolarCore);
    mb.add_uv_sphere({ 0.13f, 0.38f, 1.44f }, { 0.045f, 0.045f, 0.045f }, 5, 6, pal::kSolarCore);
    // Head crest
    mb.add_box_rot({ 0.0f, 0.56f, 1.15f }, { 0.04f, 0.12f, 0.30f }, -0.5f, 0.0f, 0.0f, pal::kTerracotta);
    // Swept wings
    for (int side = -1; side <= 1; side += 2) {
        const float s = static_cast<float>(side);
        mb.add_box_rot({ s * 0.95f, 0.22f, 0.05f }, { 0.68f, 0.04f, 0.34f }, 0.0f, s * -0.22f, s * 0.18f, pal::kBronzeDark);
        mb.add_box_rot({ s * 1.72f, 0.42f, -0.32f }, { 0.55f, 0.03f, 0.22f }, 0.0f, s * -0.45f, s * 0.24f, pal::kTerracotta);
        // Wing leading edge strut
        mb.add_box_rot({ s * 1.05f, 0.28f, 0.30f }, { 0.78f, 0.05f, 0.05f }, 0.0f, s * -0.24f, s * 0.18f, pal::kGold);
    }
    // Tail & rudder fin
    mb.add_tapered_box({ 0.0f, 0.0f, -1.25f }, -0.10f, 0.12f, 0.18f, 0.55f, 0.08f, 0.50f, pal::kBronze);
    mb.add_box_rot({ 0.0f, 0.10f, -1.85f }, { 0.28f, 0.03f, 0.24f }, 0.0f, 0.0f, 0.0f, pal::kGold);
    return mb.upload_static(ctx);
}

static inline uint32_t build_obelisk(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Stepped marble plinth (base y=0)
    mb.add_box({ 0.0f, 0.35f, 0.0f }, { 1.65f, 0.35f, 1.65f }, pal::kWarmMarble);
    mb.add_box({ 0.0f, 0.90f, 0.0f }, { 1.28f, 0.20f, 1.28f }, pal::kIvoryMarble);
    mb.add_box({ 0.0f, 1.25f, 0.0f }, { 1.02f, 0.15f, 1.02f }, pal::kBronze);
    // Tapered obelisk shaft (y=1.40 .. 6.50)
    mb.add_tapered_box({ 0.0f, 0.0f, 0.0f }, 1.40f, 6.50f, 0.78f, 0.78f, 0.44f, 0.44f, pal::kIvoryMarble);
    // Ornate bronze collar bands
    mb.add_box({ 0.0f, 2.75f, 0.0f }, { 0.74f, 0.09f, 0.74f }, pal::kBronze);
    mb.add_box({ 0.0f, 4.45f, 0.0f }, { 0.62f, 0.09f, 0.62f }, pal::kBronze);
    mb.add_box({ 0.0f, 6.10f, 0.0f }, { 0.50f, 0.11f, 0.50f }, pal::kGold);
    // Glowing pyramidion finial (y=6.50 .. 7.65)
    mb.add_tapered_box({ 0.0f, 0.0f, 0.0f }, 6.50f, 7.65f, 0.46f, 0.46f, 0.01f, 0.01f, pal::kSolarCore);
    // Subtle corner solar strips
    for (int sx = -1; sx <= 1; sx += 2) {
        mb.add_box({ static_cast<float>(sx) * 0.60f, 3.60f, 0.0f }, { 0.03f, 1.50f, 0.10f }, pal::kSolarAmber);
        mb.add_box({ 0.0f, 3.60f, static_cast<float>(sx) * 0.60f }, { 0.10f, 1.50f, 0.03f }, pal::kSolarAmber);
    }
    return mb.upload_static(ctx);
}

static inline uint32_t build_astrolabe_ring(GeaiHostContext* ctx) {
    MeshBuilder mb;
    mb.add_torus_ring({ 0.0f, 0.0f, 0.0f }, 2.40f, 0.11f, 32, 10, pal::kBronze, false);
    mb.add_torus_ring({ 0.0f, 0.0f, 0.0f }, 2.15f, 0.05f, 32, 8, pal::kGold, false);
    // Cardinal pointer notches
    for (int i = 0; i < 8; ++i) {
        const float a = solaris::kTwoPi * static_cast<float>(i) / 8.0f;
        const float len = (i % 2 == 0) ? 0.24f : 0.14f;
        const float rad = 2.40f + 0.11f;
        mb.add_box_rot({ std::cos(a) * rad, std::sin(a) * rad, 0.0f },
                       { len, 0.06f, 0.09f }, 0.0f, 0.0f, a,
                       (i % 2 == 0) ? pal::kSolarAmber : pal::kGold);
    }
    return mb.upload_static(ctx);
}

static inline uint32_t build_column(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Square plinth (y=0..0.42)
    mb.add_box({ 0.0f, 0.21f, 0.0f }, { 0.80f, 0.21f, 0.80f }, pal::kWarmMarble);
    // Torus attic base (y=0.42..0.72)
    mb.add_torus_ring({ 0.0f, 0.56f, 0.0f }, 0.56f, 0.13f, 16, 8, pal::kIvoryMarble, true);
    // 12-flute tapered shaft (y=0.68..5.95)
    mb.add_cylinder({ 0.0f, 0.68f, 0.0f }, 0.52f, 0.44f, 5.27f, 24, pal::kIvoryMarble, false, false, 0.06f);
    // Necking bronze ring
    mb.add_torus_ring({ 0.0f, 5.95f, 0.0f }, 0.46f, 0.06f, 16, 8, pal::kBronze, true);
    // Ornate acanthus bell capital (y=5.95..6.50)
    mb.add_cylinder({ 0.0f, 5.95f, 0.0f }, 0.46f, 0.72f, 0.55f, 12, pal::kWarmMarble, true, true, 0.08f);
    // Abacus cap (y=6.50..6.80)
    mb.add_box({ 0.0f, 6.65f, 0.0f }, { 0.82f, 0.15f, 0.82f }, pal::kIvoryMarble);
    return mb.upload_static(ctx);
}

static inline uint32_t build_temple_roof(GeaiHostContext* ctx) {
    MeshBuilder mb;
    const float hw = 9.0f;
    const float hd = 5.25f;
    const float arch_h = 0.72f;
    const float peak_y = 3.20f;

    // Architrave & cornice base (y=0..0.72)
    mb.add_box({ 0.0f, arch_h * 0.5f, 0.0f }, { hw, arch_h * 0.5f, hd }, pal::kIvoryMarble);
    mb.add_box({ 0.0f, arch_h - 0.10f, 0.0f }, { hw + 0.25f, 0.10f, hd + 0.25f }, pal::kWarmMarble);
    // Subtle gold frieze trim
    mb.add_box({ 0.0f, 0.34f, -hd - 0.03f }, { hw - 0.4f, 0.08f, 0.04f }, pal::kBronze);
    mb.add_box({ 0.0f, 0.34f, hd + 0.03f }, { hw - 0.4f, 0.08f, 0.04f }, pal::kBronze);

    // Triangular pediments (-Z & +Z faces)
    mb.add_tri_oriented({ -hw, arch_h, -hd }, { 0.0f, peak_y, -hd }, { hw, arch_h, -hd }, { 0, 0, -1 }, pal::kWarmMarble);
    mb.add_tri_oriented({ hw, arch_h, hd }, { 0.0f, peak_y, hd }, { -hw, arch_h, hd }, { 0, 0, 1 }, pal::kWarmMarble);

    // Golden sun medallions in pediments
    mb.add_uv_sphere({ 0.0f, 1.55f, -hd - 0.06f }, { 0.52f, 0.52f, 0.10f }, 8, 12, pal::kGold);
    mb.add_uv_sphere({ 0.0f, 1.55f, hd + 0.06f }, { 0.52f, 0.52f, 0.10f }, 8, 12, pal::kGold);

    // Pitched terracotta roof slopes (with slight overhang)
    const float rh = peak_y - arch_h;
    const float over_x = 0.45f;
    const float over_z = 0.45f;
    const V3 n_left = v3_norm({ -rh, hw, 0.0f });
    const V3 n_right = v3_norm({ rh, hw, 0.0f });

    // Left slope
    mb.add_quad_oriented({ -hw - over_x, arch_h - 0.12f, -hd - over_z },
                         { 0.0f, peak_y + 0.06f, -hd - over_z },
                         { 0.0f, peak_y + 0.06f, hd + over_z },
                         { -hw - over_x, arch_h - 0.12f, hd + over_z },
                         n_left, pal::kTerracotta, 0, 0, 4, 2);
    // Right slope
    mb.add_quad_oriented({ 0.0f, peak_y + 0.06f, -hd - over_z },
                         { hw + over_x, arch_h - 0.12f, -hd - over_z },
                         { hw + over_x, arch_h - 0.12f, hd + over_z },
                         { 0.0f, peak_y + 0.06f, hd + over_z },
                         n_right, pal::kTerracotta, 0, 0, 4, 2);
    // Ridge beam
    mb.add_box({ 0.0f, peak_y + 0.10f, 0.0f }, { 0.18f, 0.14f, hd + over_z }, pal::kTerracottaDk);
    // Bronze acroteria finials
    mb.add_cone({ 0.0f, peak_y + 0.20f, -hd - 0.12f }, 0.22f, 0.62f, 6, pal::kGold);
    mb.add_cone({ 0.0f, peak_y + 0.20f, hd + 0.12f }, 0.22f, 0.62f, 6, pal::kGold);

    return mb.upload_static(ctx);
}

static inline uint32_t build_viaduct_arch(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // width 9.0m (half_w 4.5), height 4.5m, depth 5.0m (half_d 2.5), top at y=0
    mb.add_extruded_arch(4.5f, 4.5f, 2.5f, 3.25f, 14, pal::kSandstone, pal::kWarmMarble);
    return mb.upload_static(ctx);
}

static inline uint32_t build_balustrade(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Length 4.0m along X, height 1.05m, base at y=0
    mb.add_box({ 0.0f, 0.10f, 0.0f }, { 2.0f, 0.10f, 0.20f }, pal::kWarmMarble);
    mb.add_box({ 0.0f, 0.96f, 0.0f }, { 2.0f, 0.09f, 0.22f }, pal::kIvoryMarble);
    // End square posts
    mb.add_box({ -1.85f, 0.53f, 0.0f }, { 0.16f, 0.43f, 0.18f }, pal::kIvoryMarble);
    mb.add_box({ 1.85f, 0.53f, 0.0f }, { 0.16f, 0.43f, 0.18f }, pal::kIvoryMarble);
    // Turned balusters
    const float prof[6][2] = {
        { 0.09f, 0.18f }, { 0.06f, 0.28f }, { 0.11f, 0.46f },
        { 0.055f, 0.64f }, { 0.085f, 0.78f }, { 0.095f, 0.88f }
    };
    for (int i = -3; i <= 3; ++i) {
        mb.add_lathe({ static_cast<float>(i) * 0.46f, 0.0f, 0.0f }, prof, 6, 8, pal::kIvoryMarble, false, false);
    }
    return mb.upload_static(ctx);
}

static inline uint32_t build_courtyard_slab(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Unit 1x1x1 centered horizontally, top at y=0
    mb.add_box({ 0.0f, -0.5f, 0.0f }, { 0.5f, 0.5f, 0.5f }, pal::kIvoryMarble, 0.5f);
    // Slight chamfer lip tucked strictly below top surface (top at -0.015) to avoid coplanar Z-fighting
    mb.add_box({ 0.0f, -0.055f, 0.0f }, { 0.505f, 0.04f, 0.505f }, pal::kWarmMarble, 0.5f);
    return mb.upload_static(ctx);
}

static inline uint32_t build_stairs(GeaiHostContext* ctx) {
    MeshBuilder mb;
    const int steps = 10;
    const float width = 10.0f;
    const float depth = 4.0f;
    const float total_h = 2.0f;
    const float sd = depth / static_cast<float>(steps);
    const float sh = total_h / static_cast<float>(steps);

    for (int i = 0; i < steps; ++i) {
        const float h = sh * static_cast<float>(i + 1);
        const float z_center = -depth * 0.5f + sd * (static_cast<float>(i) + 0.5f);
        mb.add_box({ 0.0f, h * 0.5f, z_center }, { (width - 0.8f) * 0.5f, h * 0.5f, sd * 0.52f },
                   (i % 2 == 0) ? pal::kIvoryMarble : pal::kWarmMarble);
    }
    // Side cheek walls
    for (int side = -1; side <= 1; side += 2) {
        const float cx = static_cast<float>(side) * (width * 0.5f - 0.22f);
        mb.add_box({ cx, total_h * 0.5f + 0.15f, depth * 0.32f }, { 0.24f, total_h * 0.5f + 0.15f, depth * 0.18f }, pal::kWarmMarble);
        mb.add_box({ cx, total_h * 0.28f + 0.10f, -depth * 0.20f }, { 0.24f, total_h * 0.28f + 0.10f, depth * 0.30f }, pal::kSandstone);
    }
    return mb.upload_static(ctx);
}

static inline uint32_t build_cypress(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Trunk
    mb.add_cylinder({ 0.0f, 0.0f, 0.0f }, 0.28f, 0.18f, 1.5f, 8, pal::kBark);
    // 4 tapered dark-emerald foliage tiers
    mb.add_cone({ 0.0f, 1.0f, 0.0f }, 1.15f, 2.8f, 10, pal::kCypressDark);
    mb.add_cone({ 0.0f, 2.5f, 0.0f }, 0.98f, 2.6f, 10, pal::kCypressMid);
    mb.add_cone({ 0.0f, 4.0f, 0.0f }, 0.72f, 2.3f, 9, pal::kCypressDark);
    mb.add_cone({ 0.0f, 5.4f, 0.0f }, 0.44f, 2.1f, 8, pal::kCypressMid);
    return mb.upload_static(ctx);
}

static inline uint32_t build_olive(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Curved trunk + two forked limbs
    mb.add_cylinder({ 0.0f, 0.0f, 0.0f }, 0.34f, 0.22f, 2.0f, 8, pal::kBark);
    mb.add_box_rot({ -0.42f, 2.3f, 0.08f }, { 0.14f, 0.72f, 0.14f }, 0.12f, 0.0f, 0.42f, pal::kBark);
    mb.add_box_rot({ 0.45f, 2.2f, -0.10f }, { 0.14f, 0.68f, 0.14f }, -0.10f, 0.0f, -0.44f, pal::kBark);
    // Lush sage-green canopy puffs
    mb.add_uv_sphere({ 0.0f, 3.35f, 0.0f }, { 1.45f, 0.95f, 1.35f }, 7, 10, pal::kOliveDark, 0.12f, 3u);
    mb.add_uv_sphere({ -1.05f, 3.05f, 0.35f }, { 1.05f, 0.78f, 0.98f }, 6, 9, pal::kOliveLight, 0.10f, 7u);
    mb.add_uv_sphere({ 1.08f, 2.95f, -0.25f }, { 1.08f, 0.76f, 1.02f }, 6, 9, pal::kOliveDark, 0.10f, 11u);
    mb.add_uv_sphere({ 0.15f, 4.05f, -0.20f }, { 1.02f, 0.74f, 0.95f }, 6, 8, pal::kOliveLight, 0.08f, 15u);
    return mb.upload_static(ctx);
}

static inline uint32_t build_mountain(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Jagged rocky granite base + bright sunlit snow cap ridges
    mb.add_cone({ 0.0f, 0.0f, 0.0f }, 18.0f, 19.5f, 10, pal::kGraniteDark);
    mb.add_cone({ -4.5f, 0.0f, 2.8f }, 10.5f, 14.0f, 8, pal::kGranite);
    mb.add_cone({ 5.2f, 0.0f, -2.5f }, 11.0f, 15.5f, 8, pal::kGranite);
    // Upper peak & snow cap
    mb.add_cylinder({ 0.0f, 10.5f, 0.0f }, 10.8f, 6.2f, 9.5f, 10, pal::kGranite, false, false, 0.16f);
    mb.add_cone({ 0.0f, 18.2f, 0.0f }, 6.8f, 10.0f, 10, pal::kSnow);
    mb.add_cone({ 4.6f, 11.5f, -2.0f }, 4.2f, 5.2f, 7, pal::kSnow);
    mb.add_cone({ -4.0f, 10.2f, 2.3f }, 3.8f, 4.5f, 7, pal::kSnow);
    return mb.upload_static(ctx);
}

static inline uint32_t build_cloud(GeaiHostContext* ctx) {
    MeshBuilder mb;
    mb.add_uv_sphere({ 0.0f, 0.25f, 0.0f }, { 2.8f, 1.45f, 1.9f }, 7, 10, pal::kCloudTop, 0.06f, 1u);
    mb.add_uv_sphere({ -2.2f, 0.0f, 0.2f }, { 1.9f, 1.05f, 1.5f }, 6, 9, pal::kCloudTop, 0.05f, 2u);
    mb.add_uv_sphere({ 2.3f, 0.05f, -0.2f }, { 2.0f, 1.1f, 1.6f }, 6, 9, pal::kCloudTop, 0.05f, 3u);
    mb.add_uv_sphere({ 0.0f, -0.45f, 0.0f }, { 3.1f, 0.65f, 1.85f }, 6, 10, pal::kCloudBot, 0.03f, 4u);
    return mb.upload_static(ctx);
}

static inline uint32_t build_crate(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Unit 1x1x1 centered at (0,0,0) matching physics box half-extents 0.5
    mb.add_box({ 0.0f, 0.0f, 0.0f }, { 0.46f, 0.46f, 0.46f }, pal::kWood);
    // Corner framing beams
    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sz = -1; sz <= 1; sz += 2) {
            mb.add_box({ static_cast<float>(sx) * 0.46f, 0.0f, static_cast<float>(sz) * 0.46f },
                       { 0.045f, 0.50f, 0.045f }, pal::kWoodDark);
        }
        // Horizontal top/bottom rails
        mb.add_box({ 0.0f, 0.46f, static_cast<float>(sx) * 0.46f }, { 0.50f, 0.045f, 0.045f }, pal::kWoodDark);
        mb.add_box({ 0.0f, -0.46f, static_cast<float>(sx) * 0.46f }, { 0.50f, 0.045f, 0.045f }, pal::kWoodDark);
        mb.add_box({ static_cast<float>(sx) * 0.46f, 0.46f, 0.0f }, { 0.045f, 0.045f, 0.50f }, pal::kWoodDark);
        mb.add_box({ static_cast<float>(sx) * 0.46f, -0.46f, 0.0f }, { 0.045f, 0.045f, 0.50f }, pal::kWoodDark);
    }
    // Diagonal cross braces
    mb.add_box_rot({ 0.0f, 0.0f, -0.475f }, { 0.04f, 0.54f, 0.025f }, 0.0f, 0.0f, 0.785f, pal::kWoodLight);
    mb.add_box_rot({ 0.0f, 0.0f, 0.475f }, { 0.04f, 0.54f, 0.025f }, 0.0f, 0.0f, -0.785f, pal::kWoodLight);
    return mb.upload_static(ctx);
}

static inline uint32_t build_marble_block(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // 1x1x1 centered at (0,0,0) with gold inlay band
    mb.add_box({ 0.0f, 0.0f, 0.0f }, { 0.49f, 0.49f, 0.49f }, pal::kIvoryMarble);
    mb.add_box({ 0.0f, 0.46f, 0.0f }, { 0.46f, 0.04f, 0.46f }, pal::kWarmMarble);
    mb.add_box({ 0.0f, -0.46f, 0.0f }, { 0.46f, 0.04f, 0.46f }, pal::kWarmMarble);
    mb.add_box({ 0.0f, 0.0f, 0.0f }, { 0.50f, 0.055f, 0.50f }, pal::kGold);
    return mb.upload_static(ctx);
}

static inline uint32_t build_urn(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Centered at (0,0,0), height ~1.0m
    const float prof[9][2] = {
        { 0.16f, -0.50f }, { 0.22f, -0.44f }, { 0.11f, -0.34f },
        { 0.30f, -0.10f }, { 0.34f,  0.08f }, { 0.20f,  0.26f },
        { 0.13f,  0.34f }, { 0.16f,  0.44f }, { 0.22f,  0.50f }
    };
    mb.add_lathe({ 0.0f, 0.0f, 0.0f }, prof, 9, 14, pal::kBronze, true, false);
    // Decorative gold band around belly
    mb.add_torus_ring({ 0.0f, 0.06f, 0.0f }, 0.34f, 0.024f, 16, 6, pal::kGold, true);
    // Twin curved handles
    for (int side = -1; side <= 1; side += 2) {
        const float s = static_cast<float>(side);
        mb.add_box_rot({ s * 0.28f, 0.27f, 0.0f }, { 0.03f, 0.16f, 0.04f }, 0.0f, 0.0f, s * 0.35f, pal::kBronzeDark);
        mb.add_box({ s * 0.21f, 0.40f, 0.0f }, { 0.08f, 0.028f, 0.04f }, pal::kBronzeDark);
    }
    return mb.upload_static(ctx);
}

static inline uint32_t build_barrel(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Explosive solar-amber barrel, centered at (0,0,0), height 1.0m, radius ~0.42m
    const float prof[7][2] = {
        { 0.33f, -0.50f }, { 0.38f, -0.34f }, { 0.42f, -0.12f },
        { 0.42f,  0.12f }, { 0.38f,  0.34f }, { 0.33f,  0.50f },
        { 0.30f,  0.50f }
    };
    mb.add_lathe({ 0.0f, 0.0f, 0.0f }, prof, 7, 14, pal::kWoodDark, true, true);
    // Bronze hoops
    mb.add_torus_ring({ 0.0f, -0.34f, 0.0f }, 0.39f, 0.025f, 16, 6, pal::kBronze, true);
    mb.add_torus_ring({ 0.0f, 0.34f, 0.0f }, 0.39f, 0.025f, 16, 6, pal::kBronze, true);
    // Deep crimson-iron powder band at center (non-neon grounded gunpowder keg)
    mb.add_torus_ring({ 0.0f, 0.0f, 0.0f }, 0.425f, 0.048f, 16, 6, pal::kTerracotta, true);
    return mb.upload_static(ctx);
}

static inline uint32_t build_chest_base(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Base at y=0, width 1.2m, height ~0.85m
    mb.add_box({ 0.0f, 0.28f, 0.0f }, { 0.60f, 0.28f, 0.38f }, pal::kWoodDark);
    // Domed lid
    mb.add_box({ 0.0f, 0.62f, 0.0f }, { 0.62f, 0.09f, 0.40f }, pal::kWood);
    mb.add_uv_sphere({ 0.0f, 0.66f, 0.0f }, { 0.61f, 0.20f, 0.39f }, 6, 10, pal::kWood);
    // Bronze straps
    mb.add_box({ -0.38f, 0.42f, 0.0f }, { 0.045f, 0.43f, 0.42f }, pal::kBronze);
    mb.add_box({ 0.38f, 0.42f, 0.0f }, { 0.045f, 0.43f, 0.42f }, pal::kBronze);
    // Lock clasp & gem
    mb.add_box({ 0.0f, 0.48f, 0.40f }, { 0.11f, 0.12f, 0.04f }, pal::kGold);
    mb.add_uv_sphere({ 0.0f, 0.48f, 0.44f }, { 0.045f, 0.045f, 0.03f }, 5, 6, pal::kSolarCore);
    return mb.upload_static(ctx);
}

static inline uint32_t build_brazier(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Base at y=0, height ~1.4m
    mb.add_cylinder({ 0.0f, 0.0f, 0.0f }, 0.50f, 0.42f, 0.18f, 8, pal::kIronDark);
    // Tripod legs
    for (int i = 0; i < 3; ++i) {
        const float a = solaris::kTwoPi * static_cast<float>(i) / 3.0f;
        mb.add_box_rot({ std::cos(a) * 0.26f, 0.52f, std::sin(a) * 0.26f },
                       { 0.06f, 0.46f, 0.06f }, 0.0f, -a, 0.18f, pal::kBronzeDark);
    }
    // Central fluted shaft
    mb.add_cylinder({ 0.0f, 0.18f, 0.0f }, 0.16f, 0.12f, 0.85f, 12, pal::kBronze, false, false, 0.08f);
    // Wide bowl
    const float bowl[5][2] = {
        { 0.18f, 1.00f }, { 0.42f, 1.12f }, { 0.56f, 1.28f },
        { 0.58f, 1.38f }, { 0.48f, 1.38f }
    };
    mb.add_lathe({ 0.0f, 0.0f, 0.0f }, bowl, 5, 14, pal::kIronDark, true, false);
    mb.add_torus_ring({ 0.0f, 1.34f, 0.0f }, 0.56f, 0.045f, 16, 6, pal::kBronze, true);
    // Glowing coal bed
    mb.add_uv_sphere({ 0.0f, 1.24f, 0.0f }, { 0.44f, 0.14f, 0.44f }, 6, 10, pal::kCoalGlow);
    return mb.upload_static(ctx);
}

static inline uint32_t build_solar_orb(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Faceted golden crystal orb (radius 0.5m) + glowing core ring
    mb.add_uv_sphere({ 0.0f, 0.0f, 0.0f }, { 0.44f, 0.44f, 0.44f }, 5, 8, pal::kSolarCore);
    mb.add_torus_ring({ 0.0f, 0.0f, 0.0f }, 0.50f, 0.055f, 18, 6, pal::kSolarAmber, true);
    mb.add_torus_ring({ 0.0f, 0.0f, 0.0f }, 0.50f, 0.04f, 18, 6, pal::kGold, false);
    return mb.upload_static(ctx);
}

static inline uint32_t build_jump_pad(GeaiHostContext* ctx) {
    MeshBuilder mb;
    // Base at y=0, radius 1.5m, height ~0.28m
    mb.add_cylinder({ 0.0f, 0.0f, 0.0f }, 1.52f, 1.42f, 0.16f, 18, pal::kWarmMarble);
    mb.add_cylinder({ 0.0f, 0.16f, 0.0f }, 1.24f, 1.18f, 0.10f, 18, pal::kBronze);
    mb.add_torus_ring({ 0.0f, 0.25f, 0.0f }, 1.05f, 0.06f, 24, 6, pal::kBronzeDark, true);
    mb.add_torus_ring({ 0.0f, 0.26f, 0.0f }, 0.56f, 0.045f, 18, 6, pal::kGold, true);
    return mb.upload_static(ctx);
}

/* ============================================================================
 * 14 Procedural RGBA8 Textures (pixel_art = 0)
 * ============================================================================ */

static inline uint32_t upload_tex(GeaiHostContext* ctx, uint32_t w, uint32_t h, const std::vector<uint8_t>& px) {
    if (!ctx || !ctx->create_texture_rgba8 || px.size() < static_cast<size_t>(w) * static_cast<size_t>(h) * 4u) {
        return 0u;
    }
    return ctx->create_texture_rgba8(ctx->render_user, w, h, px.data(), 0u);
}

static inline void build_marble_textures(GeaiHostContext* ctx, solaris::MeshHandles& a) {
    const uint32_t aw = 256u, ah = 256u;
    std::vector<uint8_t> alb(aw * ah * 4u);
    for (uint32_t y = 0u; y < ah; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(ah);
        for (uint32_t x = 0u; x < aw; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(aw);
            const float n = fbm_tile(u, v, 4, 17u);
            const float vein = std::fabs(std::sin((u * 6.0f + v * 3.0f + n * 2.8f) * solaris::kPi));
            const float vmask = std::pow(clamp01(1.0f - vein), 6.0f);

            // 2x2 subtle marble tile grout lines
            const float tu = std::fmod(u * 2.0f, 1.0f);
            const float tv = std::fmod(v * 2.0f, 1.0f);
            const float grout = (tu < 0.018f || tu > 0.982f || tv < 0.018f || tv > 0.982f) ? 0.56f : 1.0f;

            const float r = (0.80f - vmask * 0.16f - n * 0.06f) * grout;
            const float g = (0.75f - vmask * 0.16f - n * 0.06f) * grout;
            const float b = (0.67f - vmask * 0.18f - n * 0.07f) * grout;
            const size_t i = (static_cast<size_t>(y) * aw + x) * 4u;
            alb[i + 0u] = to_u8(r);
            alb[i + 1u] = to_u8(g);
            alb[i + 2u] = to_u8(b);
            alb[i + 3u] = 255u;
        }
    }
    a.tex_marble_albedo = upload_tex(ctx, aw, ah, alb);

    const uint32_t nw = 128u, nh = 128u;
    std::vector<uint8_t> nrm(nw * nh * 4u);
    std::vector<uint8_t> orm(nw * nh * 4u);
    for (uint32_t y = 0u; y < nh; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(nh);
        for (uint32_t x = 0u; x < nw; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(nw);
            const float tu = std::fmod(u * 2.0f, 1.0f);
            const float tv = std::fmod(v * 2.0f, 1.0f);
            float nx = 0.0f, ny = 0.0f;
            if (tu < 0.04f) nx = 0.45f;
            else if (tu > 0.96f) nx = -0.45f;
            if (tv < 0.04f) ny = 0.45f;
            else if (tv > 0.96f) ny = -0.45f;
            const float n = fbm_tile(u, v, 8, 53u);
            nx += (n - 0.5f) * 0.10f;
            ny += (tile_noise2(u, v, 8, 91u) - 0.5f) * 0.10f;
            const float nz = std::sqrt(std::max(0.01f, 1.0f - nx * nx - ny * ny));
            const size_t i = (static_cast<size_t>(y) * nw + x) * 4u;
            nrm[i + 0u] = to_u8(nx * 0.5f + 0.5f);
            nrm[i + 1u] = to_u8(ny * 0.5f + 0.5f);
            nrm[i + 2u] = to_u8(nz * 0.5f + 0.5f);
            nrm[i + 3u] = 255u;

            const bool is_grout = (tu < 0.025f || tu > 0.975f || tv < 0.025f || tv > 0.975f);
            orm[i + 0u] = to_u8(is_grout ? 0.65f : 0.98f); // AO
            orm[i + 1u] = to_u8(is_grout ? 0.88f : (0.28f + n * 0.14f)); // Roughness
            orm[i + 2u] = to_u8(0.04f); // Metallic
            orm[i + 3u] = 255u;
        }
    }
    a.tex_marble_normal = upload_tex(ctx, nw, nh, nrm);
    a.tex_marble_orm = upload_tex(ctx, nw, nh, orm);
}

static inline void build_sandstone_textures(GeaiHostContext* ctx, solaris::MeshHandles& a) {
    const uint32_t aw = 256u, ah = 256u;
    std::vector<uint8_t> alb(aw * ah * 4u);
    for (uint32_t y = 0u; y < ah; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(ah);
        const int row = static_cast<int>(v * 4.0f);
        const float tv = std::fmod(v * 4.0f, 1.0f);
        const float row_off = (row % 2 == 0) ? 0.0f : 0.5f;
        for (uint32_t x = 0u; x < aw; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(aw);
            const float tu = std::fmod(u * 2.0f + row_off, 1.0f);
            const bool mortar = (tu < 0.024f || tu > 0.976f || tv < 0.042f || tv > 0.958f);
            const float grain = fbm_tile(u, v, 8, 123u);
            const float tint = 0.92f + 0.12f * hash2(static_cast<int>(u * 2.0f + row_off), row, 41u);
            const float m = mortar ? 0.68f : tint;
            const size_t i = (static_cast<size_t>(y) * aw + x) * 4u;
            alb[i + 0u] = to_u8((0.83f - grain * 0.12f) * m);
            alb[i + 1u] = to_u8((0.70f - grain * 0.12f) * m);
            alb[i + 2u] = to_u8((0.50f - grain * 0.10f) * m);
            alb[i + 3u] = 255u;
        }
    }
    a.tex_sandstone_albedo = upload_tex(ctx, aw, ah, alb);

    const uint32_t nw = 128u, nh = 128u;
    std::vector<uint8_t> nrm(nw * nh * 4u);
    for (uint32_t y = 0u; y < nh; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(nh);
        const int row = static_cast<int>(v * 4.0f);
        const float tv = std::fmod(v * 4.0f, 1.0f);
        const float row_off = (row % 2 == 0) ? 0.0f : 0.5f;
        for (uint32_t x = 0u; x < nw; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(nw);
            const float tu = std::fmod(u * 2.0f + row_off, 1.0f);
            float nx = 0.0f, ny = 0.0f;
            if (tu < 0.06f) nx = 0.5f;
            else if (tu > 0.94f) nx = -0.5f;
            if (tv < 0.08f) ny = 0.5f;
            else if (tv > 0.92f) ny = -0.5f;
            nx += (fbm_tile(u, v, 8, 211u) - 0.5f) * 0.28f;
            ny += (fbm_tile(u, v, 8, 277u) - 0.5f) * 0.28f;
            const float nz = std::sqrt(std::max(0.01f, 1.0f - nx * nx - ny * ny));
            const size_t i = (static_cast<size_t>(y) * nw + x) * 4u;
            nrm[i + 0u] = to_u8(nx * 0.5f + 0.5f);
            nrm[i + 1u] = to_u8(ny * 0.5f + 0.5f);
            nrm[i + 2u] = to_u8(nz * 0.5f + 0.5f);
            nrm[i + 3u] = 255u;
        }
    }
    a.tex_sandstone_normal = upload_tex(ctx, nw, nh, nrm);
}

static inline uint32_t build_terracotta_tex(GeaiHostContext* ctx) {
    const uint32_t w = 128u, h = 128u;
    std::vector<uint8_t> px(w * h * 4u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(h);
        const float tv = std::fmod(v * 6.0f, 1.0f);
        for (uint32_t x = 0u; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(w);
            const float wave = 0.5f + 0.5f * std::sin(u * 8.0f * solaris::kTwoPi);
            const float lap = (tv < 0.14f) ? 0.68f : (0.86f + 0.14f * tv);
            const float n = fbm_tile(u, v, 6, 303u);
            const float s = (0.76f + 0.24f * wave) * lap * (0.92f + 0.14f * n);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            px[i + 0u] = to_u8(0.80f * s);
            px[i + 1u] = to_u8(0.38f * s);
            px[i + 2u] = to_u8(0.24f * s);
            px[i + 3u] = 255u;
        }
    }
    return upload_tex(ctx, w, h, px);
}

static inline uint32_t build_bronze_tex(GeaiHostContext* ctx) {
    const uint32_t w = 128u, h = 128u;
    std::vector<uint8_t> px(w * h * 4u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(h);
        for (uint32_t x = 0u; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(w);
            const float brush = tile_noise2(u * 0.25f, v * 4.0f, 8, 409u);
            const float patina = fbm_tile(u, v, 4, 419u);
            const float s = 0.88f + 0.22f * brush;
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            px[i + 0u] = to_u8((0.76f - patina * 0.08f) * s);
            px[i + 1u] = to_u8((0.57f - patina * 0.06f) * s);
            px[i + 2u] = to_u8((0.28f - patina * 0.02f) * s);
            px[i + 3u] = 255u;
        }
    }
    return upload_tex(ctx, w, h, px);
}

static inline uint32_t build_scorch_tex(GeaiHostContext* ctx) {
    const uint32_t w = 128u, h = 128u;
    std::vector<uint8_t> px(w * h * 4u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float dy = (static_cast<float>(y) / static_cast<float>(h)) * 2.0f - 1.0f;
        for (uint32_t x = 0u; x < w; ++x) {
            const float dx = (static_cast<float>(x) / static_cast<float>(w)) * 2.0f - 1.0f;
            const float d = std::sqrt(dx * dx + dy * dy);
            const float n = vnoise2(dx * 5.0f + 8.0f, dy * 5.0f + 8.0f, 77u);
            const float alpha = clamp01(1.0f - (d + (n - 0.5f) * 0.22f));
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            px[i + 0u] = to_u8(0.10f + 0.06f * n);
            px[i + 1u] = to_u8(0.08f + 0.04f * n);
            px[i + 2u] = to_u8(0.07f);
            px[i + 3u] = to_u8(alpha * alpha * 0.88f);
        }
    }
    return upload_tex(ctx, w, h, px);
}

static inline uint32_t build_rune_tex(GeaiHostContext* ctx) {
    const uint32_t w = 128u, h = 128u;
    std::vector<uint8_t> px(w * h * 4u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float dy = (static_cast<float>(y) / static_cast<float>(h)) * 2.0f - 1.0f;
        for (uint32_t x = 0u; x < w; ++x) {
            const float dx = (static_cast<float>(x) / static_cast<float>(w)) * 2.0f - 1.0f;
            const float d = std::sqrt(dx * dx + dy * dy);
            const float ang = std::atan2(dy, dx);
            const float outer_ring = std::exp(-std::pow((d - 0.78f) * 18.0f, 2.0f));
            const float inner_ring = std::exp(-std::pow((d - 0.48f) * 20.0f, 2.0f));
            const float rays = (d > 0.46f && d < 0.78f) ? std::pow(clamp01(std::cos(ang * 8.0f)), 10.0f) : 0.0f;
            const float core = std::exp(-d * d * 12.0f) * 0.55f;
            const float a = clamp01(outer_ring + inner_ring + rays * 0.8f + core);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            px[i + 0u] = to_u8(1.00f);
            px[i + 1u] = to_u8(0.80f + 0.16f * core);
            px[i + 2u] = to_u8(0.28f + 0.35f * core);
            px[i + 3u] = to_u8(a);
        }
    }
    return upload_tex(ctx, w, h, px);
}

static inline uint32_t build_glow_tex(GeaiHostContext* ctx) {
    const uint32_t w = 64u, h = 64u;
    std::vector<uint8_t> px(w * h * 4u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float dy = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f - 1.0f;
        for (uint32_t x = 0u; x < w; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f;
            const float d = std::sqrt(dx * dx + dy * dy);
            const float fall = clamp01(1.0f - d);
            const float g = fall * fall * (1.2f - 0.2f * fall);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            px[i + 0u] = 255u;
            px[i + 1u] = 255u;
            px[i + 2u] = 255u;
            px[i + 3u] = to_u8(g);
        }
    }
    return upload_tex(ctx, w, h, px);
}

static inline uint32_t build_icon_hero(GeaiHostContext* ctx) {
    const uint32_t w = 64u, h = 64u;
    std::vector<uint8_t> px(w * h * 4u, 0u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float dy = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f - 1.0f;
        for (uint32_t x = 0u; x < w; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f;
            const float d = std::sqrt(dx * dx + dy * dy);
            if (d > 0.96f) continue;
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            // Crimson shield backdrop with gold rim
            if (d > 0.80f) {
                px[i + 0u] = to_u8(0.92f); px[i + 1u] = to_u8(0.72f); px[i + 2u] = to_u8(0.28f); px[i + 3u] = 255u;
            } else {
                const float ang = std::atan2(dy, dx);
                const float rays = (d > 0.24f && d < 0.72f) ? std::pow(clamp01(std::cos(ang * 8.0f)), 6.0f) : 0.0f;
                const bool helm = (std::fabs(dx) < 0.28f && dy > -0.35f && dy < 0.35f);
                const bool visor = (std::fabs(dx) < 0.20f && dy > -0.06f && dy < 0.05f);
                if (visor) {
                    px[i + 0u] = 24u; px[i + 1u] = 24u; px[i + 2u] = 28u; px[i + 3u] = 255u;
                } else if (helm) {
                    px[i + 0u] = to_u8(0.94f); px[i + 1u] = to_u8(0.84f); px[i + 2u] = to_u8(0.45f); px[i + 3u] = 255u;
                } else {
                    px[i + 0u] = to_u8(0.62f + 0.36f * rays);
                    px[i + 1u] = to_u8(0.16f + 0.62f * rays);
                    px[i + 2u] = to_u8(0.14f + 0.16f * rays);
                    px[i + 3u] = 255u;
                }
            }
        }
    }
    return upload_tex(ctx, w, h, px);
}

static inline uint32_t build_icon_bolt(GeaiHostContext* ctx) {
    const uint32_t w = 64u, h = 64u;
    std::vector<uint8_t> px(w * h * 4u, 0u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float dy = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f - 1.0f;
        for (uint32_t x = 0u; x < w; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f;
            const float d = std::sqrt(dx * dx + dy * dy);
            if (d > 0.96f) continue;
            // Diagonal solar lance spark
            const float u = (dx - dy) * 0.707f;
            const float v = (dx + dy) * 0.707f;
            const float shaft = clamp01(1.0f - std::fabs(v) * 6.5f) * clamp01(1.0f - std::fabs(u) * 1.1f);
            const float tip = std::exp(-((dx - 0.34f) * (dx - 0.34f) + (dy + 0.34f) * (dy + 0.34f)) * 14.0f);
            const float glow = clamp01(shaft + tip);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            px[i + 0u] = to_u8(0.18f + 0.82f * glow);
            px[i + 1u] = to_u8(0.14f + 0.74f * glow);
            px[i + 2u] = to_u8(0.10f + 0.38f * tip);
            px[i + 3u] = 255u;
        }
    }
    return upload_tex(ctx, w, h, px);
}

static inline uint32_t build_icon_push(GeaiHostContext* ctx) {
    const uint32_t w = 64u, h = 64u;
    std::vector<uint8_t> px(w * h * 4u, 0u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float dy = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f - 1.0f;
        for (uint32_t x = 0u; x < w; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f;
            const float d = std::sqrt(dx * dx + dy * dy);
            if (d > 0.96f) continue;
            const float r1 = std::exp(-std::pow((d - 0.28f) * 12.0f, 2.0f));
            const float r2 = std::exp(-std::pow((d - 0.56f) * 12.0f, 2.0f));
            const float r3 = std::exp(-std::pow((d - 0.80f) * 14.0f, 2.0f));
            const float wv = clamp01(r1 + r2 * 0.9f + r3 * 0.75f);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            px[i + 0u] = to_u8(0.10f + 0.24f * wv);
            px[i + 1u] = to_u8(0.18f + 0.68f * wv);
            px[i + 2u] = to_u8(0.24f + 0.68f * wv);
            px[i + 3u] = 255u;
        }
    }
    return upload_tex(ctx, w, h, px);
}

static inline uint32_t build_icon_meteor(GeaiHostContext* ctx) {
    const uint32_t w = 64u, h = 64u;
    std::vector<uint8_t> px(w * h * 4u, 0u);
    for (uint32_t y = 0u; y < h; ++y) {
        const float dy = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f - 1.0f;
        for (uint32_t x = 0u; x < w; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f;
            const float d = std::sqrt(dx * dx + dy * dy);
            if (d > 0.96f) continue;
            const float orb = std::exp(-((dx + 0.14f) * (dx + 0.14f) + (dy - 0.14f) * (dy - 0.14f)) * 9.0f);
            const float tail = clamp01(1.0f - std::fabs(dx + dy) * 2.6f) * clamp01((dx - dy) * 0.9f + 0.35f);
            const float blaze = clamp01(orb * 1.15f + tail * 0.72f);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            px[i + 0u] = to_u8(0.22f + 0.78f * blaze);
            px[i + 1u] = to_u8(0.10f + 0.54f * blaze + 0.28f * orb);
            px[i + 2u] = to_u8(0.08f + 0.22f * orb * orb);
            px[i + 3u] = 255u;
        }
    }
    return upload_tex(ctx, w, h, px);
}

} // namespace solaris_models

static inline void solaris_init_assets(GeaiHostContext* ctx, solaris::SolarisState* st) {
    if (!ctx || !st || st->assets.assets_ready) {
        return;
    }
    solaris::MeshHandles& a = st->assets;

    // Skinned meshes (2)
    a.skinned_hero = solaris_models::build_hero_skinned(ctx);
    a.skinned_golem = solaris_models::build_golem_skinned(ctx);

    // Static sculpted meshes (21)
    a.mesh_drake = solaris_models::build_drake(ctx);
    a.mesh_obelisk = solaris_models::build_obelisk(ctx);
    a.mesh_astrolabe_ring = solaris_models::build_astrolabe_ring(ctx);
    a.mesh_column = solaris_models::build_column(ctx);
    a.mesh_temple_roof = solaris_models::build_temple_roof(ctx);
    a.mesh_viaduct_arch = solaris_models::build_viaduct_arch(ctx);
    a.mesh_balustrade = solaris_models::build_balustrade(ctx);
    a.mesh_courtyard_slab = solaris_models::build_courtyard_slab(ctx);
    a.mesh_stairs = solaris_models::build_stairs(ctx);
    a.mesh_cypress = solaris_models::build_cypress(ctx);
    a.mesh_olive = solaris_models::build_olive(ctx);
    a.mesh_mountain = solaris_models::build_mountain(ctx);
    a.mesh_cloud = solaris_models::build_cloud(ctx);
    a.mesh_crate = solaris_models::build_crate(ctx);
    a.mesh_marble_block = solaris_models::build_marble_block(ctx);
    a.mesh_urn = solaris_models::build_urn(ctx);
    a.mesh_barrel = solaris_models::build_barrel(ctx);
    a.mesh_chest_base = solaris_models::build_chest_base(ctx);
    a.mesh_brazier = solaris_models::build_brazier(ctx);
    a.mesh_solar_orb = solaris_models::build_solar_orb(ctx);
    a.mesh_jump_pad = solaris_models::build_jump_pad(ctx);

    // Procedural RGBA8 textures (14)
    solaris_models::build_marble_textures(ctx, a);
    solaris_models::build_sandstone_textures(ctx, a);
    a.tex_terracotta = solaris_models::build_terracotta_tex(ctx);
    a.tex_bronze = solaris_models::build_bronze_tex(ctx);
    a.tex_scorch = solaris_models::build_scorch_tex(ctx);
    a.tex_rune = solaris_models::build_rune_tex(ctx);
    a.tex_glow = solaris_models::build_glow_tex(ctx);
    a.tex_icon_hero = solaris_models::build_icon_hero(ctx);
    a.tex_icon_bolt = solaris_models::build_icon_bolt(ctx);
    a.tex_icon_push = solaris_models::build_icon_push(ctx);
    a.tex_icon_meteor = solaris_models::build_icon_meteor(ctx);

    a.assets_ready = 1u;
}
