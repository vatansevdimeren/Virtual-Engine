#pragma once

#include "geai/picture.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace geai::cook {

struct CookOptions {
    bool remove_bg = true;
    u8 bg_tolerance = 28u;
    bool auto_crop = true;
    u32 padding = 1u;
    u32 target_w = 0u;
    u32 target_h = 0u;
    bool pixel_art = false;
};

struct CookReport {
    u32 src_w = 0u;
    u32 src_h = 0u;
    u32 out_w = 0u;
    u32 out_h = 0u;
    u64 bg_pixels_removed = 0u;
};

namespace detail {

inline bool rgba_byte_size(u32 w, u32 h, usize& out_bytes) noexcept {
    if (w == 0u || h == 0u) {
        out_bytes = 0u;
        return false;
    }
    constexpr usize kMaxBytes = std::numeric_limits<usize>::max();
    if (static_cast<usize>(w) > kMaxBytes / 4u) {
        return false;
    }
    const usize row_bytes = static_cast<usize>(w) * 4u;
    if (static_cast<usize>(h) > kMaxBytes / row_bytes) {
        return false;
    }
    out_bytes = row_bytes * static_cast<usize>(h);
    return true;
}

inline u32 rgb_dist_sq(u8 r0, u8 g0, u8 b0, u8 r1, u8 g1, u8 b1) noexcept {
    const i32 dr = static_cast<i32>(r0) - static_cast<i32>(r1);
    const i32 dg = static_cast<i32>(g0) - static_cast<i32>(g1);
    const i32 db = static_cast<i32>(b0) - static_cast<i32>(b1);
    return static_cast<u32>(dr * dr + dg * dg + db * db);
}

inline u8 clamp_to_u8(f32 v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) {
        return 0u;
    }
    if (v >= 255.0f) {
        return 255u;
    }
    return static_cast<u8>(v + 0.5f);
}

}  // namespace detail

// Detects the dominant background color from the 4 corners, flood-fills from all border pixels
// within Euclidean RGB tolerance, sets matched background pixels to alpha = 0, and softly feathers
// adjacent near-background fringe pixels. Returns the number of pixels made transparent.
inline u64 remove_solid_background(std::vector<u8>& rgba, u32 w, u32 h, u8 tolerance) {
    usize expected = 0u;
    if (!detail::rgba_byte_size(w, h, expected) || rgba.size() < expected) {
        return 0u;
    }

    const u32 corner_coords[4][2] = {
        {0u, 0u},
        {w - 1u, 0u},
        {0u, h - 1u},
        {w - 1u, h - 1u},
    };

    struct CornerSample {
        u8 r = 0u;
        u8 g = 0u;
        u8 b = 0u;
        bool valid = false;
    };

    std::array<CornerSample, 4> corners{};
    u32 valid_count = 0u;
    for (u32 i = 0u; i < 4u; ++i) {
        const usize idx = (static_cast<usize>(corner_coords[i][1]) * w + corner_coords[i][0]) * 4u;
        if (rgba[idx + 3u] > 0u) {
            corners[i] = {rgba[idx + 0u], rgba[idx + 1u], rgba[idx + 2u], true};
            ++valid_count;
        }
    }

    if (valid_count == 0u) {
        return 0u;
    }

    const u32 tol_sq = static_cast<u32>(tolerance) * static_cast<u32>(tolerance);

    // Pick the dominant corner color cluster (deterministic tie-break: earliest corner).
    u32 best_idx = 0u;
    u32 best_votes = 0u;
    for (u32 i = 0u; i < 4u; ++i) {
        if (!corners[i].valid) {
            continue;
        }
        u32 votes = 0u;
        for (u32 j = 0u; j < 4u; ++j) {
            if (!corners[j].valid) {
                continue;
            }
            if (detail::rgb_dist_sq(corners[i].r, corners[i].g, corners[i].b,
                                    corners[j].r, corners[j].g, corners[j].b) <= tol_sq) {
                ++votes;
            }
        }
        if (votes > best_votes) {
            best_votes = votes;
            best_idx = i;
        }
    }

    // Average RGB across all valid corners in the dominant cluster.
    u32 sum_r = 0u;
    u32 sum_g = 0u;
    u32 sum_b = 0u;
    u32 cluster_count = 0u;
    for (u32 j = 0u; j < 4u; ++j) {
        if (!corners[j].valid) {
            continue;
        }
        if (detail::rgb_dist_sq(corners[best_idx].r, corners[best_idx].g, corners[best_idx].b,
                                corners[j].r, corners[j].g, corners[j].b) <= tol_sq) {
            sum_r += corners[j].r;
            sum_g += corners[j].g;
            sum_b += corners[j].b;
            ++cluster_count;
        }
    }

    const u8 bg_r = static_cast<u8>(sum_r / cluster_count);
    const u8 bg_g = static_cast<u8>(sum_g / cluster_count);
    const u8 bg_b = static_cast<u8>(sum_b / cluster_count);

    const usize pixel_count = static_cast<usize>(w) * static_cast<usize>(h);
    std::vector<u8> visited(pixel_count, 0u);
    std::vector<u32> queue;
    queue.reserve(static_cast<usize>(w) * 2u + static_cast<usize>(h) * 2u);

    auto try_seed = [&](u32 x, u32 y) {
        const usize p = static_cast<usize>(y) * w + x;
        if (visited[p] != 0u) {
            return;
        }
        const usize off = p * 4u;
        const u8 a = rgba[off + 3u];
        const u32 dsq = detail::rgb_dist_sq(rgba[off + 0u], rgba[off + 1u], rgba[off + 2u],
                                            bg_r, bg_g, bg_b);
        if (a == 0u || dsq <= tol_sq) {
            visited[p] = 1u;
            queue.push_back(static_cast<u32>(p));
        }
    };

    for (u32 x = 0u; x < w; ++x) {
        try_seed(x, 0u);
        if (h > 1u) {
            try_seed(x, h - 1u);
        }
    }
    for (u32 y = 1u; y + 1u < h; ++y) {
        try_seed(0u, y);
        if (w > 1u) {
            try_seed(w - 1u, y);
        }
    }

    u64 removed = 0u;
    usize head = 0u;
    while (head < queue.size()) {
        const u32 p = queue[head++];
        const usize off = static_cast<usize>(p) * 4u;
        if (rgba[off + 3u] > 0u) {
            rgba[off + 3u] = 0u;
            ++removed;
        }

        const u32 x = p % w;
        const u32 y = p / w;
        if (x > 0u) {
            try_seed(x - 1u, y);
        }
        if (x + 1u < w) {
            try_seed(x + 1u, y);
        }
        if (y > 0u) {
            try_seed(x, y - 1u);
        }
        if (y + 1u < h) {
            try_seed(x, y + 1u);
        }
    }

    // Soft feathering along the boundary of removed background pixels.
    if (tolerance > 0u) {
        const f32 inner = static_cast<f32>(tolerance);
        const f32 feather_band = std::max(1.0f, inner * 0.5f);
        const f32 outer = inner + feather_band;
        const u32 outer_sq = static_cast<u32>(std::ceil(outer * outer));

        for (u32 y = 0u; y < h; ++y) {
            for (u32 x = 0u; x < w; ++x) {
                const usize p = static_cast<usize>(y) * w + x;
                if (visited[p] != 0u) {
                    continue;
                }
                const usize off = p * 4u;
                const u8 a = rgba[off + 3u];
                if (a == 0u) {
                    continue;
                }

                const bool touches_bg =
                    (x > 0u && visited[p - 1u] != 0u) ||
                    (x + 1u < w && visited[p + 1u] != 0u) ||
                    (y > 0u && visited[p - w] != 0u) ||
                    (y + 1u < h && visited[p + w] != 0u);
                if (!touches_bg) {
                    continue;
                }

                const u32 dsq = detail::rgb_dist_sq(rgba[off + 0u], rgba[off + 1u], rgba[off + 2u],
                                                    bg_r, bg_g, bg_b);
                if (dsq <= outer_sq) {
                    const f32 dist = std::sqrt(static_cast<f32>(dsq));
                    const f32 t = std::clamp((dist - inner) / feather_band, 0.0f, 1.0f);
                    const u8 feathered = detail::clamp_to_u8(static_cast<f32>(a) * t);
                    rgba[off + 3u] = feathered;
                }
            }
        }
    }

    return removed;
}

// Finds the tight bounding box of pixels with alpha > 8 and copies them into out_rgba with
// optional transparent padding on each side. Returns false if input is invalid or fully transparent.
inline bool auto_crop_rgba(const u8* rgba, u32 w, u32 h, u32 padding,
                           u32& out_w, u32& out_h, std::vector<u8>& out_rgba) {
    out_w = 0u;
    out_h = 0u;
    out_rgba.clear();

    usize src_bytes = 0u;
    if (rgba == nullptr || !detail::rgba_byte_size(w, h, src_bytes)) {
        return false;
    }

    u32 min_x = w;
    u32 min_y = h;
    u32 max_x = 0u;
    u32 max_y = 0u;
    bool found = false;

    for (u32 y = 0u; y < h; ++y) {
        const usize row_off = static_cast<usize>(y) * w * 4u;
        for (u32 x = 0u; x < w; ++x) {
            if (rgba[row_off + static_cast<usize>(x) * 4u + 3u] > 8u) {
                found = true;
                min_x = std::min(min_x, x);
                min_y = std::min(min_y, y);
                max_x = std::max(max_x, x);
                max_y = std::max(max_y, y);
            }
        }
    }

    if (!found) {
        return false;
    }

    const u32 crop_w = max_x - min_x + 1u;
    const u32 crop_h = max_y - min_y + 1u;
    const u32 max_u32 = std::numeric_limits<u32>::max();
    if (padding > (max_u32 - crop_w) / 2u || padding > (max_u32 - crop_h) / 2u) {
        return false;
    }

    const u32 dw = crop_w + padding * 2u;
    const u32 dh = crop_h + padding * 2u;
    usize dst_bytes = 0u;
    if (!detail::rgba_byte_size(dw, dh, dst_bytes)) {
        return false;
    }

    out_rgba.assign(dst_bytes, 0u);
    const usize copy_row_bytes = static_cast<usize>(crop_w) * 4u;
    for (u32 y = 0u; y < crop_h; ++y) {
        const usize src_off = (static_cast<usize>(min_y + y) * w + min_x) * 4u;
        const usize dst_off = (static_cast<usize>(padding + y) * dw + padding) * 4u;
        std::memcpy(out_rgba.data() + dst_off, rgba + src_off, copy_row_bytes);
    }

    out_w = dw;
    out_h = dh;
    return true;
}

// Resizes an RGBA8 image using either nearest-neighbor (nearest = true) or premultiplied bilinear
// filtering (nearest = false).
inline bool resize_rgba(const u8* src, u32 sw, u32 sh, u32 dw, u32 dh,
                        bool nearest, std::vector<u8>& out_rgba) {
    out_rgba.clear();
    usize src_bytes = 0u;
    usize dst_bytes = 0u;
    if (src == nullptr || !detail::rgba_byte_size(sw, sh, src_bytes) ||
        !detail::rgba_byte_size(dw, dh, dst_bytes)) {
        return false;
    }

    out_rgba.resize(dst_bytes);
    if (sw == dw && sh == dh) {
        std::memcpy(out_rgba.data(), src, dst_bytes);
        return true;
    }

    if (nearest) {
        for (u32 y = 0u; y < dh; ++y) {
            const u32 sy = std::min(static_cast<u32>((static_cast<u64>(y) * sh) / dh), sh - 1u);
            const usize src_row = static_cast<usize>(sy) * sw * 4u;
            const usize dst_row = static_cast<usize>(y) * dw * 4u;
            for (u32 x = 0u; x < dw; ++x) {
                const u32 sx = std::min(static_cast<u32>((static_cast<u64>(x) * sw) / dw), sw - 1u);
                const usize s_off = src_row + static_cast<usize>(sx) * 4u;
                const usize d_off = dst_row + static_cast<usize>(x) * 4u;
                std::memcpy(out_rgba.data() + d_off, src + s_off, 4u);
            }
        }
        return true;
    }

    const f32 scale_x = static_cast<f32>(sw) / static_cast<f32>(dw);
    const f32 scale_y = static_cast<f32>(sh) / static_cast<f32>(dh);
    const f32 max_x = static_cast<f32>(sw - 1u);
    const f32 max_y = static_cast<f32>(sh - 1u);

    for (u32 y = 0u; y < dh; ++y) {
        const f32 v = std::clamp((static_cast<f32>(y) + 0.5f) * scale_y - 0.5f, 0.0f, max_y);
        const u32 y0 = static_cast<u32>(std::floor(v));
        const u32 y1 = std::min(y0 + 1u, sh - 1u);
        const f32 fy = v - static_cast<f32>(y0);
        const f32 iy = 1.0f - fy;
        const usize row0 = static_cast<usize>(y0) * sw * 4u;
        const usize row1 = static_cast<usize>(y1) * sw * 4u;
        const usize dst_row = static_cast<usize>(y) * dw * 4u;

        for (u32 x = 0u; x < dw; ++x) {
            const f32 u = std::clamp((static_cast<f32>(x) + 0.5f) * scale_x - 0.5f, 0.0f, max_x);
            const u32 x0 = static_cast<u32>(std::floor(u));
            const u32 x1 = std::min(x0 + 1u, sw - 1u);
            const f32 fx = u - static_cast<f32>(x0);
            const f32 ix = 1.0f - fx;

            const f32 w00 = ix * iy;
            const f32 w10 = fx * iy;
            const f32 w01 = ix * fy;
            const f32 w11 = fx * fy;

            const u8* p00 = src + row0 + static_cast<usize>(x0) * 4u;
            const u8* p10 = src + row0 + static_cast<usize>(x1) * 4u;
            const u8* p01 = src + row1 + static_cast<usize>(x0) * 4u;
            const u8* p11 = src + row1 + static_cast<usize>(x1) * 4u;

            const f32 a00 = static_cast<f32>(p00[3]) * (1.0f / 255.0f);
            const f32 a10 = static_cast<f32>(p10[3]) * (1.0f / 255.0f);
            const f32 a01 = static_cast<f32>(p01[3]) * (1.0f / 255.0f);
            const f32 a11 = static_cast<f32>(p11[3]) * (1.0f / 255.0f);

            const f32 a = w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11;
            const usize d_off = dst_row + static_cast<usize>(x) * 4u;

            if (a > 1e-6f) {
                const f32 pr = w00 * p00[0] * a00 + w10 * p10[0] * a10 +
                               w01 * p01[0] * a01 + w11 * p11[0] * a11;
                const f32 pg = w00 * p00[1] * a00 + w10 * p10[1] * a10 +
                               w01 * p01[1] * a01 + w11 * p11[1] * a11;
                const f32 pb = w00 * p00[2] * a00 + w10 * p10[2] * a10 +
                               w01 * p01[2] * a01 + w11 * p11[2] * a11;
                const f32 inv_a = 1.0f / a;
                out_rgba[d_off + 0u] = detail::clamp_to_u8(pr * inv_a);
                out_rgba[d_off + 1u] = detail::clamp_to_u8(pg * inv_a);
                out_rgba[d_off + 2u] = detail::clamp_to_u8(pb * inv_a);
                out_rgba[d_off + 3u] = detail::clamp_to_u8(a * 255.0f);
            } else {
                out_rgba[d_off + 0u] = 0u;
                out_rgba[d_off + 1u] = 0u;
                out_rgba[d_off + 2u] = 0u;
                out_rgba[d_off + 3u] = 0u;
            }
        }
    }

    return true;
}

// Runs the full cook pipeline: remove_solid_background -> auto_crop_rgba -> resize_rgba.
inline CookReport cook_rgba(const u8* src, u32 src_w, u32 src_h,
                            const CookOptions& opts, std::vector<u8>& out_rgba) {
    CookReport report{};
    report.src_w = src_w;
    report.src_h = src_h;
    out_rgba.clear();

    usize src_bytes = 0u;
    if (src == nullptr || !detail::rgba_byte_size(src_w, src_h, src_bytes)) {
        return report;
    }

    std::vector<u8> work(src, src + src_bytes);
    u32 cur_w = src_w;
    u32 cur_h = src_h;

    if (opts.remove_bg) {
        report.bg_pixels_removed = remove_solid_background(work, cur_w, cur_h, opts.bg_tolerance);
    }

    if (opts.auto_crop) {
        u32 crop_w = 0u;
        u32 crop_h = 0u;
        std::vector<u8> cropped;
        if (!auto_crop_rgba(work.data(), cur_w, cur_h, opts.padding, crop_w, crop_h, cropped)) {
            return report;
        }
        work = std::move(cropped);
        cur_w = crop_w;
        cur_h = crop_h;
    }

    if (opts.target_w > 0u || opts.target_h > 0u) {
        u32 dw = opts.target_w;
        u32 dh = opts.target_h;
        if (dw == 0u) {
            const f32 ratio = static_cast<f32>(cur_w) / static_cast<f32>(cur_h);
            dw = std::max(1u, static_cast<u32>(static_cast<f32>(dh) * ratio + 0.5f));
        } else if (dh == 0u) {
            const f32 ratio = static_cast<f32>(cur_h) / static_cast<f32>(cur_w);
            dh = std::max(1u, static_cast<u32>(static_cast<f32>(dw) * ratio + 0.5f));
        }

        std::vector<u8> resized;
        if (!resize_rgba(work.data(), cur_w, cur_h, dw, dh, opts.pixel_art, resized)) {
            return report;
        }
        work = std::move(resized);
        cur_w = dw;
        cur_h = dh;
    }

    report.out_w = cur_w;
    report.out_h = cur_h;
    out_rgba = std::move(work);
    return report;
}

inline CookReport cook_picture(const platform::Picture& src,
                               const CookOptions& opts,
                               platform::Picture& out) {
    out.width = 0u;
    out.height = 0u;
    out.rgba.clear();

    usize expected = 0u;
    if (!detail::rgba_byte_size(src.width, src.height, expected) || src.rgba.size() < expected) {
        return CookReport{src.width, src.height, 0u, 0u, 0u};
    }

    const CookReport report = cook_rgba(src.rgba.data(), src.width, src.height, opts, out.rgba);
    out.width = report.out_w;
    out.height = report.out_h;
    return report;
}

}  // namespace geai::cook
