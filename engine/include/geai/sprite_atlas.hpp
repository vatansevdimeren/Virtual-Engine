#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

namespace geai::gpu {

struct SpriteUV {
    f32 u0 = 0.0f;
    f32 v0 = 0.0f;
    f32 u1 = 1.0f;
    f32 v1 = 1.0f;
};

struct Rgba8 {
    u8 r = 0u;
    u8 g = 0u;
    u8 b = 0u;
    u8 a = 0u;
};

struct BuiltAtlas {
    u32 width = 0u;
    u32 height = 0u;
    std::vector<u8> rgba;
    std::vector<SpriteUV> uvs;
};

// Header-only procedural RGBA8 pixel-art sprite atlas builder.
// Packs N (tile_w x tile_h) sprites into a single contiguous RGBA8 atlas buffer
// and returns normalized UV rects {u0, v0, u1, v1} for each sprite.
class SpriteAtlasBuilder {
public:
    explicit SpriteAtlasBuilder(u32 tile_w = 16u, u32 tile_h = 16u, u32 padding = 0u) noexcept
        : tile_w_(tile_w > 0u ? tile_w : 1u)
        , tile_h_(tile_h > 0u ? tile_h : 1u)
        , padding_(padding) {}

    u32 tile_width() const noexcept { return tile_w_; }
    u32 tile_height() const noexcept { return tile_h_; }
    u32 padding() const noexcept { return padding_; }
    u32 sprite_count() const noexcept { return static_cast<u32>(sprites_.size()); }

    void clear() noexcept { sprites_.clear(); }

    // Adds a raw RGBA8 sprite of dimensions (tile_w x tile_h). Returns its sprite index.
    u32 add_rgba8(const u8* rgba_pixels) {
        const usize bytes = static_cast<usize>(tile_w_) * static_cast<usize>(tile_h_) * 4u;
        std::vector<u8> tile(bytes, 0u);
        if (rgba_pixels != nullptr) {
            std::memcpy(tile.data(), rgba_pixels, bytes);
        }
        sprites_.push_back(std::move(tile));
        return static_cast<u32>(sprites_.size() - 1u);
    }

    // Adds a procedural pixel-art sprite from ASCII rows and a palette callable:
    //   Rgba8 palette_fn(char ch)  (or any callable returning an indexable 4-byte color).
    template <typename PaletteFn>
    u32 add_from_ascii(u32 src_w, u32 src_h, const char* const* rows, PaletteFn&& palette_fn) {
        const usize bytes = static_cast<usize>(tile_w_) * static_cast<usize>(tile_h_) * 4u;
        std::vector<u8> tile(bytes, 0u);
        if (rows != nullptr) {
            const u32 copy_h = std::min(src_h, tile_h_);
            const u32 copy_w = std::min(src_w, tile_w_);
            for (u32 y = 0u; y < copy_h; ++y) {
                const char* row = rows[y];
                if (row == nullptr) {
                    continue;
                }
                for (u32 x = 0u; x < copy_w; ++x) {
                    const char ch = row[x];
                    if (ch == '\0') {
                        break;
                    }
                    const auto col = palette_fn(ch);
                    const usize dst = (static_cast<usize>(y) * tile_w_ + x) * 4u;
                    if constexpr (std::is_same_v<std::decay_t<decltype(col)>, Rgba8>) {
                        tile[dst + 0u] = col.r;
                        tile[dst + 1u] = col.g;
                        tile[dst + 2u] = col.b;
                        tile[dst + 3u] = col.a;
                    } else {
                        tile[dst + 0u] = static_cast<u8>(col[0]);
                        tile[dst + 1u] = static_cast<u8>(col[1]);
                        tile[dst + 2u] = static_cast<u8>(col[2]);
                        tile[dst + 3u] = static_cast<u8>(col[3]);
                    }
                }
            }
        }
        sprites_.push_back(std::move(tile));
        return static_cast<u32>(sprites_.size() - 1u);
    }

    // Convenience overload using the builder's configured tile_w x tile_h.
    template <typename PaletteFn>
    u32 add_from_ascii(const char* const* rows, PaletteFn&& palette_fn) {
        return add_from_ascii(tile_w_, tile_h_, rows, std::forward<PaletteFn>(palette_fn));
    }

    // Packs all added sprites into a contiguous RGBA8 atlas and computes normalized UV rects.
    BuiltAtlas build() const {
        BuiltAtlas out{};
        if (sprites_.empty()) {
            return out;
        }

        const u32 count = static_cast<u32>(sprites_.size());
        const u32 cols = std::max(1u, static_cast<u32>(std::ceil(std::sqrt(static_cast<f64>(count)))));
        const u32 rows = (count + cols - 1u) / cols;
        const u32 cell_w = tile_w_ + padding_ * 2u;
        const u32 cell_h = tile_h_ + padding_ * 2u;

        out.width = cols * cell_w;
        out.height = rows * cell_h;
        out.rgba.assign(static_cast<usize>(out.width) * static_cast<usize>(out.height) * 4u, 0u);
        out.uvs.resize(count);

        const f32 inv_w = 1.0f / static_cast<f32>(out.width);
        const f32 inv_h = 1.0f / static_cast<f32>(out.height);

        for (u32 i = 0u; i < count; ++i) {
            const u32 col = i % cols;
            const u32 row = i / cols;
            const u32 dst_x0 = col * cell_w + padding_;
            const u32 dst_y0 = row * cell_h + padding_;
            const std::vector<u8>& src = sprites_[i];

            for (u32 y = 0u; y < tile_h_; ++y) {
                const usize src_off = static_cast<usize>(y) * tile_w_ * 4u;
                const usize dst_off = (static_cast<usize>(dst_y0 + y) * out.width + dst_x0) * 4u;
                std::memcpy(out.rgba.data() + dst_off, src.data() + src_off, static_cast<usize>(tile_w_) * 4u);
            }

            // Extrude border pixels into padding when padding > 0 to avoid filter bleed.
            if (padding_ > 0u) {
                for (u32 p = 1u; p <= padding_; ++p) {
                    const usize top_src = (static_cast<usize>(dst_y0) * out.width + dst_x0) * 4u;
                    const usize top_dst = (static_cast<usize>(dst_y0 - p) * out.width + dst_x0) * 4u;
                    std::memcpy(out.rgba.data() + top_dst, out.rgba.data() + top_src, static_cast<usize>(tile_w_) * 4u);

                    const usize bot_src = (static_cast<usize>(dst_y0 + tile_h_ - 1u) * out.width + dst_x0) * 4u;
                    const usize bot_dst = (static_cast<usize>(dst_y0 + tile_h_ - 1u + p) * out.width + dst_x0) * 4u;
                    std::memcpy(out.rgba.data() + bot_dst, out.rgba.data() + bot_src, static_cast<usize>(tile_w_) * 4u);
                }
                for (u32 y = 0u; y < tile_h_; ++y) {
                    const u32 ay = dst_y0 + y;
                    const usize left_src = (static_cast<usize>(ay) * out.width + dst_x0) * 4u;
                    const usize right_src = (static_cast<usize>(ay) * out.width + (dst_x0 + tile_w_ - 1u)) * 4u;
                    for (u32 p = 1u; p <= padding_; ++p) {
                        const usize left_dst = (static_cast<usize>(ay) * out.width + (dst_x0 - p)) * 4u;
                        const usize right_dst = (static_cast<usize>(ay) * out.width + (dst_x0 + tile_w_ - 1u + p)) * 4u;
                        std::memcpy(out.rgba.data() + left_dst, out.rgba.data() + left_src, 4u);
                        std::memcpy(out.rgba.data() + right_dst, out.rgba.data() + right_src, 4u);
                    }
                }
            }

            out.uvs[i] = SpriteUV{
                static_cast<f32>(dst_x0) * inv_w,
                static_cast<f32>(dst_y0) * inv_h,
                static_cast<f32>(dst_x0 + tile_w_) * inv_w,
                static_cast<f32>(dst_y0 + tile_h_) * inv_h,
            };
        }

        return out;
    }

private:
    u32 tile_w_ = 16u;
    u32 tile_h_ = 16u;
    u32 padding_ = 0u;
    std::vector<std::vector<u8>> sprites_;
};

}  // namespace geai::gpu
