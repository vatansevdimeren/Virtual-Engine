#include "geai/studio.hpp"

#include "geai/blueprint.hpp"
#include "geai/json.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

namespace geai::studio {

namespace {

constexpr u32 kTargetSize = 32u;     // Larger pictures are reduced to this many pixels
constexpr usize kColors = 48u;       // The format allows 64; fewer keep the file readable
// Keys for colors, without '.', '"' and '\', which have a meaning in the file.
constexpr std::string_view kKeys = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-";

struct Pixel {
    u8 r = 0u;
    u8 g = 0u;
    u8 b = 0u;
    bool solid = false;

    u32 rgb() const noexcept { return static_cast<u32>(r) << 16u | static_cast<u32>(g) << 8u | b; }
};

struct Region {
    u32 x0 = 0u;
    u32 y0 = 0u;
    u32 x1 = 0u;                     // Exclusive
    u32 y1 = 0u;
};

// A picture without transparency on a plain background, which is the color in all four corners: what
// is connected with the edge is left out. The same color inside the figure, like white eyes, stays.
void remove_background(platform::Picture& p) {
    const usize width = p.width;
    const usize pixels = p.rgba.size() / 4u;
    for (usize i = 0; i < pixels; ++i) {
        if (p.rgba[i * 4u + 3u] != 255u) {
            return;
        }
    }
    const std::array<u8, 3> back{p.rgba[0], p.rgba[1], p.rgba[2]};
    const auto is_back = [&](usize i) {
        bool same = p.rgba[i * 4u + 3u] != 0u;
        for (usize k = 0; k < 3u; ++k) {
            same = same && std::abs(static_cast<i32>(p.rgba[i * 4u + k]) - static_cast<i32>(back[k])) <= 10;  // JPEG is not exact
        }
        return same;
    };
    if (!is_back(width - 1u) || !is_back(pixels - width) || !is_back(pixels - 1u)) {
        return;
    }
    usize figure = 0u;
    for (usize i = 0; i < pixels; ++i) {
        figure += is_back(i) ? 0u : 1u;
    }
    if (figure == 0u) {
        return;  // A picture of one color stays as it is
    }
    std::vector<usize> open;
    const auto visit = [&](usize i) {
        if (is_back(i)) {
            p.rgba[i * 4u + 3u] = 0u;
            open.push_back(i);
        }
    };
    for (usize i = 0; i < pixels; ++i) {
        if (i < width || i >= pixels - width || i % width == 0u || i % width == width - 1u) {
            visit(i);
        }
    }
    while (!open.empty()) {
        const usize i = open.back();
        open.pop_back();
        if (i % width != 0u) {
            visit(i - 1u);
        }
        if (i % width != width - 1u) {
            visit(i + 1u);
        }
        if (i >= width) {
            visit(i - width);
        }
        if (i + width < pixels) {
            visit(i + width);
        }
    }
}

// Average of the pixels that fall into one pixel of the sprite.
Pixel average(const platform::Picture& p, const Region& r) {
    u64 sum[4]{};
    for (u32 y = r.y0; y < r.y1; ++y) {
        for (u32 x = r.x0; x < r.x1; ++x) {
            const u8* c = &p.rgba[(static_cast<usize>(y) * p.width + x) * 4u];
            for (u32 k = 0; k < 3u; ++k) {
                sum[k] += static_cast<u64>(c[k]) * c[3];
            }
            sum[3] += c[3];
        }
    }
    const u64 count = static_cast<u64>(r.x1 - r.x0) * (r.y1 - r.y0);
    if (sum[3] * 2u < count * 255u || sum[3] == 0u) {
        return Pixel{};
    }
    const auto channel = [&](u32 k) { return static_cast<u8>((sum[k] + sum[3] / 2u) / sum[3]); };
    return Pixel{channel(0), channel(1), channel(2), true};
}

// Median cut: splits the set of colors along its longest side until there are few enough groups.
std::vector<u32> make_palette(std::vector<u32> colors) {
    std::sort(colors.begin(), colors.end());
    std::vector<u32> distinct = colors;
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    if (distinct.size() <= kColors) {
        return distinct;
    }
    const auto channel = [](u32 c, u32 k) { return c >> (16u - 8u * k) & 255u; };
    std::vector<std::vector<u32>> groups{std::move(colors)};
    while (groups.size() < kColors) {
        usize chosen = 0u;
        u32 axis = 0u;
        u32 widest = 0u;
        for (usize g = 0; g < groups.size(); ++g) {
            for (u32 k = 0; k < 3u; ++k) {
                const auto [lo, hi] = std::minmax_element(groups[g].begin(), groups[g].end(),
                                                          [&](u32 a, u32 b) { return channel(a, k) < channel(b, k); });
                const u32 range = channel(*hi, k) - channel(*lo, k);
                if (range > widest) {
                    widest = range;
                    chosen = g;
                    axis = k;
                }
            }
        }
        if (widest == 0u) {
            break;
        }
        std::vector<u32>& all = groups[chosen];
        std::sort(all.begin(), all.end(), [&](u32 a, u32 b) {
            return channel(a, axis) != channel(b, axis) ? channel(a, axis) < channel(b, axis) : a < b;
        });
        // Between two different values, as near to the middle as possible.
        usize middle = all.size() / 2u;
        while (middle < all.size() && channel(all[middle], axis) == channel(all[0], axis)) {
            ++middle;
        }
        const u32 split = channel(all[middle], axis);
        while (channel(all[middle - 1u], axis) == split) {
            --middle;
        }
        std::vector<u32> upper(all.begin() + static_cast<std::ptrdiff_t>(middle), all.end());
        all.resize(middle);
        groups.push_back(std::move(upper));
    }
    std::vector<u32> palette;
    for (const std::vector<u32>& group : groups) {
        u64 sum[3]{};
        for (const u32 c : group) {
            for (u32 k = 0; k < 3u; ++k) {
                sum[k] += channel(c, k);
            }
        }
        const auto mean = [&](u32 k) { return static_cast<u32>((sum[k] + group.size() / 2u) / group.size()); };
        palette.push_back(mean(0) << 16u | mean(1) << 8u | mean(2));
    }
    std::sort(palette.begin(), palette.end());
    palette.erase(std::unique(palette.begin(), palette.end()), palette.end());
    return palette;
}

usize nearest(const std::vector<u32>& palette, u32 c) {
    usize best = 0u;
    i64 best_distance = -1;
    for (usize i = 0; i < palette.size(); ++i) {
        i64 d = 0;
        for (const u32 shift : {16u, 8u, 0u}) {
            const i64 delta = static_cast<i64>(palette[i] >> shift & 255u) - static_cast<i64>(c >> shift & 255u);
            d += delta * delta;
        }
        if (best_distance < 0 || d < best_distance) {
            best = i;
            best_distance = d;
        }
    }
    return best;
}

}  // namespace

bool sprite_from_picture(platform::Picture picture, u32 frames, json::Value& out, std::string& error) {
    if (picture.width == 0u || picture.height == 0u || picture.rgba.size() != static_cast<usize>(picture.width) * picture.height * 4u) {
        error = "resim boş";
        return false;
    }
    if (frames == 0u || frames > game::kMaxFrames || picture.width % frames != 0u) {
        error = "kare sayısı 1 ile " + std::to_string(game::kMaxFrames) + " arasında olmalı ve resmin genişliğini (" +
                std::to_string(picture.width) + ") tam bölmeli";
        return false;
    }
    remove_background(picture);

    // The part that is used in any of the frames: the sprite is stretched to the box of its prefab.
    const u32 frame_width = picture.width / frames;
    Region used{frame_width, picture.height, 0u, 0u};
    for (u32 y = 0; y < picture.height; ++y) {
        for (u32 x = 0; x < picture.width; ++x) {
            if (picture.rgba[(static_cast<usize>(y) * picture.width + x) * 4u + 3u] >= 128u) {
                const u32 fx = x % frame_width;
                used = {std::min(used.x0, fx), std::min(used.y0, y), std::max(used.x1, fx + 1u), std::max(used.y1, y + 1u)};
            }
        }
    }
    if (used.x1 == 0u) {
        error = "resim tamamen saydam";
        return false;
    }
    const u32 uw = used.x1 - used.x0;
    const u32 uh = used.y1 - used.y0;
    const u32 longest = std::max(uw, uh);
    const auto reduced = [&](u32 n) {
        return longest <= game::kMaxSpriteSize ? n : std::max((n * kTargetSize + longest / 2u) / longest, 1u);
    };
    const u32 w = reduced(uw);
    const u32 h = reduced(uh);

    std::vector<Pixel> pixels;
    std::vector<u32> colors;
    for (u32 f = 0; f < frames; ++f) {
        for (u32 y = 0; y < h; ++y) {
            for (u32 x = 0; x < w; ++x) {
                const u32 left = f * frame_width + used.x0;
                pixels.push_back(average(picture, {left + x * uw / w, used.y0 + y * uh / h, left + (x + 1u) * uw / w,
                                                   used.y0 + (y + 1u) * uh / h}));
                if (pixels.back().solid) {
                    colors.push_back(pixels.back().rgb());
                }
            }
        }
    }
    if (colors.empty()) {
        error = "resimdeki çizgiler küçültülünce kayboluyor; daha küçük ya da daha dolu bir resim dene";
        return false;
    }
    const std::vector<u32> palette = make_palette(std::move(colors));

    json::Value legend = json::Value::make_object();
    for (usize i = 0; i < palette.size(); ++i) {
        char text[8];
        std::snprintf(text, sizeof(text), "#%06x", static_cast<unsigned>(palette[i] & 0xFFFFFFu));
        legend.set(kKeys.substr(i, 1u), json::Value::make_string(text));
    }
    json::Value list = json::Value::make_array();
    usize next = 0u;
    for (u32 f = 0; f < frames; ++f) {
        json::Value rows = json::Value::make_array();
        for (u32 y = 0; y < h; ++y) {
            std::string row;
            for (u32 x = 0; x < w; ++x) {
                const Pixel& p = pixels[next++];
                row.push_back(p.solid ? kKeys[nearest(palette, p.rgb())] : '.');
            }
            rows.push_back(json::Value::make_string(std::move(row)));
        }
        list.push_back(std::move(rows));
    }
    out = json::Value::make_object();
    out.set("colors", std::move(legend));
    out.set("frames", std::move(list));
    return true;
}

}  // namespace geai::studio
