#include "geai/observer.hpp"

#include "font.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace geai::observer {

namespace {

enum class Accent : u8 { None, Dots, Dot, Breve, Cedilla, Circumflex };

struct GlyphRef {
    u8 base = 127u - 32u;
    Accent accent = Accent::None;
    bool dotless = false;
};

// Decodes one UTF-8 character and advances pos. Malformed input consumes one byte.
u32 next_code_point(std::string_view text, usize& pos) noexcept {
    const auto at = [&](usize i) noexcept { return static_cast<u32>(static_cast<u8>(text[i])); };
    const u32 lead = at(pos++);
    if (lead < 0x80u) {
        return lead;
    }
    u32 extra = 0u;
    u32 value = 0u;
    if ((lead & 0xE0u) == 0xC0u) {
        extra = 1u;
        value = lead & 0x1Fu;
    } else if ((lead & 0xF0u) == 0xE0u) {
        extra = 2u;
        value = lead & 0x0Fu;
    } else if ((lead & 0xF8u) == 0xF0u) {
        extra = 3u;
        value = lead & 0x07u;
    } else {
        return 0xFFFDu;
    }
    if (text.size() - pos < extra) {
        return 0xFFFDu;
    }
    for (u32 i = 0u; i < extra; ++i) {
        if ((at(pos + i) & 0xC0u) != 0x80u) {
            return 0xFFFDu;
        }
        value = (value << 6u) | (at(pos + i) & 0x3Fu);
    }
    pos += extra;
    return value;
}

GlyphRef glyph_for(u32 code_point) noexcept {
    const auto make = [](char c, Accent accent, bool dotless = false) noexcept {
        return GlyphRef{static_cast<u8>(c - ' '), accent, dotless};
    };
    if (code_point >= 32u && code_point < 127u) {
        return GlyphRef{static_cast<u8>(code_point - 32u), Accent::None, false};
    }
    switch (code_point) {
        case 0x00E7u: return make('c', Accent::Cedilla);
        case 0x00C7u: return make('C', Accent::Cedilla);
        case 0x011Fu: return make('g', Accent::Breve);
        case 0x011Eu: return make('G', Accent::Breve);
        case 0x0131u: return make('i', Accent::None, true);
        case 0x0130u: return make('I', Accent::Dot);
        case 0x00F6u: return make('o', Accent::Dots);
        case 0x00D6u: return make('O', Accent::Dots);
        case 0x015Fu: return make('s', Accent::Cedilla);
        case 0x015Eu: return make('S', Accent::Cedilla);
        case 0x00FCu: return make('u', Accent::Dots);
        case 0x00DCu: return make('U', Accent::Dots);
        case 0x00E2u: return make('a', Accent::Circumflex);
        case 0x00EEu: return make('i', Accent::Circumflex, true);
        case 0x00FBu: return make('u', Accent::Circumflex);
        case 0x2018u:
        case 0x2019u: return make('\'', Accent::None);
        case 0x201Cu:
        case 0x201Du: return make('"', Accent::None);
        case 0x2013u:
        case 0x2014u: return make('-', Accent::None);
        default: return GlyphRef{};
    }
}

}  // namespace

bool SoftwareRenderer::begin_frame(u32 width, u32 height, Color background) {
    if (width == 0u || height == 0u || width > kMaxDimension || height > kMaxDimension ||
        static_cast<u64>(width) * static_cast<u64>(height) > kMaxPixels) {
        return false;
    }
    framebuffer_.resize(static_cast<usize>(width) * static_cast<usize>(height) * 3u);
    width_ = width;
    height_ = height;
    clear(background);
    return true;
}

void SoftwareRenderer::fill_ellipse(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept {
    if (x0 > x1) {
        std::swap(x0, x1);
    }
    if (y0 > y1) {
        std::swap(y0, y1);
    }
    const f64 cx = (static_cast<f64>(x0) + static_cast<f64>(x1)) * 0.5;
    const f64 cy = (static_cast<f64>(y0) + static_cast<f64>(y1)) * 0.5;
    const f64 rx = (static_cast<f64>(x1) - static_cast<f64>(x0) + 1.0) * 0.5;
    const f64 ry = (static_cast<f64>(y1) - static_cast<f64>(y0) + 1.0) * 0.5;
    const i32 top = std::max(0, y0);
    const i32 bottom = std::min(static_cast<i32>(height_) - 1, y1);
    for (i32 y = top; y <= bottom; ++y) {
        const f64 ny = (static_cast<f64>(y) - cy) / ry;
        const f64 half = rx * std::sqrt(std::max(0.0, 1.0 - ny * ny));
        const i32 left = static_cast<i32>(std::ceil(cx - half));
        const i32 right = static_cast<i32>(std::floor(cx + half));
        if (left <= right) {
            fill_rect(left, y, right, y, color);
        }
    }
}

void SoftwareRenderer::fill_triangle(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept {
    if (x0 > x1) {
        std::swap(x0, x1);
    }
    if (y0 > y1) {
        std::swap(y0, y1);
    }
    const f64 cx = (static_cast<f64>(x0) + static_cast<f64>(x1)) * 0.5;
    const f64 half_w = (static_cast<f64>(x1) - static_cast<f64>(x0)) * 0.5;
    const f64 rows = static_cast<f64>(y1) - static_cast<f64>(y0) + 1.0;
    const i32 top = std::max(0, y0);
    const i32 bottom = std::min(static_cast<i32>(height_) - 1, y1);
    for (i32 y = top; y <= bottom; ++y) {
        const f64 half = half_w * ((static_cast<f64>(y) - static_cast<f64>(y0) + 1.0) / rows);
        fill_rect(static_cast<i32>(std::floor(cx - half + 0.5)), y,
                  static_cast<i32>(std::floor(cx + half + 0.5)), y, color);
    }
}

void SoftwareRenderer::fill_diamond(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept {
    if (x0 > x1) {
        std::swap(x0, x1);
    }
    if (y0 > y1) {
        std::swap(y0, y1);
    }
    const f64 cx = (static_cast<f64>(x0) + static_cast<f64>(x1)) * 0.5;
    const f64 cy = (static_cast<f64>(y0) + static_cast<f64>(y1)) * 0.5;
    const f64 half_w = (static_cast<f64>(x1) - static_cast<f64>(x0)) * 0.5;
    const f64 half_h = (static_cast<f64>(y1) - static_cast<f64>(y0) + 1.0) * 0.5;
    const i32 top = std::max(0, y0);
    const i32 bottom = std::min(static_cast<i32>(height_) - 1, y1);
    for (i32 y = top; y <= bottom; ++y) {
        const f64 half = half_w * std::max(0.0, 1.0 - std::abs(static_cast<f64>(y) - cy) / half_h);
        fill_rect(static_cast<i32>(std::floor(cx - half + 0.5)), y,
                  static_cast<i32>(std::floor(cx + half + 0.5)), y, color);
    }
}

void SoftwareRenderer::darken_rect(i32 x0, i32 y0, i32 x1, i32 y1, u32 keep) noexcept {
    keep = std::min(keep, 256u);
    const i32 min_x = std::max(0, std::min(x0, x1));
    const i32 max_x = std::min(static_cast<i32>(width_) - 1, std::max(x0, x1));
    const i32 min_y = std::max(0, std::min(y0, y1));
    const i32 max_y = std::min(static_cast<i32>(height_) - 1, std::max(y0, y1));
    for (i32 y = min_y; y <= max_y; ++y) {
        u8* px = framebuffer_.data() +
                 (static_cast<usize>(y) * static_cast<usize>(width_) + static_cast<usize>(min_x)) * 3u;
        for (i32 i = 0; i < (max_x - min_x + 1) * 3; ++i) {
            px[i] = static_cast<u8>((static_cast<u32>(px[i]) * keep) >> 8u);
        }
    }
}

void SoftwareRenderer::blend_rect(i32 x0, i32 y0, i32 x1, i32 y1, Color color, u32 alpha) noexcept {
    alpha = std::min(alpha, 256u);
    const i32 min_x = std::max(0, std::min(x0, x1));
    const i32 max_x = std::min(static_cast<i32>(width_) - 1, std::max(x0, x1));
    const i32 min_y = std::max(0, std::min(y0, y1));
    const i32 max_y = std::min(static_cast<i32>(height_) - 1, std::max(y0, y1));
    const u32 add[3] = {color.r * alpha, color.g * alpha, color.b * alpha};
    for (i32 y = min_y; y <= max_y; ++y) {
        u8* px = framebuffer_.data() +
                 (static_cast<usize>(y) * static_cast<usize>(width_) + static_cast<usize>(min_x)) * 3u;
        for (i32 i = 0; i < (max_x - min_x + 1) * 3; ++i) {
            px[i] = static_cast<u8>((static_cast<u32>(px[i]) * (256u - alpha) + add[i % 3]) >> 8u);
        }
    }
}

i32 SoftwareRenderer::text_width(std::string_view utf8, i32 scale) noexcept {
    i32 glyphs = 0;
    for (usize pos = 0u; pos < utf8.size();) {
        (void)next_code_point(utf8, pos);
        ++glyphs;
    }
    return glyphs > 0 ? (glyphs * kGlyphAdvance - 1) * std::max(scale, 1) : 0;
}

void SoftwareRenderer::draw_text(i32 x, i32 y, i32 scale, std::string_view utf8, Color color) noexcept {
    scale = std::max(scale, 1);
    // Rows 0-1 of the cell are for accents above, 2-8 the body, 9-10 descenders and cedillas.
    const auto dot = [&](i32 col, i32 row) noexcept {
        fill_rect(x + col * scale, y + row * scale,
                  x + (col + 1) * scale - 1, y + (row + 1) * scale - 1, color);
    };

    for (usize pos = 0u; pos < utf8.size() && x < static_cast<i32>(width_);) {
        const GlyphRef ref = glyph_for(next_code_point(utf8, pos));
        const font::Glyph& glyph = font::kGlyphs[ref.base];
        for (i32 row = ref.dotless ? 2 : 0; row < 9; ++row) {
            for (i32 col = 0; col < 5; ++col) {
                if ((glyph.rows[row] & (0x10u >> static_cast<u32>(col))) != 0u) {
                    dot(col, row + 2);
                }
            }
        }

        // Lowercase bodies are two rows shorter, so their accents sit two rows lower.
        const bool lower = ref.base >= static_cast<u8>('a' - ' ') && ref.base <= static_cast<u8>('z' - ' ');
        const i32 top = lower ? 2 : 0;
        switch (ref.accent) {
            case Accent::Dots:
                dot(1, top);
                dot(3, top);
                break;
            case Accent::Dot:
                dot(2, top);
                break;
            case Accent::Breve:
                dot(1, top);
                dot(3, top);
                dot(2, top + 1);
                break;
            case Accent::Circumflex:
                dot(2, top);
                dot(1, top + 1);
                dot(3, top + 1);
                break;
            case Accent::Cedilla:
                dot(2, 9);
                dot(1, 10);
                dot(2, 10);
                break;
            case Accent::None:
            default:
                break;
        }
        x += kGlyphAdvance * scale;
    }
}

}  // namespace geai::observer
