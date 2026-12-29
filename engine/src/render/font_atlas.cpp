#include "font_atlas.hpp"

#include "../observer/font.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#if GEAI_PLATFORM_WINDOWS
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <objbase.h>
    #include <wincodec.h>
    #include <wrl/client.h>

    #pragma comment(lib, "gdi32.lib")
    #pragma comment(lib, "ole32.lib")
    #pragma comment(lib, "windowscodecs.lib")
#endif

namespace geai::gpu::detail {

namespace {

// Turkish & European Latin-Extended + common UI symbols baked into FontAtlas.
inline constexpr std::array<u32, 34u> kExtraUnicodeCodepoints = {{
    // Turkish letters
    0x011Fu,  // ğ
    0x011Eu,  // Ğ
    0x00FCu,  // ü
    0x00DCu,  // Ü
    0x015Fu,  // ş
    0x015Eu,  // Ş
    0x0131u,  // ı
    0x0130u,  // İ
    0x00F6u,  // ö
    0x00D6u,  // Ö
    0x00E7u,  // ç
    0x00C7u,  // Ç
    // European Latin-Extended
    0x00E9u,  // é
    0x00C9u,  // É
    0x00E8u,  // è
    0x00C8u,  // È
    0x00EAu,  // ê
    0x00CAu,  // Ê
    0x00E0u,  // à
    0x00C0u,  // À
    0x00E2u,  // â
    0x00C2u,  // Â
    0x00E4u,  // ä
    0x00C4u,  // Ä
    0x00F1u,  // ñ
    0x00D1u,  // Ñ
    0x00DFu,  // ß
    // Common symbols
    0x20ACu,  // €
    0x00B0u,  // °
    0x00B1u,  // ±
    0x00D7u,  // ×
    0x00F7u,  // ÷
    0x2022u,  // •
    0x2014u,  // —
}};

f32 normalized_scale(const FontAtlas& atlas, f32 scale) noexcept {
    const f32 atlas_lh = std::max(atlas.line_height, 1.0f);
    return scale * (static_cast<f32>(kGlyphH) / atlas_lh);
}

f32 space_advance_px(const FontAtlas& atlas, f32 norm_scale) noexcept {
    const GlyphInfo* sp = atlas.find_glyph(static_cast<u32>(' '));
    if (sp && sp->advance > 0.0f) {
        return sp->advance * norm_scale;
    }
    return static_cast<f32>(kGlyphW + 1u) * norm_scale;
}

f32 codepoint_advance_px(const FontAtlas& atlas, u32 cp, f32 norm_scale) noexcept {
    if (cp == static_cast<u32>('\t')) {
        return 4.0f * space_advance_px(atlas, norm_scale);
    }
    const GlyphInfo* g = atlas.find_glyph(cp);
    return g ? (g->advance * norm_scale) : 0.0f;
}

void build_fallback_bitmap_atlas(FontAtlas& out, i32 pixel_height) {
    out = FontAtlas{};
    const u32 scale_factor = static_cast<u32>(std::clamp(pixel_height / 8, 1, 8));
    const u32 gw = kGlyphW * scale_factor;
    const u32 gh = kGlyphH * scale_factor;
    const u32 cell_w = gw + 4u;
    const u32 cell_h = gh + 4u;
    const u32 cols = kFontCols;
    const u32 rows = (kAsciiGlyphCount + cols - 1u) / cols;
    const u32 atlas_w = cols * cell_w;
    const u32 atlas_h = rows * cell_h;

    out.width = atlas_w;
    out.height = atlas_h;
    out.pixel_height = pixel_height;
    out.ascent = static_cast<f32>(gh);
    out.line_height = static_cast<f32>(gh + 2u * scale_factor);
    out.rgba.assign(static_cast<usize>(atlas_w) * static_cast<usize>(atlas_h) * 4u, 0u);

    const f32 inv_w = 1.0f / static_cast<f32>(atlas_w);
    const f32 inv_h = 1.0f / static_cast<f32>(atlas_h);

    for (u32 idx = 0u; idx < kAsciiGlyphCount; ++idx) {
        const u32 col = idx % cols;
        const u32 row = idx / cols;
        const u32 base_x = col * cell_w + 2u;
        const u32 base_y = row * cell_h + 2u;
        const geai::observer::font::Glyph& g = geai::observer::font::kGlyphs[idx];

        for (u32 gy = 0u; gy < kGlyphH; ++gy) {
            const u8 bits = g.rows[gy];
            for (u32 gx = 0u; gx < kGlyphW; ++gx) {
                if ((bits & (1u << (4u - gx))) != 0u) {
                    for (u32 sy = 0u; sy < scale_factor; ++sy) {
                        for (u32 sx = 0u; sx < scale_factor; ++sx) {
                            const usize px = (static_cast<usize>(base_y + gy * scale_factor + sy) * atlas_w +
                                              (base_x + gx * scale_factor + sx)) * 4u;
                            out.rgba[px + 0u] = 255u;
                            out.rgba[px + 1u] = 255u;
                            out.rgba[px + 2u] = 255u;
                            out.rgba[px + 3u] = 255u;
                        }
                    }
                }
            }
        }

        GlyphInfo info{};
        info.codepoint = kFirstGlyph + idx;
        info.u0 = static_cast<f32>(base_x) * inv_w;
        info.v0 = static_cast<f32>(base_y) * inv_h;
        info.u1 = static_cast<f32>(base_x + gw) * inv_w;
        info.v1 = static_cast<f32>(base_y + gh) * inv_h;
        info.width = static_cast<f32>(gw);
        info.height = static_cast<f32>(gh);
        info.x_offset = 0.0f;
        info.y_offset = 0.0f;
        info.advance = static_cast<f32>(gw + scale_factor);
        info.valid = true;
        out.ascii_glyphs[idx] = info;
    }
}

}  // namespace

const GlyphInfo* FontAtlas::find_glyph(u32 codepoint) const noexcept {
    if (codepoint >= kFirstGlyph && codepoint <= kLastGlyph) {
        const GlyphInfo& g = ascii_glyphs[codepoint - kFirstGlyph];
        if (g.valid) {
            return &g;
        }
    }
    const auto it = unicode_glyphs.find(codepoint);
    if (it != unicode_glyphs.end() && it->second.valid) {
        return &it->second;
    }
    constexpr u32 kFallbackIdx = static_cast<u32>('?') - kFirstGlyph;
    const GlyphInfo& fallback = ascii_glyphs[kFallbackIdx];
    return fallback.valid ? &fallback : nullptr;
}

u32 decode_utf8_next(std::string_view text, usize& offset) noexcept {
    if (offset >= text.size()) {
        return 0u;
    }

    const u8 b0 = static_cast<u8>(text[offset]);
    if (b0 < 0x80u) {
        ++offset;
        return static_cast<u32>(b0);
    }

    constexpr u32 kReplacement = 0xFFFDu;

    // 2-byte sequence: 110xxxxx 10xxxxxx (valid lead: 0xC2..0xDF)
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (offset + 1u < text.size()) {
            const u8 b1 = static_cast<u8>(text[offset + 1u]);
            if ((b1 & 0xC0u) == 0x80u) {
                const u32 cp = (static_cast<u32>(b0 & 0x1Fu) << 6u) |
                               static_cast<u32>(b1 & 0x3Fu);
                if (cp >= 0x80u) {
                    offset += 2u;
                    return cp;
                }
            }
        }
        ++offset;
        return kReplacement;
    }

    // 3-byte sequence: 1110xxxx 10xxxxxx 10xxxxxx (valid lead: 0xE0..0xEF)
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (offset + 2u < text.size()) {
            const u8 b1 = static_cast<u8>(text[offset + 1u]);
            const u8 b2 = static_cast<u8>(text[offset + 2u]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                const u32 cp = (static_cast<u32>(b0 & 0x0Fu) << 12u) |
                               (static_cast<u32>(b1 & 0x3Fu) << 6u) |
                               static_cast<u32>(b2 & 0x3Fu);
                if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) {
                    offset += 3u;
                    return cp;
                }
            }
        }
        ++offset;
        return kReplacement;
    }

    // 4-byte sequence: 11110xxx 10xxxxxx 10xxxxxx 10xxxxxx (valid lead: 0xF0..0xF4)
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (offset + 3u < text.size()) {
            const u8 b1 = static_cast<u8>(text[offset + 1u]);
            const u8 b2 = static_cast<u8>(text[offset + 2u]);
            const u8 b3 = static_cast<u8>(text[offset + 3u]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                const u32 cp = (static_cast<u32>(b0 & 0x07u) << 18u) |
                               (static_cast<u32>(b1 & 0x3Fu) << 12u) |
                               (static_cast<u32>(b2 & 0x3Fu) << 6u) |
                               static_cast<u32>(b3 & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                    offset += 4u;
                    return cp;
                }
            }
        }
        ++offset;
        return kReplacement;
    }

    ++offset;
    return kReplacement;
}

void measure_text(const FontAtlas& atlas,
                  std::string_view utf8,
                  f32 scale,
                  f32& out_w,
                  f32& out_h) noexcept {
    out_w = 0.0f;
    out_h = 0.0f;
    if (utf8.empty() || !std::isfinite(scale) || scale <= 0.0f) {
        return;
    }

    const f32 norm_s = normalized_scale(atlas, scale);
    f32 cur_w = 0.0f;
    f32 max_w = 0.0f;
    u32 lines = 1u;

    usize off = 0u;
    while (off < utf8.size()) {
        const u32 cp = decode_utf8_next(utf8, off);
        if (cp == static_cast<u32>('\r')) {
            continue;
        }
        if (cp == static_cast<u32>('\n')) {
            max_w = std::max(max_w, cur_w);
            cur_w = 0.0f;
            ++lines;
            continue;
        }
        cur_w += codepoint_advance_px(atlas, cp, norm_s);
    }

    out_w = std::max(max_w, cur_w);
    out_h = static_cast<f32>(lines) * static_cast<f32>(kGlyphH + 2u) * scale;
}

std::vector<std::string> wrap_text(const FontAtlas& atlas,
                                   std::string_view utf8,
                                   f32 scale,
                                   f32 max_width_px) {
    std::vector<std::string> lines;
    if (utf8.empty()) {
        return lines;
    }

    // Split on explicit newlines only when wrapping width or scale is non-positive or non-finite.
    if (!std::isfinite(scale) || scale <= 0.0f ||
        !std::isfinite(max_width_px) || max_width_px <= 0.0f) {
        usize pos = 0u;
        while (pos <= utf8.size()) {
            const usize nl = utf8.find('\n', pos);
            std::string_view seg = (nl == std::string_view::npos)
                                       ? utf8.substr(pos)
                                       : utf8.substr(pos, nl - pos);
            if (!seg.empty() && seg.back() == '\r') {
                seg.remove_suffix(1u);
            }
            lines.emplace_back(seg);
            if (nl == std::string_view::npos) {
                break;
            }
            pos = nl + 1u;
        }
        return lines;
    }

    const f32 norm_s = normalized_scale(atlas, scale);
    const f32 sp_w = space_advance_px(atlas, norm_s);

    auto append_broken_word = [&](std::string_view word,
                                  std::string& cur_line,
                                  f32& cur_w,
                                  bool& emitted_in_para) {
        usize off = 0u;
        while (off < word.size()) {
            const usize cp_start = off;
            const u32 cp = decode_utf8_next(word, off);
            if (cp == static_cast<u32>('\r')) {
                continue;
            }
            const f32 cw = codepoint_advance_px(atlas, cp, norm_s);
            if (!cur_line.empty() && (cur_w + cw > max_width_px)) {
                lines.push_back(std::move(cur_line));
                cur_line.clear();
                cur_w = 0.0f;
                emitted_in_para = true;
            }
            cur_line.append(word.substr(cp_start, off - cp_start));
            cur_w += cw;
        }
    };

    usize para_start = 0u;
    while (para_start <= utf8.size()) {
        const usize nl = utf8.find('\n', para_start);
        std::string_view para = (nl == std::string_view::npos)
                                    ? utf8.substr(para_start)
                                    : utf8.substr(para_start, nl - para_start);
        if (!para.empty() && para.back() == '\r') {
            para.remove_suffix(1u);
        }

        if (para.empty()) {
            lines.emplace_back();
        } else {
            std::string cur_line;
            f32 cur_w = 0.0f;
            bool emitted_in_para = false;
            usize off = 0u;

            while (off < para.size()) {
                // Skip leading/inter-word ASCII spaces and stray CR
                while (off < para.size() && (para[off] == ' ' || para[off] == '\r')) {
                    ++off;
                }
                if (off >= para.size()) {
                    break;
                }

                // Scan next word up to space or CR
                const usize word_start = off;
                f32 word_w = 0.0f;
                while (off < para.size() && para[off] != ' ' && para[off] != '\r') {
                    const u32 cp = decode_utf8_next(para, off);
                    word_w += codepoint_advance_px(atlas, cp, norm_s);
                }
                const std::string_view word = para.substr(word_start, off - word_start);

                if (cur_line.empty()) {
                    if (word_w <= max_width_px) {
                        cur_line.assign(word.data(), word.size());
                        cur_w = word_w;
                    } else {
                        append_broken_word(word, cur_line, cur_w, emitted_in_para);
                    }
                } else if (cur_w + sp_w + word_w <= max_width_px) {
                    cur_line.push_back(' ');
                    cur_line.append(word.data(), word.size());
                    cur_w += sp_w + word_w;
                } else {
                    lines.push_back(std::move(cur_line));
                    cur_line.clear();
                    cur_w = 0.0f;
                    emitted_in_para = true;
                    if (word_w <= max_width_px) {
                        cur_line.assign(word.data(), word.size());
                        cur_w = word_w;
                    } else {
                        append_broken_word(word, cur_line, cur_w, emitted_in_para);
                    }
                }
            }

            if (!cur_line.empty() || !emitted_in_para) {
                lines.push_back(std::move(cur_line));
            }
        }

        if (nl == std::string_view::npos) {
            break;
        }
        para_start = nl + 1u;
    }

    return lines;
}

#if GEAI_PLATFORM_WINDOWS

using Microsoft::WRL::ComPtr;

namespace {

bool utf8_to_wide(const std::string& utf8, std::wstring& out) {
    out.clear();
    if (utf8.empty()) {
        return true;
    }
    const int bytes = static_cast<int>(utf8.size());
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), bytes, nullptr, 0);
    if (n <= 0) {
        return false;
    }
    out.assign(static_cast<usize>(n), L'\0');
    (void)MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), bytes, out.data(), n);
    if (out.find(L'\0') != std::wstring::npos) {
        out.clear();
        return false;
    }
    return true;
}

class PrivateFontGuard {
public:
    explicit PrivateFontGuard(std::wstring path)
        : path_(std::move(path)),
          added_(AddFontResourceExW(path_.c_str(), FR_PRIVATE, nullptr)) {}

    ~PrivateFontGuard() {
        if (added_ > 0) {
            RemoveFontResourceExW(path_.c_str(), FR_PRIVATE, nullptr);
        }
    }

    PrivateFontGuard(const PrivateFontGuard&) = delete;
    PrivateFontGuard& operator=(const PrivateFontGuard&) = delete;

    [[nodiscard]] bool ok() const noexcept { return added_ > 0; }

private:
    std::wstring path_;
    int added_ = 0;
};

struct MeasuredGlyph {
    u32 codepoint = 0u;
    int abc_a = 0;
    int abc_b = 0;
    int advance = 1;
};

bool bake_gdi_font_atlas(const wchar_t* family_w,
                         i32 pixel_height,
                         DWORD pitch_and_family,
                         FontAtlas& out) {
    if (pixel_height <= 0 || pixel_height > 256) {
        return false;
    }

    HDC mem_dc = CreateCompatibleDC(nullptr);
    if (!mem_dc) {
        return false;
    }

    HFONT font = CreateFontW(
        -pixel_height, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, pitch_and_family, family_w ? family_w : L"");
    if (!font) {
        DeleteDC(mem_dc);
        return false;
    }

    HGDIOBJ old_font = SelectObject(mem_dc, font);
    TEXTMETRICW tm{};
    if (!GetTextMetricsW(mem_dc, &tm) || tm.tmHeight <= 0) {
        SelectObject(mem_dc, old_font);
        DeleteObject(font);
        DeleteDC(mem_dc);
        return false;
    }

    std::vector<MeasuredGlyph> glyphs;
    glyphs.reserve(static_cast<usize>(kAsciiGlyphCount) + kExtraUnicodeCodepoints.size());

    auto measure_cp = [&](u32 cp) {
        MeasuredGlyph mg{};
        mg.codepoint = cp;
        ABC abc{};
        if (GetCharABCWidthsW(mem_dc, static_cast<UINT>(cp), static_cast<UINT>(cp), &abc)) {
            mg.abc_a = abc.abcA;
            mg.abc_b = static_cast<int>(abc.abcB);
            mg.advance = std::max(abc.abcA + static_cast<int>(abc.abcB) + abc.abcC, 1);
        } else {
            const wchar_t wch = static_cast<wchar_t>(cp);
            SIZE sz{};
            if (GetTextExtentPoint32W(mem_dc, &wch, 1, &sz)) {
                mg.abc_a = 0;
                mg.abc_b = static_cast<int>(std::max<LONG>(sz.cx, 0));
                mg.advance = std::max<int>(mg.abc_b, 1);
            } else {
                mg.abc_a = 0;
                mg.abc_b = std::max<int>(tm.tmAveCharWidth, 1);
                mg.advance = mg.abc_b;
            }
        }
        glyphs.push_back(mg);
    };

    for (u32 cp = kFirstGlyph; cp <= kLastGlyph; ++cp) {
        measure_cp(cp);
    }
    for (u32 cp : kExtraUnicodeCodepoints) {
        measure_cp(cp);
    }

    int max_black_w = 1;
    for (const MeasuredGlyph& mg : glyphs) {
        max_black_w = std::max(max_black_w, mg.abc_b);
    }

    constexpr u32 kPad = 2u;
    constexpr u32 kCols = 16u;
    const u32 glyph_h = static_cast<u32>(tm.tmHeight);
    const u32 cell_w = static_cast<u32>(max_black_w) + kPad * 2u + 2u;
    const u32 cell_h = glyph_h + kPad * 2u;
    const u32 rows = (static_cast<u32>(glyphs.size()) + kCols - 1u) / kCols;
    const u32 atlas_w = kCols * cell_w;
    const u32 atlas_h = rows * cell_h;

    if (atlas_w == 0u || atlas_h == 0u || atlas_w > 8192u || atlas_h > 8192u) {
        SelectObject(mem_dc, old_font);
        DeleteObject(font);
        DeleteDC(mem_dc);
        return false;
    }

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = static_cast<LONG>(atlas_w);
    bmi.bmiHeader.biHeight = -static_cast<LONG>(atlas_h);  // top-down
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* dib_bits = nullptr;
    HBITMAP dib = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &dib_bits, nullptr, 0);
    if (!dib || !dib_bits) {
        if (dib) {
            DeleteObject(dib);
        }
        SelectObject(mem_dc, old_font);
        DeleteObject(font);
        DeleteDC(mem_dc);
        return false;
    }

    HGDIOBJ old_bmp = SelectObject(mem_dc, dib);
    const usize px_count = static_cast<usize>(atlas_w) * static_cast<usize>(atlas_h);
    std::memset(dib_bits, 0, px_count * 4u);
    SetBkMode(mem_dc, TRANSPARENT);
    SetTextColor(mem_dc, RGB(255, 255, 255));
    SetTextAlign(mem_dc, TA_TOP | TA_LEFT);

    FontAtlas result{};
    result.width = atlas_w;
    result.height = atlas_h;
    result.pixel_height = pixel_height;
    result.ascent = static_cast<f32>(tm.tmAscent);
    result.line_height = static_cast<f32>(glyph_h + static_cast<u32>(std::max<LONG>(tm.tmExternalLeading, 0)));
    result.rgba.assign(px_count * 4u, 0u);
    result.unicode_glyphs.reserve(kExtraUnicodeCodepoints.size());

    const f32 inv_w = 1.0f / static_cast<f32>(atlas_w);
    const f32 inv_h = 1.0f / static_cast<f32>(atlas_h);

    for (u32 i = 0u; i < static_cast<u32>(glyphs.size()); ++i) {
        const MeasuredGlyph& mg = glyphs[i];
        const u32 col = i % kCols;
        const u32 row = i / kCols;
        const u32 cell_x = col * cell_w;
        const u32 cell_y = row * cell_h;

        if (mg.abc_b > 0) {
            const int draw_x = static_cast<int>(cell_x + kPad + 1u) - mg.abc_a;
            const int draw_y = static_cast<int>(cell_y + kPad);
            const wchar_t wch = static_cast<wchar_t>(mg.codepoint);
            TextOutW(mem_dc, draw_x, draw_y, &wch, 1);
        }

        const u32 box_w = (mg.abc_b > 0) ? (static_cast<u32>(mg.abc_b) + 2u) : 0u;
        GlyphInfo info{};
        info.codepoint = mg.codepoint;
        info.u0 = static_cast<f32>(cell_x + kPad) * inv_w;
        info.v0 = static_cast<f32>(cell_y + kPad) * inv_h;
        info.u1 = static_cast<f32>(cell_x + kPad + box_w) * inv_w;
        info.v1 = static_cast<f32>(cell_y + kPad + glyph_h) * inv_h;
        info.width = static_cast<f32>(box_w);
        info.height = static_cast<f32>(glyph_h);
        info.x_offset = (mg.abc_b > 0) ? static_cast<f32>(mg.abc_a - 1) : 0.0f;
        info.y_offset = 0.0f;
        info.advance = static_cast<f32>(mg.advance);
        info.valid = true;

        if (mg.codepoint >= kFirstGlyph && mg.codepoint <= kLastGlyph) {
            result.ascii_glyphs[mg.codepoint - kFirstGlyph] = info;
        } else {
            result.unicode_glyphs.emplace(mg.codepoint, info);
        }
    }

    GdiFlush();
    const auto* src = static_cast<const u8*>(dib_bits);
    for (usize i = 0u; i < px_count; ++i) {
        const u8 cov = std::max({src[i * 4u + 0u], src[i * 4u + 1u], src[i * 4u + 2u]});
        if (cov > 0u) {
            result.rgba[i * 4u + 0u] = 255u;
            result.rgba[i * 4u + 1u] = 255u;
            result.rgba[i * 4u + 2u] = 255u;
            result.rgba[i * 4u + 3u] = cov;
        }
    }

    SelectObject(mem_dc, old_bmp);
    DeleteObject(dib);
    SelectObject(mem_dc, old_font);
    DeleteObject(font);
    DeleteDC(mem_dc);

    out = std::move(result);
    return true;
}

}  // namespace

bool build_default_font_atlas(FontAtlas& out, i32 pixel_height) {
    const i32 clamped_h = std::clamp(pixel_height, 8, 256);
    if (bake_gdi_font_atlas(L"Consolas", clamped_h, FIXED_PITCH | FF_MODERN, out)) {
        return true;
    }
    build_fallback_bitmap_atlas(out, clamped_h);
    return true;
}

bool build_ttf_font_atlas(const std::string& ttf_path_utf8,
                          const std::string& family_name,
                          i32 pixel_height,
                          FontAtlas& out) {
    if (ttf_path_utf8.empty() || pixel_height <= 0 || pixel_height > 256) {
        return false;
    }

    std::wstring wpath;
    if (!utf8_to_wide(ttf_path_utf8, wpath) || wpath.empty()) {
        return false;
    }

    std::wstring wfamily;
    if (!utf8_to_wide(family_name, wfamily)) {
        return false;
    }

    const PrivateFontGuard guard(wpath);
    if (!guard.ok()) {
        return false;
    }

    return bake_gdi_font_atlas(wfamily.c_str(), pixel_height, DEFAULT_PITCH | FF_DONTCARE, out);
}

void build_font_atlas_rgba8(std::vector<u8>& out_rgba) {
    out_rgba.assign(static_cast<usize>(kFontAtlasW) * static_cast<usize>(kFontAtlasH) * 4u, 0u);

    // Primary path: Windows GDI TrueType anti-aliased Consolas atlas (zero third-party deps)
    bool gdi_ok = false;
    HDC mem_dc = CreateCompatibleDC(nullptr);
    if (mem_dc) {
        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = static_cast<LONG>(kFontAtlasW);
        bmi.bmiHeader.biHeight = -static_cast<LONG>(kFontAtlasH);  // top-down
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;

        void* dib_bits = nullptr;
        HBITMAP dib = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &dib_bits, nullptr, 0);
        if (dib && dib_bits) {
            HGDIOBJ old_bmp = SelectObject(mem_dc, dib);
            HFONT font = CreateFontW(
                -30, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                ANSI_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
            if (font) {
                HGDIOBJ old_font = SelectObject(mem_dc, font);
                std::memset(dib_bits, 0, static_cast<usize>(kFontAtlasW) * static_cast<usize>(kFontAtlasH) * 4u);
                SetBkMode(mem_dc, TRANSPARENT);
                SetTextColor(mem_dc, RGB(255, 255, 255));

                for (u32 glyph_idx = 0u; glyph_idx < 96u; ++glyph_idx) {
                    const u32 col = glyph_idx % kFontCols;
                    const u32 row = glyph_idx / kFontCols;
                    RECT rc{};
                    rc.left = static_cast<LONG>(col * kFontCellW);
                    rc.top = static_cast<LONG>(row * kFontCellH);
                    rc.right = rc.left + static_cast<LONG>(kGlyphAtlasW);
                    rc.bottom = rc.top + static_cast<LONG>(kGlyphAtlasH);
                    wchar_t ch = static_cast<wchar_t>(32u + glyph_idx);
                    DrawTextW(mem_dc, &ch, 1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                }

                GdiFlush();
                const auto* src = static_cast<const u8*>(dib_bits);
                const usize px_count = static_cast<usize>(kFontAtlasW) * static_cast<usize>(kFontAtlasH);
                for (usize i = 0u; i < px_count; ++i) {
                    const u8 cov = std::max({src[i * 4u + 0u], src[i * 4u + 1u], src[i * 4u + 2u]});
                    if (cov > 0u) {
                        out_rgba[i * 4u + 0u] = 255u;
                        out_rgba[i * 4u + 1u] = 255u;
                        out_rgba[i * 4u + 2u] = 255u;
                        out_rgba[i * 4u + 3u] = cov;
                    }
                }
                gdi_ok = true;
                SelectObject(mem_dc, old_font);
                DeleteObject(font);
            }
            SelectObject(mem_dc, old_bmp);
            DeleteObject(dib);
        } else if (dib) {
            DeleteObject(dib);
        }
        DeleteDC(mem_dc);
    }

    if (gdi_ok) {
        return;
    }

    // Fallback: 4x upscaled built-in 5x9 bitmap font
    for (u32 glyph_idx = 0u; glyph_idx < 96u; ++glyph_idx) {
        const u32 col = glyph_idx % kFontCols;
        const u32 row = glyph_idx / kFontCols;
        const u32 base_x = col * kFontCellW;
        const u32 base_y = row * kFontCellH;
        const geai::observer::font::Glyph& g = geai::observer::font::kGlyphs[glyph_idx];
        for (u32 gy = 0u; gy < kGlyphH; ++gy) {
            const u8 bits = g.rows[gy];
            for (u32 gx = 0u; gx < kGlyphW; ++gx) {
                if ((bits & (1u << (4u - gx))) != 0u) {
                    for (u32 sy = 0u; sy < 4u; ++sy) {
                        for (u32 sx = 0u; sx < 4u; ++sx) {
                            const usize px = (static_cast<usize>(base_y + gy * 4u + sy) * kFontAtlasW +
                                              (base_x + gx * 4u + sx)) * 4u;
                            out_rgba[px + 0u] = 255u;
                            out_rgba[px + 1u] = 255u;
                            out_rgba[px + 2u] = 255u;
                            out_rgba[px + 3u] = 255u;
                        }
                    }
                }
            }
        }
    }
}

class ComInitGuard {
public:
    ComInitGuard() : hr_(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) {}
    ~ComInitGuard() {
        if (SUCCEEDED(hr_)) {
            CoUninitialize();
        }
    }
    ComInitGuard(const ComInitGuard&) = delete;
    ComInitGuard& operator=(const ComInitGuard&) = delete;
    bool ok() const noexcept { return SUCCEEDED(hr_) || hr_ == RPC_E_CHANGED_MODE; }

private:
    HRESULT hr_;
};

bool decode_image_file_wic_rgba8(const std::string& path_utf8,
                                 u32& out_width,
                                 u32& out_height,
                                 std::vector<u8>& out_rgba) {
    out_width = 0u;
    out_height = 0u;
    out_rgba.clear();
    if (path_utf8.empty()) {
        return false;
    }

    std::wstring wpath;
    if (!utf8_to_wide(path_utf8, wpath) || wpath.empty()) {
        return false;
    }

    const ComInitGuard com;
    if (!com.ok()) {
        return false;
    }

    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICFormatConverter> converter;
    UINT w = 0u;
    UINT h = 0u;

    constexpr UINT kMaxDim = 16384u;
    constexpr u64 kMaxImageBytes = 256ULL * 1024ULL * 1024ULL;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.GetAddressOf()))) ||
        FAILED(factory->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.GetAddressOf())) ||
        FAILED(decoder->GetFrame(0u, frame.GetAddressOf())) ||
        FAILED(frame->GetSize(&w, &h)) ||
        w == 0u || h == 0u || w > kMaxDim || h > kMaxDim) {
        return false;
    }

    const u64 total_bytes_64 = static_cast<u64>(w) * static_cast<u64>(h) * 4ULL;
    if (total_bytes_64 > kMaxImageBytes || total_bytes_64 > static_cast<u64>(std::numeric_limits<UINT>::max())) {
        return false;
    }

    if (FAILED(factory->CreateFormatConverter(converter.GetAddressOf())) ||
        FAILED(converter->Initialize(frame.Get(),
                                     GUID_WICPixelFormat32bppRGBA,
                                     WICBitmapDitherTypeNone,
                                     nullptr,
                                     0.0,
                                     WICBitmapPaletteTypeCustom))) {
        return false;
    }

    const usize total_bytes = static_cast<usize>(total_bytes_64);
    out_rgba.resize(total_bytes);
    if (FAILED(converter->CopyPixels(nullptr, w * 4u, static_cast<UINT>(total_bytes), out_rgba.data()))) {
        out_rgba.clear();
        return false;
    }
    out_width = static_cast<u32>(w);
    out_height = static_cast<u32>(h);
    return true;
}

#else  // !GEAI_PLATFORM_WINDOWS

bool build_default_font_atlas(FontAtlas& out, i32 pixel_height) {
    const i32 clamped_h = std::clamp(pixel_height, 8, 256);
    build_fallback_bitmap_atlas(out, clamped_h);
    return true;
}

bool build_ttf_font_atlas(const std::string& ttf_path_utf8,
                          const std::string& family_name,
                          i32 pixel_height,
                          FontAtlas& out) {
    (void)ttf_path_utf8;
    (void)family_name;
    (void)pixel_height;
    out = FontAtlas{};
    return false;
}

void build_font_atlas_rgba8(std::vector<u8>& out_rgba) {
    out_rgba.assign(static_cast<usize>(kFontAtlasW) * static_cast<usize>(kFontAtlasH) * 4u, 0u);
    for (u32 glyph_idx = 0u; glyph_idx < 96u; ++glyph_idx) {
        const u32 col = glyph_idx % kFontCols;
        const u32 row = glyph_idx / kFontCols;
        const u32 base_x = col * kFontCellW;
        const u32 base_y = row * kFontCellH;
        const geai::observer::font::Glyph& g = geai::observer::font::kGlyphs[glyph_idx];
        for (u32 gy = 0u; gy < kGlyphH; ++gy) {
            const u8 bits = g.rows[gy];
            for (u32 gx = 0u; gx < kGlyphW; ++gx) {
                if ((bits & (1u << (4u - gx))) != 0u) {
                    for (u32 sy = 0u; sy < 4u; ++sy) {
                        for (u32 sx = 0u; sx < 4u; ++sx) {
                            const usize px = (static_cast<usize>(base_y + gy * 4u + sy) * kFontAtlasW +
                                              (base_x + gx * 4u + sx)) * 4u;
                            out_rgba[px + 0u] = 255u;
                            out_rgba[px + 1u] = 255u;
                            out_rgba[px + 2u] = 255u;
                            out_rgba[px + 3u] = 255u;
                        }
                    }
                }
            }
        }
    }
}

bool decode_image_file_wic_rgba8(const std::string& path_utf8,
                                 u32& out_width,
                                 u32& out_height,
                                 std::vector<u8>& out_rgba) {
    (void)path_utf8;
    out_width = 0u;
    out_height = 0u;
    out_rgba.clear();
    return false;
}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace geai::gpu::detail
