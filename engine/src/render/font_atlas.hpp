#pragma once

#include "geai/types.hpp"

#include <array>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace geai::gpu::detail {

// Legacy font atlas layout: 96 glyphs (ASCII 32..127) in a 16x6 grid of HD 24x40 TrueType cells
// (logical character box stays 5x9 * scale so all HUD layouts remain pixel-aligned).
inline constexpr u32 kFontCols = 16u;
inline constexpr u32 kFontRows = 6u;
inline constexpr u32 kGlyphW = 5u;
inline constexpr u32 kGlyphH = 9u;
inline constexpr u32 kGlyphAtlasW = 20u;
inline constexpr u32 kGlyphAtlasH = 36u;
inline constexpr u32 kFontCellW = 24u;
inline constexpr u32 kFontCellH = 40u;
inline constexpr u32 kFontAtlasW = kFontCols * kFontCellW;  // 384
inline constexpr u32 kFontAtlasH = kFontRows * kFontCellH;  // 240

// Printable ASCII fast-path range for FontAtlas.
inline constexpr u32 kFirstGlyph = 32u;
inline constexpr u32 kLastGlyph = 126u;
inline constexpr u32 kAsciiGlyphCount = kLastGlyph - kFirstGlyph + 1u;

struct GlyphInfo {
    u32 codepoint = 0u;
    f32 u0 = 0.0f;
    f32 v0 = 0.0f;
    f32 u1 = 0.0f;
    f32 v1 = 0.0f;
    f32 width = 0.0f;
    f32 height = 0.0f;
    f32 x_offset = 0.0f;
    f32 y_offset = 0.0f;
    f32 advance = 0.0f;
    bool valid = false;
};

struct FontAtlas {
    u32 width = 0u;
    u32 height = 0u;
    f32 line_height = 0.0f;
    f32 ascent = 0.0f;
    i32 pixel_height = 0;
    std::vector<u8> rgba;
    std::array<GlyphInfo, kAsciiGlyphCount> ascii_glyphs{};
    std::unordered_map<u32, GlyphInfo> unicode_glyphs;

    [[nodiscard]] const GlyphInfo* find_glyph(u32 codepoint) const noexcept;
};

// Decode the next UTF-8 codepoint starting at `offset` and advance `offset`.
// Safe against truncated or malformed sequences (never reads out of bounds).
// Returns 0 if `offset >= text.size()`, or U+FFFD on invalid byte sequences.
[[nodiscard]] u32 decode_utf8_next(std::string_view text, usize& offset) noexcept;

// Build the default Unicode-capable font atlas (ASCII + Turkish/European Latin-Extended).
bool build_default_font_atlas(FontAtlas& out, i32 pixel_height = 30);

// Load a custom TrueType (.ttf/.otf) font privately via GDI and bake a Unicode font atlas.
bool build_ttf_font_atlas(const std::string& ttf_path_utf8,
                          const std::string& family_name,
                          i32 pixel_height,
                          FontAtlas& out);

// Measure UTF-8 text bounds (supports multi-line '\n' and tabs).
void measure_text(const FontAtlas& atlas,
                  std::string_view utf8,
                  f32 scale,
                  f32& out_w,
                  f32& out_h) noexcept;

// Word-wrap UTF-8 text into lines fitting within `max_width_px`.
[[nodiscard]] std::vector<std::string> wrap_text(const FontAtlas& atlas,
                                                 std::string_view utf8,
                                                 f32 scale,
                                                 f32 max_width_px);

// Legacy fixed-grid RGBA8 atlas builder preserved for backward compatibility.
void build_font_atlas_rgba8(std::vector<u8>& out_rgba);

bool decode_image_file_wic_rgba8(const std::string& path_utf8,
                                 u32& out_width,
                                 u32& out_height,
                                 std::vector<u8>& out_rgba);

}  // namespace geai::gpu::detail
