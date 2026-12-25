#pragma once

#include "geai/types.hpp"

#include <string>
#include <vector>

namespace geai::gpu::detail {

// Font atlas layout: 96 glyphs (ASCII 32..127) in a 16x6 grid of HD 24x40 TrueType cells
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

void build_font_atlas_rgba8(std::vector<u8>& out_rgba);

bool decode_image_file_wic_rgba8(const std::string& path_utf8,
                                 u32& out_width,
                                 u32& out_height,
                                 std::vector<u8>& out_rgba);

}  // namespace geai::gpu::detail
