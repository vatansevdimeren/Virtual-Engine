#pragma once

#include "geai/types.hpp"

#include <vector>

namespace geai::observer {

// ============================================================================
// PNG writer (own DEFLATE encoder, no dependencies)
//
// Lossless and deterministic: the same picture always gives the same bytes. Flat pictures, which is
// what the engine draws, become very small.
// ============================================================================

// rgb24 holds width * height * 3 bytes, first row on top, like SoftwareRenderer::data(). The result
// is empty if the picture is empty or larger than SoftwareRenderer::render() allows.
std::vector<u8> encode_png(const u8* rgb24, u32 width, u32 height);

// path_utf8 is UTF-8; an existing file is replaced.
bool write_png(const char* path_utf8, const u8* rgb24, u32 width, u32 height);

// rgba32 holds width * height * 4 bytes (R, G, B, A), first row on top. Encodes a true RGBA PNG
// (color type 6, 8 bits per channel) preserving full alpha transparency.
std::vector<u8> encode_png_rgba(const u8* rgba32, u32 width, u32 height);

// path_utf8 is UTF-8; an existing file is replaced.
bool write_png_rgba(const char* path_utf8, const u8* rgba32, u32 width, u32 height);

}  // namespace geai::observer
