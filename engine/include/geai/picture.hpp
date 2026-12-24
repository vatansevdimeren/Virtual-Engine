#pragma once

#include "geai/types.hpp"

#include <string>
#include <vector>

namespace geai::platform {

struct Picture {
    u32 width = 0u;
    u32 height = 0u;
    std::vector<u8> rgba;            // 4 bytes per pixel, first row on top, not premultiplied
};

inline constexpr u32 kMaxPictureSize = 4096u;   // Pixels per side

// Reads a picture with the decoders of the operating system (PNG, JPEG, BMP, GIF, TIFF). path_utf8 is
// UTF-8. Returns false if there is no such file, it is not a picture, or it is too large.
bool load_picture(const std::string& path_utf8, Picture& out);

}  // namespace geai::platform
