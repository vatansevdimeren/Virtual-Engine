#include "geai/gpu_renderer.hpp"

#include "geai/image.hpp"

#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace geai::gpu {

namespace {

inline constexpr u32 kStripDividerPx = 2u;
inline constexpr u32 kMaxStripFrameDim = 8192u;
inline constexpr u32 kMaxStripFrames = 256u;
inline constexpr u64 kMaxStripWidth = 32768ULL;

}  // namespace

// ============================================================================
// KeyframeStrip (cross-platform)
// ============================================================================

void KeyframeStrip::init(u32 frame_w, u32 frame_h, u32 max_frames) {
    frame_w_ = 0u;
    frame_h_ = 0u;
    max_frames_ = 0u;
    frame_count_ = 0u;
    pixels_.clear();

    if (frame_w == 0u || frame_w > kMaxStripFrameDim ||
        frame_h == 0u || frame_h > kMaxStripFrameDim ||
        max_frames == 0u || max_frames > kMaxStripFrames) {
        return;
    }

    const u64 frame_pixels = static_cast<u64>(frame_w) * static_cast<u64>(frame_h);
    if (frame_pixels > ((std::numeric_limits<u64>::max)() / 3ULL)) {
        return;
    }
    const u64 frame_bytes = frame_pixels * 3ULL;
    if (frame_bytes > ((std::numeric_limits<u64>::max)() / static_cast<u64>(max_frames))) {
        return;
    }
    const u64 total_bytes = frame_bytes * static_cast<u64>(max_frames);
    if (total_bytes > static_cast<u64>((std::numeric_limits<usize>::max)())) {
        return;
    }

    const u64 divider_total = (max_frames > 1u)
                                  ? static_cast<u64>(max_frames - 1u) * static_cast<u64>(kStripDividerPx)
                                  : 0ULL;
    const u64 strip_w = static_cast<u64>(max_frames) * static_cast<u64>(frame_w) + divider_total;
    if (strip_w == 0ULL || strip_w > kMaxStripWidth) {
        return;
    }

    frame_w_ = frame_w;
    frame_h_ = frame_h;
    max_frames_ = max_frames;
    pixels_.reserve(static_cast<usize>(total_bytes));
}

void KeyframeStrip::push_frame(const u8* rgb24) {
    if (rgb24 == nullptr ||
        frame_w_ == 0u || frame_w_ > kMaxStripFrameDim ||
        frame_h_ == 0u || frame_h_ > kMaxStripFrameDim ||
        max_frames_ == 0u || max_frames_ > kMaxStripFrames ||
        frame_count_ >= max_frames_) {
        return;
    }

    const u64 frame_bytes_64 = static_cast<u64>(frame_w_) * static_cast<u64>(frame_h_) * 3ULL;
    if (frame_bytes_64 == 0ULL || frame_bytes_64 > static_cast<u64>((std::numeric_limits<usize>::max)())) {
        return;
    }
    const usize frame_bytes = static_cast<usize>(frame_bytes_64);
    const usize old_size = pixels_.size();
    if (old_size > (std::numeric_limits<usize>::max)() - frame_bytes) {
        return;
    }

    pixels_.resize(old_size + frame_bytes);
    std::memcpy(pixels_.data() + old_size, rgb24, frame_bytes);
    ++frame_count_;
}

void KeyframeStrip::clear() noexcept {
    frame_count_ = 0u;
    pixels_.clear();
}

bool KeyframeStrip::save_png(const std::string& path_utf8) const {
    if (frame_count_ == 0u || frame_count_ > kMaxStripFrames ||
        frame_w_ == 0u || frame_w_ > kMaxStripFrameDim ||
        frame_h_ == 0u || frame_h_ > kMaxStripFrameDim) {
        return false;
    }

    const u64 divider_total = (frame_count_ > 1u)
                                  ? static_cast<u64>(frame_count_ - 1u) * static_cast<u64>(kStripDividerPx)
                                  : 0ULL;
    const u64 strip_w_64 = static_cast<u64>(frame_count_) * static_cast<u64>(frame_w_) + divider_total;
    if (strip_w_64 == 0ULL || strip_w_64 > kMaxStripWidth) {
        return false;
    }

    const u64 row_bytes_64 = strip_w_64 * 3ULL;
    const u64 stitched_bytes_64 = row_bytes_64 * static_cast<u64>(frame_h_);
    const u64 frame_row_bytes_64 = static_cast<u64>(frame_w_) * 3ULL;
    const u64 frame_bytes_64 = frame_row_bytes_64 * static_cast<u64>(frame_h_);
    const u64 expected_pixels_64 = frame_bytes_64 * static_cast<u64>(frame_count_);
    if (stitched_bytes_64 > static_cast<u64>((std::numeric_limits<usize>::max)()) ||
        expected_pixels_64 > static_cast<u64>(pixels_.size())) {
        return false;
    }

    const u32 strip_w = static_cast<u32>(strip_w_64);
    const u32 strip_h = frame_h_;
    const usize row_bytes = static_cast<usize>(row_bytes_64);
    const usize frame_row_bytes = static_cast<usize>(frame_row_bytes_64);
    const usize frame_bytes = static_cast<usize>(frame_bytes_64);

    std::vector<u8> stitched(static_cast<usize>(stitched_bytes_64), 0u);
    for (usize i = 0; i + 2u < stitched.size(); i += 3u) {
        stitched[i + 0u] = 16u;
        stitched[i + 1u] = 18u;
        stitched[i + 2u] = 24u;
    }

    for (u32 f = 0; f < frame_count_; ++f) {
        const usize dst_x = static_cast<usize>(f) * (static_cast<usize>(frame_w_) + static_cast<usize>(kStripDividerPx));
        const u8* src_frame = pixels_.data() + static_cast<usize>(f) * frame_bytes;
        for (u32 y = 0; y < frame_h_; ++y) {
            const u8* src_row = src_frame + static_cast<usize>(y) * frame_row_bytes;
            u8* dst_row = stitched.data() + static_cast<usize>(y) * row_bytes + dst_x * 3u;
            std::memcpy(dst_row, src_row, frame_row_bytes);
        }
    }

    return geai::observer::write_png(path_utf8.c_str(), stitched.data(), strip_w, strip_h);
}

}  // namespace geai::gpu
