#include "geai/asset_cook.hpp"
#include "test_support.hpp"

#include <vector>

namespace {

using geai::u8;
using geai::u32;
using geai::u64;
using geai::usize;

void set_px(std::vector<u8>& img, u32 w, u32 x, u32 y, u8 r, u8 g, u8 b, u8 a) {
    const usize off = (static_cast<usize>(y) * w + x) * 4u;
    img[off + 0u] = r;
    img[off + 1u] = g;
    img[off + 2u] = b;
    img[off + 3u] = a;
}

u8 get_alpha(const std::vector<u8>& img, u32 w, u32 x, u32 y) {
    return img[(static_cast<usize>(y) * w + x) * 4u + 3u];
}

void test_remove_green_background_preserves_interior() {
    constexpr u32 kW = 10u;
    constexpr u32 kH = 10u;
    std::vector<u8> img(static_cast<usize>(kW) * kH * 4u, 0u);

    // Fill with solid green background.
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = 0u; x < kW; ++x) {
            set_px(img, kW, x, y, 0u, 255u, 0u, 255u);
        }
    }

    // Draw an opaque red box [3..6, 3..6] with an enclosed green interior pixel at (4,4).
    for (u32 y = 3u; y <= 6u; ++y) {
        for (u32 x = 3u; x <= 6u; ++x) {
            set_px(img, kW, x, y, 220u, 30u, 30u, 255u);
        }
    }
    set_px(img, kW, 4u, 4u, 0u, 255u, 0u, 255u);

    const u64 removed = geai::cook::remove_solid_background(img, kW, kH, 28u);
    CHECK(removed == static_cast<u64>(kW * kH - 16u));

    // Corners must be transparent.
    CHECK(get_alpha(img, kW, 0u, 0u) == 0u);
    CHECK(get_alpha(img, kW, kW - 1u, 0u) == 0u);
    CHECK(get_alpha(img, kW, 0u, kH - 1u) == 0u);
    CHECK(get_alpha(img, kW, kW - 1u, kH - 1u) == 0u);

    // Exterior sprite border stays opaque.
    CHECK(get_alpha(img, kW, 3u, 3u) == 255u);
    CHECK(get_alpha(img, kW, 6u, 6u) == 255u);

    // Enclosed green pixel inside the sprite is NOT flood-filled.
    CHECK(get_alpha(img, kW, 4u, 4u) == 255u);
}

void test_remove_white_background_and_feathering() {
    constexpr u32 kW = 8u;
    constexpr u32 kH = 8u;
    std::vector<u8> img(static_cast<usize>(kW) * kH * 4u, 0u);

    // Off-white background.
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = 0u; x < kW; ++x) {
            set_px(img, kW, x, y, 250u, 250u, 250u, 255u);
        }
    }

    // Dark blue sprite core at [3..4, 3..4].
    for (u32 y = 3u; y <= 4u; ++y) {
        for (u32 x = 3u; x <= 4u; ++x) {
            set_px(img, kW, x, y, 20u, 40u, 200u, 255u);
        }
    }

    // Place a near-white fringe pixel adjacent to background.
    // Distance from (250,250,250) to (230,230,230) is sqrt(1200) ~= 34.6, in feather band (28, 42].
    set_px(img, kW, 2u, 3u, 230u, 230u, 230u, 255u);

    const u64 removed = geai::cook::remove_solid_background(img, kW, kH, 28u);
    CHECK(removed > 0u);
    CHECK(get_alpha(img, kW, 0u, 0u) == 0u);
    CHECK(get_alpha(img, kW, 3u, 3u) == 255u);

    const u8 fringe_a = get_alpha(img, kW, 2u, 3u);
    CHECK(fringe_a > 0u && fringe_a < 255u);
}

void test_auto_crop() {
    constexpr u32 kW = 12u;
    constexpr u32 kH = 10u;
    std::vector<u8> img(static_cast<usize>(kW) * kH * 4u, 0u);

    // Faint noise (alpha <= 8) should be ignored.
    set_px(img, kW, 1u, 1u, 255u, 255u, 255u, 8u);

    // Actual opaque sprite spans x in [4..7] (w=4), y in [3..5] (h=3).
    for (u32 y = 3u; y <= 5u; ++y) {
        for (u32 x = 4u; x <= 7u; ++x) {
            set_px(img, kW, x, y, 100u, 180u, 240u, 255u);
        }
    }

    u32 out_w = 0u;
    u32 out_h = 0u;
    std::vector<u8> cropped;
    CHECK(geai::cook::auto_crop_rgba(img.data(), kW, kH, 0u, out_w, out_h, cropped));
    CHECK(out_w == 4u);
    CHECK(out_h == 3u);
    CHECK(cropped.size() == static_cast<usize>(4u * 3u * 4u));
    CHECK(get_alpha(cropped, out_w, 0u, 0u) == 255u);

    // With 2px padding.
    CHECK(geai::cook::auto_crop_rgba(img.data(), kW, kH, 2u, out_w, out_h, cropped));
    CHECK(out_w == 8u);
    CHECK(out_h == 7u);
    CHECK(get_alpha(cropped, out_w, 0u, 0u) == 0u);
    CHECK(get_alpha(cropped, out_w, 2u, 2u) == 255u);
    CHECK(get_alpha(cropped, out_w, 5u, 4u) == 255u);
    CHECK(get_alpha(cropped, out_w, 6u, 5u) == 0u);

    // Fully transparent image.
    std::vector<u8> empty(static_cast<usize>(4u * 4u * 4u), 0u);
    CHECK(!geai::cook::auto_crop_rgba(empty.data(), 4u, 4u, 1u, out_w, out_h, cropped));
    CHECK(out_w == 0u && out_h == 0u && cropped.empty());
}

void test_resize_nearest_and_bilinear() {
    // 2x2 image: red, green, blue, white.
    const std::vector<u8> src = {
        255u, 0u,   0u,   255u,   0u,   255u, 0u,   255u,
        0u,   0u,   255u, 255u,   255u, 255u, 255u, 255u,
    };

    std::vector<u8> nearest_out;
    CHECK(geai::cook::resize_rgba(src.data(), 2u, 2u, 8u, 8u, true, nearest_out));
    CHECK(nearest_out.size() == static_cast<usize>(8u * 8u * 4u));
    // Top-left quadrant must be pure red.
    CHECK(nearest_out[0] == 255u && nearest_out[1] == 0u && nearest_out[2] == 0u && nearest_out[3] == 255u);
    // Bottom-right quadrant must be pure white.
    const usize br = (static_cast<usize>(7u) * 8u + 7u) * 4u;
    CHECK(nearest_out[br + 0u] == 255u && nearest_out[br + 1u] == 255u && nearest_out[br + 2u] == 255u);

    std::vector<u8> bilinear_out;
    CHECK(geai::cook::resize_rgba(src.data(), 2u, 2u, 8u, 8u, false, bilinear_out));
    CHECK(bilinear_out.size() == static_cast<usize>(8u * 8u * 4u));
    // Center pixel should be a blend of all 4 colors.
    const usize center = (static_cast<usize>(4u) * 8u + 4u) * 4u;
    CHECK(bilinear_out[center + 0u] > 40u && bilinear_out[center + 0u] < 240u);
    CHECK(bilinear_out[center + 1u] > 40u && bilinear_out[center + 1u] < 240u);
    CHECK(bilinear_out[center + 2u] > 40u && bilinear_out[center + 2u] < 240u);
    CHECK(bilinear_out[center + 3u] == 255u);

    // Invalid calls.
    CHECK(!geai::cook::resize_rgba(nullptr, 2u, 2u, 4u, 4u, true, nearest_out));
    CHECK(!geai::cook::resize_rgba(src.data(), 2u, 2u, 0u, 4u, true, nearest_out));
}

void test_cook_pipeline() {
    constexpr u32 kW = 16u;
    constexpr u32 kH = 16u;
    geai::platform::Picture pic{};
    pic.width = kW;
    pic.height = kH;
    pic.rgba.assign(static_cast<usize>(kW) * kH * 4u, 0u);

    // Solid white background.
    for (u32 y = 0u; y < kH; ++y) {
        for (u32 x = 0u; x < kW; ++x) {
            set_px(pic.rgba, kW, x, y, 255u, 255u, 255u, 255u);
        }
    }

    // 6x4 opaque sprite in center.
    for (u32 y = 6u; y < 10u; ++y) {
        for (u32 x = 5u; x < 11u; ++x) {
            set_px(pic.rgba, kW, x, y, 240u, 80u, 40u, 255u);
        }
    }

    // 1) Remove bg + auto_crop with 1px padding, no resize -> 8x6.
    geai::cook::CookOptions opts{};
    opts.remove_bg = true;
    opts.bg_tolerance = 28u;
    opts.auto_crop = true;
    opts.padding = 1u;
    opts.target_w = 0u;
    opts.target_h = 0u;
    opts.pixel_art = true;

    geai::platform::Picture cooked{};
    const geai::cook::CookReport r1 = geai::cook::cook_picture(pic, opts, cooked);
    CHECK(r1.src_w == kW && r1.src_h == kH);
    CHECK(r1.out_w == 8u && r1.out_h == 6u);
    CHECK(r1.bg_pixels_removed == static_cast<u64>(kW * kH - 24u));
    CHECK(cooked.width == 8u && cooked.height == 6u);
    CHECK(get_alpha(cooked.rgba, 8u, 0u, 0u) == 0u);
    CHECK(get_alpha(cooked.rgba, 8u, 1u, 1u) == 255u);

    // 2) Full pipeline with explicit target resize.
    opts.target_w = 16u;
    opts.target_h = 12u;
    opts.pixel_art = false;
    std::vector<u8> out_rgba;
    const geai::cook::CookReport r2 = geai::cook::cook_rgba(pic.rgba.data(), kW, kH, opts, out_rgba);
    CHECK(r2.src_w == kW && r2.src_h == kH);
    CHECK(r2.out_w == 16u && r2.out_h == 12u);
    CHECK(r2.bg_pixels_removed == static_cast<u64>(kW * kH - 24u));
    CHECK(out_rgba.size() == static_cast<usize>(16u * 12u * 4u));
}

}  // namespace

int main() {
    test_remove_green_background_preserves_interior();
    test_remove_white_background_and_feathering();
    test_auto_crop();
    test_resize_nearest_and_bilinear();
    test_cook_pipeline();
    return ::test::finish("test_asset_cook");
}
