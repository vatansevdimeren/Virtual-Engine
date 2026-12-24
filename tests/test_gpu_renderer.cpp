#include "test_support.hpp"

#include "geai/gpu_renderer.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

bool file_exists_non_empty(const char* path) {
    FILE* f = nullptr;
#if defined(_MSC_VER)
    if (fopen_s(&f, path, "rb") != 0 || f == nullptr) {
        return false;
    }
#else
    f = std::fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
#endif
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fclose(f);
    return size > 0;
}

void test_hlsl_validation() {
    const std::string valid_ps = R"HLSL(
struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 world_pos : TEXCOORD0;
    float2 uv : TEXCOORD1;
    float4 color : COLOR0;
    float emissive : TEXCOORD2;
};
float4 main(PSIn input) : SV_TARGET {
    return float4(input.color.rgb, 1.0f);
}
)HLSL";

    std::string err;
    CHECK(geai::gpu::Dx11Renderer::validate_hlsl_source(valid_ps, "main", "ps_4_0", err));
    CHECK(err.empty());

    const std::string broken_ps = R"HLSL(
float4 main() : SV_TARGET {
    return this_symbol_does_not_exist;
}
)HLSL";
    CHECK(!geai::gpu::Dx11Renderer::validate_hlsl_source(broken_ps, "main", "ps_4_0", err));
    CHECK(!err.empty());
}

void test_2d_lighting_and_hot_reload() {
    constexpr geai::u32 kW = 320u;
    constexpr geai::u32 kH = 180u;

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = kW;
    cfg.height = kH;
    cfg.headless = true;

    std::string err;
    const bool ok = renderer.init(cfg, err);
    if (!ok) {
        std::fprintf(stderr, "Dx11Renderer::init failed: %s\n", err.c_str());
    }
    CHECK(ok);
    if (!ok) {
        return;
    }

    CHECK(renderer.is_initialized());
    CHECK(renderer.width() == kW);
    CHECK(renderer.height() == kH);

    const geai::gpu::Camera2D cam{0.0f, 0.0f, 32.0f, 18.0f};
    const geai::gpu::Quad2D quads[] = {
        // Large neutral floor quad covering the viewport
        {0.0f, 0.0f, 32.0f, 18.0f, 0.0f, 0.85f, 0.85f, 0.85f, 1.0f, 0.0f},
        // Glowing emissive marker at center
        {0.0f, 0.0f, 1.6f, 1.6f, 0.45f, 1.0f, 0.95f, 0.3f, 1.0f, 0.9f},
    };
    const geai::gpu::PointLight2D lights[] = {
        // Warm red/orange light on the left
        {-8.0f, 0.0f, 10.0f, 1.3f, 1.0f, 0.35f, 0.1f},
        // Cool blue/cyan light on the right
        {8.0f, 0.0f, 10.0f, 1.3f, 0.1f, 0.55f, 1.0f},
    };
    const geai::gpu::DebugBox2D debug_boxes[] = {
        {-9.0f, -1.0f, -7.0f, 1.0f, 1.0f, 0.8f, 0.2f},
        {7.0f, -1.0f, 9.0f, 1.0f, 0.2f, 0.9f, 1.0f},
    };

    renderer.begin_frame(0.02f, 0.03f, 0.05f);
    renderer.draw_2d_scene(cam, quads, 2u, lights, 2u, 0.08f, debug_boxes, 2u);

    CHECK(renderer.stats().quads_drawn == 2u);
    CHECK(renderer.stats().lights_active == 2u);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    CHECK(rgb.size() == static_cast<geai::usize>(kW) * static_cast<geai::usize>(kH) * 3u);

    auto pixel_at = [&](geai::u32 x, geai::u32 y) -> const geai::u8* {
        return rgb.data() + (static_cast<geai::usize>(y) * kW + x) * 3u;
    };

    // Left light center (-8, 0) maps to x = 80, y = 90
    const geai::u8* left_lit = pixel_at(80u, 90u);
    // Right light center (+8, 0) maps to x = 240, y = 90
    const geai::u8* right_lit = pixel_at(240u, 90u);
    // Far top corner near (-16, +9) maps to x = 8, y = 8
    const geai::u8* dark_corner = pixel_at(8u, 8u);

    const int left_sum = left_lit[0] + left_lit[1] + left_lit[2];
    const int right_sum = right_lit[0] + right_lit[1] + right_lit[2];
    const int corner_sum = dark_corner[0] + dark_corner[1] + dark_corner[2];

    CHECK(left_sum > corner_sum + 100);
    CHECK(right_sum > corner_sum + 100);
    CHECK(left_lit[0] > left_lit[2]);   // warm light: R > B
    CHECK(right_lit[2] > right_lit[0]); // cool light: B > R

    const char* png_2d = "test_gpu_2d_lit.png";
    CHECK(renderer.save_png(png_2d));
    CHECK(file_exists_non_empty(png_2d));
    std::remove(png_2d);

    // Hot-reload custom shader (solid magenta output)
    const std::string custom_ps = R"HLSL(
struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 world_pos : TEXCOORD0;
    float2 uv : TEXCOORD1;
    float4 color : COLOR0;
    float emissive : TEXCOORD2;
};
float4 main(PSIn input) : SV_TARGET {
    return float4(0.9f, 0.1f, 0.8f, 1.0f);
}
)HLSL";
    CHECK(renderer.compile_custom_2d_shader(custom_ps, err));
    CHECK(err.empty());

    // Broken shader must fail without crashing or losing the custom shader
    CHECK(!renderer.compile_custom_2d_shader("float4 main() : SV_TARGET { return nope; }", err));
    CHECK(!err.empty());

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, quads, 1u, nullptr, 0u, 0.1f, nullptr, 0u);
    CHECK(renderer.readback_rgb24(rgb));
    const geai::u8* center = pixel_at(kW / 2u, kH / 2u);
    CHECK(center[0] > 200u);
    CHECK(center[1] < 50u);
    CHECK(center[2] > 180u);

    renderer.reset_default_2d_shader();
    renderer.shutdown();
    CHECK(!renderer.is_initialized());
}

void test_3d_mesh_and_keyframe_strip() {
    constexpr geai::u32 kW = 320u;
    constexpr geai::u32 kH = 180u;

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = kW;
    cfg.height = kH;
    cfg.headless = true;

    std::string err;
    CHECK(renderer.init(cfg, err));
    if (!renderer.is_initialized()) {
        return;
    }

    std::vector<geai::gpu::MeshVertex3D> cube_v;
    std::vector<geai::u32> cube_i;
    geai::gpu::build_cube_mesh(2.5f, 0.25f, 0.72f, 0.96f, cube_v, cube_i);
    CHECK(cube_v.size() == 24u);
    CHECK(cube_i.size() == 36u);

    std::vector<geai::gpu::MeshVertex3D> plane_v;
    std::vector<geai::u32> plane_i;
    geai::gpu::build_plane_mesh(12.0f, 12.0f, 0.35f, 0.38f, 0.42f, plane_v, plane_i);
    CHECK(plane_v.size() == 4u);
    CHECK(plane_i.size() == 6u);

    geai::gpu::KeyframeStrip strip;
    strip.init(kW, kH, 3u);

    std::vector<geai::u8> frame_rgb;
    const geai::gpu::Vec3 cam_positions[3] = {
        {-4.0f, 3.0f, -6.0f},
        {0.0f, 3.5f, -6.5f},
        {4.0f, 3.0f, -6.0f},
    };

    for (geai::u32 i = 0; i < 3u; ++i) {
        geai::gpu::Camera3D cam{};
        cam.pos = cam_positions[i];
        cam.target = {0.0f, 0.0f, 0.0f};
        cam.up = {0.0f, 1.0f, 0.0f};

        renderer.begin_frame(0.04f, 0.05f, 0.09f);
        renderer.draw_3d_mesh(cam,
                              plane_v.data(),
                              static_cast<geai::u32>(plane_v.size()),
                              plane_i.data(),
                              static_cast<geai::u32>(plane_i.size()));
        renderer.draw_3d_mesh(cam,
                              cube_v.data(),
                              static_cast<geai::u32>(cube_v.size()),
                              cube_i.data(),
                              static_cast<geai::u32>(cube_i.size()));
        CHECK(renderer.stats().triangles_3d == 14u);
        CHECK(renderer.readback_rgb24(frame_rgb));
        strip.push_frame(frame_rgb.data());
    }

    CHECK(strip.frame_count() == 3u);

    // Center pixel should be the lit blue-ish cube rather than the dark clear color
    const geai::u8* mid = frame_rgb.data() + (static_cast<geai::usize>(kH / 2u) * kW + kW / 2u) * 3u;
    CHECK(mid[2] > mid[0] + 40);

    const char* png_3d = "test_gpu_3d_cube.png";
    CHECK(renderer.save_png(png_3d));
    CHECK(file_exists_non_empty(png_3d));
    std::remove(png_3d);

    const char* png_strip = "test_gpu_keyframe_strip.png";
    CHECK(strip.save_png(png_strip));
    CHECK(file_exists_non_empty(png_strip));
    std::remove(png_strip);

    renderer.shutdown();
}

}  // namespace

int main() {
#if GEAI_PLATFORM_WINDOWS
    test_hlsl_validation();
    test_2d_lighting_and_hot_reload();
    test_3d_mesh_and_keyframe_strip();
#else
    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    std::string err;
    CHECK(!renderer.init(cfg, err));
    CHECK(!err.empty());
#endif
    return test::finish("test_gpu_renderer");
}
