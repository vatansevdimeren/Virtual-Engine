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
        {0.0f, 0.0f, 32.0f, 18.0f, 0.0f, 0.85f, 0.85f, 0.85f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.6f, 1.6f, 0.45f, 1.0f, 0.95f, 0.3f, 1.0f, 0.9f},
    };
    const geai::gpu::PointLight2D lights[] = {
        {-8.0f, 0.0f, 10.0f, 1.3f, 1.0f, 0.35f, 0.1f},
        {8.0f, 0.0f, 10.0f, 1.3f, 0.1f, 0.55f, 1.0f},
    };
    const geai::gpu::DebugBox2D debug_boxes[] = {
        {-9.0f, -1.0f, -7.0f, 1.0f, 1.0f, 0.8f, 0.2f},
        {7.0f, -1.0f, 9.0f, 1.0f, 0.2f, 0.9f, 1.0f},
    };

    renderer.begin_frame(0.02f, 0.03f, 0.05f);
    renderer.draw_2d_scene(cam, quads, 2u, lights, 2u, 0.08f, debug_boxes, 2u);
    renderer.end_frame();

    CHECK(renderer.stats().quads_drawn == 2u);
    CHECK(renderer.stats().lights_active == 2u);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    CHECK(rgb.size() == static_cast<geai::usize>(kW) * static_cast<geai::usize>(kH) * 3u);

    auto pixel_at = [&](geai::u32 x, geai::u32 y) -> const geai::u8* {
        return rgb.data() + (static_cast<geai::usize>(y) * kW + x) * 3u;
    };

    const geai::u8* left_lit = pixel_at(80u, 90u);
    const geai::u8* right_lit = pixel_at(240u, 90u);
    const geai::u8* dark_corner = pixel_at(8u, 8u);

    const int left_sum = left_lit[0] + left_lit[1] + left_lit[2];
    const int right_sum = right_lit[0] + right_lit[1] + right_lit[2];
    const int corner_sum = dark_corner[0] + dark_corner[1] + dark_corner[2];

    CHECK(left_sum > corner_sum + 100);
    CHECK(right_sum > corner_sum + 100);
    CHECK(left_lit[0] > left_lit[2]);
    CHECK(right_lit[2] > right_lit[0]);

    const char* png_2d = "test_gpu_2d_lit.png";
    CHECK(renderer.save_png(png_2d));
    CHECK(file_exists_non_empty(png_2d));
    std::remove(png_2d);

    // Hot-reload custom 2D shader (solid bright magenta HDR output)
    const std::string custom_ps = R"HLSL(
struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 world_pos : TEXCOORD0;
    float2 uv : TEXCOORD1;
    float4 color : COLOR0;
    float emissive : TEXCOORD2;
};
float4 main(PSIn input) : SV_TARGET {
    return float4(2.0f, 0.0f, 2.0f, 1.0f);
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
    CHECK(center[1] < 20u);
    CHECK(center[2] > 200u);

    renderer.reset_default_2d_shader();
    renderer.shutdown();
    CHECK(!renderer.is_initialized());
}

void test_hdr_bloom_halo() {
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

    const geai::gpu::Camera2D cam{0.0f, 0.0f, 32.0f, 18.0f};
    // Small 2x2 quad in center (occupies ~20x20 px: x in [150..170], y in [80..100])
    const geai::gpu::Quad2D emissive_quad[] = {
        {0.0f, 0.0f, 2.0f, 2.0f, 0.0f, 1.0f, 0.9f, 0.4f, 1.0f, 2.0f},
    };

    geai::gpu::PostProcessConfig pp_off{};
    pp_off.enable_bloom = false;
    renderer.set_post_process(pp_off);
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, emissive_quad, 1u, nullptr, 0u, 0.0f);
    std::vector<geai::u8> rgb_off;
    CHECK(renderer.readback_rgb24(rgb_off));

    geai::gpu::PostProcessConfig pp_on{};
    pp_on.enable_bloom = true;
    pp_on.bloom_threshold = 0.6f;
    pp_on.bloom_intensity = 1.0f;
    pp_on.exposure = 1.15f;
    renderer.set_post_process(pp_on);
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, emissive_quad, 1u, nullptr, 0u, 0.0f);
    std::vector<geai::u8> rgb_on;
    CHECK(renderer.readback_rgb24(rgb_on));

    // Pixel at (175, 90) is 5 pixels outside the right edge of the emissive quad.
    const geai::usize halo_idx = (static_cast<geai::usize>(90u) * kW + 175u) * 3u;
    const int off_sum = rgb_off[halo_idx + 0u] + rgb_off[halo_idx + 1u] + rgb_off[halo_idx + 2u];
    const int on_sum = rgb_on[halo_idx + 0u] + rgb_on[halo_idx + 1u] + rgb_on[halo_idx + 2u];
    CHECK(off_sum == 0);
    CHECK(on_sum > 30);

    renderer.shutdown();
}

void test_resize() {
    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = 160u;
    cfg.height = 90u;
    cfg.headless = true;

    std::string err;
    CHECK(renderer.init(cfg, err));
    if (!renderer.is_initialized()) {
        return;
    }

    CHECK(!renderer.resize(0u, 180u, err));
    CHECK(!err.empty());

    CHECK(renderer.resize(320u, 180u, err));
    CHECK(err.empty());
    CHECK(renderer.width() == 320u);
    CHECK(renderer.height() == 180u);

    const geai::gpu::Camera2D cam{0.0f, 0.0f, 32.0f, 18.0f};
    const geai::gpu::Quad2D quad{0.0f, 0.0f, 10.0f, 10.0f, 0.0f, 0.2f, 0.8f, 0.3f, 1.0f, 0.5f};
    renderer.begin_frame(0.01f, 0.02f, 0.04f);
    renderer.draw_2d_scene(cam, &quad, 1u, nullptr, 0u, 0.5f);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    CHECK(rgb.size() == 320u * 180u * 3u);

    const geai::usize mid = (90u * 320u + 160u) * 3u;
    CHECK(rgb[mid + 1u] > rgb[mid + 0u]);
    CHECK(rgb[mid + 1u] > rgb[mid + 2u]);

    renderer.shutdown();
}

void test_textured_quads_and_destroy() {
    constexpr geai::u32 kW = 160u;
    constexpr geai::u32 kH = 90u;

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

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = false;
    pp.vignette = 0.0f;
    renderer.set_post_process(pp);

    // 2x2 RGBA8 texture:
    // Top-left = Red,    Top-right = Green
    // Bot-left = Blue,   Bot-right = Yellow
    const geai::u8 pixels[16] = {
        255u, 0u,   0u,   255u,   0u,   255u, 0u,   255u,
        0u,   0u,   255u, 255u,   255u, 255u, 0u,   255u,
    };
    const geai::u32 tex_id = renderer.create_texture_rgba8(2u, 2u, pixels, true);
    CHECK(tex_id != 0u);

    const geai::gpu::Camera2D cam{0.0f, 0.0f, 10.0f, 10.0f};
    geai::gpu::Quad2D q{};
    q.x = 0.0f;
    q.y = 0.0f;
    q.w = 10.0f;
    q.h = 10.0f;
    q.r = 1.0f;
    q.g = 1.0f;
    q.b = 1.0f;
    q.a = 1.0f;
    q.emissive = 0.0f;
    q.texture_id = tex_id;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, &q, 1u, nullptr, 0u, 1.0f);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    auto at = [&](geai::u32 x, geai::u32 y) -> const geai::u8* {
        return rgb.data() + (static_cast<geai::usize>(y) * kW + x) * 3u;
    };
    const geai::u8* tl = at(20u, 15u);
    const geai::u8* tr = at(140u, 15u);
    const geai::u8* bl = at(20u, 75u);
    const geai::u8* br = at(140u, 75u);

    CHECK(tl[0] > 180u && tl[1] < 30u && tl[2] < 30u);   // Red
    CHECK(tr[1] > 180u && tr[0] < 30u && tr[2] < 30u);   // Green
    CHECK(bl[2] > 180u && bl[0] < 30u && bl[1] < 30u);   // Blue
    CHECK(br[0] > 180u && br[1] > 180u && br[2] < 30u);  // Yellow

    // Destroy texture; drawing with destroyed handle must safely fall back to white texture.
    renderer.destroy_texture(tex_id);
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, &q, 1u, nullptr, 0u, 1.0f);
    CHECK(renderer.readback_rgb24(rgb));
    const geai::u8* fallback_mid = at(kW / 2u, kH / 2u);
    CHECK(fallback_mid[0] > 180u && fallback_mid[1] > 180u && fallback_mid[2] > 180u);

    renderer.shutdown();
}

void test_hud_bitmap_text() {
    constexpr geai::u32 kW = 160u;
    constexpr geai::u32 kH = 90u;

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

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_text_screen(10.0f, 10.0f, 2.0f, 1.0f, 1.0f, 0.2f, 1.0f, "HI");

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));

    geai::u32 lit_in_box = 0u;
    for (geai::u32 y = 10u; y < 28u; ++y) {
        for (geai::u32 x = 10u; x < 34u; ++x) {
            const geai::usize idx = (static_cast<geai::usize>(y) * kW + x) * 3u;
            if (rgb[idx + 0u] > 200u && rgb[idx + 1u] > 200u) {
                ++lit_in_box;
            }
        }
    }
    CHECK(lit_in_box > 20u);

    // Far bottom-right pixel must remain untouched black.
    const geai::usize far_px = (static_cast<geai::usize>(kH - 2u) * kW + (kW - 2u)) * 3u;
    CHECK(rgb[far_px + 0u] == 0u && rgb[far_px + 1u] == 0u && rgb[far_px + 2u] == 0u);

    renderer.shutdown();
}

void test_custom_post_shader_hot_reload() {
    constexpr geai::u32 kW = 160u;
    constexpr geai::u32 kH = 90u;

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

    const std::string custom_post = R"HLSL(
cbuffer PostCB : register(b0) {
    float4 params0;
    float4 params1;
};
Texture2D g_scene_tex : register(t0);
Texture2D g_bloom_tex : register(t1);
SamplerState g_linear_clamp : register(s0);

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
};

float4 main(PSIn input) : SV_TARGET {
    float3 s = g_scene_tex.Sample(g_linear_clamp, input.uv).rgb;
    float3 b = g_bloom_tex.Sample(g_linear_clamp, input.uv).rgb;
    return float4(saturate(float3(0.1f, 0.9f, 0.8f) + (s + b) * 0.01f), 1.0f);
}
)HLSL";

    CHECK(renderer.compile_custom_post_shader(custom_post, err));
    CHECK(err.empty());

    // Broken ps_5_0 shader must fail without losing the working custom post shader.
    CHECK(!renderer.compile_custom_post_shader("float4 main() : SV_TARGET { return bad_sym; }", err));
    CHECK(!err.empty());

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    const geai::usize mid = (static_cast<geai::usize>(kH / 2u) * kW + (kW / 2u)) * 3u;
    CHECK(rgb[mid + 0u] < 50u);
    CHECK(rgb[mid + 1u] > 200u);
    CHECK(rgb[mid + 2u] > 180u);

    renderer.reset_default_post_shader();
    renderer.shutdown();
}

void test_obj_loader_and_3d_multilight() {
    const std::string obj_quad = R"OBJ(
# Simple front-facing quad facing -Z in LH coords
v -2.0 -2.0 0.0
v -2.0  2.0 0.0
v  2.0  2.0 0.0
v  2.0 -2.0 0.0
f 1 2 3 4
)OBJ";

    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<geai::u32> indices;
    std::string err;
    CHECK(geai::gpu::load_obj_mesh(obj_quad, 0.8f, 0.8f, 0.8f, verts, indices, err));
    CHECK(err.empty());
    CHECK(verts.size() == 6u);
    CHECK(indices.size() == 6u);
    // Auto-generated flat normal should point along -Z
    CHECK(verts[0].nz < -0.9f);

    // Invalid OBJ should fail cleanly
    CHECK(!geai::gpu::load_obj_mesh("v 1 2\nf 1 2 3", 1.0f, 1.0f, 1.0f, verts, indices, err));
    CHECK(!err.empty());

    constexpr geai::u32 kW = 160u;
    constexpr geai::u32 kH = 90u;
    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = kW;
    cfg.height = kH;
    cfg.headless = true;
    CHECK(renderer.init(cfg, err));
    if (!renderer.is_initialized()) {
        return;
    }

    CHECK(geai::gpu::load_obj_mesh(obj_quad, 0.9f, 0.9f, 0.9f, verts, indices, err));

    geai::gpu::Camera3D cam{};
    cam.pos = {0.0f, 0.0f, -5.0f};
    cam.target = {0.0f, 0.0f, 0.0f};
    cam.up = {0.0f, 1.0f, 0.0f};

    const geai::gpu::PointLight3D lights[1] = {
        {{0.0f, 0.0f, -2.0f}, 8.0f, 1.0f, 0.0f, 0.0f, 2.5f},
    };

    renderer.begin_frame(0.01f, 0.01f, 0.02f);
    renderer.draw_3d_mesh(cam,
                          verts.data(),
                          static_cast<geai::u32>(verts.size()),
                          indices.data(),
                          static_cast<geai::u32>(indices.size()),
                          {0.0f, 0.0f, 1.0f},
                          lights,
                          1u);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    const geai::usize mid = (static_cast<geai::usize>(kH / 2u) * kW + (kW / 2u)) * 3u;
    // Strong red point light must make R dominate B
    CHECK(rgb[mid + 0u] > rgb[mid + 2u] + 50);

    renderer.shutdown();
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
    test_hdr_bloom_halo();
    test_resize();
    test_textured_quads_and_destroy();
    test_hud_bitmap_text();
    test_custom_post_shader_hot_reload();
    test_obj_loader_and_3d_multilight();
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
