#include "test_support.hpp"

#include "geai/gpu_renderer.hpp"
#include "geai/sprite_atlas.hpp"
#include "../engine/src/render/font_atlas.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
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

void test_additive_blend_and_flip_uv() {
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

    const geai::gpu::Camera2D cam{0.0f, 0.0f, 10.0f, 10.0f};

    // Additive blend: red base quad + additive blue quad => magenta (both R and B high)
    geai::gpu::Quad2D quads[2]{};
    quads[0].w = 10.0f;
    quads[0].h = 10.0f;
    quads[0].r = 0.9f;
    quads[0].g = 0.0f;
    quads[0].b = 0.0f;
    quads[0].a = 1.0f;
    quads[0].blend = geai::gpu::BlendMode::Alpha;

    quads[1].w = 10.0f;
    quads[1].h = 10.0f;
    quads[1].r = 0.0f;
    quads[1].g = 0.0f;
    quads[1].b = 0.9f;
    quads[1].a = 1.0f;
    quads[1].blend = geai::gpu::BlendMode::Additive;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, quads, 2u, nullptr, 0u, 1.0f);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    const geai::usize mid = (static_cast<geai::usize>(kH / 2u) * kW + kW / 2u) * 3u;
    CHECK(rgb[mid + 0u] > 170u);
    CHECK(rgb[mid + 1u] < 30u);
    CHECK(rgb[mid + 2u] > 170u);

    // Flip UV test: 2x1 texture (left = Red, right = Green), draw with u0=1, u1=0
    const geai::u8 lr_pixels[8] = {
        255u, 0u, 0u, 255u,
        0u, 255u, 0u, 255u,
    };
    const geai::u32 tex_id = renderer.create_texture_rgba8(2u, 1u, lr_pixels, true);
    CHECK(tex_id != 0u);

    geai::gpu::Quad2D flipped{};
    flipped.w = 10.0f;
    flipped.h = 10.0f;
    flipped.texture_id = tex_id;
    flipped.u0 = 1.0f;
    flipped.v0 = 0.0f;
    flipped.u1 = 0.0f;
    flipped.v1 = 1.0f;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, &flipped, 1u, nullptr, 0u, 1.0f);
    CHECK(renderer.readback_rgb24(rgb));

    const geai::usize left_px = (static_cast<geai::usize>(kH / 2u) * kW + 20u) * 3u;
    const geai::usize right_px = (static_cast<geai::usize>(kH / 2u) * kW + 140u) * 3u;
    // Left side should now be Green, right side should now be Red
    CHECK(rgb[left_px + 1u] > 170u && rgb[left_px + 0u] < 30u);
    CHECK(rgb[right_px + 0u] > 170u && rgb[right_px + 1u] < 30u);

    renderer.destroy_texture(tex_id);
    renderer.shutdown();
}

void test_sprite_atlas_and_png_load() {
    geai::gpu::SpriteAtlasBuilder builder(4u, 4u);
    const char* red_rows[4] = {
        "RRRR",
        "RRRR",
        "RRRR",
        "RRRR",
    };
    const char* cyan_rows[4] = {
        "CCCC",
        "CCCC",
        "CCCC",
        "CCCC",
    };
    auto palette = [](char ch) -> geai::gpu::Rgba8 {
        if (ch == 'R') {
            return {255u, 0u, 0u, 255u};
        }
        if (ch == 'C') {
            return {0u, 240u, 255u, 255u};
        }
        return {0u, 0u, 0u, 0u};
    };

    const geai::u32 idx_red = builder.add_from_ascii(4u, 4u, red_rows, palette);
    const geai::u32 idx_cyan = builder.add_from_ascii(4u, 4u, cyan_rows, palette);
    CHECK(idx_red == 0u);
    CHECK(idx_cyan == 1u);
    CHECK(builder.sprite_count() == 2u);

    const geai::gpu::BuiltAtlas atlas = builder.build();
    CHECK(atlas.width == 8u);
    CHECK(atlas.height == 4u);
    CHECK(atlas.rgba.size() == 8u * 4u * 4u);
    CHECK(atlas.uvs.size() == 2u);
    CHECK(atlas.uvs[idx_red].u0 == 0.0f && atlas.uvs[idx_red].u1 == 0.5f);
    CHECK(atlas.uvs[idx_cyan].u0 == 0.5f && atlas.uvs[idx_cyan].u1 == 1.0f);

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

    const geai::u32 atlas_tex = renderer.create_texture_rgba8(atlas.width, atlas.height, atlas.rgba.data(), true);
    CHECK(atlas_tex != 0u);

    const geai::gpu::Camera2D cam{0.0f, 0.0f, 10.0f, 10.0f};
    geai::gpu::Quad2D q{};
    q.w = 10.0f;
    q.h = 10.0f;
    q.texture_id = atlas_tex;
    q.u0 = atlas.uvs[idx_cyan].u0;
    q.v0 = atlas.uvs[idx_cyan].v0;
    q.u1 = atlas.uvs[idx_cyan].u1;
    q.v1 = atlas.uvs[idx_cyan].v1;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, &q, 1u, nullptr, 0u, 1.0f);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    const geai::usize mid = (static_cast<geai::usize>(kH / 2u) * kW + kW / 2u) * 3u;
    CHECK(rgb[mid + 0u] < 80u && rgb[mid + 1u] > 180u && rgb[mid + 2u] > 180u);

    // Round-trip save_png -> create_texture_from_png_file
    const char* tmp_png = "test_gpu_atlas_roundtrip.png";
    CHECK(renderer.save_png(tmp_png));
    const geai::u32 loaded_tex = renderer.create_texture_from_png_file(tmp_png, true);
    CHECK(loaded_tex != 0u);
    std::remove(tmp_png);

    // Missing file must return 0 cleanly
    CHECK(renderer.create_texture_from_png_file("does_not_exist_geai_12345.png", true) == 0u);

    renderer.destroy_texture(loaded_tex);
    renderer.destroy_texture(atlas_tex);
    renderer.shutdown();
}

void test_2d_shadow_occlusion_and_ui_rect() {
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

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = false;
    pp.vignette = 0.0f;
    renderer.set_post_process(pp);

    const geai::gpu::Camera2D cam{0.0f, 0.0f, 32.0f, 18.0f};
    const geai::gpu::Quad2D floor_quad{0.0f, 0.0f, 32.0f, 18.0f, 0.0f, 0.9f, 0.9f, 0.9f, 1.0f, 0.0f};
    const geai::gpu::PointLight2D light{0.0f, 0.0f, 14.0f, 2.0f, 1.0f, 0.95f, 0.85f};
    // Occluder wall on the right of the light (x in [2, 3], y in [-3, 3])
    const geai::gpu::Occluder2D occ{2.0f, -3.0f, 3.0f, 3.0f};

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_scene(cam, &floor_quad, 1u, &light, 1u, 0.08f, nullptr, 0u, &occ, 1u);
    // Crisp post-tonemap UI bar at top-left (x in [8..68], y in [8..20])
    renderer.draw_ui_rect_screen(8.0f, 8.0f, 60.0f, 12.0f, 0.1f, 0.95f, 0.25f, 1.0f);
    renderer.end_frame();

    CHECK(renderer.stats().gpu_frame_ms >= 0.0f);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    auto at = [&](geai::u32 x, geai::u32 y) -> const geai::u8* {
        return rgb.data() + (static_cast<geai::usize>(y) * kW + x) * 3u;
    };

    // World x = -5 -> pixel x = 160 - 50 = 110 (unshadowed, dist = 5)
    // World x = +5 -> pixel x = 160 + 50 = 210 (shadowed behind occluder, dist = 5)
    const geai::u8* unshadowed = at(110u, 90u);
    const geai::u8* shadowed = at(210u, 90u);
    const int unshadowed_sum = unshadowed[0] + unshadowed[1] + unshadowed[2];
    const int shadowed_sum = shadowed[0] + shadowed[1] + shadowed[2];
    CHECK(unshadowed_sum > shadowed_sum + 120);

    // UI rect interior pixel at (30, 14) must be bright green
    const geai::u8* ui_px = at(30u, 14u);
    CHECK(ui_px[1] > 200u && ui_px[0] < 60u && ui_px[2] < 90u);

    renderer.shutdown();
}

void test_mat4_and_3d_pipeline_extensions() {
    // 1. Mat4 math checks
    const geai::gpu::Mat4 id = geai::gpu::Mat4::identity();
    CHECK(id.m[0] == 1.0f && id.m[5] == 1.0f && id.m[10] == 1.0f && id.m[15] == 1.0f);

    const geai::gpu::Mat4 tr = geai::gpu::Mat4::translation(3.0f, -2.0f, 5.0f);
    CHECK(tr.m[12] == 3.0f && tr.m[13] == -2.0f && tr.m[14] == 5.0f);

    const geai::gpu::Mat4 sc = geai::gpu::Mat4::scale(2.0f, 3.0f, 4.0f);
    const geai::gpu::Mat4 srt = geai::gpu::Mat4::multiply(sc, tr);
    CHECK(srt.m[0] == 2.0f && srt.m[5] == 3.0f && srt.m[10] == 4.0f);
    CHECK(srt.m[12] == 3.0f && srt.m[13] == -2.0f && srt.m[14] == 5.0f);

    const geai::gpu::Mat4 rx = geai::gpu::Mat4::rotation_x(0.0f);
    const geai::gpu::Mat4 ry = geai::gpu::Mat4::rotation_y(0.0f);
    const geai::gpu::Mat4 rz = geai::gpu::Mat4::rotation_z(0.0f);
    CHECK(std::fabs(rx.m[5] - 1.0f) < 1e-5f);
    CHECK(std::fabs(ry.m[0] - 1.0f) < 1e-5f);
    CHECK(std::fabs(rz.m[0] - 1.0f) < 1e-5f);

    // 2. Sphere & cylinder builders
    std::vector<geai::gpu::MeshVertex3D> sphere_v;
    std::vector<geai::u32> sphere_i;
    geai::gpu::build_sphere_mesh(1.5f, 8u, 12u, 0.9f, 0.3f, 0.2f, sphere_v, sphere_i);
    CHECK(sphere_v.size() == 9u * 13u);
    CHECK(sphere_i.size() == 8u * 12u * 6u);

    std::vector<geai::gpu::MeshVertex3D> cyl_v;
    std::vector<geai::u32> cyl_i;
    geai::gpu::build_cylinder_mesh(1.0f, 2.5f, 12u, 0.2f, 0.8f, 0.9f, cyl_v, cyl_i);
    CHECK(!cyl_v.empty());
    CHECK(!cyl_i.empty());

    // 3. OBJ loader with vt UVs
    const std::string obj_uv = R"OBJ(
v -2.0 -2.0 0.0
v -2.0  2.0 0.0
v  2.0  2.0 0.0
v  2.0 -2.0 0.0
vt 0.0 1.0
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
f 1/1 2/2 3/3 4/4
)OBJ";
    std::vector<geai::gpu::MeshVertex3D> uv_v;
    std::vector<geai::u32> uv_i;
    std::string err;
    CHECK(geai::gpu::load_obj_mesh(obj_uv, 1.0f, 1.0f, 1.0f, uv_v, uv_i, err));
    CHECK(uv_v.size() == 6u);
    // V is flipped for DirectX top-left UV origin (v_dx = 1.0 - v_obj); (0,1,2) winding preserved.
    CHECK(std::fabs(uv_v[0].u - 0.0f) < 1e-5f && std::fabs(uv_v[0].v - 0.0f) < 1e-5f);
    CHECK(std::fabs(uv_v[2].u - 1.0f) < 1e-5f && std::fabs(uv_v[2].v - 1.0f) < 1e-5f);

    // 4. GPU render: model_matrix + texture + Fog3D + draw_3d_debug_box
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

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = false;
    pp.vignette = 0.0f;
    renderer.set_post_process(pp);

    // Solid yellow 2x2 texture
    const geai::u8 yellow_px[16] = {
        255u, 240u, 20u, 255u,  255u, 240u, 20u, 255u,
        255u, 240u, 20u, 255u,  255u, 240u, 20u, 255u,
    };
    const geai::u32 yellow_tex = renderer.create_texture_rgba8(2u, 2u, yellow_px, true);
    CHECK(yellow_tex != 0u);

    geai::gpu::Camera3D cam{};
    cam.pos = {0.0f, 0.0f, -10.0f};
    cam.target = {0.0f, 0.0f, 0.0f};
    cam.up = {0.0f, 1.0f, 0.0f};

    // Draw textured sphere translated to z = +10 (distance 20 from camera) with fog OFF
    const geai::gpu::Mat4 far_model = geai::gpu::Mat4::multiply(
        geai::gpu::Mat4::scale(3.0f, 3.0f, 3.0f),
        geai::gpu::Mat4::translation(0.0f, 0.0f, 10.0f));

    geai::gpu::Fog3D fog_off{};
    fog_off.enabled = false;
    renderer.set_fog_3d(fog_off);

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_mesh(cam,
                          sphere_v.data(),
                          static_cast<geai::u32>(sphere_v.size()),
                          sphere_i.data(),
                          static_cast<geai::u32>(sphere_i.size()),
                          {0.0f, 0.2f, -1.0f},
                          nullptr,
                          0u,
                          &far_model,
                          yellow_tex);
    std::vector<geai::u8> rgb_no_fog;
    CHECK(renderer.readback_rgb24(rgb_no_fog));

    // Same draw with strong blue fog enabled (start=5, end=15 -> 100% fogged at dist=17..20)
    geai::gpu::Fog3D fog_on{};
    fog_on.enabled = true;
    fog_on.start = 5.0f;
    fog_on.end = 15.0f;
    fog_on.r = 0.05f;
    fog_on.g = 0.15f;
    fog_on.b = 0.95f;
    renderer.set_fog_3d(fog_on);

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_mesh(cam,
                          sphere_v.data(),
                          static_cast<geai::u32>(sphere_v.size()),
                          sphere_i.data(),
                          static_cast<geai::u32>(sphere_i.size()),
                          {0.0f, 0.2f, -1.0f},
                          nullptr,
                          0u,
                          &far_model,
                          yellow_tex);
    std::vector<geai::u8> rgb_fog;
    CHECK(renderer.readback_rgb24(rgb_fog));

    const geai::usize mid = (static_cast<geai::usize>(kH / 2u) * kW + kW / 2u) * 3u;
    // Without fog: red-tinted sphere * yellow texture -> R dominates B
    CHECK(rgb_no_fog[mid + 0u] > rgb_no_fog[mid + 2u] + 50);
    // With blue fog: B dominates R
    CHECK(rgb_fog[mid + 2u] > rgb_fog[mid + 0u] + 50);

    // 5. draw_3d_debug_box + cylinder render check
    renderer.set_fog_3d(fog_off);
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_debug_box(cam, {-2.0f, -2.0f, -2.0f}, {2.0f, 2.0f, 2.0f}, 0.0f, 1.0f, 0.1f);
    std::vector<geai::u8> rgb_box;
    CHECK(renderer.readback_rgb24(rgb_box));

    geai::u32 green_pixels = 0u;
    for (geai::usize i = 0u; i + 2u < rgb_box.size(); i += 3u) {
        if (rgb_box[i + 1u] > 150u && rgb_box[i + 0u] < 40u) {
            ++green_pixels;
        }
    }
    CHECK(green_pixels > 40u);

    // Cylinder draw check
    const geai::gpu::Mat4 cyl_model = geai::gpu::Mat4::rotation_y(0.5f);
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_mesh(cam,
                          cyl_v.data(),
                          static_cast<geai::u32>(cyl_v.size()),
                          cyl_i.data(),
                          static_cast<geai::u32>(cyl_i.size()),
                          {0.0f, 0.4f, -1.0f},
                          nullptr,
                          0u,
                          &cyl_model,
                          0u);
    std::vector<geai::u8> rgb_cyl;
    CHECK(renderer.readback_rgb24(rgb_cyl));
    CHECK(rgb_cyl[mid + 2u] > 80u);

    renderer.destroy_texture(yellow_tex);
    renderer.shutdown();
}

void test_3d_v3_shadows_skybox_pbr_instancing_billboards() {
    constexpr geai::u32 kW = 256u;
    constexpr geai::u32 kH = 144u;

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

    geai::gpu::Skybox3D sky{};
    sky.enabled = true;
    sky.zenith_r = 0.1f; sky.zenith_g = 0.35f; sky.zenith_b = 0.85f;
    sky.horizon_r = 0.5f; sky.horizon_g = 0.7f; sky.horizon_b = 0.95f;
    sky.sun_dir = {0.0f, 1.0f, -0.35f};
    renderer.set_skybox_3d(sky);

    std::vector<geai::gpu::MeshVertex3D> plane_v, cube_v;
    std::vector<geai::u32> plane_i, cube_i;
    geai::gpu::build_plane_mesh(24.0f, 24.0f, 0.85f, 0.85f, 0.85f, plane_v, plane_i);
    geai::gpu::build_cube_mesh(2.0f, 0.9f, 0.3f, 0.2f, cube_v, cube_i);

    geai::gpu::Camera3D cam{};
    cam.pos = {0.0f, 6.0f, -10.0f};
    cam.target = {0.0f, 0.5f, 0.0f};
    cam.fov_deg = 55.0f;

    geai::gpu::MeshInstance3D insts[3]{};
    insts[0].model = geai::gpu::Mat4::translation(-4.0f, 1.0f, 0.0f);
    insts[1].model = geai::gpu::Mat4::translation(0.0f, 1.0f, 0.0f);
    insts[2].model = geai::gpu::Mat4::translation(4.0f, 1.0f, 0.0f);

    geai::gpu::Material3D mat{};
    mat.roughness = 0.3f;
    mat.metallic = 0.6f;

    geai::gpu::Billboard3D bb{};
    bb.pos = {0.0f, 3.0f, 0.0f};
    bb.size = 1.5f;
    bb.r = 0.2f; bb.g = 1.0f; bb.b = 0.9f; bb.a = 1.0f;
    bb.emissive = 1.5f;
    bb.blend = geai::gpu::BlendMode::Additive;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);

    geai::gpu::ShadowConfig3D scfg{};
    scfg.enabled = true;
    scfg.light_dir = sky.sun_dir;
    scfg.focus_pos = {0.0f, 0.0f, 0.0f};
    renderer.begin_shadow_pass(scfg);
    renderer.draw_shadow_caster_instanced(
        cube_v.data(), static_cast<geai::u32>(cube_v.size()),
        cube_i.data(), static_cast<geai::u32>(cube_i.size()),
        insts, 3u);
    renderer.end_shadow_pass();

    renderer.draw_skybox_3d(cam);
    renderer.draw_3d_mesh_pbr(cam, plane_v.data(), static_cast<geai::u32>(plane_v.size()),
                              plane_i.data(), static_cast<geai::u32>(plane_i.size()),
                              mat, sky.sun_dir);
    renderer.draw_3d_mesh_instanced(cam, cube_v.data(), static_cast<geai::u32>(cube_v.size()),
                                    cube_i.data(), static_cast<geai::u32>(cube_i.size()),
                                    insts, 3u, mat, sky.sun_dir);
    renderer.draw_3d_billboards(cam, &bb, 1u);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    CHECK(renderer.stats().triangles_3d > 30u);
    // Top-center sky pixel must be bright sky blue (skybox active)
    const geai::usize sky_px = (4u * kW + kW / 2u) * 3u;
    CHECK(rgb[sky_px + 2u] > 100u && rgb[sky_px + 2u] > rgb[sky_px + 0u]);

    // AAA v5.0: Hardware GPU Skeletal Skinning + Depth SSAO + Cinematic Color Grading
    std::vector<geai::gpu::SkinnedVertex3D> sk_verts(cube_v.size());
    for (geai::usize i = 0u; i < cube_v.size(); ++i) {
        sk_verts[i].px = cube_v[i].px; sk_verts[i].py = cube_v[i].py; sk_verts[i].pz = cube_v[i].pz;
        sk_verts[i].nx = cube_v[i].nx; sk_verts[i].ny = cube_v[i].ny; sk_verts[i].nz = cube_v[i].nz;
        sk_verts[i].r = 0.2f; sk_verts[i].g = 0.9f; sk_verts[i].b = 0.4f; sk_verts[i].a = 1.0f;
        sk_verts[i].u = cube_v[i].u; sk_verts[i].v = cube_v[i].v;
        sk_verts[i].bone_idx[0] = 0u;
        sk_verts[i].bone_weight[0] = 1.0f;
    }
    geai::gpu::Mat4 bones[2] = {geai::gpu::Mat4::rotation_y(0.45f), geai::gpu::Mat4::identity()};
    pp.ssao_strength = 0.45f;
    pp.saturation = 1.12f;
    pp.contrast = 1.08f;
    pp.temperature = 0.15f;
    pp.chromatic_aberration = 0.25f;
    pp.film_grain = 0.15f;
    renderer.set_post_process(pp);

    renderer.begin_frame(0.02f, 0.03f, 0.05f);
    renderer.draw_3d_mesh_skinned(
        cam, sk_verts.data(), static_cast<geai::u32>(sk_verts.size()),
        cube_i.data(), static_cast<geai::u32>(cube_i.size()),
        bones, 2u, mat, sky.sun_dir);
    std::vector<geai::u8> rgb_skin;
    CHECK(renderer.readback_rgb24(rgb_skin));
    CHECK(renderer.stats().triangles_3d == cube_i.size() / 3u);

    // Phase B AAA: 3D Decals + Animated Gerstner Water + 32 Dynamic 3D Point Lights
    geai::gpu::PointLight3D many_lights[32]{};
    for (geai::u32 li = 0u; li < 32u; ++li) {
        many_lights[li].pos = {-8.0f + static_cast<geai::f32>(li) * 0.5f, 2.0f, 0.0f};
        many_lights[li].radius = 6.0f;
        many_lights[li].r = 0.2f; many_lights[li].g = 0.7f; many_lights[li].b = 1.0f;
        many_lights[li].intensity = 0.5f;
    }
    geai::gpu::Decal3D decal{};
    decal.pos = {0.0f, 0.0f, 0.0f};
    decal.width = 3.0f; decal.depth = 3.0f;
    geai::gpu::WaterPlane3D water{};
    water.center = {0.0f, -0.5f, 0.0f};
    water.width = 30.0f; water.depth = 30.0f;
    water.time_sec = 1.25f;

    renderer.begin_frame(0.01f, 0.02f, 0.04f);
    renderer.draw_3d_mesh_pbr(cam, plane_v.data(), static_cast<geai::u32>(plane_v.size()),
                              plane_i.data(), static_cast<geai::u32>(plane_i.size()),
                              mat, sky.sun_dir, many_lights, 32u);
    CHECK(renderer.stats().lights_active == 32u);
    renderer.draw_3d_decals(cam, &decal, 1u);
    renderer.draw_3d_water(cam, water, sky.sun_dir);
    std::vector<geai::u8> rgb_water;
    CHECK(renderer.readback_rgb24(rgb_water));
    CHECK(renderer.stats().triangles_3d > 1000u);

    renderer.shutdown();
}

void test_regressions_topdown_multidecal_resize_and_png_memory() {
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
    pp.ssao_strength = 0.0f;
    renderer.set_post_process(pp);

    // 1. Multi-texture decals viewed from a strict top-down look-at camera (view dir = (0, -1, 0), up = (0, 1, 0))
    const geai::u8 red_px[4] = {255u, 20u, 20u, 255u};
    const geai::u8 blue_px[4] = {20u, 20u, 255u, 255u};
    const geai::u32 red_tex = renderer.create_texture_rgba8(1u, 1u, red_px, true);
    const geai::u32 blue_tex = renderer.create_texture_rgba8(1u, 1u, blue_px, true);
    CHECK(red_tex != 0u);
    CHECK(blue_tex != 0u);

    geai::gpu::Camera3D top_cam{};
    top_cam.pos = {0.0f, 8.0f, 0.0f};
    top_cam.target = {0.0f, 0.0f, 0.0f};
    top_cam.up = {0.0f, 1.0f, 0.0f};
    top_cam.fov_deg = 60.0f;

    std::vector<geai::gpu::MeshVertex3D> floor_v;
    std::vector<geai::u32> floor_i;
    geai::gpu::build_plane_mesh(20.0f, 20.0f, 0.25f, 0.25f, 0.25f, floor_v, floor_i);
    geai::gpu::Material3D floor_mat{};
    floor_mat.roughness = 0.9f;

    geai::gpu::Decal3D decals[2]{};
    decals[0].pos = {-2.2f, 0.0f, 0.0f};
    decals[0].width = 3.0f;
    decals[0].depth = 3.0f;
    decals[0].r = 1.0f; decals[0].g = 1.0f; decals[0].b = 1.0f; decals[0].a = 1.0f;
    decals[0].texture_id = red_tex;
    decals[1].pos = {2.2f, 0.0f, 0.0f};
    decals[1].width = 3.0f;
    decals[1].depth = 3.0f;
    decals[1].r = 1.0f; decals[1].g = 1.0f; decals[1].b = 1.0f; decals[1].a = 1.0f;
    decals[1].texture_id = blue_tex;

    geai::gpu::Billboard3D bb{};
    bb.pos = {0.0f, 0.5f, 0.0f};
    bb.size = 0.4f;
    bb.r = 0.2f; bb.g = 1.0f; bb.b = 0.2f; bb.a = 1.0f;

    geai::gpu::Skybox3D sky{};
    sky.enabled = true;
    renderer.set_skybox_3d(sky);

    renderer.begin_frame(0.02f, 0.02f, 0.03f);
    renderer.draw_skybox_3d(top_cam);
    renderer.draw_3d_mesh_pbr(top_cam,
                              floor_v.data(), static_cast<geai::u32>(floor_v.size()),
                              floor_i.data(), static_cast<geai::u32>(floor_i.size()),
                              floor_mat, {0.0f, 1.0f, 0.0f});
    renderer.draw_3d_decals(top_cam, decals, 2u);
    renderer.draw_3d_billboards(top_cam, &bb, 1u);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    CHECK(rgb.size() == static_cast<geai::usize>(kW) * static_cast<geai::usize>(kH) * 3u);

    // Left half should have red-dominant decal pixels; right half should have blue-dominant decal pixels
    geai::u32 red_hits = 0u;
    geai::u32 blue_hits = 0u;
    for (geai::u32 y = 20u; y < kH - 20u; ++y) {
        for (geai::u32 x = 10u; x < kW / 2u - 10u; ++x) {
            const geai::usize idx = (static_cast<geai::usize>(y) * kW + x) * 3u;
            if (rgb[idx + 0u] > rgb[idx + 2u] + 60) {
                ++red_hits;
            }
        }
        for (geai::u32 x = kW / 2u + 10u; x < kW - 10u; ++x) {
            const geai::usize idx = (static_cast<geai::usize>(y) * kW + x) * 3u;
            if (rgb[idx + 2u] > rgb[idx + 0u] + 60) {
                ++blue_hits;
            }
        }
    }
    CHECK(red_hits > 50u);
    CHECK(blue_hits > 50u);

    // 2. create_texture_from_png_memory: invalid inputs return 0, valid PNG bytes succeed
    CHECK(renderer.create_texture_from_png_memory(nullptr, 0u) == 0u);
    const geai::u8 junk[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    CHECK(renderer.create_texture_from_png_memory(junk, sizeof(junk)) == 0u);

    const char* tmp_png = "test_gpu_mem_png.png";
    CHECK(renderer.save_png(tmp_png));
    FILE* f = nullptr;
#if defined(_MSC_VER)
    CHECK(fopen_s(&f, tmp_png, "rb") == 0 && f != nullptr);
#else
    f = std::fopen(tmp_png, "rb");
    CHECK(f != nullptr);
#endif
    if (f != nullptr) {
        std::fseek(f, 0, SEEK_END);
        const long fsz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        CHECK(fsz > 0);
        std::vector<geai::u8> png_bytes(static_cast<geai::usize>(fsz));
        CHECK(std::fread(png_bytes.data(), 1u, png_bytes.size(), f) == png_bytes.size());
        std::fclose(f);
        const geai::u32 mem_tex = renderer.create_texture_from_png_memory(png_bytes.data(), png_bytes.size(), false);
        CHECK(mem_tex != 0u);
        renderer.destroy_texture(mem_tex);
    }
    std::remove(tmp_png);

    // 3. resize() followed immediately by readback_rgb24() without begin_frame()
    CHECK(renderer.resize(200u, 100u, err));
    CHECK(err.empty());
    std::vector<geai::u8> resized_rgb;
    CHECK(renderer.readback_rgb24(resized_rgb));
    CHECK(resized_rgb.size() == 200u * 100u * 3u);

    renderer.destroy_texture(red_tex);
    renderer.destroy_texture(blue_tex);
    renderer.shutdown();
}

void test_v6_skinned_shadows_emissive_decals_and_billboards() {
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
    pp.ssao_strength = 0.0f;
    renderer.set_post_process(pp);

    std::vector<geai::gpu::MeshVertex3D> floor_v, cube_v;
    std::vector<geai::u32> floor_i, cube_i;
    geai::gpu::build_plane_mesh(20.0f, 20.0f, 0.9f, 0.9f, 0.9f, floor_v, floor_i);
    geai::gpu::build_cube_mesh(2.5f, 0.2f, 0.2f, 0.2f, cube_v, cube_i);

    std::vector<geai::gpu::SkinnedVertex3D> sk_cube(cube_v.size());
    for (geai::usize i = 0u; i < cube_v.size(); ++i) {
        sk_cube[i].px = cube_v[i].px;
        sk_cube[i].py = cube_v[i].py;
        sk_cube[i].pz = cube_v[i].pz;
        sk_cube[i].nx = cube_v[i].nx;
        sk_cube[i].ny = cube_v[i].ny;
        sk_cube[i].nz = cube_v[i].nz;
        sk_cube[i].r = 0.2f;
        sk_cube[i].g = 0.2f;
        sk_cube[i].b = 0.2f;
        sk_cube[i].a = 1.0f;
        sk_cube[i].u = cube_v[i].u;
        sk_cube[i].v = cube_v[i].v;
        sk_cube[i].bone_idx[0] = 0u;
        sk_cube[i].bone_weight[0] = 1.0f;
    }

    geai::gpu::Camera3D cam{};
    cam.pos = {0.0f, 9.0f, -0.01f};
    cam.target = {0.0f, 0.0f, 0.0f};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fov_deg = 55.0f;

    geai::gpu::Material3D floor_mat{};
    floor_mat.roughness = 0.9f;
    floor_mat.metallic = 0.0f;

    // 1. Skinned mesh shadow casting (bone 0 translates caster over origin at y=4)
    const geai::gpu::Mat4 shadow_bones[1] = {geai::gpu::Mat4::translation(0.0f, 4.0f, 0.0f)};
    geai::gpu::ShadowConfig3D scfg{};
    scfg.enabled = true;
    scfg.light_dir = {0.0f, 1.0f, 0.0f};
    scfg.focus_pos = {0.0f, 0.0f, 0.0f};
    scfg.ortho_half_size = 12.0f;
    scfg.strength = 0.85f;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.begin_shadow_pass(scfg);
    renderer.draw_shadow_caster_skinned(
        sk_cube.data(),
        static_cast<geai::u32>(sk_cube.size()),
        cube_i.data(),
        static_cast<geai::u32>(cube_i.size()),
        shadow_bones,
        1u);
    renderer.end_shadow_pass();
    renderer.draw_3d_mesh_pbr(
        cam,
        floor_v.data(),
        static_cast<geai::u32>(floor_v.size()),
        floor_i.data(),
        static_cast<geai::u32>(floor_i.size()),
        floor_mat,
        scfg.light_dir);
    std::vector<geai::u8> rgb_shadow;
    CHECK(renderer.readback_rgb24(rgb_shadow));
    const geai::usize center_px = (static_cast<geai::usize>(kH / 2u) * kW + kW / 2u) * 3u;
    const geai::usize lit_px = (static_cast<geai::usize>(kH / 2u) * kW + 15u) * 3u;
    const int center_luma = rgb_shadow[center_px + 0u] + rgb_shadow[center_px + 1u] + rgb_shadow[center_px + 2u];
    const int lit_luma = rgb_shadow[lit_px + 0u] + rgb_shadow[lit_px + 1u] + rgb_shadow[lit_px + 2u];
    CHECK(lit_luma > center_luma + 100);

    // 2. PBR emissive_tex_id glows bright green on dark albedo mesh
    const geai::u8 green_em_px[16] = {
        0u, 255u, 0u, 255u,  0u, 255u, 0u, 255u,
        0u, 255u, 0u, 255u,  0u, 255u, 0u, 255u,
    };
    const geai::u32 em_tex = renderer.create_texture_rgba8(2u, 2u, green_em_px, false);
    CHECK(em_tex != 0u);

    geai::gpu::Material3D em_mat{};
    em_mat.roughness = 0.8f;
    em_mat.metallic = 0.0f;
    em_mat.emissive = 1.5f;
    em_mat.emissive_tex_id = em_tex;

    geai::gpu::Camera3D front_cam{};
    front_cam.pos = {0.0f, 0.0f, -5.0f};
    front_cam.target = {0.0f, 0.0f, 0.0f};
    front_cam.up = {0.0f, 1.0f, 0.0f};

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_mesh_pbr(
        front_cam,
        cube_v.data(),
        static_cast<geai::u32>(cube_v.size()),
        cube_i.data(),
        static_cast<geai::u32>(cube_i.size()),
        em_mat,
        {0.0f, 1.0f, 0.0f});
    std::vector<geai::u8> rgb_em;
    CHECK(renderer.readback_rgb24(rgb_em));
    CHECK(rgb_em[center_px + 1u] > 180u);
    CHECK(rgb_em[center_px + 1u] > rgb_em[center_px + 0u] + 100);
    CHECK(rgb_em[center_px + 1u] > rgb_em[center_px + 2u] + 100);

    // 3. draw_3d_decals with point lights forwarded
    geai::gpu::Decal3D decal{};
    decal.pos = {0.0f, 0.0f, 0.0f};
    decal.width = 6.0f;
    decal.depth = 6.0f;
    decal.r = 0.9f;
    decal.g = 0.9f;
    decal.b = 0.9f;
    decal.a = 1.0f;

    const geai::gpu::PointLight3D red_light = {{0.0f, 1.5f, 0.0f}, 10.0f, 1.0f, 0.0f, 0.0f, 3.0f};
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_decals(cam, &decal, 1u, {0.0f, -1.0f, 0.0f}, nullptr, 0u);
    std::vector<geai::u8> rgb_decal_unlit;
    CHECK(renderer.readback_rgb24(rgb_decal_unlit));

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_decals(cam, &decal, 1u, {0.0f, -1.0f, 0.0f}, &red_light, 1u);
    std::vector<geai::u8> rgb_decal;
    CHECK(renderer.readback_rgb24(rgb_decal));
    CHECK(rgb_decal[center_px + 0u] > rgb_decal[center_px + 2u] + 50);
    CHECK(rgb_decal[center_px + 0u] > rgb_decal_unlit[center_px + 0u] + 40);

    // 4. Alpha billboard depth sorting (near red submitted before far blue -> near red must win)
    //    and textured billboard preserves corners without radial mask clipping
    const geai::u8 white_px[16] = {
        255u, 255u, 255u, 255u,  255u, 255u, 255u, 255u,
        255u, 255u, 255u, 255u,  255u, 255u, 255u, 255u,
    };
    const geai::u32 white_tex = renderer.create_texture_rgba8(2u, 2u, white_px, true);
    CHECK(white_tex != 0u);

    geai::gpu::Billboard3D bbs[2]{};
    // Near red billboard (z = -1, dist = 4) submitted FIRST
    bbs[0].pos = {0.0f, 0.0f, -1.0f};
    bbs[0].size = 3.0f;
    bbs[0].r = 1.0f; bbs[0].g = 0.0f; bbs[0].b = 0.0f; bbs[0].a = 1.0f;
    bbs[0].texture_id = white_tex;
    bbs[0].blend = geai::gpu::BlendMode::Alpha;
    // Far blue billboard (z = +1, dist = 6) submitted SECOND
    bbs[1].pos = {0.0f, 0.0f, 1.0f};
    bbs[1].size = 4.0f;
    bbs[1].r = 0.0f; bbs[1].g = 0.0f; bbs[1].b = 1.0f; bbs[1].a = 1.0f;
    bbs[1].texture_id = white_tex;
    bbs[1].blend = geai::gpu::BlendMode::Alpha;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_billboards(front_cam, bbs, 2u);
    std::vector<geai::u8> rgb_bb;
    CHECK(renderer.readback_rgb24(rgb_bb));
    // Center must be red (near billboard drawn last over far blue billboard)
    CHECK(rgb_bb[center_px + 0u] > 180u && rgb_bb[center_px + 2u] < 40u);

    renderer.destroy_texture(white_tex);
    renderer.destroy_texture(em_tex);
    renderer.shutdown();
}

void test_obj_scene_and_mtl_loader() {
    const std::string mtl_text = R"MTL(
# Material library for Phase 3B test
newmtl RedMetal
Kd 0.9 0.1 0.1
Ks 0.8 0.8 0.8
Ns 200.0
Pm 0.9
map_Kd textures/red_metal.png
map_Bump textures/red_metal_bump.png

newmtl BlueMatte
Kd 0.1 0.2 0.85
Ks 0.05 0.05 0.05
Ns 5.0
Pm 0.0
bump textures/blue_matte_bump.png
)MTL";

    const std::string obj_text = R"OBJ(
mtllib props.mtl
v -1.0 -1.0 0.0
v -1.0  1.0 0.0
v  1.0  1.0 0.0
v  1.0 -1.0 0.0
v  2.0 -1.0 0.0
v  3.0  1.0 0.0
v  4.0 -1.0 0.0
vt 0.0 0.0
vt 1.0 1.0
vn 0.0 0.0 -1.0
o MetalPlate
usemtl RedMetal
f 1/1/1 2/2/1 3/2/1 4/1/1
g MatteFin
usemtl BlueMatte
f 5/1/1 6/2/1 7/1/1
)OBJ";

    geai::gpu::ObjScene scene;
    std::string err;
    CHECK(geai::gpu::load_obj_scene(obj_text, mtl_text, scene, err));
    CHECK(err.empty());
    CHECK(scene.mtllib == "props.mtl");
    CHECK(scene.materials.size() == 2u);
    CHECK(scene.submeshes.size() == 2u);

    // Material properties
    CHECK(scene.materials[0].name == "RedMetal");
    CHECK(std::fabs(scene.materials[0].metallic - 0.9f) < 1e-4f);
    CHECK(scene.materials[0].map_kd == "textures/red_metal.png");
    CHECK(scene.materials[0].map_bump == "textures/red_metal_bump.png");
    CHECK(scene.materials[1].name == "BlueMatte");
    CHECK(std::fabs(scene.materials[1].metallic - 0.0f) < 1e-4f);
    CHECK(scene.materials[0].roughness < scene.materials[1].roughness);
    CHECK(scene.materials[1].map_bump == "textures/blue_matte_bump.png");

    // Submesh ranges (quad -> 6 indices, triangle -> 3 indices)
    CHECK(scene.submeshes[0].name == "MetalPlate");
    CHECK(scene.submeshes[0].material_name == "RedMetal");
    CHECK(scene.submeshes[0].first_index == 0u);
    CHECK(scene.submeshes[0].index_count == 6u);

    CHECK(scene.submeshes[1].name == "MatteFin");
    CHECK(scene.submeshes[1].material_name == "BlueMatte");
    CHECK(scene.submeshes[1].first_index == 6u);
    CHECK(scene.submeshes[1].index_count == 3u);
    CHECK(scene.indices.size() == 9u);

    // Distinct vertex colors per submesh
    const geai::gpu::MeshVertex3D& v_red = scene.verts[scene.indices[scene.submeshes[0].first_index]];
    const geai::gpu::MeshVertex3D& v_blue = scene.verts[scene.indices[scene.submeshes[1].first_index]];
    CHECK(v_red.r > 0.8f && v_red.b < 0.2f);
    CHECK(v_blue.b > 0.8f && v_blue.r < 0.2f);
    CHECK(std::fabs(v_red.r - v_blue.r) > 0.5f);
    CHECK(std::fabs(v_red.b - v_blue.b) > 0.5f);

    // Missing material defaults to white
    geai::gpu::ObjScene no_mtl_scene;
    CHECK(geai::gpu::load_obj_scene(obj_text, "", no_mtl_scene, err));
    CHECK(no_mtl_scene.materials.empty());
    CHECK(no_mtl_scene.submeshes.size() == 2u);
    CHECK(std::fabs(no_mtl_scene.verts[0].r - 1.0f) < 1e-5f);
    CHECK(std::fabs(no_mtl_scene.verts[0].g - 1.0f) < 1e-5f);
    CHECK(std::fabs(no_mtl_scene.verts[0].b - 1.0f) < 1e-5f);
}

#if GEAI_PLATFORM_WINDOWS
void test_phase4_aaa_rendering_completeness() {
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
    pp.ssao_strength = 0.0f;
    renderer.set_post_process(pp);

    auto pixel_at = [&](const std::vector<geai::u8>& rgb, geai::u32 x, geai::u32 y) -> const geai::u8* {
        return rgb.data() + (static_cast<geai::usize>(y) * kW + x) * 3u;
    };

    geai::gpu::Camera3D cam{};
    cam.pos = {0.0f, 0.0f, -4.0f};
    cam.target = {0.0f, 0.0f, 0.0f};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fov_deg = 60.0f;

    // Front-facing quad in XY plane at z = 0 (CW facing -Z camera in LH)
    const geai::gpu::MeshVertex3D front_quad[4] = {
        {-2.0f, -2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 1.0f, 1.0f, 1.0f,  0.0f, 1.0f},
        {-2.0f,  2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 1.0f, 1.0f, 1.0f,  0.0f, 0.0f},
        { 2.0f,  2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 0.0f},
        { 2.0f, -2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f},
    };
    const geai::u32 front_idx[6] = {0u, 1u, 2u, 0u, 2u, 3u};
    const geai::u32 back_idx[6] = {0u, 2u, 1u, 0u, 3u, 2u};

    // 1. AlphaMode3D::Mask cutout test
    // 2x1 texture: left pixel alpha=0 (discarded), right pixel opaque red (alpha=255)
    const geai::u8 mask_px[8] = {
        255u, 0u, 0u, 0u,
        255u, 0u, 0u, 255u,
    };
    const geai::u32 mask_tex = renderer.create_texture_rgba8(2u, 1u, mask_px, true);
    CHECK(mask_tex != 0u);

    geai::gpu::Material3D mask_mat{};
    mask_mat.albedo_tex_id = mask_tex;
    mask_mat.emissive = 1.0f;
    mask_mat.alpha_mode = geai::gpu::AlphaMode3D::Mask;
    mask_mat.alpha_cutoff = 0.5f;

    renderer.begin_frame(0.0f, 0.0f, 0.8f);
    renderer.draw_3d_mesh_pbr(cam, front_quad, 4u, front_idx, 6u, mask_mat, {0.0f, 0.0f, -1.0f});
    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));

    const geai::u8* left_cutout = pixel_at(rgb, kW / 2u - 16u, kH / 2u);
    const geai::u8* right_solid = pixel_at(rgb, kW / 2u + 16u, kH / 2u);
    // Left half must be discarded -> blue background visible
    CHECK(left_cutout[2] > left_cutout[0] + 60);
    // Right half must be opaque red
    CHECK(right_solid[0] > right_solid[2] + 60);

    // 2. double_sided test (back-facing quad culled when false, visible when true)
    geai::gpu::Material3D ds_mat{};
    ds_mat.emissive = 1.0f;
    ds_mat.double_sided = false;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_mesh_pbr(cam, front_quad, 4u, back_idx, 6u, ds_mat, {0.0f, 0.0f, -1.0f});
    CHECK(renderer.readback_rgb24(rgb));
    const geai::u8* culled_mid = pixel_at(rgb, kW / 2u, kH / 2u);
    CHECK(culled_mid[0] < 10u && culled_mid[1] < 10u && culled_mid[2] < 10u);

    ds_mat.double_sided = true;
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_mesh_pbr(cam, front_quad, 4u, back_idx, 6u, ds_mat, {0.0f, 0.0f, -1.0f});
    CHECK(renderer.readback_rgb24(rgb));
    const geai::u8* visible_mid = pixel_at(rgb, kW / 2u, kH / 2u);
    CHECK(visible_mid[0] > 150u && visible_mid[1] > 150u && visible_mid[2] > 150u);

    // 3. DebugViewMode::WorldNormal test (normal (0, 1, 0) -> rgb (0.5, 1.0, 0.5), G dominates R/B)
    geai::gpu::MeshVertex3D up_normal_quad[4] = {
        front_quad[0], front_quad[1], front_quad[2], front_quad[3],
    };
    for (int i = 0; i < 4; ++i) {
        up_normal_quad[i].nx = 0.0f;
        up_normal_quad[i].ny = 1.0f;
        up_normal_quad[i].nz = 0.0f;
    }
    renderer.set_debug_view_mode(geai::gpu::DebugViewMode::WorldNormal);
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_mesh_pbr(cam, up_normal_quad, 4u, front_idx, 6u, geai::gpu::Material3D{});
    CHECK(renderer.readback_rgb24(rgb));
    const geai::u8* wn_mid = pixel_at(rgb, kW / 2u, kH / 2u);
    CHECK(wn_mid[1] > wn_mid[0] + 15 && wn_mid[1] > wn_mid[2] + 15);
    renderer.set_debug_view_mode(geai::gpu::DebugViewMode::Lit);

    // 4. draw_3d_line, draw_3d_sphere_wire, draw_2d_line
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_line(cam, {-1.5f, 0.0f, 0.0f}, {1.5f, 0.0f, 0.0f}, 0.0f, 2.0f, 0.0f);
    CHECK(renderer.readback_rgb24(rgb));
    geai::u32 line3d_green_px = 0u;
    for (geai::u32 y = kH / 2u - 3u; y <= kH / 2u + 3u; ++y) {
        for (geai::u32 x = kW / 2u - 20u; x <= kW / 2u + 20u; ++x) {
            const geai::u8* p = pixel_at(rgb, x, y);
            if (p[1] > 150u && p[0] < 40u && p[2] < 40u) {
                ++line3d_green_px;
            }
        }
    }
    CHECK(line3d_green_px > 10u);

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_3d_sphere_wire(cam, {0.0f, 0.0f, 0.0f}, 1.2f, 0.0f, 2.0f, 2.0f, 16u);
    CHECK(renderer.readback_rgb24(rgb));
    geai::u32 sphere_cyan_px = 0u;
    for (geai::u32 y = 0u; y < kH; ++y) {
        for (geai::u32 x = 0u; x < kW; ++x) {
            const geai::u8* p = pixel_at(rgb, x, y);
            if (p[1] > 150u && p[2] > 150u && p[0] < 40u) {
                ++sphere_cyan_px;
            }
        }
    }
    CHECK(sphere_cyan_px > 30u);

    const geai::gpu::Camera2D cam2d{0.0f, 0.0f, 10.0f, 10.0f};
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_2d_line(cam2d, -4.0f, 0.0f, 4.0f, 0.0f, 2.0f, 2.0f, 0.0f);
    CHECK(renderer.readback_rgb24(rgb));
    geai::u32 line2d_yellow_px = 0u;
    for (geai::u32 y = kH / 2u - 3u; y <= kH / 2u + 3u; ++y) {
        for (geai::u32 x = kW / 2u - 20u; x <= kW / 2u + 20u; ++x) {
            const geai::u8* p = pixel_at(rgb, x, y);
            if (p[0] > 150u && p[1] > 150u && p[2] < 40u) {
                ++line2d_yellow_px;
            }
        }
    }
    CHECK(line2d_yellow_px > 10u);

    // 5. set_viewport / reset_viewport test (render only to left half)
    geai::gpu::Quad2D full_quad{};
    full_quad.w = 10.0f;
    full_quad.h = 10.0f;
    full_quad.r = 1.0f;
    full_quad.g = 1.0f;
    full_quad.b = 1.0f;
    full_quad.a = 1.0f;

    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.set_viewport(0u, 0u, kW / 2u, kH);
    renderer.draw_2d_scene(cam2d, &full_quad, 1u, nullptr, 0u, 1.0f);
    renderer.reset_viewport();
    CHECK(renderer.readback_rgb24(rgb));
    const geai::u8* vp_left = pixel_at(rgb, kW / 4u, kH / 2u);
    const geai::u8* vp_right = pixel_at(rgb, (kW * 3u) / 4u, kH / 2u);
    CHECK(vp_left[0] > 150u && vp_left[1] > 150u && vp_left[2] > 150u);
    CHECK(vp_right[0] < 10u && vp_right[1] < 10u && vp_right[2] < 10u);

    // 6. Skybox3D::env_tex_id equirectangular HDRI texture test
    const geai::u8 env_px[4 * 2 * 4] = {
        255u, 0u, 230u, 255u,  255u, 0u, 230u, 255u,  255u, 0u, 230u, 255u,  255u, 0u, 230u, 255u,
        255u, 0u, 230u, 255u,  255u, 0u, 230u, 255u,  255u, 0u, 230u, 255u,  255u, 0u, 230u, 255u,
    };
    const geai::u32 env_tex = renderer.create_texture_rgba8(4u, 2u, env_px, false);
    CHECK(env_tex != 0u);

    geai::gpu::Skybox3D sky{};
    sky.enabled = true;
    sky.env_tex_id = env_tex;
    renderer.set_skybox_3d(sky);
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_skybox_3d(cam);
    CHECK(renderer.readback_rgb24(rgb));
    const geai::u8* sky_mid = pixel_at(rgb, kW / 2u, kH / 2u);
    CHECK(sky_mid[0] > 160u && sky_mid[2] > 140u && sky_mid[1] < 20u);

    renderer.destroy_texture(env_tex);
    renderer.destroy_texture(mask_tex);
    renderer.shutdown();
}

void test_utf8_text_and_shadow_viewport_regressions() {
    constexpr geai::u32 kW = 240u;
    constexpr geai::u32 kH = 120u;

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

    // 1. Turkish UTF-8 text ("ğĞüÜşŞıİöÖçÇ") must render non-zero pixels via draw_text_screen.
    const std::string turkish_utf8 =
        "\xC4\x9F\xC4\x9E\xC3\xBC\xC3\x9C\xC5\x9F\xC5\x9E"
        "\xC4\xB1\xC4\xB0\xC3\xB6\xC3\x96\xC3\xA7\xC3\x87";
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.draw_text_screen(10.0f, 16.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, turkish_utf8);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));

    geai::u32 utf8_lit_px = 0u;
    for (geai::u32 y = 10u; y < 44u; ++y) {
        for (geai::u32 x = 8u; x < kW - 8u; ++x) {
            const geai::usize idx = (static_cast<geai::usize>(y) * kW + x) * 3u;
            if (rgb[idx + 0u] > 80u || rgb[idx + 1u] > 80u || rgb[idx + 2u] > 80u) {
                ++utf8_lit_px;
            }
        }
    }
    CHECK(utf8_lit_px > 40u);

    // 2. end_shadow_pass() must preserve the active custom viewport.
    const geai::gpu::Camera2D cam2d{0.0f, 0.0f, 10.0f, 10.0f};
    geai::gpu::Quad2D full_quad{};
    full_quad.w = 10.0f;
    full_quad.h = 10.0f;
    full_quad.r = 1.0f;
    full_quad.g = 1.0f;
    full_quad.b = 1.0f;
    full_quad.a = 1.0f;

    geai::gpu::ShadowConfig3D scfg{};
    scfg.enabled = true;
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    renderer.set_viewport(0u, 0u, kW / 2u, kH);
    renderer.begin_shadow_pass(scfg);
    renderer.end_shadow_pass();
    renderer.draw_2d_scene(cam2d, &full_quad, 1u, nullptr, 0u, 1.0f);
    renderer.reset_viewport();

    CHECK(renderer.readback_rgb24(rgb));
    auto pixel_at = [&](geai::u32 x, geai::u32 y) -> const geai::u8* {
        return rgb.data() + (static_cast<geai::usize>(y) * kW + x) * 3u;
    };
    const geai::u8* left_px = pixel_at(kW / 4u, kH / 2u);
    const geai::u8* right_px = pixel_at((kW * 3u) / 4u, kH / 2u);
    CHECK(left_px[0] > 150u && left_px[1] > 150u && left_px[2] > 150u);
    CHECK(right_px[0] < 10u && right_px[1] < 10u && right_px[2] < 10u);

    renderer.shutdown();
}

void test_renderer_audit_regressions_14_to_19() {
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
    pp.ssao_strength = 0.0f;
    renderer.set_post_process(pp);

    auto pixel_at = [&](const std::vector<geai::u8>& rgb, geai::u32 x, geai::u32 y) -> const geai::u8* {
        return rgb.data() + (static_cast<geai::usize>(y) * kW + x) * 3u;
    };

    const geai::gpu::Camera3D cam{
        {0.0f, 0.0f, -5.0f},
        {0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        60.0f,
        0.1f,
        200.0f,
    };
    const geai::gpu::MeshVertex3D quad[4] = {
        {-2.0f, -2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 1.0f, 1.0f, 1.0f,  0.0f, 1.0f},
        {-2.0f,  2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 1.0f, 1.0f, 1.0f,  0.0f, 0.0f},
        { 2.0f,  2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 0.0f},
        { 2.0f, -2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f},
    };
    const geai::u32 quad_idx[6] = {0u, 1u, 2u, 0u, 2u, 3u};
    std::vector<geai::u8> rgb;

    // #15: Backface point-light and spot-light specular must be suppressed (ndl == 0).
    {
        geai::gpu::Material3D shiny{};
        shiny.roughness = 0.25f;
        shiny.metallic = 1.0f;
        const geai::gpu::PointLight3D back_pt = {{0.0f, 0.0f, 1.5f}, 12.0f, 1.0f, 0.0f, 0.0f, 8.0f};
        geai::gpu::SpotLight3D back_spot{};
        back_spot.pos = {0.0f, 0.0f, 2.0f};
        back_spot.dir = {0.0f, 0.0f, -1.0f};
        back_spot.range = 12.0f;
        back_spot.r = 0.0f; back_spot.g = 1.0f; back_spot.b = 0.0f;
        back_spot.intensity = 8.0f;

        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_pbr(cam, quad, 4u, quad_idx, 6u, shiny, {0.0f, 0.0f, 1.0f}, nullptr, 0u);
        std::vector<geai::u8> rgb_base;
        CHECK(renderer.readback_rgb24(rgb_base));

        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.add_spot_light_3d(back_spot);
        renderer.draw_3d_mesh_pbr(cam, quad, 4u, quad_idx, 6u, shiny, {0.0f, 0.0f, 1.0f}, &back_pt, 1u);
        CHECK(renderer.readback_rgb24(rgb));

        const geai::u8* base_mid = pixel_at(rgb_base, kW / 2u, kH / 2u);
        const geai::u8* back_mid = pixel_at(rgb, kW / 2u, kH / 2u);
        // Backface specular must not add bright red/green spike over the unlit metallic base.
        CHECK(std::abs(static_cast<int>(back_mid[0]) - static_cast<int>(base_mid[0])) <= 4);
        CHECK(std::abs(static_cast<int>(back_mid[1]) - static_cast<int>(base_mid[1])) <= 4);
    }

    // #16: Skinned zero-weight fallback defaults to bone 0 weight 1; non-uniform bone scale uses adjugate-transpose.
    {
        geai::gpu::SkinnedVertex3D sk[4]{};
        for (int i = 0; i < 4; ++i) {
            sk[i].px = quad[i].px; sk[i].py = quad[i].py; sk[i].pz = quad[i].pz;
            sk[i].nx = 0.0f; sk[i].ny = 0.0f; sk[i].nz = -1.0f;
            sk[i].r = 0.0f; sk[i].g = 1.0f; sk[i].b = 0.0f; sk[i].a = 1.0f;
            sk[i].bone_idx[0] = 3u;
            sk[i].bone_weight[0] = 0.0f;
            sk[i].bone_weight[1] = 0.0f;
            sk[i].bone_weight[2] = 0.0f;
            sk[i].bone_weight[3] = 0.0f;
        }
        geai::gpu::Mat4 bones[4]{};
        bones[0] = geai::gpu::Mat4::identity();
        bones[1] = geai::gpu::Mat4::identity();
        bones[2] = geai::gpu::Mat4::identity();
        bones[3] = geai::gpu::Mat4::translation(100.0f, 0.0f, 0.0f);
        geai::gpu::Material3D em{};
        em.roughness = 0.95f;
        em.metallic = 0.0f;
        em.emissive = 0.5f;
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_skinned(cam, sk, 4u, quad_idx, 6u, bones, 4u, em, {0.0f, 0.0f, -1.0f});
        CHECK(renderer.readback_rgb24(rgb));
        const geai::u8* skin_mid = pixel_at(rgb, kW / 2u, kH / 2u);
        CHECK(skin_mid[1] > 180u && skin_mid[1] > skin_mid[0] + 100);

        // Non-uniform bone scale (4, 1, 1) with normal (0.707, 0.707, 0): true normal becomes ~(0.24, 0.97, 0) (G > R).
        for (int i = 0; i < 4; ++i) {
            sk[i].nx = 0.70710678f; sk[i].ny = 0.70710678f; sk[i].nz = 0.0f;
            sk[i].bone_idx[0] = 0u;
            sk[i].bone_weight[0] = 1.0f;
        }
        bones[0] = geai::gpu::Mat4::scale(4.0f, 1.0f, 1.0f);
        renderer.set_debug_view_mode(geai::gpu::DebugViewMode::WorldNormal);
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_skinned(cam, sk, 4u, quad_idx, 6u, bones, 1u, geai::gpu::Material3D{});
        CHECK(renderer.readback_rgb24(rgb));
        const geai::u8* wn_mid = pixel_at(rgb, kW / 2u, kH / 2u);
        CHECK(wn_mid[1] > wn_mid[0] + 40);
        renderer.set_debug_view_mode(geai::gpu::DebugViewMode::Lit);
    }

    // #17: Single-gamma sRGB decode on 2D sprite texture & PBR dielectric (no contact AO darkening below y=0).
    {
        const geai::u8 mid_gray[4] = {128u, 128u, 128u, 255u};
        const geai::u32 gray_tex = renderer.create_texture_rgba8(1u, 1u, mid_gray, true);
        CHECK(gray_tex != 0u);
        const geai::gpu::Camera2D cam2d{0.0f, 0.0f, 10.0f, 10.0f};
        geai::gpu::Quad2D q{};
        q.w = 10.0f; q.h = 10.0f;
        q.texture_id = gray_tex;
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_2d_scene(cam2d, &q, 1u, nullptr, 0u, 1.0f);
        CHECK(renderer.readback_rgb24(rgb));
        const geai::u8* gpx = pixel_at(rgb, kW / 2u, kH / 2u);
        // Without sRGB decode, 128/255 double-encoded would land near ~197; with single-gamma it lands near ~134.
        CHECK(gpx[0] > 90u && gpx[0] < 165u);
        renderer.destroy_texture(gray_tex);

        geai::gpu::Material3D matte{};
        matte.roughness = 0.9f;
        matte.metallic = 0.0f;
        const geai::gpu::Camera3D low_cam{{0.0f, -5.0f, -5.0f}, {0.0f, -5.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        const geai::gpu::Camera3D hi_cam{{0.0f, 5.0f, -5.0f}, {0.0f, 5.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        const geai::gpu::Mat4 low_m = geai::gpu::Mat4::translation(0.0f, -5.0f, 0.0f);
        const geai::gpu::Mat4 hi_m = geai::gpu::Mat4::translation(0.0f, 5.0f, 0.0f);
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_pbr(low_cam, quad, 4u, quad_idx, 6u, matte, {0.0f, 0.0f, -1.0f}, nullptr, 0u, &low_m);
        std::vector<geai::u8> rgb_low;
        CHECK(renderer.readback_rgb24(rgb_low));
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_pbr(hi_cam, quad, 4u, quad_idx, 6u, matte, {0.0f, 0.0f, -1.0f}, nullptr, 0u, &hi_m);
        std::vector<geai::u8> rgb_hi;
        CHECK(renderer.readback_rgb24(rgb_hi));
        const geai::u8* low_mid = pixel_at(rgb_low, kW / 2u, kH / 2u);
        const geai::u8* hi_mid = pixel_at(rgb_hi, kW / 2u, kH / 2u);
        CHECK(std::abs(static_cast<int>(low_mid[0]) - static_cast<int>(hi_mid[0])) <= 2);
    }

    // #18: Height fog starts strictly at fog.start and reaches 1.0 at fog.end even at high elevation.
    {
        geai::gpu::Fog3D fog{};
        fog.enabled = true;
        fog.start = 10.0f;
        fog.end = 20.0f;
        fog.r = 0.0f; fog.g = 0.1f; fog.b = 1.0f;
        renderer.set_fog_3d(fog);

        const geai::gpu::MeshVertex3D red_quad[4] = {
            {-4.0f, -4.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,  0.0f, 1.0f},
            {-4.0f,  4.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,  0.0f, 0.0f},
            { 4.0f,  4.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,  1.0f, 0.0f},
            { 4.0f, -4.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 0.0f, 0.0f, 1.0f,  1.0f, 1.0f},
        };
        geai::gpu::Material3D em{};
        em.emissive = 1.0f;

        // Distance 8 < fog.start (10): exact zero fog leak compared to fog disabled.
        const geai::gpu::Camera3D near_cam{{0.0f, 0.0f, -8.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        geai::gpu::Fog3D fog_off{};
        fog_off.enabled = false;
        renderer.set_fog_3d(fog_off);
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_pbr(near_cam, red_quad, 4u, quad_idx, 6u, em, {0.0f, 0.0f, -1.0f});
        std::vector<geai::u8> rgb_near_off;
        CHECK(renderer.readback_rgb24(rgb_near_off));

        renderer.set_fog_3d(fog);
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_pbr(near_cam, red_quad, 4u, quad_idx, 6u, em, {0.0f, 0.0f, -1.0f});
        CHECK(renderer.readback_rgb24(rgb));
        const geai::u8* near_off_mid = pixel_at(rgb_near_off, kW / 2u, kH / 2u);
        const geai::u8* near_mid = pixel_at(rgb, kW / 2u, kH / 2u);
        CHECK(near_mid[0] > 180u);
        CHECK(std::abs(static_cast<int>(near_mid[0]) - static_cast<int>(near_off_mid[0])) <= 1);
        CHECK(std::abs(static_cast<int>(near_mid[1]) - static_cast<int>(near_off_mid[1])) <= 1);
        CHECK(std::abs(static_cast<int>(near_mid[2]) - static_cast<int>(near_off_mid[2])) <= 1);

        // Distance 25 > fog.end (20) at high Y=100: full fog (1.0), so red channel must be completely gone.
        const geai::gpu::Mat4 high_m = geai::gpu::Mat4::translation(0.0f, 100.0f, 0.0f);
        const geai::gpu::Camera3D far_high_cam{{0.0f, 100.0f, -25.0f}, {0.0f, 100.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_pbr(far_high_cam, red_quad, 4u, quad_idx, 6u, em, {0.0f, 0.0f, -1.0f}, nullptr, 0u, &high_m);
        CHECK(renderer.readback_rgb24(rgb));
        const geai::u8* far_mid = pixel_at(rgb, kW / 2u, kH / 2u);
        CHECK(far_mid[2] > 180u && far_mid[0] < 35u);

        fog.enabled = false;
        renderer.set_fog_3d(fog);
    }

    // #19: AlphaMode3D::Opaque ignores low alpha (binds opaque_blend_state and outputs alpha=1.0).
    {
        const geai::gpu::MeshVertex3D low_a_red[4] = {
            {-2.0f, -2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 0.0f, 0.0f, 0.05f,  0.0f, 1.0f},
            {-2.0f,  2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 0.0f, 0.0f, 0.05f,  0.0f, 0.0f},
            { 2.0f,  2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 0.0f, 0.0f, 0.05f,  1.0f, 0.0f},
            { 2.0f, -2.0f, 0.0f,  0.0f, 0.0f, -1.0f,  1.0f, 0.0f, 0.0f, 0.05f,  1.0f, 1.0f},
        };
        geai::gpu::Material3D opaque_mat{};
        opaque_mat.alpha_mode = geai::gpu::AlphaMode3D::Opaque;
        opaque_mat.emissive = 1.0f;
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_3d_mesh_pbr(cam, low_a_red, 4u, quad_idx, 6u, opaque_mat, {0.0f, 0.0f, -1.0f});
        std::vector<geai::u8> rgb_on_black;
        CHECK(renderer.readback_rgb24(rgb_on_black));

        renderer.begin_frame(0.0f, 0.0f, 1.0f);
        renderer.draw_3d_mesh_pbr(cam, low_a_red, 4u, quad_idx, 6u, opaque_mat, {0.0f, 0.0f, -1.0f});
        CHECK(renderer.readback_rgb24(rgb));
        const geai::u8* omid_blk = pixel_at(rgb_on_black, kW / 2u, kH / 2u);
        const geai::u8* omid = pixel_at(rgb, kW / 2u, kH / 2u);
        CHECK(omid[0] > 180u);
        CHECK(std::abs(static_cast<int>(omid[0]) - static_cast<int>(omid_blk[0])) <= 1);
        CHECK(std::abs(static_cast<int>(omid[1]) - static_cast<int>(omid_blk[1])) <= 1);
        CHECK(std::abs(static_cast<int>(omid[2]) - static_cast<int>(omid_blk[2])) <= 1);
    }

    // #19: Shadow frustum expands far_z to cover dist + ortho_half_size * 2.0f.
    {
        std::vector<geai::gpu::MeshVertex3D> floor_v, cube_v;
        std::vector<geai::u32> floor_i, cube_i;
        geai::gpu::build_plane_mesh(20.0f, 20.0f, 0.9f, 0.9f, 0.9f, floor_v, floor_i);
        geai::gpu::build_cube_mesh(3.0f, 0.2f, 0.2f, 0.2f, cube_v, cube_i);
        geai::gpu::ShadowConfig3D scfg{};
        scfg.enabled = true;
        scfg.light_dir = {0.0f, 1.0f, 0.0f};
        scfg.focus_pos = {0.0f, 0.0f, 0.0f};
        scfg.ortho_half_size = 50.0f;
        scfg.far_z = 20.0f;  // Intentionally smaller than dist (80) + 100
        scfg.strength = 0.85f;
        const geai::gpu::Mat4 caster_m = geai::gpu::Mat4::translation(0.0f, 3.0f, 0.0f);
        const geai::gpu::Camera3D top_cam{{0.0f, 10.0f, -0.01f}, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        geai::gpu::Material3D floor_mat{};
        floor_mat.roughness = 0.9f;
        floor_mat.metallic = 0.0f;

        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.begin_shadow_pass(scfg);
        renderer.draw_shadow_caster(cube_v.data(), static_cast<geai::u32>(cube_v.size()),
                                    cube_i.data(), static_cast<geai::u32>(cube_i.size()), &caster_m);
        renderer.end_shadow_pass();
        renderer.draw_3d_mesh_pbr(top_cam, floor_v.data(), static_cast<geai::u32>(floor_v.size()),
                                  floor_i.data(), static_cast<geai::u32>(floor_i.size()),
                                  floor_mat, scfg.light_dir);
        CHECK(renderer.readback_rgb24(rgb));
        const geai::u8* sh_mid = pixel_at(rgb, kW / 2u, kH / 2u);
        const geai::u8* sh_lit = pixel_at(rgb, 15u, kH / 2u);
        CHECK((sh_lit[0] + sh_lit[1] + sh_lit[2]) > (sh_mid[0] + sh_mid[1] + sh_mid[2]) + 80);
    }

    // #19: Interleaved HUD rect/text submission order preserved.
    {
        renderer.begin_frame(0.0f, 0.0f, 0.0f);
        renderer.draw_text_screen(10.0f, 10.0f, 2.0f, 1.0f, 0.0f, 0.0f, 1.0f, "####");
        renderer.draw_ui_rect_screen(8.0f, 8.0f, 60.0f, 26.0f, 0.0f, 0.0f, 1.0f, 1.0f);
        renderer.draw_ui_rect_screen(8.0f, 40.0f, 60.0f, 26.0f, 0.0f, 1.0f, 0.0f, 1.0f);
        renderer.draw_text_screen(10.0f, 44.0f, 2.0f, 1.0f, 1.0f, 0.0f, 1.0f, "##");
        renderer.end_frame();
        CHECK(renderer.readback_rgb24(rgb));

        // Top box drawn AFTER red text -> every pixel must be pure blue (no red text leaking on top).
        for (geai::u32 y = 10u; y < 30u; ++y) {
            for (geai::u32 x = 10u; x < 64u; ++x) {
                const geai::u8* p = pixel_at(rgb, x, y);
                CHECK(p[2] > 200u && p[0] < 15u);
            }
        }
        // Bottom text drawn AFTER green box -> must contain yellow pixels (high R & G).
        geai::u32 yellow_px = 0u;
        for (geai::u32 y = 42u; y < 64u; ++y) {
            for (geai::u32 x = 10u; x < 64u; ++x) {
                const geai::u8* p = pixel_at(rgb, x, y);
                if (p[0] > 180u && p[1] > 180u && p[2] < 40u) {
                    ++yellow_px;
                }
            }
        }
        CHECK(yellow_px > 10u);
    }

    // #19: measure_text & wrap_text use kGlyphH / atlas.line_height scale normalization matching draw_pending_hud.
    {
        geai::gpu::detail::FontAtlas atlas;
        CHECK(geai::gpu::detail::build_default_font_atlas(atlas, 30));
        geai::f32 w1 = 0.0f, h1 = 0.0f;
        geai::gpu::detail::measure_text(atlas, "ABCD", 1.0f, w1, h1);
        const geai::f32 expected_h = static_cast<geai::f32>(geai::gpu::detail::kGlyphH + 2u);
        CHECK(std::fabs(h1 - expected_h) < 1e-4f);
        CHECK(w1 > 10.0f && w1 < 40.0f);
        const auto wrapped = geai::gpu::detail::wrap_text(atlas, "ABCD EFGH", 1.0f, w1 + 2.0f);
        CHECK(wrapped.size() == 2u);
    }

    // #19: neon_crypt.hlsl compiles under both ps_5_0 and ps_4_0 and honors PostProcessV2 bindings.
    {
        const std::filesystem::path shader_path =
            std::filesystem::path(__FILE__).parent_path().parent_path() / "games" / "neon_crypt" / "shaders" / "neon_crypt.hlsl";
        std::ifstream ifs(shader_path);
        CHECK(ifs.good());
        if (ifs.good()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            const std::string src = oss.str();
            CHECK(geai::gpu::Dx11Renderer::validate_hlsl_source(src, "main", "ps_4_0", err));
            CHECK(renderer.compile_custom_post_shader(src, err));
            renderer.reset_default_post_shader();
        }
    }

    // #19: Invalid resize rejected cleanly while renderer remains valid, and resize after begin_frame closes active timer.
    renderer.begin_frame(0.0f, 0.0f, 0.0f);
    CHECK(!renderer.resize(0u, 0u, err));
    CHECK(renderer.is_initialized());
    CHECK(renderer.resize(200u, 120u, err));
    CHECK(renderer.is_initialized());
    CHECK(renderer.width() == 200u && renderer.height() == 120u);

    renderer.shutdown();
}
#endif

}  // namespace

int main() {
    test_obj_scene_and_mtl_loader();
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
    test_additive_blend_and_flip_uv();
    test_sprite_atlas_and_png_load();
    test_2d_shadow_occlusion_and_ui_rect();
    test_mat4_and_3d_pipeline_extensions();
    test_3d_v3_shadows_skybox_pbr_instancing_billboards();
    test_regressions_topdown_multidecal_resize_and_png_memory();
    test_v6_skinned_shadows_emissive_decals_and_billboards();
    test_phase4_aaa_rendering_completeness();
    test_utf8_text_and_shadow_viewport_regressions();
    test_renderer_audit_regressions_14_to_19();
#else
    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    std::string err;
    CHECK(!renderer.init(cfg, err));
    CHECK(!err.empty());
#endif
    return test::finish("test_gpu_renderer");
}
