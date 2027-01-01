#pragma once

#include "agent/agent_common.hpp"
#include "geai/gpu_renderer.hpp"

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

struct BackdropConfig {
    f32 clear_r = 0.01f;
    f32 clear_g = 0.012f;
    f32 clear_b = 0.02f;
    geai::gpu::Skybox3D sky{};
    geai::gpu::Fog3D fog{};
    geai::gpu::Vec3 sun_dir{0.45f, 0.72f, -0.52f};
    f32 floor_color[3] = {0.045f, 0.052f, 0.072f};
    f32 pedestal_color[3] = {0.14f, 0.15f, 0.19f};
    f32 grid_color[3] = {0.13f, 0.18f, 0.25f};
    std::vector<geai::gpu::PointLight3D> lights;
};

inline BackdropConfig make_lookdev_backdrop(std::string_view name) {
    BackdropConfig cfg{};
    cfg.sky.enabled = true;
    cfg.fog.enabled = true;
    cfg.fog.start = 12.0f;
    cfg.fog.end = 42.0f;

    if (name == "neutral_studio") {
        cfg.clear_r = 0.22f; cfg.clear_g = 0.24f; cfg.clear_b = 0.28f;
        cfg.sky.zenith_r = 0.34f; cfg.sky.zenith_g = 0.37f; cfg.sky.zenith_b = 0.42f;
        cfg.sky.horizon_r = 0.48f; cfg.sky.horizon_g = 0.50f; cfg.sky.horizon_b = 0.54f;
        cfg.sky.ground_r = 0.22f; cfg.sky.ground_g = 0.23f; cfg.sky.ground_b = 0.26f;
        cfg.sky.sun_r = 1.0f; cfg.sky.sun_g = 0.98f; cfg.sky.sun_b = 0.95f;
        cfg.sky.sun_intensity = 1.8f;
        cfg.fog.r = 0.44f; cfg.fog.g = 0.46f; cfg.fog.b = 0.50f;
        cfg.floor_color[0] = 0.36f; cfg.floor_color[1] = 0.38f; cfg.floor_color[2] = 0.42f;
        cfg.pedestal_color[0] = 0.52f; cfg.pedestal_color[1] = 0.54f; cfg.pedestal_color[2] = 0.58f;
        cfg.grid_color[0] = 0.24f; cfg.grid_color[1] = 0.26f; cfg.grid_color[2] = 0.30f;
        cfg.lights.push_back({{3.5f, 4.5f, -3.5f}, 16.0f, 1.0f, 0.96f, 0.90f, 2.0f});
        cfg.lights.push_back({{-4.0f, 3.0f, 2.5f}, 14.0f, 0.72f, 0.84f, 1.0f, 1.4f});
        return cfg;
    }

    if (name == "outdoor_day") {
        cfg.clear_r = 0.28f; cfg.clear_g = 0.48f; cfg.clear_b = 0.74f;
        cfg.sky.zenith_r = 0.14f; cfg.sky.zenith_g = 0.36f; cfg.sky.zenith_b = 0.76f;
        cfg.sky.horizon_r = 0.72f; cfg.sky.horizon_g = 0.80f; cfg.sky.horizon_b = 0.88f;
        cfg.sky.ground_r = 0.22f; cfg.sky.ground_g = 0.28f; cfg.sky.ground_b = 0.20f;
        cfg.sky.sun_r = 1.0f; cfg.sky.sun_g = 0.93f; cfg.sky.sun_b = 0.78f;
        cfg.sky.sun_intensity = 2.6f;
        cfg.fog.start = 16.0f; cfg.fog.end = 60.0f;
        cfg.fog.r = 0.66f; cfg.fog.g = 0.76f; cfg.fog.b = 0.86f;
        cfg.floor_color[0] = 0.28f; cfg.floor_color[1] = 0.38f; cfg.floor_color[2] = 0.24f;
        cfg.pedestal_color[0] = 0.56f; cfg.pedestal_color[1] = 0.53f; cfg.pedestal_color[2] = 0.48f;
        cfg.grid_color[0] = 0.20f; cfg.grid_color[1] = 0.28f; cfg.grid_color[2] = 0.18f;
        cfg.lights.push_back({{4.0f, 6.0f, -4.0f}, 22.0f, 1.0f, 0.95f, 0.82f, 2.2f});
        return cfg;
    }

    if (name == "neon_night") {
        cfg.clear_r = 0.02f; cfg.clear_g = 0.02f; cfg.clear_b = 0.06f;
        cfg.sky.zenith_r = 0.02f; cfg.sky.zenith_g = 0.02f; cfg.sky.zenith_b = 0.08f;
        cfg.sky.horizon_r = 0.08f; cfg.sky.horizon_g = 0.05f; cfg.sky.horizon_b = 0.18f;
        cfg.sky.ground_r = 0.03f; cfg.sky.ground_g = 0.02f; cfg.sky.ground_b = 0.06f;
        cfg.sky.sun_r = 0.40f; cfg.sky.sun_g = 0.55f; cfg.sky.sun_b = 1.0f;
        cfg.sky.sun_intensity = 0.9f;
        cfg.fog.r = 0.05f; cfg.fog.g = 0.03f; cfg.fog.b = 0.12f;
        cfg.floor_color[0] = 0.06f; cfg.floor_color[1] = 0.07f; cfg.floor_color[2] = 0.13f;
        cfg.pedestal_color[0] = 0.14f; cfg.pedestal_color[1] = 0.16f; cfg.pedestal_color[2] = 0.26f;
        cfg.grid_color[0] = 0.18f; cfg.grid_color[1] = 0.62f; cfg.grid_color[2] = 0.92f;
        cfg.lights.push_back({{-3.5f, 2.8f, -2.5f}, 12.0f, 0.18f, 0.85f, 1.0f, 2.2f});
        cfg.lights.push_back({{3.5f, 2.5f, 2.2f}, 12.0f, 0.96f, 0.22f, 0.88f, 2.0f});
        return cfg;
    }

    // Default: "dark_studio" (deep slate studio for high-contrast Look-Dev)
    cfg.clear_r = 0.01f; cfg.clear_g = 0.012f; cfg.clear_b = 0.02f;
    cfg.sky.zenith_r = 0.008f; cfg.sky.zenith_g = 0.012f; cfg.sky.zenith_b = 0.024f;
    cfg.sky.horizon_r = 0.022f; cfg.sky.horizon_g = 0.028f; cfg.sky.horizon_b = 0.044f;
    cfg.sky.ground_r = 0.01f; cfg.sky.ground_g = 0.012f; cfg.sky.ground_b = 0.018f;
    cfg.sky.sun_r = 0.90f; cfg.sky.sun_g = 0.88f; cfg.sky.sun_b = 0.82f;
    cfg.sky.sun_intensity = 0.75f;
    cfg.fog.r = 0.02f; cfg.fog.g = 0.026f; cfg.fog.b = 0.04f;
    cfg.floor_color[0] = 0.045f; cfg.floor_color[1] = 0.052f; cfg.floor_color[2] = 0.072f;
    cfg.pedestal_color[0] = 0.14f; cfg.pedestal_color[1] = 0.15f; cfg.pedestal_color[2] = 0.19f;
    cfg.grid_color[0] = 0.13f; cfg.grid_color[1] = 0.18f; cfg.grid_color[2] = 0.25f;
    cfg.lights.push_back({{3.0f, 3.8f, -3.2f}, 14.0f, 0.96f, 0.90f, 0.80f, 1.35f});
    cfg.lights.push_back({{-3.2f, 2.5f, 2.8f}, 14.0f, 0.40f, 0.62f, 0.96f, 0.95f});
    return cfg;
}

inline bool write_text_file_with_overwrite(const fs::path& dst,
                                           const std::string& text,
                                           bool overwrite,
                                           std::string& out_err) {
    if (!overwrite) {
        return write_text_file_exclusive(dst, text, out_err);
    }
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    std::ofstream f(dst, std::ios::binary | std::ios::trunc);
    if (!f) {
        out_err = "Failed to open file for writing: " + dst.string();
        return false;
    }
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f.good()) {
        out_err = "Failed while writing file: " + dst.string();
        return false;
    }
    return true;
}

inline void tint_vertices(const std::vector<geai::gpu::MeshVertex3D>& src,
                          f32 r, f32 g, f32 b, f32 a,
                          std::vector<geai::gpu::MeshVertex3D>& dst) {
    dst = src;
    for (auto& mv : dst) {
        mv.r = r;
        mv.g = g;
        mv.b = b;
        mv.a = a;
    }
}

inline void draw_lookdev_floor_and_grid(geai::gpu::Dx11Renderer& renderer,
                                        const geai::gpu::Camera3D& cam,
                                        const BackdropConfig& bd,
                                        const std::vector<geai::gpu::MeshVertex3D>& floor_v,
                                        const std::vector<u32>& floor_i,
                                        const std::vector<geai::gpu::PointLight3D>& lights,
                                        int grid_half_extent = 4) {
    geai::gpu::Material3D floor_mat{};
    floor_mat.roughness = 0.84f;
    floor_mat.metallic = 0.06f;
    renderer.draw_3d_mesh_pbr(cam,
                              floor_v.data(), static_cast<u32>(floor_v.size()),
                              floor_i.data(), static_cast<u32>(floor_i.size()),
                              floor_mat, bd.sun_dir,
                              lights.empty() ? nullptr : lights.data(),
                              static_cast<u32>(lights.size()),
                              nullptr);

    const f32 ext = static_cast<f32>(grid_half_extent);
    for (int gi = -grid_half_extent; gi <= grid_half_extent; ++gi) {
        const f32 c = static_cast<f32>(gi);
        renderer.draw_3d_line(cam, {c, 0.01f, -ext}, {c, 0.01f, ext},
                              bd.grid_color[0], bd.grid_color[1], bd.grid_color[2]);
        renderer.draw_3d_line(cam, {-ext, 0.01f, c}, {ext, 0.01f, c},
                              bd.grid_color[0], bd.grid_color[1], bd.grid_color[2]);
    }
}

}  // namespace geai::agent
