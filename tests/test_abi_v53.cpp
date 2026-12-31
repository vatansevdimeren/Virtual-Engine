#include "test_support.hpp"

#include "agent/host_bridge.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/module_api.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

void set_identity_mat4(float m[16]) {
    std::memset(m, 0, sizeof(float) * 16u);
    m[0] = 1.0f;
    m[5] = 1.0f;
    m[10] = 1.0f;
    m[15] = 1.0f;
}

float vec3_len(float x, float y, float z) {
    return std::sqrt(x * x + y * y + z * z);
}

void test_abi_v53_contract(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v53_contract").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    static_assert(GEAI_MODULE_API_VERSION == 5u, "Expected ABI major version 5");
    static_assert(GEAI_MODULE_ABI_MINOR >= 3u, "Expected ABI minor version >= 3");

    CHECK(ctx.api_version == 5u);
    CHECK(ctx.abi_minor >= 3u);
    CHECK(ctx.struct_size >= static_cast<uint32_t>(sizeof(GeaiHostContext)));

    // Verify all 14 new ABI v5.3 callbacks pass GEAI_HOST_HAS and are non-null.
    CHECK(GEAI_HOST_HAS(&ctx, set_viewport_3d) && ctx.set_viewport_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, create_terrain_3d) && ctx.create_terrain_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, terrain_3d_sample_height) && ctx.terrain_3d_sample_height != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, spline_3d_create) && ctx.spline_3d_create != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, spline_3d_sample) && ctx.spline_3d_sample != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, spline_3d_destroy) && ctx.spline_3d_destroy != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, ik_solve_two_bone_3d) && ctx.ik_solve_two_bone_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_get_body_vel) && ctx.physics_3d_get_body_vel != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_set_body_pos) && ctx.physics_3d_set_body_pos != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_add_force) && ctx.physics_3d_add_force != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_add_torque) && ctx.physics_3d_add_torque != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, emit_sfx_material_3d) && ctx.emit_sfx_material_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, audio_3d_add_reverb_zone) && ctx.audio_3d_add_reverb_zone != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, audio_3d_clear_reverb_zones) && ctx.audio_3d_clear_reverb_zones != nullptr);
}

void test_v53_procedural_terrain_3d(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v53_terrain").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    GeaiTerrainConfig3D cfg{};
    cfg.grid_x = 16u;
    cfg.grid_z = 16u;
    cfg.cell_size = 1.0f;
    cfg.max_height = 6.0f;
    cfg.noise_scale = 0.15f;
    cfg.octaves = 4u;
    cfg.seed = 42u;
    cfg.island_falloff = 0u;

    geai::u32 mesh_id = 0u;
    const geai::u32 terrain_id = ctx.create_terrain_3d(ctx.render_user, &cfg, &mesh_id);
    CHECK(terrain_id > 0u);
    CHECK(mesh_id >= 100u);

    float y = -1.0f;
    float nx = 0.0f;
    float ny = 0.0f;
    float nz = 0.0f;
    const int ok = ctx.terrain_3d_sample_height(ctx.render_user, terrain_id, 4.5f, 4.5f, &y, &nx, &ny, &nz);
    CHECK(ok == 1);
    CHECK(std::isfinite(y));
    CHECK(y >= 0.0f && y <= 6.0f);
    CHECK(std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz));
    CHECK(std::fabs(vec3_len(nx, ny, nz) - 1.0f) < 1e-2f);
    CHECK(ny > 0.2f);
}

void test_v53_spline_3d(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v53_spline").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    const float pts[12] = {
        0.0f, 0.0f, 0.0f,
        2.0f, 1.0f, 0.0f,
        4.0f, 1.0f, 2.0f,
        6.0f, 0.0f, 2.0f,
    };

    // Open spline
    {
        const geai::u32 sid = ctx.spline_3d_create(ctx.render_user, pts, 4u, 0u);
        CHECK(sid > 0u);

        float px0 = 0.0f, py0 = 0.0f, pz0 = 0.0f, tx0 = 0.0f, ty0 = 0.0f, tz0 = 0.0f;
        float pxm = 0.0f, pym = 0.0f, pzm = 0.0f, txm = 0.0f, tym = 0.0f, tzm = 0.0f;
        float px1 = 0.0f, py1 = 0.0f, pz1 = 0.0f, tx1 = 0.0f, ty1 = 0.0f, tz1 = 0.0f;

        CHECK(ctx.spline_3d_sample(ctx.render_user, sid, 0.0f, &px0, &py0, &pz0, &tx0, &ty0, &tz0) == 1);
        CHECK(ctx.spline_3d_sample(ctx.render_user, sid, 0.5f, &pxm, &pym, &pzm, &txm, &tym, &tzm) == 1);
        CHECK(ctx.spline_3d_sample(ctx.render_user, sid, 1.0f, &px1, &py1, &pz1, &tx1, &ty1, &tz1) == 1);

        CHECK(std::isfinite(px0) && std::isfinite(py0) && std::isfinite(pz0));
        CHECK(std::isfinite(pxm) && std::isfinite(pym) && std::isfinite(pzm));
        CHECK(std::isfinite(px1) && std::isfinite(py1) && std::isfinite(pz1));

        CHECK(std::fabs(px0 - 0.0f) < 1e-2f && std::fabs(py0 - 0.0f) < 1e-2f && std::fabs(pz0 - 0.0f) < 1e-2f);
        CHECK(std::fabs(px1 - 6.0f) < 1e-2f && std::fabs(py1 - 0.0f) < 1e-2f && std::fabs(pz1 - 2.0f) < 1e-2f);
        CHECK(pxm > 0.5f && pxm < 5.5f);

        CHECK(std::fabs(vec3_len(tx0, ty0, tz0) - 1.0f) < 1e-2f);
        CHECK(std::fabs(vec3_len(txm, tym, tzm) - 1.0f) < 1e-2f);
        CHECK(std::fabs(vec3_len(tx1, ty1, tz1) - 1.0f) < 1e-2f);

        CHECK(ctx.spline_3d_destroy(ctx.render_user, sid) == 1);
        CHECK(ctx.spline_3d_sample(ctx.render_user, sid, 0.5f, &pxm, &pym, &pzm, &txm, &tym, &tzm) == 0);
    }

    // Closed spline
    {
        const geai::u32 sid = ctx.spline_3d_create(ctx.render_user, pts, 4u, 1u);
        CHECK(sid > 0u);

        float px0 = 0.0f, py0 = 0.0f, pz0 = 0.0f, tx0 = 0.0f, ty0 = 0.0f, tz0 = 0.0f;
        float pxm = 0.0f, pym = 0.0f, pzm = 0.0f, txm = 0.0f, tym = 0.0f, tzm = 0.0f;
        float px1 = 0.0f, py1 = 0.0f, pz1 = 0.0f, tx1 = 0.0f, ty1 = 0.0f, tz1 = 0.0f;

        CHECK(ctx.spline_3d_sample(ctx.render_user, sid, 0.0f, &px0, &py0, &pz0, &tx0, &ty0, &tz0) == 1);
        CHECK(ctx.spline_3d_sample(ctx.render_user, sid, 0.5f, &pxm, &pym, &pzm, &txm, &tym, &tzm) == 1);
        CHECK(ctx.spline_3d_sample(ctx.render_user, sid, 1.0f, &px1, &py1, &pz1, &tx1, &ty1, &tz1) == 1);

        CHECK(std::fabs(px0 - px1) < 1e-2f && std::fabs(py0 - py1) < 1e-2f && std::fabs(pz0 - pz1) < 1e-2f);
        CHECK(std::fabs(vec3_len(tx0, ty0, tz0) - 1.0f) < 1e-2f);
        CHECK(std::fabs(vec3_len(txm, tym, tzm) - 1.0f) < 1e-2f);
        CHECK(std::fabs(vec3_len(tx1, ty1, tz1) - 1.0f) < 1e-2f);

        CHECK(ctx.spline_3d_destroy(ctx.render_user, sid) == 1);
        CHECK(ctx.spline_3d_sample(ctx.render_user, sid, 0.5f, &pxm, &pym, &pzm, &txm, &tym, &tzm) == 0);
    }
}

void test_v53_two_bone_ik_3d(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v53_ik").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    GeaiTwoBoneIkResult3D res{};
    const int ok = ctx.ik_solve_two_bone_3d(
        ctx.render_user,
        0.0f, 0.0f, 0.0f,  // root
        0.0f, 1.0f, 0.0f,  // mid
        0.0f, 2.0f, 0.0f,  // end
        1.0f, 1.0f, 0.0f,  // target
        0.0f, 0.0f, 1.0f,  // pole
        &res);

    CHECK(ok == 1);
    CHECK(res.reachable == 1u);

    const float err_end = vec3_len(res.end_x - 1.0f, res.end_y - 1.0f, res.end_z - 0.0f);
    CHECK(err_end < 1e-3f);

    const float upper_len = vec3_len(res.mid_x - 0.0f, res.mid_y - 0.0f, res.mid_z - 0.0f);
    const float lower_len = vec3_len(res.end_x - res.mid_x, res.end_y - res.mid_y, res.end_z - res.mid_z);
    CHECK(std::fabs(upper_len - 1.0f) < 1e-3f);
    CHECK(std::fabs(lower_len - 1.0f) < 1e-3f);
}

void test_v53_physics_forces_vel_pos(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v53_physics").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    ctx.physics_3d_clear(ctx.render_user);
    const geai::u32 sphere_id = ctx.physics_3d_add_sphere(
        ctx.render_user, 0.0f, 5.0f, 0.0f, 0.5f, 1.0f, 1u);
    CHECK(sphere_id != 0xFFFFFFFFu);

    CHECK(ctx.physics_3d_set_body_pos(ctx.render_user, sphere_id, 2.0f, 5.0f, 0.0f) == 1);
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    CHECK(ctx.physics_3d_get_body_pos(ctx.render_user, sphere_id, &px, &py, &pz) == 1);
    CHECK(std::fabs(px - 2.0f) < 1e-3f && std::fabs(py - 5.0f) < 1e-3f && std::fabs(pz - 0.0f) < 1e-3f);

    CHECK(ctx.physics_3d_add_force(ctx.render_user, sphere_id, 0.0f, 30.0f, 0.0f) == 1);
    CHECK(ctx.physics_3d_add_torque(ctx.render_user, sphere_id, 0.0f, 5.0f, 0.0f) == 1);

    for (int i = 0; i < 10; ++i) {
        ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, 0.0f);
    }

    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    CHECK(ctx.physics_3d_get_body_vel(ctx.render_user, sphere_id, &vx, &vy, &vz) == 1);
    CHECK(vy > 0.0f);

    float wx = 0.0f, wy = 0.0f, wz = 0.0f;
    CHECK(ctx.physics_3d_get_body_ang_vel(ctx.render_user, sphere_id, &wx, &wy, &wz) == 1);
    CHECK(wy > 0.0f);
}

void test_v53_material_foley_and_reverb_zones(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v53_audio").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    const geai::u32 zone_id = ctx.audio_3d_add_reverb_zone(
        ctx.render_user, 0.0f, 0.0f, 0.0f, 10.0f, 0.7f, 0.4f, 0.35f);
    CHECK(zone_id > 0u);

    GeaiAudioListener3D listener{};
    listener.px = 0.0f;
    listener.py = 1.0f;
    listener.pz = 0.0f;
    listener.fx = 0.0f;
    listener.fy = 0.0f;
    listener.fz = 1.0f;
    listener.ux = 0.0f;
    listener.uy = 1.0f;
    listener.uz = 0.0f;
    ctx.set_audio_listener_3d(ctx.render_user, &listener);

    const geai::u64 before_sfx = capture.sfx_events;
    const GeaiMaterialSfxKind kinds[6] = {
        GEAI_MAT_SFX_WOOD,
        GEAI_MAT_SFX_GLASS,
        GEAI_MAT_SFX_METAL,
        GEAI_MAT_SFX_STONE,
        GEAI_MAT_SFX_BOUNCE,
        GEAI_MAT_SFX_SPLASH,
    };
    for (int i = 0; i < 6; ++i) {
        ctx.emit_sfx_material_3d(
            ctx.render_user, static_cast<uint32_t>(kinds[i]), static_cast<float>(i), 0.5f, 1.0f, 0.8f, 1.0f);
    }
    CHECK((capture.sfx_events - before_sfx) >= 6u);

    ctx.audio_3d_clear_reverb_zones(ctx.render_user);
}

void test_v53_dx11_ibl_toon_water_and_viewport(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v53_render").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);
    capture.last_error.clear();

    GeaiCamera3D cam{};
    cam.px = 0.0f;
    cam.py = 3.0f;
    cam.pz = -7.0f;
    cam.tx = 0.0f;
    cam.ty = 1.0f;
    cam.tz = 0.0f;
    cam.ux = 0.0f;
    cam.uy = 1.0f;
    cam.uz = 0.0f;
    cam.fov_deg = 55.0f;
    cam.near_z = 0.1f;
    cam.far_z = 120.0f;
    ctx.set_camera_3d(ctx.render_user, &cam);

    GeaiSkybox3D sky{};
    sky.enabled = 1u;
    sky.zenith_r = 0.12f;
    sky.zenith_g = 0.28f;
    sky.zenith_b = 0.65f;
    sky.horizon_r = 0.68f;
    sky.horizon_g = 0.78f;
    sky.horizon_b = 0.92f;
    sky.ground_r = 0.18f;
    sky.ground_g = 0.22f;
    sky.ground_b = 0.16f;
    sky.sun_dir_x = 0.45f;
    sky.sun_dir_y = 0.8f;
    sky.sun_dir_z = -0.35f;
    sky.sun_r = 1.0f;
    sky.sun_g = 0.95f;
    sky.sun_b = 0.85f;
    sky.sun_intensity = 2.0f;
    ctx.set_skybox_3d(ctx.render_user, &sky);

    // Toon mesh with inverted-hull outline
    GeaiMesh3DMaterialExt toon{};
    toon.base.mesh_id = GEAI_MESH_SPHERE;
    set_identity_mat4(toon.base.model_mat4);
    toon.base.model_mat4[12] = -1.4f;
    toon.base.model_mat4[13] = 1.2f;
    toon.base.r = 0.95f;
    toon.base.g = 0.42f;
    toon.base.b = 0.22f;
    toon.base.a = 1.0f;
    toon.base.roughness = 0.55f;
    toon.base.metallic = 0.0f;
    toon.base.cast_shadow = 1u;
    toon.uv_scale_x = 1.0f;
    toon.uv_scale_y = 1.0f;
    toon.shading_mode = GEAI_SHADING_TOON;
    toon.outline_width = 0.06f;
    ctx.emit_mesh_3d_pbr_v3(ctx.render_user, &toon);

    // PBR metallic sphere for hemisphere IBL reflection
    GeaiMesh3DMaterialExt pbr{};
    pbr.base.mesh_id = GEAI_MESH_SPHERE;
    set_identity_mat4(pbr.base.model_mat4);
    pbr.base.model_mat4[12] = 1.4f;
    pbr.base.model_mat4[13] = 1.2f;
    pbr.base.r = 0.85f;
    pbr.base.g = 0.88f;
    pbr.base.b = 0.94f;
    pbr.base.a = 1.0f;
    pbr.base.roughness = 0.18f;
    pbr.base.metallic = 0.95f;
    pbr.base.cast_shadow = 1u;
    pbr.uv_scale_x = 1.0f;
    pbr.uv_scale_y = 1.0f;
    pbr.shading_mode = GEAI_SHADING_PBR;
    ctx.emit_mesh_3d_pbr_v3(ctx.render_user, &pbr);

    // Gerstner water plane
    GeaiWaterPlane3D water{};
    water.cx = 0.0f;
    water.cy = 0.0f;
    water.cz = 2.0f;
    water.width = 24.0f;
    water.depth = 24.0f;
    water.wave_amp = 0.15f;
    water.wave_freq = 0.6f;
    water.shallow_r = 0.14f;
    water.shallow_g = 0.68f;
    water.shallow_b = 0.78f;
    water.deep_r = 0.04f;
    water.deep_g = 0.16f;
    water.deep_b = 0.34f;
    water.alpha = 0.88f;
    ctx.emit_water_3d(ctx.render_user, &water);

    // Split-screen viewport (left half of 320x180)
    ctx.set_viewport_3d(ctx.render_user, 0u, 0u, 160u, 180u);

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 320u;
    gcfg.height = 180u;
    gcfg.headless = true;
    std::string gpu_err;
    if (!renderer.init(gcfg, gpu_err)) {
        std::cerr << "[SKIP] DX11 init unavailable in test_v53_dx11_ibl_toon_water_and_viewport: "
                  << gpu_err << "\n";
        return;
    }

    geai::agent::BuiltinMeshCache mesh_cache{};
    geai::agent::render_captured_frame(renderer, capture, mesh_cache, false, 0.25f, true, true);

    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    geai::u64 sum = 0u;
    for (geai::u8 v : rgb) {
        sum += v;
    }
    CHECK(!rgb.empty());
    CHECK(sum > 0u);
    CHECK(capture.anomalies == 0u);

    renderer.shutdown();
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "geai_abi_v53_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    test_abi_v53_contract(tmp_dir);
    test_v53_procedural_terrain_3d(tmp_dir);
    test_v53_spline_3d(tmp_dir);
    test_v53_two_bone_ik_3d(tmp_dir);
    test_v53_physics_forces_vel_pos(tmp_dir);
    test_v53_material_foley_and_reverb_zones(tmp_dir);
    test_v53_dx11_ibl_toon_water_and_viewport(tmp_dir);

    fs::remove_all(tmp_dir, ec);
    return test::finish("test_abi_v53");
}
