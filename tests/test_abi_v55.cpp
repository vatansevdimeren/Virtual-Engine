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

float vec3_dist(float ax, float ay, float az, float bx, float by, float bz) {
    const float dx = ax - bx;
    const float dy = ay - by;
    const float dz = az - bz;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

void test_abi_v55_contract(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v55_contract").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    static_assert(GEAI_MODULE_API_VERSION == 5u, "Expected ABI major version 5");
    static_assert(GEAI_MODULE_ABI_MINOR >= 5u, "Expected ABI minor version >= 5");

    CHECK(ctx.api_version == 5u);
    CHECK(ctx.abi_minor >= 5u);
    CHECK(ctx.struct_size >= static_cast<uint32_t>(sizeof(GeaiHostContext)));

    // Verify all 12 new ABI v5.5 callbacks pass GEAI_HOST_HAS and are non-null.
    CHECK(GEAI_HOST_HAS(&ctx, set_post_process_v4) && ctx.set_post_process_v4 != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, vehicle_3d_create) && ctx.vehicle_3d_create != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, vehicle_3d_step) && ctx.vehicle_3d_step != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, vehicle_3d_get_state) && ctx.vehicle_3d_get_state != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, vehicle_3d_destroy) && ctx.vehicle_3d_destroy != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, camera_rig_3d_create) && ctx.camera_rig_3d_create != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, camera_rig_3d_update) && ctx.camera_rig_3d_update != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, camera_rig_3d_add_trauma) && ctx.camera_rig_3d_add_trauma != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, camera_rig_3d_destroy) && ctx.camera_rig_3d_destroy != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, ik_solve_fabrik_3d) && ctx.ik_solve_fabrik_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, set_time_of_day_3d) && ctx.set_time_of_day_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, audio_set_bus_lowpass) && ctx.audio_set_bus_lowpass != nullptr);
}

void test_v55_vehicle_3d_terrain(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v55_vehicle").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    GeaiTerrainConfig3D tcfg{};
    tcfg.grid_x = 32u;
    tcfg.grid_z = 32u;
    tcfg.cell_size = 2.0f;
    tcfg.max_height = 0.0f;
    tcfg.noise_scale = 0.1f;
    tcfg.octaves = 2u;
    tcfg.seed = 42u;
    tcfg.island_falloff = 0u;

    geai::u32 mesh_id = 0u;
    const geai::u32 terrain_id = ctx.create_terrain_3d(ctx.render_user, &tcfg, &mesh_id);
    CHECK(terrain_id > 0u);

    GeaiVehicleConfig3D vcfg{};
    vcfg.mass = 1200.0f;
    vcfg.wheelbase = 2.6f;
    vcfg.track_width = 1.6f;
    vcfg.max_engine_force = 9500.0f;
    vcfg.brake_force = 12000.0f;
    vcfg.max_steer_rad = 0.55f;
    vcfg.drag_coeff = 0.35f;
    vcfg.downforce_coeff = 0.5f;
    vcfg.lateral_grip = 8.0f;
    vcfg.drift_grip = 3.0f;
    vcfg.suspension_rest = 0.5f;
    vcfg.suspension_stiffness = 35000.0f;
    vcfg.suspension_damping = 4500.0f;
    vcfg.redline_rpm = 7500.0f;
    vcfg.nitro_force = 6000.0f;
    vcfg.nitro_capacity = 100.0f;

    const geai::u32 veh_id = ctx.vehicle_3d_create(ctx.render_user, &vcfg, 0.0f, 0.5f, 0.0f, 0.0f);
    CHECK(veh_id > 0u);

    GeaiVehicleInput3D input{};
    input.throttle = 1.0f;
    input.steer = 0.0f;
    input.brake = 0.0f;
    input.handbrake = 0u;
    input.nitro = 1u;

    GeaiVehicleState3D step_state{};
    for (int i = 0; i < 60; ++i) {
        CHECK(ctx.vehicle_3d_step(ctx.render_user, veh_id, &input, 1.0f / 60.0f, terrain_id, &step_state) == 1);
    }

    CHECK(step_state.speed_mps > 2.0f);
    CHECK(step_state.wheels_grounded > 0u);
    CHECK(step_state.nitro_remaining < 100.0f);

    GeaiVehicleState3D readback{};
    CHECK(ctx.vehicle_3d_get_state(ctx.render_user, veh_id, &readback) == 1);
    CHECK(std::fabs(readback.x - step_state.x) < 1e-4f);
    CHECK(std::fabs(readback.y - step_state.y) < 1e-4f);
    CHECK(std::fabs(readback.z - step_state.z) < 1e-4f);
    CHECK(std::fabs(readback.speed_mps - step_state.speed_mps) < 1e-4f);
    CHECK(readback.wheels_grounded == step_state.wheels_grounded);
    CHECK(std::fabs(readback.nitro_remaining - step_state.nitro_remaining) < 1e-4f);

    CHECK(ctx.vehicle_3d_destroy(ctx.render_user, veh_id) == 1);
}

void test_v55_camera_rig_3d(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v55_camrig").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    GeaiCameraRig3DConfig cfg{};
    cfg.follow_stiffness = 12.0f;
    cfg.follow_damping = 6.0f;
    cfg.orbit_stiffness = 10.0f;
    cfg.orbit_damping = 5.0f;
    cfg.min_pitch = -1.2f;
    cfg.max_pitch = 1.2f;
    cfg.min_distance = 1.5f;
    cfg.max_distance = 25.0f;
    cfg.trauma_decay = 1.0f;
    cfg.max_shake_pos = 0.4f;
    cfg.max_shake_roll_rad = 0.08f;
    cfg.base_fov_deg = 60.0f;

    const geai::u32 rig = ctx.camera_rig_3d_create(ctx.render_user, &cfg);
    CHECK(rig > 0u);

    CHECK(ctx.camera_rig_3d_add_trauma(ctx.render_user, rig, 0.7f, 12.0f) == 1);

    GeaiCameraRig3DState state{};
    for (int i = 0; i < 15; ++i) {
        CHECK(ctx.camera_rig_3d_update(
                  ctx.render_user, rig, 5.0f, 2.0f, 3.0f, 0.0f, 0.25f, 6.0f, 1.0f / 60.0f, 1u, &state) == 1);
    }

    CHECK(std::isfinite(state.pos_x) && std::isfinite(state.pos_y) && std::isfinite(state.pos_z));
    CHECK(vec3_dist(state.look_x, state.look_y, state.look_z, 5.0f, 2.0f, 3.0f) < 6.5f);
    CHECK(state.fov_deg > 60.0f);
    CHECK(state.trauma < 0.7f);
    CHECK(capture.has_camera_3d);

    CHECK(ctx.camera_rig_3d_destroy(ctx.render_user, rig) == 1);
}

void test_v55_fabrik_ik(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v55_fabrik").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    float joints[12] = {
        0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 2.0f, 0.0f,
        0.0f, 3.0f, 0.0f
    };

    const int ok = ctx.ik_solve_fabrik_3d(
        ctx.render_user, joints, 4u, 1.5f, 1.5f, 0.0f, 20u, 0.005f);
    CHECK(ok == 1);

    // Root stays pinned at origin.
    CHECK(vec3_dist(joints[0], joints[1], joints[2], 0.0f, 0.0f, 0.0f) < 1e-3f);

    // End effector reaches target within 0.02m.
    CHECK(vec3_dist(joints[9], joints[10], joints[11], 1.5f, 1.5f, 0.0f) < 0.02f);

    // Segment lengths preserved (~1.0f each).
    for (int i = 0; i < 3; ++i) {
        const float seg_len = vec3_dist(
            joints[i * 3 + 0], joints[i * 3 + 1], joints[i * 3 + 2],
            joints[(i + 1) * 3 + 0], joints[(i + 1) * 3 + 1], joints[(i + 1) * 3 + 2]);
        CHECK(std::fabs(seg_len - 1.0f) < 0.01f);
    }
}

void test_v55_time_of_day_and_weather(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v55_tod").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    // Noon + clear sky
    GeaiTimeOfDay3D noon{};
    noon.hour_of_day = 12.0f;
    noon.weather_type = GEAI_WEATHER_CLEAR;
    noon.wind_angle_rad = 0.0f;
    noon.apply_to_scene = 1u;

    GeaiAtmosphereOut3D out_noon{};
    CHECK(ctx.set_time_of_day_3d(ctx.render_user, &noon, &out_noon) == 1);
    CHECK(out_noon.sun_dir_y > 0.5f);
    CHECK(capture.has_skybox_3d_override && capture.skybox_3d_override.enabled);
    CHECK(capture.has_dir_light_3d_override);

    // Midnight + rain
    GeaiTimeOfDay3D midnight{};
    midnight.hour_of_day = 0.0f;
    midnight.weather_type = GEAI_WEATHER_RAIN;
    midnight.wind_angle_rad = 0.5f;
    midnight.apply_to_scene = 1u;

    GeaiAtmosphereOut3D out_midnight{};
    CHECK(ctx.set_time_of_day_3d(ctx.render_user, &midnight, &out_midnight) == 1);
    CHECK(out_midnight.sun_dir_y < 0.0f);
    CHECK(out_midnight.precipitation > 0.5f);
}

void test_v55_audio_bus_lowpass(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v55_audio_lp").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    ctx.audio_set_bus_lowpass(ctx.render_user, 0u, 800.0f, 0.707f);
    CHECK(capture.anomalies == 0u);

    ctx.audio_set_bus_lowpass(ctx.render_user, 0u, 0.0f, 0.707f);
    CHECK(capture.anomalies == 0u);
}

void test_v55_dx11_ssr_spot_shadow_toon_ink(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v55_render").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);
    capture.last_error.clear();

    GeaiCamera3D cam{};
    cam.px = 0.0f;
    cam.py = 3.2f;
    cam.pz = -7.5f;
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

    // Reflective PBR floor
    GeaiMesh3DPbrInstance floor_inst{};
    floor_inst.mesh_id = GEAI_MESH_PLANE;
    set_identity_mat4(floor_inst.model_mat4);
    floor_inst.model_mat4[0] = 20.0f;
    floor_inst.model_mat4[10] = 20.0f;
    floor_inst.r = 0.75f;
    floor_inst.g = 0.78f;
    floor_inst.b = 0.82f;
    floor_inst.a = 1.0f;
    floor_inst.roughness = 0.08f;
    floor_inst.metallic = 0.9f;
    floor_inst.cast_shadow = 0u;
    ctx.emit_mesh_3d_pbr(ctx.render_user, &floor_inst);

    // Toon-shaded cube with inverted-hull outline
    GeaiMesh3DMaterialExt toon{};
    toon.base.mesh_id = GEAI_MESH_CUBE;
    set_identity_mat4(toon.base.model_mat4);
    toon.base.model_mat4[13] = 1.0f;
    toon.base.r = 0.25f;
    toon.base.g = 0.65f;
    toon.base.b = 0.95f;
    toon.base.a = 1.0f;
    toon.base.roughness = 0.5f;
    toon.base.metallic = 0.1f;
    toon.base.cast_shadow = 1u;
    toon.uv_scale_x = 1.0f;
    toon.uv_scale_y = 1.0f;
    toon.shading_mode = GEAI_SHADING_TOON;
    toon.outline_width = 0.04f;
    ctx.emit_mesh_3d_pbr_v3(ctx.render_user, &toon);

    // Primary spotlight casting shadow
    GeaiSpotLight3D spot{};
    spot.x = 3.0f;
    spot.y = 6.0f;
    spot.z = -3.0f;
    spot.dir_x = -0.35f;
    spot.dir_y = -0.85f;
    spot.dir_z = 0.35f;
    spot.range = 24.0f;
    spot.inner_cos = 0.88f;
    spot.outer_cos = 0.72f;
    spot.r = 1.0f;
    spot.g = 0.95f;
    spot.b = 0.85f;
    spot.intensity = 4.0f;
    ctx.emit_spot_light_3d(ctx.render_user, &spot);

    // PostProcessV4: SSR + spotlight shadow + custom crimson toon ink color
    GeaiPostProcessV4 ppv4{};
    ppv4.base.tonemap_mode = GEAI_TONEMAP_ACES;
    ppv4.base.sharpen_strength = 0.15f;
    ppv4.ssr_intensity = 0.75f;
    ppv4.ssr_max_distance = 18.0f;
    ppv4.ssr_thickness = 0.08f;
    ppv4.ssr_roughness_fade = 0.65f;
    ppv4.toon_outline_r = 0.8f;
    ppv4.toon_outline_g = 0.1f;
    ppv4.toon_outline_b = 0.2f;
    ppv4.spot_shadow_enabled = 1u;
    ctx.set_post_process_v4(ctx.render_user, &ppv4);

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 320u;
    gcfg.height = 180u;
    gcfg.headless = true;
    std::string gpu_err;
    if (!renderer.init(gcfg, gpu_err)) {
        std::cerr << "[SKIP] DX11 init unavailable in test_v55_dx11_ssr_spot_shadow_toon_ink: "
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
    const fs::path tmp_dir = fs::temp_directory_path() / "geai_abi_v55_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    test_abi_v55_contract(tmp_dir);
    test_v55_vehicle_3d_terrain(tmp_dir);
    test_v55_camera_rig_3d(tmp_dir);
    test_v55_fabrik_ik(tmp_dir);
    test_v55_time_of_day_and_weather(tmp_dir);
    test_v55_audio_bus_lowpass(tmp_dir);
    test_v55_dx11_ssr_spot_shadow_toon_ink(tmp_dir);

    fs::remove_all(tmp_dir, ec);
    return test::finish("test_abi_v55");
}
