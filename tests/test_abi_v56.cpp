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

void test_abi_v56_contract(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v56_contract").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    static_assert(GEAI_MODULE_API_VERSION == 5u, "Expected ABI major version 5");
    static_assert(GEAI_MODULE_ABI_MINOR >= 6u, "Expected ABI minor version >= 6");

    CHECK(ctx.api_version == 5u);
    CHECK(ctx.abi_minor >= 6u);
    CHECK(ctx.struct_size >= static_cast<uint32_t>(sizeof(GeaiHostContext)));

    // Verify all 16 new ABI v5.6 callbacks pass GEAI_HOST_HAS and are non-null.
    CHECK(GEAI_HOST_HAS(&ctx, mesh_lod_group_create) && ctx.mesh_lod_group_create != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, emit_mesh_3d_lod) && ctx.emit_mesh_3d_lod != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, mesh_lod_group_destroy) && ctx.mesh_lod_group_destroy != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, verlet_chain_3d_create) && ctx.verlet_chain_3d_create != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, verlet_chain_3d_set_pin) && ctx.verlet_chain_3d_set_pin != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, verlet_chain_3d_step) && ctx.verlet_chain_3d_step != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, verlet_chain_3d_destroy) && ctx.verlet_chain_3d_destroy != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, step_atmosphere_3d) && ctx.step_atmosphere_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, net_udp_bind) && ctx.net_udp_bind != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, net_udp_send) && ctx.net_udp_send != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, net_udp_recv) && ctx.net_udp_recv != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, net_udp_close) && ctx.net_udp_close != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, net_rollback_create) && ctx.net_rollback_create != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, net_rollback_submit_input) && ctx.net_rollback_submit_input != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, net_rollback_step) && ctx.net_rollback_step != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, net_rollback_destroy) && ctx.net_rollback_destroy != nullptr);
}

void test_v56_mesh_lod_and_frustum_culling(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v56_lod").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    GeaiCamera3D cam{};
    cam.px = 0.0f;
    cam.py = 0.0f;
    cam.pz = 0.0f;
    cam.tx = 0.0f;
    cam.ty = 0.0f;
    cam.tz = 1.0f;
    cam.ux = 0.0f;
    cam.uy = 1.0f;
    cam.uz = 0.0f;
    cam.fov_deg = 60.0f;
    cam.near_z = 0.1f;
    cam.far_z = 100.0f;
    ctx.set_camera_3d(ctx.render_user, &cam);

    GeaiMeshLodGroup3D lod_desc{};
    lod_desc.lod_mesh_ids[0] = GEAI_MESH_SPHERE;
    lod_desc.lod_mesh_ids[1] = GEAI_MESH_CUBE;
    lod_desc.lod_mesh_ids[2] = GEAI_MESH_PLANE;
    lod_desc.lod_distances[0] = 10.0f;
    lod_desc.lod_distances[1] = 25.0f;
    lod_desc.lod_distances[2] = 60.0f;
    lod_desc.lod_count = 3u;
    lod_desc.hysteresis = 1.5f;

    const geai::u32 lod_group = ctx.mesh_lod_group_create(ctx.render_user, &lod_desc);
    CHECK(lod_group > 0u);

    GeaiMesh3DMaterialExt ext{};
    set_identity_mat4(ext.base.model_mat4);
    ext.base.r = 0.8f;
    ext.base.g = 0.8f;
    ext.base.b = 0.8f;
    ext.base.a = 1.0f;
    ext.base.roughness = 0.5f;
    ext.base.metallic = 0.0f;
    ext.uv_scale_x = 1.0f;
    ext.uv_scale_y = 1.0f;
    ext.shading_mode = GEAI_SHADING_PBR;

    // In front at z = 5 -> LOD 0
    ext.base.model_mat4[14] = 5.0f;
    geai::u32 selected_lod = 99u;
    CHECK(ctx.emit_mesh_3d_lod(ctx.render_user, lod_group, &ext, 1.0f, &selected_lod) == 1);
    CHECK(selected_lod == 0u);

    // In front at z = 18 -> LOD 1
    ext.base.model_mat4[14] = 18.0f;
    selected_lod = 99u;
    CHECK(ctx.emit_mesh_3d_lod(ctx.render_user, lod_group, &ext, 1.0f, &selected_lod) == 1);
    CHECK(selected_lod == 1u);

    // Behind camera at z = -40 -> auto frustum culled (returns 0)
    ext.base.model_mat4[14] = -40.0f;
    selected_lod = 99u;
    CHECK(ctx.emit_mesh_3d_lod(ctx.render_user, lod_group, &ext, 1.0f, &selected_lod) == 0);

    CHECK(ctx.mesh_lod_group_destroy(ctx.render_user, lod_group) == 1);
}

void test_v56_verlet_chain_3d(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v56_verlet").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    constexpr geai::u32 kNodes = 6u;
    float nodes[kNodes * 3u] = {};
    for (geai::u32 i = 0u; i < kNodes; ++i) {
        nodes[i * 3u + 0u] = static_cast<float>(i);
        nodes[i * 3u + 1u] = 5.0f;
        nodes[i * 3u + 2u] = 0.0f;
    }

    const geai::u32 chain_id =
        ctx.verlet_chain_3d_create(ctx.render_user, nodes, kNodes, -9.81f, 0.98f, 4u);
    CHECK(chain_id > 0u);
    CHECK(ctx.verlet_chain_3d_set_pin(ctx.render_user, chain_id, 0u, 1u, 0.0f, 5.0f, 0.0f) == 1);

    float out_nodes[kNodes * 3u] = {};
    for (int step = 0; step < 30; ++step) {
        CHECK(ctx.verlet_chain_3d_step(
                  ctx.render_user, chain_id, 1.0f / 60.0f, out_nodes, kNodes) == 1);
    }

    // Node 0 stays pinned at (0, 5, 0)
    CHECK(vec3_dist(out_nodes[0], out_nodes[1], out_nodes[2], 0.0f, 5.0f, 0.0f) < 1e-3f);

    // Tail node 5 has dropped under gravity
    CHECK(out_nodes[(kNodes - 1u) * 3u + 1u] < 4.5f);

    // All coordinates are finite
    for (geai::u32 i = 0u; i < kNodes * 3u; ++i) {
        CHECK(std::isfinite(out_nodes[i]));
    }

    CHECK(ctx.verlet_chain_3d_destroy(ctx.render_user, chain_id) == 1);
}

void test_v56_step_atmosphere_3d(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v56_atmo").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    GeaiTimeOfDay3D noon{};
    noon.hour_of_day = 12.0f;
    noon.weather_type = GEAI_WEATHER_CLEAR;
    noon.wind_angle_rad = 0.0f;
    noon.apply_to_scene = 1u;

    GeaiAtmosphereOut3D out_init{};
    CHECK(ctx.set_time_of_day_3d(ctx.render_user, &noon, &out_init) == 1);

    GeaiAtmosphereOut3D out_atmo{};
    for (int i = 0; i < 10; ++i) {
        CHECK(ctx.step_atmosphere_3d(
                  ctx.render_user,
                  1.0f / 60.0f,
                  24.0f,
                  GEAI_WEATHER_STORM,
                  0.5f,
                  1u,
                  &out_atmo) == 1);
    }

    CHECK(out_atmo.precipitation > 0.0f);
    CHECK(capture.has_skybox_3d_override && capture.skybox_3d_override.enabled);
}

void test_v56_udp_and_rollback(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v56_net").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    // Loopback UDP send/recv roundtrip
    constexpr uint16_t kRecvPort = 45123u;
    const geai::u32 sender = ctx.net_udp_bind(ctx.render_user, 0u);
    const geai::u32 receiver = ctx.net_udp_bind(ctx.render_user, kRecvPort);
    CHECK(sender > 0u);
    CHECK(receiver > 0u);

    const char send_payload[12] = {
        'G', 'E', 'A', 'I', '_', 'V', '5', '6', '_', 'U', 'D', 'P'
    };
    CHECK(ctx.net_udp_send(
              ctx.render_user,
              sender,
              "127.0.0.1",
              kRecvPort,
              42u,
              7u,
              send_payload,
              static_cast<uint32_t>(sizeof(send_payload))) == 1);

    GeaiNetPacketOut pkt{};
    char recv_payload[64] = {};
    int got = 0;
    for (int attempt = 0; attempt < 200 && got == 0; ++attempt) {
        got = ctx.net_udp_recv(
            ctx.render_user,
            receiver,
            &pkt,
            recv_payload,
            static_cast<uint32_t>(sizeof(recv_payload)));
    }
    CHECK(got == 1);
    CHECK(pkt.msg_type == 42u);
    CHECK(pkt.seq == 7u);
    CHECK(pkt.payload_bytes == sizeof(send_payload));
    CHECK(std::memcmp(recv_payload, send_payload, sizeof(send_payload)) == 0);

    CHECK(ctx.net_udp_close(ctx.render_user, sender) == 1);
    CHECK(ctx.net_udp_close(ctx.render_user, receiver) == 1);

    // Deterministic 2-player rollback session
    const geai::u32 session = ctx.net_rollback_create(ctx.render_user, 2u, 2u, 8u);
    CHECK(session > 0u);

    geai::u32 out_frame = 0u;
    geai::u32 out_rollbacks = 0u;
    geai::u32 out_desyncs = 0u;
    for (geai::u32 f = 0u; f < 5u; ++f) {
        CHECK(ctx.net_rollback_submit_input(
                  ctx.render_user, session, f, 0u, 1u << (f & 3u), 0.5f, 0.0f, 0u) == 1);
        CHECK(ctx.net_rollback_submit_input(
                  ctx.render_user, session, f, 1u, 1u << ((f + 1u) & 3u), -0.5f, 0.25f, 1u) == 1);
        CHECK(ctx.net_rollback_step(
                  ctx.render_user, session, &out_frame, &out_rollbacks, &out_desyncs) == 1);
    }

    CHECK(out_frame >= 5u);
    CHECK(ctx.net_rollback_destroy(ctx.render_user, session) == 1);
}

void test_v56_audio_per_bus_lowpass(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v56_audio_lp").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    for (geai::u32 bus = 0u; bus < 4u; ++bus) {
        ctx.audio_set_bus_lowpass(ctx.render_user, bus, 800.0f + static_cast<float>(bus) * 200.0f, 0.707f);
    }
    CHECK(capture.anomalies == 0u);

    for (geai::u32 bus = 0u; bus < 4u; ++bus) {
        ctx.audio_set_bus_lowpass(ctx.render_user, bus, 0.0f, 0.707f);
    }
    CHECK(capture.anomalies == 0u);
}

void test_v56_dx11_foliage_and_terrain_splat(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v56_render").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);
    capture.last_error.clear();

    // Advance atmosphere so env_time_sec > 0 for wind-swaying foliage.
    GeaiAtmosphereOut3D out_atmo{};
    CHECK(ctx.step_atmosphere_3d(
              ctx.render_user, 0.25f, 120.0f, GEAI_WEATHER_CLEAR, 1.0f, 1u, &out_atmo) == 1);

    GeaiCamera3D cam{};
    cam.px = 0.0f;
    cam.py = 3.5f;
    cam.pz = -8.0f;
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

    // Terrain with height/slope triplanar splatting shader.
    GeaiTerrainConfig3D tcfg{};
    tcfg.grid_x = 16u;
    tcfg.grid_z = 16u;
    tcfg.cell_size = 1.5f;
    tcfg.max_height = 3.0f;
    tcfg.noise_scale = 0.15f;
    tcfg.octaves = 2u;
    tcfg.seed = 77u;
    tcfg.island_falloff = 0u;
    geai::u32 terrain_mesh_id = 0u;
    const geai::u32 terrain_id = ctx.create_terrain_3d(ctx.render_user, &tcfg, &terrain_mesh_id);
    CHECK(terrain_id > 0u);
    CHECK(terrain_mesh_id > 0u);

    GeaiMesh3DMaterialExt terrain{};
    terrain.base.mesh_id = terrain_mesh_id;
    set_identity_mat4(terrain.base.model_mat4);
    terrain.base.r = 1.0f;
    terrain.base.g = 1.0f;
    terrain.base.b = 1.0f;
    terrain.base.a = 1.0f;
    terrain.base.roughness = 0.85f;
    terrain.base.metallic = 0.0f;
    terrain.base.cast_shadow = 0u;
    terrain.uv_scale_x = 1.0f;
    terrain.uv_scale_y = 1.0f;
    terrain.shading_mode = GEAI_SHADING_TERRAIN_SPLAT;
    ctx.emit_mesh_3d_pbr_v3(ctx.render_user, &terrain);

    // Foliage mesh with wind-sway & subsurface translucency shader.
    GeaiMesh3DMaterialExt foliage{};
    foliage.base.mesh_id = GEAI_MESH_CONE;
    set_identity_mat4(foliage.base.model_mat4);
    foliage.base.model_mat4[0] = 1.8f;
    foliage.base.model_mat4[5] = 2.6f;
    foliage.base.model_mat4[10] = 1.8f;
    foliage.base.model_mat4[13] = 2.0f;
    foliage.base.r = 0.22f;
    foliage.base.g = 0.58f;
    foliage.base.b = 0.18f;
    foliage.base.a = 1.0f;
    foliage.base.roughness = 0.65f;
    foliage.base.metallic = 0.0f;
    foliage.base.cast_shadow = 1u;
    foliage.uv_scale_x = 1.0f;
    foliage.uv_scale_y = 1.0f;
    foliage.shading_mode = GEAI_SHADING_FOLIAGE;
    ctx.emit_mesh_3d_pbr_v3(ctx.render_user, &foliage);

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 320u;
    gcfg.height = 180u;
    gcfg.headless = true;
    std::string gpu_err;
    if (!renderer.init(gcfg, gpu_err)) {
        std::cerr << "[SKIP] DX11 init unavailable in test_v56_dx11_foliage_and_terrain_splat: "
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
    const fs::path tmp_dir = fs::temp_directory_path() / "geai_abi_v56_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    test_abi_v56_contract(tmp_dir);
    test_v56_mesh_lod_and_frustum_culling(tmp_dir);
    test_v56_verlet_chain_3d(tmp_dir);
    test_v56_step_atmosphere_3d(tmp_dir);
    test_v56_udp_and_rollback(tmp_dir);
    test_v56_audio_per_bus_lowpass(tmp_dir);
    test_v56_dx11_foliage_and_terrain_splat(tmp_dir);

    fs::remove_all(tmp_dir, ec);
    return test::finish("test_abi_v56");
}
