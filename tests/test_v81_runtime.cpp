#include "test_support.hpp"

#include "agent/host_bridge.hpp"
#include "geai/gltf.hpp"
#include "geai/image.hpp"
#include "geai/pak_archive.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

void test_v10_spot_lights_and_bloom_pyramid(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v10_spot").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    CHECK(ctx.emit_spot_light_3d != nullptr);
    CHECK(ctx.set_camera_3d != nullptr);
    CHECK(ctx.emit_mesh_3d_pbr != nullptr);
    CHECK(ctx.set_post_process_v2 != nullptr);
    CHECK(ctx.get_last_error != nullptr);

    capture.last_error.clear();

    GeaiCamera3D cam{};
    cam.px = 0.0f;
    cam.py = 4.0f;
    cam.pz = -8.0f;
    cam.tx = 0.0f;
    cam.ty = 1.0f;
    cam.tz = 0.0f;
    cam.ux = 0.0f;
    cam.uy = 1.0f;
    cam.uz = 0.0f;
    cam.fov_deg = 55.0f;
    cam.near_z = 0.1f;
    cam.far_z = 100.0f;
    ctx.set_camera_3d(ctx.render_user, &cam);

    // Lit PBR floor plane
    GeaiMesh3DPbrInstance floor_inst{};
    floor_inst.mesh_id = GEAI_MESH_PLANE;
    floor_inst.model_mat4[0] = 20.0f;
    floor_inst.model_mat4[5] = 1.0f;
    floor_inst.model_mat4[10] = 20.0f;
    floor_inst.model_mat4[15] = 1.0f;
    floor_inst.r = 0.65f;
    floor_inst.g = 0.68f;
    floor_inst.b = 0.72f;
    floor_inst.a = 1.0f;
    floor_inst.roughness = 0.85f;
    floor_inst.metallic = 0.05f;
    floor_inst.cast_shadow = 0u;
    ctx.emit_mesh_3d_pbr(ctx.render_user, &floor_inst);

    // Lit PBR cube
    GeaiMesh3DPbrInstance cube_inst{};
    cube_inst.mesh_id = GEAI_MESH_CUBE;
    cube_inst.model_mat4[0] = 2.0f;
    cube_inst.model_mat4[5] = 2.0f;
    cube_inst.model_mat4[10] = 2.0f;
    cube_inst.model_mat4[13] = 1.0f;
    cube_inst.model_mat4[15] = 1.0f;
    cube_inst.r = 0.90f;
    cube_inst.g = 0.90f;
    cube_inst.b = 0.92f;
    cube_inst.a = 1.0f;
    cube_inst.roughness = 0.4f;
    cube_inst.metallic = 0.15f;
    cube_inst.emissive = 0.05f;
    cube_inst.cast_shadow = 1u;
    ctx.emit_mesh_3d_pbr(ctx.render_user, &cube_inst);

    // Warm spotlight
    GeaiSpotLight3D warm_spot{};
    warm_spot.x = -2.5f;
    warm_spot.y = 5.0f;
    warm_spot.z = -2.0f;
    warm_spot.dir_x = 0.42f;
    warm_spot.dir_y = -0.84f;
    warm_spot.dir_z = 0.34f;
    warm_spot.range = 18.0f;
    warm_spot.inner_cos = 0.90f;
    warm_spot.outer_cos = 0.75f;
    warm_spot.r = 1.0f;
    warm_spot.g = 0.72f;
    warm_spot.b = 0.38f;
    warm_spot.intensity = 6.0f;
    ctx.emit_spot_light_3d(ctx.render_user, &warm_spot);

    // Cyan spotlight
    GeaiSpotLight3D cyan_spot{};
    cyan_spot.x = 2.5f;
    cyan_spot.y = 5.0f;
    cyan_spot.z = -2.0f;
    cyan_spot.dir_x = -0.42f;
    cyan_spot.dir_y = -0.84f;
    cyan_spot.dir_z = 0.34f;
    cyan_spot.range = 18.0f;
    cyan_spot.inner_cos = 0.90f;
    cyan_spot.outer_cos = 0.75f;
    cyan_spot.r = 0.25f;
    cyan_spot.g = 0.85f;
    cyan_spot.b = 1.0f;
    cyan_spot.intensity = 6.0f;
    ctx.emit_spot_light_3d(ctx.render_user, &cyan_spot);

    CHECK(capture.spot_lights_3d.size() == 2u);

    GeaiPostProcessV2 pp{};
    pp.enable_bloom = 1u;
    pp.bloom_threshold = 0.75f;
    pp.bloom_intensity = 0.65f;
    pp.exposure = 1.15f;
    pp.vignette = 0.20f;
    pp.ssao_strength = 0.25f;
    pp.saturation = 1.0f;
    pp.contrast = 1.0f;
    ctx.set_post_process_v2(ctx.render_user, &pp);

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 320u;
    gcfg.height = 180u;
    gcfg.headless = true;
    std::string gpu_err;
    if (!renderer.init(gcfg, gpu_err)) {
        std::cerr << "[SKIP] DX11 init unavailable in test_v10_spot_lights_and_bloom_pyramid: "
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
    CHECK(std::string(ctx.get_last_error(ctx.render_user)).empty());

    renderer.shutdown();
}

void test_v10_capsule_and_character_controller(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v10_char").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    CHECK(ctx.physics_3d_add_capsule != nullptr);
    CHECK(ctx.physics_3d_remove_body != nullptr);
    CHECK(ctx.character_3d_move_and_slide != nullptr);

    ctx.physics_3d_clear(ctx.render_user);

    // Floor, wall at x=3..4, and low 0.25 step ledge at x=-4..-2
    (void)ctx.physics_3d_add_box(ctx.render_user, -20.0f, -1.0f, -20.0f, 20.0f, 0.0f, 20.0f, 1u);
    (void)ctx.physics_3d_add_box(ctx.render_user, 3.0f, 0.0f, -5.0f, 4.0f, 4.0f, 5.0f, 1u);
    (void)ctx.physics_3d_add_box(ctx.render_user, -4.0f, 0.0f, -2.0f, -2.0f, 0.25f, 2.0f, 1u);

    // Capsule body creation & removal
    const geai::u32 capsule_id = ctx.physics_3d_add_capsule(
        ctx.render_user, 0.0f, 3.0f, 0.0f, 0.4f, 0.5f, 1.0f, 1u);
    CHECK(capsule_id != 0xFFFFFFFFu);
    CHECK(ctx.physics_3d_remove_body(ctx.render_user, capsule_id) == 1);
    CHECK(ctx.physics_3d_remove_body(ctx.render_user, capsule_id) == 0);

    constexpr float kRadius = 0.4f;
    constexpr float kHalfHeight = 0.5f;
    constexpr float kDt = 1.0f / 60.0f;
    constexpr float kGravity = -9.81f;
    constexpr float kStepHeight = 0.35f;

    // 1. Falling onto the floor
    float floor_y = 0.0f;
    {
        GeaiCharMoveResult3D res{};
        float x = 0.0f;
        float y = 2.0f;
        float z = 0.0f;
        float vy = -2.0f;
        for (int i = 0; i < 60; ++i) {
            const int ok = ctx.character_3d_move_and_slide(
                ctx.render_user,
                x, y, z,
                0.0f, vy, 0.0f,
                kRadius, kHalfHeight,
                kDt, kGravity, kStepHeight,
                1u, &res);
            CHECK(ok == 1);
            x = res.x;
            y = res.y;
            z = res.z;
            vy = res.vy;
            if (res.grounded == 1u) {
                break;
            }
        }
        CHECK(res.grounded == 1u);
        CHECK(res.vy == 0.0f);
        floor_y = res.y;
    }

    // 2. Walking diagonally into the wall at x=3 and sliding along +Z
    {
        const float start_z = 0.0f;
        float x = 2.4f;
        float y = floor_y;
        float z = start_z;
        float vy = 0.0f;
        GeaiCharMoveResult3D res{};
        for (int i = 0; i < 15; ++i) {
            const int ok = ctx.character_3d_move_and_slide(
                ctx.render_user,
                x, y, z,
                6.0f, vy, 4.0f,
                kRadius, kHalfHeight,
                kDt, kGravity, kStepHeight,
                1u, &res);
            CHECK(ok == 1);
            x = res.x;
            y = res.y;
            z = res.z;
            vy = res.vy;
        }
        CHECK(res.hit_wall == 1u);
        CHECK(res.x < 3.0f);
        CHECK(res.z > start_z);
    }

    // 3. Walking onto the 0.25 step ledge with step_height=0.35f
    {
        float x = -1.4f;
        float y = floor_y;
        float z = 0.0f;
        float vy = 0.0f;
        GeaiCharMoveResult3D res{};
        for (int i = 0; i < 20; ++i) {
            const int ok = ctx.character_3d_move_and_slide(
                ctx.render_user,
                x, y, z,
                -4.0f, vy, 0.0f,
                kRadius, kHalfHeight,
                kDt, kGravity, kStepHeight,
                1u, &res);
            CHECK(ok == 1);
            x = res.x;
            y = res.y;
            z = res.z;
            vy = res.vy;
        }
        CHECK(res.y >= floor_y + 0.24f);
        CHECK(res.y >= 0.24f);
    }
}

void test_v10_blend_glb_animations_guard(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v10_anim").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    CHECK(ctx.blend_glb_animations != nullptr);
    CHECK(ctx.get_last_error != nullptr);

    capture.last_error.clear();
    float out_bones[16]{};
    const geai::u32 blended = ctx.blend_glb_animations(
        ctx.render_user, 9999u, 0u, 0.0f, 1u, 0.5f, 0.5f, 1u, out_bones, 1u);
    CHECK(blended == 0u);
    CHECK(!std::string(ctx.get_last_error(ctx.render_user)).empty());
}

void test_host_asset_sandboxing(const std::filesystem::path& tmp_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto write_bytes = [](const fs::path& p, const void* data, size_t n) {
        std::error_code wec;
        fs::create_directories(p.parent_path(), wec);
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
        out.flush();
    };
    auto make_minimal_wav = []() {
        std::vector<geai::u8> w(48u, 0u);
        auto put_u16 = [&](size_t off, geai::u16 v) { std::memcpy(w.data() + off, &v, 2u); };
        auto put_u32 = [&](size_t off, geai::u32 v) { std::memcpy(w.data() + off, &v, 4u); };
        std::memcpy(w.data() + 0u, "RIFF", 4u);
        put_u32(4u, 40u);
        std::memcpy(w.data() + 8u, "WAVE", 4u);
        std::memcpy(w.data() + 12u, "fmt ", 4u);
        put_u32(16u, 16u);
        put_u16(20u, 1u);
        put_u16(22u, 1u);
        put_u32(24u, 22050u);
        put_u32(28u, 44100u);
        put_u16(32u, 2u);
        put_u16(34u, 16u);
        std::memcpy(w.data() + 36u, "data", 4u);
        put_u32(40u, 4u);
        return w;
    };

    const fs::path sandbox_dir = tmp_dir / "sandbox";
    const fs::path outside_dir = tmp_dir / "outside";
    const fs::path prefix_evil_dir = fs::path(sandbox_dir.string() + "_evil");
    fs::create_directories(sandbox_dir, ec);
    fs::create_directories(outside_dir, ec);
    fs::create_directories(prefix_evil_dir, ec);

    const std::vector<geai::u8> rgb24(4u * 4u * 3u, 180u);
    const std::vector<geai::u8> png_bytes = geai::observer::encode_png(rgb24.data(), 4u, 4u);
    const std::string obj_text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    const std::vector<geai::u8> glb_bytes = geai::gltf::build_test_pbr_skinned_glb();
    const std::vector<geai::u8> wav_bytes = make_minimal_wav();
    const std::string imap_text = "{\"name\":\"sb_map\",\"actions\":{\"jump\":[\"Space\"]}}";

    std::vector<geai::u8> pak_bytes;
    {
        geai::pak::PakWriter pw;
        CHECK(pw.add_memory("vfs/pak_tex.png", png_bytes.data(), png_bytes.size()));
        const fs::path tmp_pak = outside_dir / "tmp_seed.gpak";
        std::string perr;
        CHECK(pw.write_to_file(tmp_pak.string(), perr));
        std::ifstream in(tmp_pak, std::ios::binary | std::ios::ate);
        const auto sz = static_cast<size_t>(in.tellg());
        in.seekg(0, std::ios::beg);
        pak_bytes.resize(sz);
        in.read(reinterpret_cast<char*>(pak_bytes.data()), static_cast<std::streamsize>(sz));
    }

    for (const fs::path& d : {sandbox_dir, outside_dir}) {
        write_bytes(d / "tex.png", png_bytes.data(), png_bytes.size());
        write_bytes(d / "tri.obj", obj_text.data(), obj_text.size());
        write_bytes(d / "hero.glb", glb_bytes.data(), glb_bytes.size());
        write_bytes(d / "beep.wav", wav_bytes.data(), wav_bytes.size());
        write_bytes(d / "pack.gpak", pak_bytes.data(), pak_bytes.size());
        write_bytes(d / "imap.json", imap_text.data(), imap_text.size());
    }
    write_bytes(prefix_evil_dir / "tex.png", png_bytes.data(), png_bytes.size());

    geai::agent::FrameCaptureBuffer sb_cap{};
    sb_cap.asset_root = sandbox_dir.string();
    GeaiHostContext sb_ctx{};
    geai::agent::init_host_context(sb_ctx, sb_cap);

    auto check_all_rejected = [&](const std::string& p_tex,
                                  const std::string& p_obj,
                                  const std::string& p_glb,
                                  const std::string& p_wav,
                                  const std::string& p_pak,
                                  const std::string& p_map) {
        GeaiGlbSceneInfo info{};
        sb_cap.last_error.clear();
        CHECK(sb_ctx.load_texture_png(sb_ctx.render_user, p_tex.c_str(), 0u) == 0u);
        CHECK(!std::string(sb_ctx.get_last_error(sb_ctx.render_user)).empty());
        sb_cap.last_error.clear();
        CHECK(sb_ctx.load_mesh_obj(sb_ctx.render_user, p_obj.c_str(), 1.0f, 1.0f, 1.0f) == 0u);
        CHECK(!std::string(sb_ctx.get_last_error(sb_ctx.render_user)).empty());
        sb_cap.last_error.clear();
        CHECK(sb_ctx.load_mesh_glb(sb_ctx.render_user, p_glb.c_str()) == 0u);
        CHECK(!std::string(sb_ctx.get_last_error(sb_ctx.render_user)).empty());
        sb_cap.last_error.clear();
        CHECK(sb_ctx.load_glb_scene(sb_ctx.render_user, p_glb.c_str(), &info) == 0u);
        CHECK(!std::string(sb_ctx.get_last_error(sb_ctx.render_user)).empty());
        sb_cap.last_error.clear();
        CHECK(sb_ctx.load_wav_clip(sb_ctx.render_user, p_wav.c_str()) == 0u);
        CHECK(!std::string(sb_ctx.get_last_error(sb_ctx.render_user)).empty());
        sb_cap.last_error.clear();
        CHECK(sb_ctx.mount_pak(sb_ctx.render_user, p_pak.c_str()) != 0);
        CHECK(!std::string(sb_ctx.get_last_error(sb_ctx.render_user)).empty());
        sb_cap.last_error.clear();
        CHECK(sb_ctx.load_input_map(sb_ctx.render_user, p_map.c_str()) != 0);
        CHECK(!std::string(sb_ctx.get_last_error(sb_ctx.render_user)).empty());
    };

    check_all_rejected("../outside/tex.png", "../outside/tri.obj", "../outside/hero.glb",
                       "../outside/beep.wav", "../outside/pack.gpak", "../outside/imap.json");
    check_all_rejected((outside_dir / "tex.png").string(), (outside_dir / "tri.obj").string(),
                       (outside_dir / "hero.glb").string(), (outside_dir / "beep.wav").string(),
                       (outside_dir / "pack.gpak").string(), (outside_dir / "imap.json").string());
    check_all_rejected((prefix_evil_dir / "tex.png").string(), (prefix_evil_dir / "tri.obj").string(),
                       (prefix_evil_dir / "hero.glb").string(), (prefix_evil_dir / "beep.wav").string(),
                       (prefix_evil_dir / "pack.gpak").string(), (prefix_evil_dir / "imap.json").string());
    check_all_rejected("\\\\localhost\\c$\\secret.png", "CON.obj", "nul/hero.glb",
                       "bad./beep.wav", "bad /pack.gpak", "sub/PRN.json");

    CHECK(sb_ctx.load_texture_png(sb_ctx.render_user, "tex.png", 0u) != 0u);
    CHECK(sb_ctx.load_mesh_obj(sb_ctx.render_user, "tri.obj", 1.0f, 1.0f, 1.0f) >= 100u);
    CHECK(sb_ctx.load_mesh_glb(sb_ctx.render_user, "hero.glb") >= 100u);
    GeaiGlbSceneInfo ok_info{};
    CHECK(sb_ctx.load_glb_scene(sb_ctx.render_user, (sandbox_dir / "hero.glb").string().c_str(), &ok_info) != 0u);
    CHECK(sb_ctx.load_wav_clip(sb_ctx.render_user, "beep.wav") != 0u);
    CHECK(sb_ctx.mount_pak(sb_ctx.render_user, "pack.gpak") == 0);
    CHECK(sb_ctx.load_input_map(sb_ctx.render_user, "imap.json") == 0);
    CHECK(sb_ctx.load_texture_png(sb_ctx.render_user, "vfs/pak_tex.png", 1u) != 0u);
}

void test_v101_physics_rotation_torque_sleep_contacts(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v101_phys").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    CHECK(ctx.abi_minor >= 1u);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_poll_contacts));
    CHECK(ctx.physics_3d_get_body_rot != nullptr);
    CHECK(ctx.physics_3d_set_body_rot != nullptr);
    CHECK(ctx.physics_3d_get_body_ang_vel != nullptr);
    CHECK(ctx.physics_3d_set_body_ang_vel != nullptr);
    CHECK(ctx.physics_3d_apply_impulse_at_point != nullptr);
    CHECK(ctx.physics_3d_set_body_sleeping != nullptr);
    CHECK(ctx.physics_3d_is_body_sleeping != nullptr);
    CHECK(ctx.physics_3d_poll_contacts != nullptr);

    ctx.physics_3d_clear(ctx.render_user);

    // Static floor box [-20,-1,-20] to [20,0,20]
    (void)ctx.physics_3d_add_box(
        ctx.render_user, -20.0f, -1.0f, -20.0f, 20.0f, 0.0f, 20.0f, 1u);

    // Dynamic box at (0, 1.5, 0) with half-extents (0.5, 0.5, 0.5), mass = 2.0f
    const geai::u32 box_id = ctx.physics_3d_add_dynamic_box(
        ctx.render_user, 0.0f, 1.5f, 0.0f, 0.5f, 0.5f, 0.5f, 2.0f, 1u);
    CHECK(box_id != 0xFFFFFFFFu);

    // Off-center impulse above center of mass -> induces angular velocity around Z
    CHECK(ctx.physics_3d_apply_impulse_at_point(
              ctx.render_user, box_id, 4.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f) == 1);

    float wx = 0.0f, wy = 0.0f, wz = 0.0f;
    CHECK(ctx.physics_3d_get_body_ang_vel(ctx.render_user, box_id, &wx, &wy, &wz) == 1);
    CHECK(std::fabs(wz) > 0.1f);

    // Step 60 ticks and accumulate observed contacts during fall/landing
    geai::u32 total_contacts = 0u;
    GeaiPhysicsContact3D contacts[16]{};
    for (int i = 0; i < 60; ++i) {
        ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, -9.8f);
        total_contacts += ctx.physics_3d_poll_contacts(ctx.render_user, contacts, 16u);
    }

    float qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
    CHECK(ctx.physics_3d_get_body_rot(ctx.render_user, box_id, &qx, &qy, &qz, &qw) == 1);
    const float qlen = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    CHECK(std::fabs(qlen - 1.0f) < 1e-3f);
    CHECK(std::fabs(qw) < 0.9999f);
    CHECK(total_contacts >= 1u);

    // Sleep / wake behavior
    CHECK(ctx.physics_3d_set_body_sleeping(ctx.render_user, box_id, 1u) == 1);
    CHECK(ctx.physics_3d_is_body_sleeping(ctx.render_user, box_id) == 1);
    CHECK(ctx.physics_3d_apply_impulse_at_point(
              ctx.render_user, box_id, 1.0f, 0.0f, 0.0f, 0.0f, 1.5f, 0.0f) == 1);
    CHECK(ctx.physics_3d_is_body_sleeping(ctx.render_user, box_id) == 0);
}

void test_v101_world_to_screen_pbr_v3_and_ui(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v101_render").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    CHECK(ctx.abi_minor >= 1u);
    CHECK(GEAI_HOST_HAS(&ctx, world_to_screen_3d));
    CHECK(GEAI_HOST_HAS(&ctx, emit_mesh_3d_pbr_v3));
    CHECK(GEAI_HOST_HAS(&ctx, measure_text));
    CHECK(GEAI_HOST_HAS(&ctx, emit_text_ex));
    CHECK(GEAI_HOST_HAS(&ctx, emit_ui_image));
    CHECK(ctx.world_to_screen_3d != nullptr);
    CHECK(ctx.emit_mesh_3d_pbr_v3 != nullptr);
    CHECK(ctx.measure_text != nullptr);
    CHECK(ctx.emit_text_ex != nullptr);
    CHECK(ctx.emit_ui_image != nullptr);

    GeaiCamera3D cam{};
    cam.px = 0.0f;
    cam.py = 2.0f;
    cam.pz = -6.0f;
    cam.tx = 0.0f;
    cam.ty = 1.0f;
    cam.tz = 0.0f;
    cam.ux = 0.0f;
    cam.uy = 1.0f;
    cam.uz = 0.0f;
    cam.fov_deg = 55.0f;
    cam.near_z = 0.1f;
    cam.far_z = 100.0f;
    ctx.set_camera_3d(ctx.render_user, &cam);

    float sx = 0.0f, sy = 0.0f, ndc_z = -1.0f;
    CHECK(ctx.world_to_screen_3d(ctx.render_user, 0.0f, 1.0f, 0.0f, &sx, &sy, &ndc_z) == 1);
    CHECK(std::fabs(sx - 320.0f) <= 5.0f);
    CHECK(std::fabs(sy - 180.0f) <= 5.0f);
    CHECK(ndc_z >= 0.0f && ndc_z <= 1.0f);

    // Point behind camera must fail projection
    CHECK(ctx.world_to_screen_3d(ctx.render_user, 0.0f, 1.0f, -20.0f, &sx, &sy, &ndc_z) == 0);

    // Mesh 1: TOON shaded cube with UV scale and outline
    GeaiMesh3DMaterialExt toon_mesh{};
    toon_mesh.base.mesh_id = GEAI_MESH_CUBE;
    toon_mesh.base.model_mat4[0] = 1.8f;
    toon_mesh.base.model_mat4[5] = 1.8f;
    toon_mesh.base.model_mat4[10] = 1.8f;
    toon_mesh.base.model_mat4[12] = -1.4f;
    toon_mesh.base.model_mat4[13] = 1.0f;
    toon_mesh.base.model_mat4[15] = 1.0f;
    toon_mesh.base.r = 0.92f;
    toon_mesh.base.g = 0.55f;
    toon_mesh.base.b = 0.25f;
    toon_mesh.base.a = 1.0f;
    toon_mesh.base.roughness = 0.6f;
    toon_mesh.base.metallic = 0.05f;
    toon_mesh.base.cast_shadow = 1u;
    toon_mesh.uv_scale_x = 4.0f;
    toon_mesh.uv_scale_y = 4.0f;
    toon_mesh.shading_mode = GEAI_SHADING_TOON;
    toon_mesh.outline_width = 0.7f;
    ctx.emit_mesh_3d_pbr_v3(ctx.render_user, &toon_mesh);

    // Mesh 2: UNLIT shaded sphere
    GeaiMesh3DMaterialExt unlit_mesh{};
    unlit_mesh.base.mesh_id = GEAI_MESH_SPHERE;
    unlit_mesh.base.model_mat4[0] = 1.5f;
    unlit_mesh.base.model_mat4[5] = 1.5f;
    unlit_mesh.base.model_mat4[10] = 1.5f;
    unlit_mesh.base.model_mat4[12] = 1.4f;
    unlit_mesh.base.model_mat4[13] = 1.0f;
    unlit_mesh.base.model_mat4[15] = 1.0f;
    unlit_mesh.base.r = 0.25f;
    unlit_mesh.base.g = 0.85f;
    unlit_mesh.base.b = 1.0f;
    unlit_mesh.base.a = 1.0f;
    unlit_mesh.base.roughness = 0.5f;
    unlit_mesh.base.metallic = 0.0f;
    unlit_mesh.uv_scale_x = 1.0f;
    unlit_mesh.uv_scale_y = 1.0f;
    unlit_mesh.shading_mode = GEAI_SHADING_UNLIT;
    ctx.emit_mesh_3d_pbr_v3(ctx.render_user, &unlit_mesh);

    // Styled text measurement & emission
    float tw = 0.0f, th = 0.0f;
    ctx.measure_text(ctx.render_user, "SCORE +5000", 1.5f, &tw, &th);
    CHECK(tw > 20.0f && th > 5.0f);

    GeaiTextStyle style{};
    style.x = 320.0f;
    style.y = 40.0f;
    style.scale = 1.5f;
    style.r = 1.0f;
    style.g = 0.95f;
    style.b = 0.4f;
    style.a = 1.0f;
    style.align = GEAI_TEXT_ALIGN_CENTER;
    style.outline_thickness = 1.5f;
    style.outline_r = 0.05f;
    style.outline_g = 0.05f;
    style.outline_b = 0.08f;
    style.outline_a = 1.0f;
    style.shadow_dx = 2.0f;
    style.shadow_dy = 2.0f;
    style.shadow_r = 0.0f;
    style.shadow_g = 0.0f;
    style.shadow_b = 0.0f;
    style.shadow_a = 0.75f;
    ctx.emit_text_ex(ctx.render_user, &style, "SCORE +5000");

    // 4x4 RGBA8 UI image
    std::vector<geai::u8> tex_rgba(4u * 4u * 4u, 255u);
    for (size_t i = 0u; i < 4u * 4u; ++i) {
        tex_rgba[i * 4u + 0u] = static_cast<geai::u8>((i * 17u) & 255u);
        tex_rgba[i * 4u + 1u] = static_cast<geai::u8>(200u);
        tex_rgba[i * 4u + 2u] = static_cast<geai::u8>(80u);
        tex_rgba[i * 4u + 3u] = 255u;
    }
    const geai::u32 tex_id = ctx.create_texture_rgba8(ctx.render_user, 4u, 4u, tex_rgba.data(), 1u);
    CHECK(tex_id != 0u);
    ctx.emit_ui_image(ctx.render_user, 16.0f, 16.0f, 32.0f, 32.0f, tex_id,
                      0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f);

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 320u;
    gcfg.height = 180u;
    gcfg.headless = true;
    std::string gpu_err;
    if (!renderer.init(gcfg, gpu_err)) {
        std::cerr << "[SKIP] DX11 init unavailable in test_v101_world_to_screen_pbr_v3_and_ui: "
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

void test_v101_anomaly_diagnostics(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v101_anom").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    // Zero-width UI rect must record an anomaly diagnostic entry
    ctx.emit_ui_rect(ctx.render_user, 10.0f, 10.0f, 0.0f, 12.0f, 1.0f, 1.0f, 1.0f, 1.0f);

    CHECK(capture.anomalies == 1u);
    CHECK(capture.anomaly_log.size() == 1u);
    if (!capture.anomaly_log.empty()) {
        CHECK(capture.anomaly_log[0].callback == "emit_ui_rect");
        CHECK(!capture.anomaly_log[0].reason.empty());
    }
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "geai_v81_runtime_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    {
        geai::agent::FrameCaptureBuffer capture{};
        capture.save_dir = (tmp_dir / "saves").string();

        GeaiHostContext ctx{};
        geai::agent::init_host_context(ctx, capture);

        // Verify all 6 new ABI v4.9 callbacks are wired
        CHECK(ctx.physics_3d_add_sphere != nullptr);
        CHECK(ctx.physics_3d_remove_body != nullptr);
        CHECK(ctx.camera_screen_to_ray_3d != nullptr);
        CHECK(ctx.nav_3d_clear != nullptr);
        CHECK(ctx.nav_3d_add_poly != nullptr);
        CHECK(ctx.nav_3d_find_path != nullptr);

        // 1. Dynamic 3D Sphere & Body Removal (ABI v4.9)
        {
            ctx.physics_3d_clear(ctx.render_user);
            // Static floor box at y in [-1, 0]
            (void)ctx.physics_3d_add_box(ctx.render_user, -10.0f, -1.0f, -10.0f, 10.0f, 0.0f, 10.0f, 1u);
            // Dynamic sphere starting at y = 5.0
            const geai::u32 sphere_id = ctx.physics_3d_add_sphere(
                ctx.render_user, 0.0f, 5.0f, 0.0f, 0.5f, 1.0f, 1u);
            CHECK(sphere_id != 0xFFFFFFFFu);

            for (int step_i = 0; step_i < 30; ++step_i) {
                ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, -9.81f);
            }

            float px = 0.0f, py = 0.0f, pz = 0.0f;
            CHECK(ctx.physics_3d_get_body_pos(ctx.render_user, sphere_id, &px, &py, &pz) == 1);
            CHECK(py < 4.5f);  // fell under gravity

            // Removing a valid body returns 1; removing it again returns 0
            CHECK(ctx.physics_3d_remove_body(ctx.render_user, sphere_id) == 1);
            CHECK(ctx.physics_3d_remove_body(ctx.render_user, sphere_id) == 0);
        }

        // 2. 3D Screen-to-Ray Picking (ABI v4.9)
        {
            capture.camera_3d.pos = {0.0f, 2.0f, -10.0f};
            capture.camera_3d.target = {0.0f, 2.0f, 0.0f};
            capture.camera_3d.up = {0.0f, 1.0f, 0.0f};
            capture.camera_3d.fov_deg = 60.0f;
            capture.camera_3d.near_z = 0.1f;
            capture.camera_3d.far_z = 500.0f;
            capture.has_camera_3d = true;

            float ox = 0.0f, oy = 0.0f, oz = 0.0f;
            float dx = 0.0f, dy = 0.0f, dz = 0.0f;
            const int ok = ctx.camera_screen_to_ray_3d(
                ctx.render_user, 320.0f, 180.0f, &ox, &oy, &oz, &dx, &dy, &dz);
            CHECK(ok == 1);
            CHECK(std::fabs(oz - (-10.0f)) < 1e-3f);
            CHECK(dz > 0.99f);
            CHECK(std::fabs(dx) < 0.01f);
            CHECK(std::fabs(dy) < 0.01f);
        }

        // 3. 3D NavMesh Clear, Add Poly & Pathfinding (ABI v4.9)
        {
            ctx.nav_3d_clear(ctx.render_user);

            // Two adjacent 3D convex quads forming a corridor: z=[0..10] and z=[10..20]
            const float quad_a[12] = {
                -2.0f, 0.0f,  0.0f,
                 2.0f, 0.0f,  0.0f,
                 2.0f, 0.0f, 10.0f,
                -2.0f, 0.0f, 10.0f
            };
            const float quad_b[12] = {
                -2.0f, 0.0f, 10.0f,
                 2.0f, 0.0f, 10.0f,
                 2.0f, 0.0f, 20.0f,
                -2.0f, 0.0f, 20.0f
            };
            const geai::u32 poly_a = ctx.nav_3d_add_poly(ctx.render_user, quad_a, 4u);
            const geai::u32 poly_b = ctx.nav_3d_add_poly(ctx.render_user, quad_b, 4u);
            CHECK(poly_a != 0xFFFFFFFFu);
            CHECK(poly_b != 0xFFFFFFFFu);

            float path_xyz[32 * 3]{};
            const geai::u32 count = ctx.nav_3d_find_path(
                ctx.render_user, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 19.0f, path_xyz, 32u);
            CHECK(count >= 2u);
            if (count >= 2u) {
                const geai::u32 last = (count - 1u) * 3u;
                CHECK(std::fabs(path_xyz[last + 0u] - 0.0f) < 0.5f);
                CHECK(std::fabs(path_xyz[last + 1u] - 0.0f) < 0.5f);
                CHECK(std::fabs(path_xyz[last + 2u] - 19.0f) < 0.5f);
            }
        }

        CHECK(capture.anomalies == 0u);

        // 4. Structured Error Diagnostics (ABI v4.10)
        {
            CHECK(ctx.get_last_error != nullptr);
            capture.last_error.clear();
            CHECK(std::string(ctx.get_last_error(ctx.render_user)).empty());
            // Trigger invalid dynamic box (negative mass) and confirm diagnostic string is populated
            const geai::u32 bad_id = ctx.physics_3d_add_dynamic_box(
                ctx.render_user, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1u);
            CHECK(bad_id == 0xFFFFFFFFu);
            CHECK(!std::string(ctx.get_last_error(ctx.render_user)).empty());
        }

        // 5. Texture Path Cache: separate pixel_art flag & do not cache failed GPU decodes (v9.1.0)
        {
            const geai::u32 id_linear = ctx.load_texture_png(ctx.render_user, "assets/hero.png", 0u);
            const geai::u32 id_linear_dup = ctx.load_texture_png(ctx.render_user, "assets/hero.png", 0u);
            const geai::u32 id_pixel = ctx.load_texture_png(ctx.render_user, "assets/hero.png", 1u);
            CHECK(id_linear != 0u);
            CHECK(id_linear_dup == id_linear);
            CHECK(id_pixel != 0u);
            CHECK(id_pixel != id_linear);

            // Simulate a failed GPU decode for id_pixel; subsequent load must retry with a fresh slot
            capture.textures[id_pixel - 1u].attempted = true;
            capture.textures[id_pixel - 1u].gpu_id = 0u;
            const geai::u32 id_pixel_retry = ctx.load_texture_png(ctx.render_user, "assets/hero.png", 1u);
            CHECK(id_pixel_retry != 0u);
            CHECK(id_pixel_retry != id_pixel);
        }

        // 6. cb_set_music_state preserves explicit music bus volume (v9.1.0)
        {
            ctx.set_audio_bus_volume(ctx.render_user, 1u, 0.35f);
            ctx.set_music_state(ctx.render_user, 2u, 1.0f);
            CHECK(std::fabs(capture.wav_mixer.bus_volume(1u) - 0.35f) < 1e-4f);
            ctx.set_music_state(ctx.render_user, 0xFFFFFFFFu, 0.0f);
            CHECK(std::fabs(capture.wav_mixer.bus_volume(1u) - 0.35f) < 1e-4f);
        }

        // 7. Regression tests: encoded texture slot free guard (#20), last_error clear (#21),
        //    has_camera_3d ray guard + true sphere/capsule overlap + non-finite pitch (#23)
        {
            // #20: slot with only encoded_image_bytes must not be treated as already freed
            geai::agent::DeferredTexture enc{};
            enc.attempted = true;
            enc.gpu_id = 0u;
            enc.encoded_image_bytes = {0x89u, 0x50u, 0x4Eu, 0x47u};
            capture.textures.push_back(std::move(enc));
            const geai::u32 enc_id = static_cast<geai::u32>(capture.textures.size());
            const geai::usize prev_free = capture.free_texture_slots.size();
            ctx.destroy_texture(ctx.render_user, enc_id);
            CHECK(capture.free_texture_slots.size() == prev_free + 1u);
            CHECK(capture.textures[enc_id - 1u].encoded_image_bytes.empty());

            // #21: valid physics call clears stale last_error
            const geai::u32 bad_dyn = ctx.physics_3d_add_dynamic_box(
                ctx.render_user, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1u);
            CHECK(bad_dyn == 0xFFFFFFFFu);
            CHECK(!capture.last_error.empty());
            const geai::u32 ok_box = ctx.physics_3d_add_box(
                ctx.render_user, -10.0f, -1.0f, -10.0f, 10.0f, 0.0f, 10.0f, 1u);
            CHECK(ok_box != 0xFFFFFFFFu);
            CHECK(capture.last_error.empty());

            // #23: camera_screen_to_ray_3d requires has_camera_3d
            capture.has_camera_3d = false;
            float ox = 0.0f, oy = 0.0f, oz = 0.0f, dx = 0.0f, dy = 0.0f, dz = 0.0f;
            CHECK(ctx.camera_screen_to_ray_3d(ctx.render_user, 320.0f, 180.0f, &ox, &oy, &oz, &dx, &dy, &dz) == 0);
            CHECK(!capture.last_error.empty());
            GeaiCamera3D cam{0.0f, 2.0f, -5.0f, 0.0f, 2.0f, 0.0f, 0.0f, 1.0f, 0.0f, 60.0f, 0.1f, 100.0f};
            ctx.set_camera_3d(ctx.render_user, &cam);
            CHECK(ctx.camera_screen_to_ray_3d(ctx.render_user, 320.0f, 180.0f, &ox, &oy, &oz, &dx, &dy, &dz) == 1);
            CHECK(capture.last_error.empty());
            CHECK(dz > 0.99f);

            // #23: sphere overlap uses true sphere distance (reject AABB corner outside sphere)
            ctx.physics_3d_clear(ctx.render_user);
            const geai::u32 sph = ctx.physics_3d_add_sphere(ctx.render_user, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 1u);
            CHECK(sph != 0xFFFFFFFFu);
            geai::u32 hit_id = 0xFFFFFFFFu;
            // (1.8, 1.8, 1.8) lies inside [-2,2]^3 AABB, but dist = ~3.118 > 2.0 + 0.05
            CHECK(ctx.physics_3d_sphere_overlap(ctx.render_user, 1.8f, 1.8f, 1.8f, 0.05f, 1u, &hit_id) == 0);
            // (1.9, 0.0, 0.0) lies inside true sphere radius 2.0
            CHECK(ctx.physics_3d_sphere_overlap(ctx.render_user, 1.9f, 0.0f, 0.0f, 0.2f, 1u, &hit_id) == 1);
            CHECK(hit_id == sph);

            // #23: emit_sfx rejects non-finite pitch
            const geai::u64 anom_before = capture.anomalies;
            ctx.emit_sfx(ctx.render_user, GEAI_SFX_SHOOT, 0.5f, std::numeric_limits<float>::quiet_NaN());
            CHECK(capture.anomalies == anom_before + 1u);
            CHECK(!capture.last_error.empty());
            capture.last_error.clear();

            // #23: sync_input_state_from_buttons updates keys & pressed edges
            geai::agent::sync_input_state_from_buttons(capture, GEAI_BTN_UP | GEAI_BTN_ACTION, 0u);
            CHECK(capture.input_state.keys['W'] == 1u);
            CHECK(capture.input_state.keys_pressed['W'] == 1u);
            CHECK(capture.input_state.keys[0x20u] == 1u);
            geai::agent::sync_input_state_from_buttons(capture, GEAI_BTN_UP, GEAI_BTN_UP | GEAI_BTN_ACTION);
            CHECK(capture.input_state.keys['W'] == 1u);
            CHECK(capture.input_state.keys_pressed['W'] == 0u);
            CHECK(capture.input_state.keys[0x20u] == 0u);
        }
    }

    // v10.0.0 / ABI v4.11 unit & headless DX11 integration tests
    test_v10_spot_lights_and_bloom_pyramid(tmp_dir);
    test_v10_capsule_and_character_controller(tmp_dir);
    test_v10_blend_glb_animations_guard(tmp_dir);
    test_host_asset_sandboxing(tmp_dir);

    // v10.1.0 / ABI v5.1 & anomaly diagnostic regression tests
    test_v101_physics_rotation_torque_sleep_contacts(tmp_dir);
    test_v101_world_to_screen_pbr_v3_and_ui(tmp_dir);
    test_v101_anomaly_diagnostics(tmp_dir);

    fs::remove_all(tmp_dir, ec);
    return ::test::finish("test_v81_runtime");
}
