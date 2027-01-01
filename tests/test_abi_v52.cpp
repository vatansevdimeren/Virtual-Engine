#include "test_support.hpp"

#include "agent/agent_common.hpp"
#include "agent/host_bridge.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/module_api.h"
#include "geai/sequencer_qa.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

std::vector<geai::u8> make_minimal_wav() {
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
}

void set_identity_mat4(float m[16]) {
    std::memset(m, 0, sizeof(float) * 16u);
    m[0] = 1.0f;
    m[5] = 1.0f;
    m[10] = 1.0f;
    m[15] = 1.0f;
}

void test_abi_v52_contract(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v52_contract").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    static_assert(GEAI_MODULE_API_VERSION == 5u, "Expected ABI major version 5");
    static_assert(GEAI_MODULE_ABI_MINOR >= 2u, "Expected ABI minor version >= 2");

    CHECK(ctx.api_version == 5u);
    CHECK(ctx.abi_minor >= 2u);
    CHECK(ctx.struct_size >= static_cast<uint32_t>(sizeof(GeaiHostContext)));

    // Verify all 18 new ABI v5.2 callbacks pass GEAI_HOST_HAS and are non-null.
    CHECK(GEAI_HOST_HAS(&ctx, update_mesh_3d) && ctx.update_mesh_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, emit_mesh_3d_instanced) && ctx.emit_mesh_3d_instanced != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, set_directional_light_3d) && ctx.set_directional_light_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, emit_billboard_3d_ex) && ctx.emit_billboard_3d_ex != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, emit_decal_3d_ex) && ctx.emit_decal_3d_ex != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, emit_trail_3d) && ctx.emit_trail_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_set_body_material) && ctx.physics_3d_set_body_material != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_set_body_filter) && ctx.physics_3d_set_body_filter != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_add_joint) && ctx.physics_3d_add_joint != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_remove_joint) && ctx.physics_3d_remove_joint != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_raycast_all) && ctx.physics_3d_raycast_all != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_sphere_cast) && ctx.physics_3d_sphere_cast != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, camera_is_aabb_visible_3d) && ctx.camera_is_aabb_visible_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, camera_spring_arm_3d) && ctx.camera_spring_arm_3d != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, emit_ui_rounded_rect) && ctx.emit_ui_rounded_rect != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, emit_ui_circle) && ctx.emit_ui_circle != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, update_wav_voice_3d_ex) && ctx.update_wav_voice_3d_ex != nullptr);
    CHECK(GEAI_HOST_HAS(&ctx, set_post_process_sharpen) && ctx.set_post_process_sharpen != nullptr);
}

void test_v52_3d_primitives_dynamic_mesh_and_instancing(const std::filesystem::path& tmp_dir) {
    // 1. Verify the 4 new built-in procedural mesh builders generate valid non-empty geometry.
    {
        std::vector<geai::gpu::MeshVertex3D> verts;
        std::vector<geai::u32> indices;

        geai::gpu::build_cone_mesh(0.6f, 1.5f, 16u, 0.9f, 0.4f, 0.2f, verts, indices);
        CHECK(!verts.empty() && !indices.empty() && (indices.size() % 3u == 0u));

        geai::gpu::build_capsule_mesh(0.4f, 1.0f, 8u, 16u, 0.2f, 0.8f, 0.5f, verts, indices);
        CHECK(!verts.empty() && !indices.empty() && (indices.size() % 3u == 0u));

        geai::gpu::build_torus_mesh(0.8f, 0.25f, 20u, 12u, 0.3f, 0.6f, 0.95f, verts, indices);
        CHECK(!verts.empty() && !indices.empty() && (indices.size() % 3u == 0u));

        geai::gpu::build_wedge_mesh(1.2f, 0.9f, 1.5f, 0.85f, 0.8f, 0.3f, verts, indices);
        CHECK(!verts.empty() && !indices.empty() && (indices.size() % 3u == 0u));
    }

    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v52_render").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);
    capture.last_error.clear();

    // 2. Dynamic mesh create_mesh_3d + update_mesh_3d (and reject invalid mesh_id).
    const float pos_init[9] = {
        -1.0f, 0.0f, 0.0f,
         1.0f, 0.0f, 0.0f,
         0.0f, 1.5f, 0.0f,
    };
    const float norm_init[9] = {
        0.0f, 0.0f, -1.0f,
        0.0f, 0.0f, -1.0f,
        0.0f, 0.0f, -1.0f,
    };
    const float uv_init[6] = {
        0.0f, 1.0f,
        1.0f, 1.0f,
        0.5f, 0.0f,
    };
    const float col_init[12] = {
        1.0f, 0.2f, 0.2f, 1.0f,
        0.2f, 1.0f, 0.2f, 1.0f,
        0.2f, 0.4f, 1.0f, 1.0f,
    };
    const geai::u32 tri_idx[3] = {0u, 1u, 2u};

    const geai::u32 dyn_mesh_id = ctx.create_mesh_3d(
        ctx.render_user, pos_init, norm_init, uv_init, col_init, 3u, tri_idx, 3u);
    CHECK(dyn_mesh_id >= 100u);

    const float pos_upd[9] = {
        -1.2f, 0.0f, 0.0f,
         1.2f, 0.0f, 0.0f,
         0.0f, 2.0f, 0.0f,
    };
    CHECK(ctx.update_mesh_3d(
              ctx.render_user, dyn_mesh_id, pos_upd, norm_init, uv_init, col_init, 3u, tri_idx, 3u) == 1);
    CHECK(ctx.update_mesh_3d(
              ctx.render_user, 99999u, pos_upd, norm_init, uv_init, col_init, 3u, tri_idx, 3u) == 0);
    CHECK(capture.anomalies >= 1u);
    capture.anomalies = 0u;

    // 3. Emit full ABI v5.2 3D + UI scene and flush cleanly to headless Dx11Renderer.
    GeaiCamera3D cam{};
    cam.px = 0.0f;
    cam.py = 3.0f;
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

    GeaiDirectionalLight3D dir_light{};
    dir_light.dir_x = 0.4f;
    dir_light.dir_y = 0.85f;
    dir_light.dir_z = -0.35f;
    dir_light.r = 1.0f;
    dir_light.g = 0.95f;
    dir_light.b = 0.86f;
    dir_light.intensity = 2.0f;
    dir_light.ambient = 0.28f;
    ctx.set_directional_light_3d(ctx.render_user, &dir_light);

    GeaiMesh3DInstanceData inst_data[3]{};
    for (int i = 0; i < 3; ++i) {
        set_identity_mat4(inst_data[i].model_mat4);
        inst_data[i].model_mat4[12] = -2.2f + static_cast<float>(i) * 2.2f;
        inst_data[i].model_mat4[13] = 1.0f;
        inst_data[i].r = 0.25f + 0.3f * static_cast<float>(i);
        inst_data[i].g = 0.65f;
        inst_data[i].b = 0.95f - 0.25f * static_cast<float>(i);
        inst_data[i].a = 1.0f;
    }
    ctx.emit_mesh_3d_instanced(ctx.render_user, GEAI_MESH_TORUS, inst_data, 3u, 0u, 1u);

    // Also emit the updated dynamic mesh and one each of the other new built-in IDs.
    GeaiMesh3DInstance cone_inst{};
    cone_inst.mesh_id = GEAI_MESH_CONE;
    set_identity_mat4(cone_inst.model_mat4);
    cone_inst.model_mat4[12] = -3.0f;
    cone_inst.model_mat4[13] = 0.75f;
    cone_inst.model_mat4[14] = 2.0f;
    cone_inst.r = 0.95f;
    cone_inst.g = 0.45f;
    cone_inst.b = 0.2f;
    cone_inst.a = 1.0f;
    ctx.emit_mesh_3d(ctx.render_user, &cone_inst);

    GeaiMesh3DInstance dyn_inst{};
    dyn_inst.mesh_id = dyn_mesh_id;
    set_identity_mat4(dyn_inst.model_mat4);
    dyn_inst.model_mat4[13] = 1.2f;
    dyn_inst.model_mat4[14] = 3.0f;
    dyn_inst.r = 1.0f;
    dyn_inst.g = 1.0f;
    dyn_inst.b = 1.0f;
    dyn_inst.a = 1.0f;
    ctx.emit_mesh_3d(ctx.render_user, &dyn_inst);

    GeaiBillboard3DEx bb{};
    bb.x = 0.0f;
    bb.y = 2.6f;
    bb.z = 0.0f;
    bb.size = 1.4f;
    bb.r = 1.0f;
    bb.g = 0.85f;
    bb.b = 0.35f;
    bb.a = 0.95f;
    bb.emissive = 0.6f;
    bb.texture_id = 0u;
    bb.blend_mode = GEAI_BLEND_ADDITIVE;
    bb.rotation = 0.5f;
    bb.u0 = 0.0f;
    bb.v0 = 0.0f;
    bb.u1 = 1.0f;
    bb.v1 = 1.0f;
    bb.soft_fade = 0.5f;
    ctx.emit_billboard_3d_ex(ctx.render_user, &bb);

    GeaiDecal3DEx decal{};
    decal.x = 0.0f;
    decal.y = 0.05f;
    decal.z = 0.0f;
    decal.nx = 0.0f;
    decal.ny = 1.0f;
    decal.nz = 0.0f;
    decal.width = 4.0f;
    decal.depth = 4.0f;
    decal.rotation = 0.35f;
    decal.r = 0.2f;
    decal.g = 0.85f;
    decal.b = 0.65f;
    decal.a = 0.85f;
    decal.texture_id = 0u;
    ctx.emit_decal_3d_ex(ctx.render_user, &decal);

    const GeaiTrailPoint3D trail_pts[4] = {
        {-2.0f, 1.5f, 1.0f, 0.35f, 1.0f, 0.3f, 0.2f, 0.9f},
        {-0.7f, 2.0f, 0.5f, 0.28f, 1.0f, 0.7f, 0.2f, 0.75f},
        { 0.7f, 1.8f, 0.0f, 0.20f, 0.3f, 0.9f, 1.0f, 0.55f},
        { 2.0f, 1.2f, -0.5f, 0.12f, 0.2f, 0.5f, 1.0f, 0.25f},
    };
    ctx.emit_trail_3d(ctx.render_user, trail_pts, 4u, 0u, GEAI_BLEND_ADDITIVE);

    ctx.set_post_process_sharpen(ctx.render_user, 0.35f);

    GeaiUiRoundedRect ui_rr{};
    ui_rr.x = 18.0f;
    ui_rr.y = 18.0f;
    ui_rr.w = 140.0f;
    ui_rr.h = 34.0f;
    ui_rr.radius = 8.0f;
    ui_rr.r = 0.12f;
    ui_rr.g = 0.18f;
    ui_rr.b = 0.28f;
    ui_rr.a = 0.88f;
    ui_rr.border_thickness = 2.0f;
    ui_rr.br = 0.35f;
    ui_rr.bg = 0.82f;
    ui_rr.bb = 1.0f;
    ui_rr.ba = 0.95f;
    ctx.emit_ui_rounded_rect(ctx.render_user, &ui_rr);

    ctx.emit_ui_circle(ctx.render_user, 596.0f, 44.0f, 22.0f, 0.95f, 0.55f, 0.2f, 0.9f, 0.75f);

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 320u;
    gcfg.height = 180u;
    gcfg.headless = true;
    std::string gpu_err;
    if (!renderer.init(gcfg, gpu_err)) {
        std::cerr << "[SKIP] DX11 init unavailable in test_v52_3d_primitives_dynamic_mesh_and_instancing: "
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

void test_v52_physics(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v52_physics").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    // 1. Trigger filter + material: records contact WITHOUT stopping dynamic sphere passing through.
    {
        ctx.physics_3d_clear(ctx.render_user);
        const geai::u32 trigger_id = ctx.physics_3d_add_box(
            ctx.render_user, -2.0f, 0.0f, -1.0f, 2.0f, 4.0f, 1.0f, 1u);
        CHECK(trigger_id != 0xFFFFFFFFu);
        CHECK(ctx.physics_3d_set_body_filter(ctx.render_user, trigger_id, 1u, 0xFFFFFFFFu, 1u) == 1);

        const geai::u32 sphere_id = ctx.physics_3d_add_sphere(
            ctx.render_user, 0.0f, 2.0f, -3.0f, 0.4f, 1.0f, 1u);
        CHECK(sphere_id != 0xFFFFFFFFu);
        CHECK(ctx.physics_3d_set_body_material(ctx.render_user, sphere_id, 0.35f, 0.65f) == 1);
        CHECK(ctx.physics_3d_set_body_vel(ctx.render_user, sphere_id, 0.0f, 0.0f, 10.0f) == 1);

        geai::u32 trigger_contacts = 0u;
        GeaiPhysicsContact3D contacts[16]{};
        for (int i = 0; i < 40; ++i) {
            ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, 0.0f);
            const geai::u32 n = ctx.physics_3d_poll_contacts(ctx.render_user, contacts, 16u);
            for (geai::u32 c = 0u; c < n; ++c) {
                if ((contacts[c].body_a == trigger_id && contacts[c].body_b == sphere_id) ||
                    (contacts[c].body_a == sphere_id && contacts[c].body_b == trigger_id)) {
                    ++trigger_contacts;
                }
            }
        }
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        CHECK(ctx.physics_3d_get_body_pos(ctx.render_user, sphere_id, &sx, &sy, &sz) == 1);
        CHECK(trigger_contacts >= 1u);
        CHECK(sz > 1.5f);  // Passed straight through the trigger box.
    }

    // 2. Spring joint between static anchor and dynamic sphere.
    {
        ctx.physics_3d_clear(ctx.render_user);
        const geai::u32 anchor_id = ctx.physics_3d_add_box(
            ctx.render_user, -0.5f, 4.5f, -0.5f, 0.5f, 5.5f, 0.5f, 1u);
        const geai::u32 sphere_id = ctx.physics_3d_add_sphere(
            ctx.render_user, 6.0f, 5.0f, 0.0f, 0.4f, 1.0f, 1u);
        CHECK(anchor_id != 0xFFFFFFFFu && sphere_id != 0xFFFFFFFFu);

        GeaiPhysicsJoint3D joint{};
        joint.body_a = anchor_id;
        joint.body_b = sphere_id;
        joint.rest_length = 1.0f;
        joint.stiffness = 45.0f;
        joint.damping = 4.0f;
        joint.kind = GEAI_JOINT_SPRING;

        const geai::u32 joint_id = ctx.physics_3d_add_joint(ctx.render_user, &joint);
        CHECK(joint_id != 0xFFFFFFFFu);

        for (int i = 0; i < 30; ++i) {
            ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, 0.0f);
        }

        float px = 0.0f, py = 0.0f, pz = 0.0f;
        CHECK(ctx.physics_3d_get_body_pos(ctx.render_user, sphere_id, &px, &py, &pz) == 1);
        CHECK(px < 5.5f);  // Pulled closer toward anchor at x=0.
        CHECK(ctx.physics_3d_remove_joint(ctx.render_user, joint_id) == 1);
    }

    // 3. raycast_all through 2 boxes: returns count == 2 sorted by ascending t.
    {
        ctx.physics_3d_clear(ctx.render_user);
        const geai::u32 far_box = ctx.physics_3d_add_box(
            ctx.render_user, -1.0f, -1.0f, 8.0f, 1.0f, 1.0f, 10.0f, 1u);
        const geai::u32 near_box = ctx.physics_3d_add_box(
            ctx.render_user, -1.0f, -1.0f, 3.0f, 1.0f, 1.0f, 5.0f, 1u);
        CHECK(far_box != 0xFFFFFFFFu && near_box != 0xFFFFFFFFu);

        GeaiRaycastHit3D hits[8]{};
        const geai::u32 count = ctx.physics_3d_raycast_all(
            ctx.render_user, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 30.0f, 1u, hits, 8u);
        CHECK(count == 2u);
        if (count == 2u) {
            CHECK(hits[0].t <= hits[1].t);
            CHECK(hits[0].body_id == near_box);
            CHECK(hits[1].body_id == far_box);
        }
    }

    // 4. sphere_cast toward a wall box.
    {
        ctx.physics_3d_clear(ctx.render_user);
        (void)ctx.physics_3d_add_box(
            ctx.render_user, -4.0f, -2.0f, 6.0f, 4.0f, 4.0f, 7.0f, 1u);

        GeaiSphereCastHit3D hit{};
        const int ok = ctx.physics_3d_sphere_cast(
            ctx.render_user, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 20.0f, 1u, &hit);
        CHECK(ok == 1);
        CHECK(hit.hit == 1u);
        CHECK(hit.distance > 0.0f);
        CHECK(hit.nz < -0.5f);  // Outward normal facing -Z toward the ray origin.
    }

    // 5. OBB rotated dynamic box (45 deg around Z) dropped onto static floor.
    {
        ctx.physics_3d_clear(ctx.render_user);
        (void)ctx.physics_3d_add_box(
            ctx.render_user, -20.0f, -1.0f, -20.0f, 20.0f, 0.0f, 20.0f, 1u);

        const geai::u32 box_id = ctx.physics_3d_add_dynamic_box(
            ctx.render_user, 0.0f, 2.0f, 0.0f, 0.5f, 0.5f, 0.5f, 1.5f, 1u);
        CHECK(box_id != 0xFFFFFFFFu);

        const float half_rad = 0.78539816f * 0.5f;  // 45 deg / 2
        CHECK(ctx.physics_3d_set_body_rot(
                  ctx.render_user, box_id, 0.0f, 0.0f, std::sin(half_rad), std::cos(half_rad)) == 1);

        geai::u32 total_contacts = 0u;
        GeaiPhysicsContact3D contacts[16]{};
        for (int i = 0; i < 90; ++i) {
            ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, -9.81f);
            total_contacts += ctx.physics_3d_poll_contacts(ctx.render_user, contacts, 16u);
        }

        float bx = 0.0f, by = 0.0f, bz = 0.0f;
        float qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
        CHECK(ctx.physics_3d_get_body_pos(ctx.render_user, box_id, &bx, &by, &bz) == 1);
        CHECK(ctx.physics_3d_get_body_rot(ctx.render_user, box_id, &qx, &qy, &qz, &qw) == 1);
        CHECK(std::isfinite(bx) && std::isfinite(by) && std::isfinite(bz));
        CHECK(std::isfinite(qx) && std::isfinite(qy) && std::isfinite(qz) && std::isfinite(qw));
        CHECK(total_contacts >= 1u);
        CHECK(by > 0.0f && by < 2.0f);
    }
}

void test_v52_camera_frustum_and_spring_arm(const std::filesystem::path& tmp_dir) {
    geai::agent::FrameCaptureBuffer capture{};
    capture.save_dir = (tmp_dir / "saves_v52_camera").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    GeaiCamera3D cam{};
    cam.px = 0.0f;
    cam.py = 2.0f;
    cam.pz = -8.0f;
    cam.tx = 0.0f;
    cam.ty = 2.0f;
    cam.tz = 0.0f;
    cam.ux = 0.0f;
    cam.uy = 1.0f;
    cam.uz = 0.0f;
    cam.fov_deg = 60.0f;
    cam.near_z = 0.1f;
    cam.far_z = 100.0f;
    ctx.set_camera_3d(ctx.render_user, &cam);

    CHECK(ctx.camera_is_aabb_visible_3d(ctx.render_user, -1.0f, 1.0f, -1.0f, 1.0f, 3.0f, 1.0f) == 1);
    CHECK(ctx.camera_is_aabb_visible_3d(ctx.render_user, -1.0f, 1.0f, -40.0f, 1.0f, 3.0f, -35.0f) == 0);

    // Static wall between pivot (0,2,0) and desired (0,2,-10).
    ctx.physics_3d_clear(ctx.render_user);
    (void)ctx.physics_3d_add_box(ctx.render_user, -5.0f, 0.0f, -5.0f, 5.0f, 6.0f, -4.0f, 1u);

    float out_x = 0.0f, out_y = 0.0f, out_z = -10.0f;
    const int hit = ctx.camera_spring_arm_3d(
        ctx.render_user, 0.0f, 2.0f, 0.0f, 0.0f, 2.0f, -10.0f, 0.25f, 1u, &out_x, &out_y, &out_z);
    CHECK(hit == 1);
    CHECK(out_z > -10.0f && out_z <= 0.0f);
}

void test_v52_doppler_audio(const std::filesystem::path& tmp_dir) {
    namespace fs = std::filesystem;
    const fs::path asset_dir = tmp_dir / "audio_assets";
    std::error_code ec;
    fs::create_directories(asset_dir, ec);

    const std::vector<geai::u8> wav_bytes = make_minimal_wav();
    {
        std::ofstream out(asset_dir / "engine.wav", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(wav_bytes.data()), static_cast<std::streamsize>(wav_bytes.size()));
    }

    geai::agent::FrameCaptureBuffer capture{};
    capture.asset_root = asset_dir.string();
    capture.save_dir = (tmp_dir / "saves_v52_audio").string();

    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);

    // Null/invalid voice must fail cleanly.
    CHECK(ctx.update_wav_voice_3d_ex(ctx.render_user, 0u, 1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f) == 0);
    CHECK(ctx.update_wav_voice_3d_ex(ctx.render_user, 99999u, 1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f, 0.0f) == 0);

    const geai::u32 clip_id = ctx.load_wav_clip(ctx.render_user, "engine.wav");
    CHECK(clip_id != 0u);
    const geai::u32 voice_id = ctx.play_wav_voice(ctx.render_user, clip_id, 0.8f, 0.0f, 1.0f, 1u, 0u);
    CHECK(voice_id != 0u);

    CHECK(ctx.update_wav_voice_3d_ex(ctx.render_user, voice_id, 5.0f, 1.0f, -2.0f, 12.0f, 0.0f, -4.0f, 0.25f) == 1);
    ctx.stop_wav_voice(ctx.render_user, voice_id);
}

void test_v52_audit_regressions() {
    using namespace geai;
    using namespace geai::agent;

    // 1. Scenario parser u32 clamping & 1-char VK allowlist
    const std::string edge_scen = R"JSON({
        "name": "clamp_test",
        "ticks": 20,
        "inputs": [
            {
                "start_tick": -10,
                "end_tick": 1e18,
                "keys": ["a", "9", " ", "!", "/", 256, -1]
            }
        ],
        "assertions": {
            "min_quads": -5,
            "max_anomalies": 1e18
        }
    })JSON";
    geai::sequencer::ScenarioSpec spec{};
    std::string err;
    CHECK(geai::sequencer::parse_scenario_json(edge_scen, spec, err));
    CHECK(spec.steps.size() == 1u);
    if (spec.steps.size() == 1u) {
        CHECK(spec.steps[0].start_tick == 0u);
        CHECK(spec.steps[0].end_tick == 0xFFFFFFFFu);
        CHECK(spec.steps[0].keys.size() == 3u);
        if (spec.steps[0].keys.size() == 3u) {
            CHECK(spec.steps[0].keys[0] == static_cast<u8>('A'));
            CHECK(spec.steps[0].keys[1] == static_cast<u8>('9'));
            CHECK(spec.steps[0].keys[2] == static_cast<u8>(' '));
        }
    }
    CHECK(spec.assertions.min_quads == 0u);
    CHECK(spec.assertions.max_anomalies == 0xFFFFFFFFu);

    // 2. apply_scenario_tick_inputs() edge detection and key release
    FrameCaptureBuffer icap;
    GeaiHostContext ictx{};
    init_host_context(ictx, icap);
    std::vector<geai::sequencer::ScriptedStep> steps(1u);
    steps[0].start_tick = 2u;
    steps[0].end_tick = 3u;
    steps[0].keys.push_back(static_cast<u8>('W'));

    apply_scenario_tick_inputs(icap, ictx, 1u, &steps);
    CHECK(icap.input_state.keys['W'] == 0u && icap.input_state.keys_pressed['W'] == 0u);
    apply_scenario_tick_inputs(icap, ictx, 2u, &steps);
    CHECK(icap.input_state.keys['W'] == 1u && icap.input_state.keys_pressed['W'] == 1u);
    apply_scenario_tick_inputs(icap, ictx, 3u, &steps);
    CHECK(icap.input_state.keys['W'] == 1u && icap.input_state.keys_pressed['W'] == 0u);
    apply_scenario_tick_inputs(icap, ictx, 4u, &steps);
    CHECK(icap.input_state.keys['W'] == 0u && icap.input_state.keys_pressed['W'] == 0u);

    // 3. BuiltinMeshCache::reset_gpu_handles() and set_directional_light_3d NaN/negative guards
    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 320u;
    gcfg.height = 180u;
    gcfg.headless = true;
    const bool init_ok = renderer.init(gcfg, err);
    CHECK(init_ok);
    if (init_ok) {
        BuiltinMeshCache cache;

        const f32 nan_v = std::numeric_limits<f32>::quiet_NaN();
        GeaiDirectionalLight3D bad_dl{};
        bad_dl.dir_x = 0.0f; bad_dl.dir_y = 1.0f; bad_dl.dir_z = 0.0f;
        bad_dl.r = nan_v; bad_dl.g = -2.0f; bad_dl.b = 1.0f;
        bad_dl.intensity = -5.0f; bad_dl.ambient = nan_v;
        ctx.set_directional_light_3d(ctx.render_user, &bad_dl);
        CHECK(capture.anomalies == 1u);
        CHECK(capture.anomaly_log.size() == 1u);
        if (capture.anomaly_log.size() == 1u) {
            CHECK(capture.anomaly_log[0].callback == "set_directional_light_3d");
        }

        GeaiDirectionalLight3D neg_dl{};
        neg_dl.dir_x = 0.0f; neg_dl.dir_y = 1.0f; neg_dl.dir_z = 0.0f;
        neg_dl.r = -1.0f; neg_dl.g = -2.0f; neg_dl.b = -3.0f;
        neg_dl.intensity = -1.0f; neg_dl.ambient = -0.5f;
        ctx.set_directional_light_3d(ctx.render_user, &neg_dl);
        CHECK(capture.dir_light_3d_override.r == 0.0f);
        CHECK(capture.dir_light_3d_override.g == 0.0f);
        CHECK(capture.dir_light_3d_override.b == 0.0f);
        CHECK(capture.dir_light_3d_override.intensity == 0.0f);
        CHECK(capture.dir_light_3d_override.ambient == 0.0f);

        geai::gpu::DirectionalLight3D direct_bad{};
        direct_bad.r = nan_v;
        renderer.set_directional_light_3d(direct_bad);
        geai::gpu::DirectionalLight3D direct_neg{};
        direct_neg.r = -1.0f;
        direct_neg.intensity = -2.0f;
        direct_neg.ambient = -0.5f;
        renderer.set_directional_light_3d(direct_neg);
        CHECK(renderer.directional_light_3d().r == 0.0f);
        CHECK(renderer.directional_light_3d().intensity == 0.0f);
        CHECK(renderer.directional_light_3d().ambient == 0.0f);

        render_captured_frame(renderer, capture, cache, false, 0.5f, true, true, false, nullptr);
        std::vector<u8> rgb;
        CHECK(renderer.readback_rgb24(rgb));
        CHECK(rgb.size() == 320u * 180u * 3u);
        renderer.shutdown();
    }
    CHECK(capture.anomalies == 1u);
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "geai_abi_v52_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    test_abi_v52_contract(tmp_dir);
    test_v52_3d_primitives_dynamic_mesh_and_instancing(tmp_dir);
    test_v52_physics(tmp_dir);
    test_v52_camera_frustum_and_spring_arm(tmp_dir);
    test_v52_doppler_audio(tmp_dir);
    test_v52_audit_regressions();

    fs::remove_all(tmp_dir, ec);
    return test::finish("test_abi_v52");
}
