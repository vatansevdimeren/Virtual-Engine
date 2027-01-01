#include "heap_check.hpp"
#include "test_support.hpp"

#include "agent/agent_common.hpp"
#include "agent/host_bridge.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/module_api.h"
#include "geai/sequencer_qa.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace geai;
using namespace geai::agent;

bool approx(f32 a, f32 b, f32 eps = 1e-2f) noexcept {
    return std::fabs(a - b) <= eps;
}

void test_abi_v51_header_guards() {
    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);

    CHECK(ctx.api_version == 5u);
    CHECK(ctx.abi_minor == 1u);
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_get_body_rot));
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_apply_impulse_at_point));
    CHECK(GEAI_HOST_HAS(&ctx, physics_3d_poll_contacts));
    CHECK(GEAI_HOST_HAS(&ctx, camera_world_to_screen_3d));
    CHECK(GEAI_HOST_HAS(&ctx, emit_mesh_3d_pbr_v3));
    CHECK(GEAI_HOST_HAS(&ctx, emit_billboard_3d_ex));
    CHECK(GEAI_HOST_HAS(&ctx, set_directional_light_3d));
    CHECK(GEAI_HOST_HAS(&ctx, measure_text));
    CHECK(GEAI_HOST_HAS(&ctx, emit_ui_image));
    CHECK(GEAI_HOST_HAS(&ctx, emit_text_ex));
    CHECK(ctx.physics_3d_get_body_rot != nullptr);
    CHECK(ctx.physics_3d_apply_impulse_at_point != nullptr);
    CHECK(ctx.physics_3d_poll_contacts != nullptr);
    CHECK(ctx.camera_world_to_screen_3d != nullptr);
    CHECK(ctx.emit_mesh_3d_pbr_v3 != nullptr);
    CHECK(ctx.emit_billboard_3d_ex != nullptr);
    CHECK(ctx.set_directional_light_3d != nullptr);
    CHECK(ctx.measure_text != nullptr);
    CHECK(ctx.emit_ui_image != nullptr);
    CHECK(ctx.emit_text_ex != nullptr);
}

void test_physics_rot_impulse_sleep_contacts() {
    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);

    ctx.physics_3d_clear(ctx.render_user);
    const u32 floor_id = ctx.physics_3d_add_box(ctx.render_user, -20.0f, -1.0f, -20.0f, 20.0f, 0.0f, 20.0f, 1u);
    const u32 box_id = ctx.physics_3d_add_dynamic_box(ctx.render_user, 0.0f, 1.5f, 0.0f, 0.5f, 0.5f, 0.5f, 1.0f, 1u);
    CHECK(floor_id != geai::physics3d::kInvalidBody);
    CHECK(box_id != geai::physics3d::kInvalidBody);

    // Off-center impulse induces torque / rotation.
    const int imp_ok = ctx.physics_3d_apply_impulse_at_point(ctx.render_user, box_id, 4.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f);
    CHECK(imp_ok == 1);

    for (u32 i = 0u; i < 60u; ++i) {
        ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, -9.81f);
    }

    f32 qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
    CHECK(ctx.physics_3d_get_body_rot(ctx.render_user, box_id, &qx, &qy, &qz, &qw) == 1);
    const f32 qlen = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    CHECK(approx(qlen, 1.0f, 1e-3f));
    CHECK(std::fabs(qw) < 0.999f);  // Must have rotated due to off-center torque

    // Poll contacts recorded during falling & floor impact.
    GeaiPhysicsContact3D contacts[64]{};
    const u32 avail = ctx.physics_3d_poll_contacts(ctx.render_user, nullptr, 0u);
    CHECK(avail > 0u);
    const u32 polled = ctx.physics_3d_poll_contacts(ctx.render_user, contacts, 64u);
    CHECK(polled > 0u);
    bool saw_positive_impulse = false;
    for (u32 i = 0u; i < polled; ++i) {
        if (contacts[i].impulse > 0.0f) {
            saw_positive_impulse = true;
            break;
        }
    }
    CHECK(saw_positive_impulse);
    // Queue is drained after polling.
    CHECK(ctx.physics_3d_poll_contacts(ctx.render_user, nullptr, 0u) == 0u);

    // Rest a fresh box on the floor and verify it goes to sleep, then wakes on impulse.
    ctx.physics_3d_clear(ctx.render_user);
    (void)ctx.physics_3d_add_box(ctx.render_user, -20.0f, -1.0f, -20.0f, 20.0f, 0.0f, 20.0f, 1u);
    const u32 calm_id = ctx.physics_3d_add_dynamic_box(ctx.render_user, 0.0f, 0.501f, 0.0f, 0.5f, 0.5f, 0.5f, 1.0f, 1u);
    for (u32 i = 0u; i < 120u; ++i) {
        ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, -9.81f);
    }
    CHECK(capture.physics_3d.is_sleeping(calm_id));
    CHECK(ctx.physics_3d_apply_impulse_at_point(ctx.render_user, calm_id, 0.0f, 5.0f, 0.0f, 0.0f, 0.5f, 0.0f) == 1);
    CHECK(!capture.physics_3d.is_sleeping(calm_id));
}

void test_world_to_screen_and_render_v51() {
    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);

    GeaiCamera3D cam{0.0f, 3.0f, -10.0f, 0.0f, 3.0f, 0.0f, 0.0f, 1.0f, 0.0f, 60.0f, 0.1f, 200.0f};
    ctx.set_camera_3d(ctx.render_user, &cam);

    f32 sx = 0.0f, sy = 0.0f;
    u32 in_front = 0u;
    CHECK(ctx.camera_world_to_screen_3d(ctx.render_user, 0.0f, 3.0f, 0.0f, &sx, &sy, &in_front) == 1);
    CHECK(in_front == 1u);
    CHECK(approx(sx, 320.0f, 1.5f));
    CHECK(approx(sy, 180.0f, 1.5f));

    CHECK(ctx.camera_world_to_screen_3d(ctx.render_user, 0.0f, 3.0f, -20.0f, &sx, &sy, &in_front) == 1);
    CHECK(in_front == 0u);

    // Measure text scaling & multi-line height.
    f32 w1 = 0.0f, h1 = 0.0f, w2 = 0.0f, h2 = 0.0f;
    ctx.measure_text(ctx.render_user, "HELLO", 1.0f, &w1, &h1);
    ctx.measure_text(ctx.render_user, "HELLO\nWORLD", 2.0f, &w2, &h2);
    CHECK(w1 > 0.0f && h1 > 0.0f);
    CHECK(w2 > w1 && h2 > h1 * 3.0f);

    // Emit PBR v3 (Toon, Unlit, PBR + UV tiling), BillboardEx, DirLight, UI image & TextEx into headless DX11.
    const u8 px[16] = {
        255, 0, 0, 255,   0, 255, 0, 255,
        0, 0, 255, 255,   255, 255, 0, 255
    };
    const u32 tex = ctx.create_texture_rgba8(ctx.render_user, 2u, 2u, px, 1u);
    CHECK(tex != 0u);

    GeaiDirectionalLight3D dl{};
    dl.dir_x = 0.4f; dl.dir_y = 0.9f; dl.dir_z = -0.3f;
    dl.r = 1.0f; dl.g = 0.95f; dl.b = 0.85f;
    dl.intensity = 1.4f; dl.ambient = 0.25f;
    ctx.set_directional_light_3d(ctx.render_user, &dl);

    for (u32 mode = 0u; mode <= 2u; ++mode) {
        GeaiMesh3DPbrV3Instance m{};
        m.mesh_id = (mode == 0u) ? GEAI_MESH_CUBE : ((mode == 1u) ? GEAI_MESH_SPHERE : GEAI_MESH_CYLINDER);
        m.model_mat4[0] = 1.0f; m.model_mat4[5] = 1.0f; m.model_mat4[10] = 1.0f; m.model_mat4[15] = 1.0f;
        m.model_mat4[12] = (static_cast<f32>(mode) - 1.0f) * 2.5f;
        m.model_mat4[13] = 2.0f;
        m.r = 1.0f; m.g = 1.0f; m.b = 1.0f; m.a = 1.0f;
        m.roughness = 0.4f; m.metallic = 0.1f;
        m.albedo_tex_id = tex;
        m.cast_shadow = 1u;
        m.uv_scale_x = 2.0f; m.uv_scale_y = 2.0f;
        m.shading_mode = mode;
        ctx.emit_mesh_3d_pbr_v3(ctx.render_user, &m);
    }

    GeaiBillboard3DEx bb{};
    bb.x = 0.0f; bb.y = 4.0f; bb.z = 0.0f; bb.size = 1.2f;
    bb.r = 1.0f; bb.g = 0.8f; bb.b = 0.2f; bb.a = 1.0f;
    bb.texture_id = tex;
    bb.rotation = 0.785398f;
    bb.u0 = 0.0f; bb.v0 = 0.0f; bb.u1 = 0.5f; bb.v1 = 0.5f;
    ctx.emit_billboard_3d_ex(ctx.render_user, &bb);

    ctx.emit_ui_image(ctx.render_user, 16.0f, 16.0f, 32.0f, 32.0f, tex, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f);

    GeaiDrawTextEx t1{320.0f, 20.0f, 0.75f, 1.0f, 1.0f, 1.0f, 1.0f, "CENTER SHADOW", GEAI_TEXT_ALIGN_CENTER, GEAI_TEXT_EFFECT_SHADOW, 0.0f, 0.0f, 0.0f, 0.9f, 1.0f};
    GeaiDrawTextEx t2{620.0f, 44.0f, 0.75f, 1.0f, 0.9f, 0.2f, 1.0f, "RIGHT OUTLINE", GEAI_TEXT_ALIGN_RIGHT, GEAI_TEXT_EFFECT_OUTLINE, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f};
    ctx.emit_text_ex(ctx.render_user, &t1);
    ctx.emit_text_ex(ctx.render_user, &t2);

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 640u;
    gcfg.height = 360u;
    gcfg.headless = true;
    std::string err;
    const bool init_ok = renderer.init(gcfg, err);
    CHECK(init_ok);
    if (init_ok) {
        BuiltinMeshCache mesh_cache;
        render_captured_frame(renderer, capture, mesh_cache, false, 0.5f, true, true, false, nullptr);
        std::vector<u8> rgb;
        CHECK(renderer.readback_rgb24(rgb));
        CHECK(rgb.size() == 640u * 360u * 3u);
        renderer.shutdown();
    }
    CHECK(capture.anomalies == 0u);
}

void test_anomaly_details_and_scenario_keys() {
    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);

    capture.current_tick = 42u;
    ctx.emit_ui_rect(ctx.render_user, 10.0f, 10.0f, 0.0f, 20.0f, 1.0f, 1.0f, 1.0f, 1.0f);
    CHECK(capture.anomalies == 1u);
    CHECK(capture.anomaly_details.size() == 1u);
    CHECK(capture.anomaly_details[0].tick == 42u);
    CHECK(capture.anomaly_details[0].callback == "emit_ui_rect");
    CHECK(capture.anomaly_details[0].reason == "w <= 0");

    const std::string j = serialize_anomaly_details_json(capture, 10u);
    CHECK(j.find("\"tick\":42") != std::string::npos);
    CHECK(j.find("\"callback\":\"emit_ui_rect\"") != std::string::npos);
    CHECK(j.find("\"reason\":\"w <= 0\"") != std::string::npos);

    const std::string scen = R"JSON({
        "name": "v51_input_test",
        "ticks": 60,
        "inputs": [
            {
                "start_tick": 5,
                "end_tick": 15,
                "keys": [32, "W", "SPACE"],
                "mouse_x": 320,
                "mouse_y": 180,
                "mouse_buttons": ["lmb"]
            }
        ],
        "assertions": { "max_anomalies": 0 }
    })JSON";
    geai::sequencer::ScenarioSpec spec{};
    std::string err;
    CHECK(geai::sequencer::parse_scenario_json(scen, spec, err));
    CHECK(spec.steps.size() == 1u);
    CHECK(spec.steps[0].keys.size() == 3u);
    CHECK(spec.steps[0].keys[0] == 32u);
    CHECK(spec.steps[0].keys[1] == static_cast<u8>('W'));
    CHECK(spec.steps[0].keys[2] == 0x20u);
    CHECK(spec.steps[0].has_mouse_screen);
    CHECK(approx(spec.steps[0].mouse_x, 320.0f));
    CHECK(approx(spec.steps[0].mouse_y, 180.0f));
    CHECK((spec.steps[0].mouse_buttons & 1u) != 0u);
}

void test_v51_regressions() {
    // 1. Partial physics_3d_poll_contacts preserves unread tail
    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    ctx.physics_3d_clear(ctx.render_user);
    (void)ctx.physics_3d_add_box(ctx.render_user, -20.0f, -1.0f, -20.0f, 20.0f, 0.0f, 20.0f, 1u);
    for (u32 i = 0u; i < 3u; ++i) {
        (void)ctx.physics_3d_add_dynamic_box(
            ctx.render_user, static_cast<f32>(i) * 3.0f - 3.0f, 0.45f, 0.0f, 0.5f, 0.5f, 0.5f, 1.0f, 1u);
    }
    for (u32 t = 0u; t < 10u; ++t) {
        ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, -9.81f);
    }
    const u32 avail = ctx.physics_3d_poll_contacts(ctx.render_user, nullptr, 0u);
    CHECK(avail >= 2u);
    GeaiPhysicsContact3D one[1]{};
    CHECK(ctx.physics_3d_poll_contacts(ctx.render_user, one, 1u) == 1u);
    const u32 remaining = ctx.physics_3d_poll_contacts(ctx.render_user, nullptr, 0u);
    CHECK(remaining == avail - 1u);
    std::vector<GeaiPhysicsContact3D> rest(remaining > 0u ? remaining : 1u);
    CHECK(ctx.physics_3d_poll_contacts(ctx.render_user, rest.data(), remaining) == remaining);
    CHECK(ctx.physics_3d_poll_contacts(ctx.render_user, nullptr, 0u) == 0u);

    // 2. Scenario parser u32 clamping & 1-char VK allowlist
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

    // 3. apply_scenario_tick_inputs() edge detection and key release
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

    // 4. BuiltinMeshCache::reset_gpu_handles() and DX11 directional light NaN/negative guard
    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 320u;
    gcfg.height = 180u;
    gcfg.headless = true;
    const bool init_ok = renderer.init(gcfg, err);
    CHECK(init_ok);
    if (init_ok) {
        BuiltinMeshCache cache;
        cache.meshes[0].gpu_mesh_id = 77u;
        cache.meshes[0].gpu_renderer_ptr = &renderer;
        cache.reset_gpu_handles();
        CHECK(cache.meshes[0].gpu_mesh_id == 0u);
        CHECK(cache.meshes[0].gpu_renderer_ptr == nullptr);

        const f32 nan_v = std::numeric_limits<f32>::quiet_NaN();
        GeaiDirectionalLight3D bad_dl{};
        bad_dl.dir_x = 0.0f; bad_dl.dir_y = 1.0f; bad_dl.dir_z = 0.0f;
        bad_dl.r = nan_v; bad_dl.g = -2.0f; bad_dl.b = 1.0f;
        bad_dl.intensity = -5.0f; bad_dl.ambient = nan_v;
        ctx.set_directional_light_3d(ctx.render_user, &bad_dl);
        CHECK(capture.anomalies == 1u);
        CHECK(capture.anomaly_details.size() == 1u);
        if (capture.anomaly_details.size() == 1u) {
            CHECK(capture.anomaly_details[0].callback == "set_directional_light_3d");
            CHECK(capture.anomaly_details[0].reason == "non-finite field");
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
    test_abi_v51_header_guards();
    test_physics_rot_impulse_sleep_contacts();
    test_world_to_screen_and_render_v51();
    test_anomaly_details_and_scenario_keys();
    test_v51_regressions();
    return test::finish("test_abi_v51");
}
