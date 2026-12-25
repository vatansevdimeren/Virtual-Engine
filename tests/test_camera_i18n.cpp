#include "test_support.hpp"

#include "geai/camera_i18n.hpp"
#include "geai/json.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

namespace {

bool approx_eq(geai::f32 a, geai::f32 b, geai::f32 eps = 1e-3f) noexcept {
    return std::fabs(a - b) <= eps;
}

void test_camera_2d_deadzone_and_follow() {
    using namespace geai;
    using namespace geai::cam;

    CameraRig2D cam;
    cam.snap_to({0.0f, 0.0f});
    cam.deadzone_x = 2.0f;
    cam.deadzone_y = 1.5f;
    cam.look_ahead_time = 0.0f;

    // Moving target strictly inside deadzone must not move the camera.
    for (int i = 0; i < 60; ++i) {
        cam.update({1.5f, -1.0f}, 1.0f / 60.0f);
    }
    CHECK(approx_eq(cam.position.x, 0.0f, 1e-5f));
    CHECK(approx_eq(cam.position.y, 0.0f, 1e-5f));

    // Moving target outside deadzone converges to target - deadzone edge.
    for (int i = 0; i < 240; ++i) {
        cam.update({10.0f, -6.0f}, 1.0f / 60.0f);
    }
    CHECK(approx_eq(cam.position.x, 8.0f, 0.05f));
    CHECK(approx_eq(cam.position.y, -4.5f, 0.05f));

    // Zero deadzone spring-damper follow converges directly to target.
    cam.deadzone_x = 0.0f;
    cam.deadzone_y = 0.0f;
    for (int i = 0; i < 240; ++i) {
        cam.update({25.0f, 12.0f}, 1.0f / 60.0f);
    }
    CHECK(approx_eq(cam.position.x, 25.0f, 0.05f));
    CHECK(approx_eq(cam.position.y, 12.0f, 0.05f));
}

void test_camera_2d_lookahead_bounds_and_trauma() {
    using namespace geai;
    using namespace geai::cam;

    CameraRig2D cam;
    cam.snap_to({0.0f, 0.0f});
    cam.look_ahead_time = 0.5f;
    cam.look_ahead_max_dist = 3.0f;
    cam.look_ahead_smoothing = 12.0f;

    // High velocity look-ahead should pull camera ahead of target, clamped to max_dist.
    for (int i = 0; i < 180; ++i) {
        cam.update({0.0f, 0.0f}, {20.0f, 0.0f}, 1.0f / 60.0f);
    }
    CHECK(cam.position.x > 2.5f);
    CHECK(cam.position.x <= 3.05f);

    // World bounds clamping.
    cam.set_bounds({-5.0f, -5.0f}, {5.0f, 5.0f});
    cam.viewport_half_w = 1.0f;
    cam.viewport_half_h = 1.0f;
    cam.look_ahead_time = 0.0f;
    for (int i = 0; i < 120; ++i) {
        cam.update({100.0f, -100.0f}, 1.0f / 60.0f);
    }
    CHECK(cam.position.x <= 4.0001f);
    CHECK(cam.position.y >= -4.0001f);

    // Trauma shake & decay.
    cam.add_trauma(-0.5f);
    cam.add_trauma(std::numeric_limits<f32>::quiet_NaN());
    CHECK(cam.trauma == 0.0f);

    cam.add_trauma(0.8f);
    cam.add_trauma(0.6f);  // Clamps at 1.0f
    CHECK(approx_eq(cam.trauma, 1.0f, 1e-6f));

    f32 max_abs_offset = 0.0f;
    f32 max_abs_roll = 0.0f;
    for (int i = 0; i < 20; ++i) {
        cam.update({0.0f, 0.0f}, 1.0f / 60.0f);
        max_abs_offset = std::max(max_abs_offset, std::fabs(cam.offset_x) + std::fabs(cam.offset_y));
        max_abs_roll = std::max(max_abs_roll, std::fabs(cam.roll_rad));
        CHECK(std::fabs(cam.offset_x) <= cam.max_shake_x + 1e-4f);
        CHECK(std::fabs(cam.offset_y) <= cam.max_shake_y + 1e-4f);
        CHECK(std::fabs(cam.roll_rad) <= cam.max_shake_roll_rad + 1e-4f);
    }
    CHECK(max_abs_offset > 0.01f);
    CHECK(max_abs_roll > 0.001f);
    CHECK(cam.trauma < 1.0f && cam.trauma > 0.0f);

    // Let trauma decay completely to zero.
    for (int i = 0; i < 120; ++i) {
        cam.update({0.0f, 0.0f}, 1.0f / 60.0f);
    }
    CHECK(cam.trauma == 0.0f);
    CHECK(cam.offset_x == 0.0f);
    CHECK(cam.offset_y == 0.0f);
    CHECK(cam.roll_rad == 0.0f);
}

void test_camera_2d_target_group() {
    using namespace geai;
    using namespace geai::cam;

    CameraRig2D cam;
    cam.base_view_width = 16.0f;
    cam.base_view_height = 9.0f;
    cam.min_zoom = 0.25f;
    cam.max_zoom = 2.0f;

    const std::array<Vec2f, 2> actors = {
        Vec2f{-10.0f, 2.0f},  // Player
        Vec2f{14.0f, 6.0f},   // Boss
    };
    const f32 padding = 4.0f;
    const FrameResult2D framed = cam.frame_target_group(actors.data(), actors.size(), padding);

    CHECK(approx_eq(framed.center.x, 2.0f, 1e-4f));
    CHECK(approx_eq(framed.center.y, 4.0f, 1e-4f));

    // Required width = 24 + 8 = 32 -> zx = 16 / 32 = 0.5; req height = 4 + 8 = 12 -> zy = 9 / 12 = 0.75.
    CHECK(approx_eq(framed.zoom, 0.5f, 1e-4f));
    CHECK((cam.base_view_width / framed.zoom) >= (24.0f + 2.0f * padding) - 1e-3f);
    CHECK((cam.base_view_height / framed.zoom) >= (4.0f + 2.0f * padding) - 1e-3f);

    // Empty / null input returns current state safely.
    const FrameResult2D empty_res = cam.frame_target_group(nullptr, 0u, 1.0f);
    CHECK(approx_eq(empty_res.zoom, cam.zoom, 1e-5f));

    // Smooth update_target_group converges position and zoom.
    for (int i = 0; i < 240; ++i) {
        (void)cam.update_target_group(actors.data(), actors.size(), padding, 1.0f / 60.0f);
    }
    CHECK(approx_eq(cam.position.x, 2.0f, 0.05f));
    CHECK(approx_eq(cam.position.y, 4.0f, 0.05f));
    CHECK(approx_eq(cam.zoom, 0.5f, 0.02f));
}

void test_camera_3d_orbit() {
    using namespace geai;
    using namespace geai::cam;

    CameraRig3D cam;
    cam.snap_to({0.0f, 1.0f, 0.0f}, 0.0f, 0.3f, 10.0f);
    CHECK(cam.pos.is_finite());
    CHECK(cam.look_at.is_finite());
    CHECK(approx_eq((cam.pos - cam.look_at).length(), 10.0f, 1e-3f));

    cam.add_trauma(0.75f);
    // Orbit across target + yaw + pitch + distance + extreme pitch clamping.
    for (int i = 0; i < 240; ++i) {
        const CameraPose3D p = cam.update({5.0f, 2.0f, -3.0f}, 1.5707963f, 3.0f, 12.0f, 1.0f / 60.0f);
        CHECK(p.pos.is_finite());
        CHECK(p.look_at.is_finite());
        CHECK(std::isfinite(p.roll_rad));
    }
    CHECK(cam.trauma == 0.0f);
    CHECK(approx_eq(cam.target.x, 5.0f, 0.05f));
    CHECK(approx_eq(cam.target.y, 2.0f, 0.05f));
    CHECK(approx_eq(cam.target.z, -3.0f, 0.05f));
    CHECK(cam.pitch <= cam.max_pitch + 1e-4f);
    CHECK(approx_eq(cam.distance, 12.0f, 0.05f));
    CHECK(approx_eq((cam.pos - cam.look_at).length(), 12.0f, 0.1f));

    // NaN resilience.
    const f32 nan = std::numeric_limits<f32>::quiet_NaN();
    const CameraPose3D safe_pose = cam.update({nan, nan, nan}, nan, nan, nan, nan);
    CHECK(safe_pose.pos.is_finite());
    CHECK(safe_pose.look_at.is_finite());
}

void test_i18n_locale_table() {
    using namespace geai::i18n;

    LocaleTable en;
    std::string err;
    const bool ok_en = en.load_json(
        R"json({"ui.play":"Play","hud.score":"Score: {score}","hud.combo":"{player} x{mult} ({{raw}})","only.en":"Fallback Only"})json",
        &err);
    CHECK(ok_en);
    CHECK(en.size() == 4u);
    CHECK(en.tr("ui.play") == "Play");

    // Non-string entry must fail without wiping valid table.
    CHECK(!en.load_json(R"({"bad": 123})", &err));
    CHECK(en.size() == 4u);

    LocaleTable tr_loc;
    CHECK(tr_loc.load_json(R"({"ui.play":"Oyna","hud.score":"Skor: {score}"})", &err));
    tr_loc.set_fallback(&en);

    // Direct lookup, fallback lookup, and missing-key passthrough.
    CHECK(tr_loc.tr("ui.play") == "Oyna");
    CHECK(tr_loc.tr("only.en") == "Fallback Only");
    CHECK(tr_loc.tr("missing.key") == "missing.key");

    // Placeholder interpolation.
    const std::array<std::pair<std::string_view, std::string_view>, 1> score_args = {
        std::pair<std::string_view, std::string_view>{"score", "9001"},
    };
    CHECK(tr_loc.format("hud.score", score_args) == "Skor: 9001");

    // Multi-placeholder, escaped braces, and non-reentrant replacement safety.
    const std::array<std::pair<std::string_view, std::string_view>, 2> combo_args = {
        std::pair<std::string_view, std::string_view>{"player", "{mult}"},
        std::pair<std::string_view, std::string_view>{"mult", "7"},
    };
    CHECK(tr_loc.format("hud.combo", combo_args) == "{mult} x7 ({raw})");

    // Unknown placeholder stays intact.
    const std::array<std::pair<std::string_view, std::string_view>, 1> partial_args = {
        std::pair<std::string_view, std::string_view>{"player", "Hero"},
    };
    CHECK(tr_loc.format("hud.combo", partial_args) == "Hero x{mult} ({raw})");

    // Self-fallback cycle guard.
    en.set_fallback(&en);
    CHECK(en.fallback() == nullptr);
}

void test_frame_profiler() {
    using namespace geai;
    using namespace geai::prof;

    // Test fixed-capacity ring wraparound with small capacity.
    BasicFrameProfiler<4u> ring;
    ring.record("e0", 100u, 10u, 1u);
    ring.record("e1", 110u, 20u, 1u);
    ring.record("e2", 130u, 30u, 2u);
    ring.record("e3", 160u, 40u, 2u);
    ring.record("e4", 200u, 50u, 3u);
    ring.record("e5 \"quoted\"", 250u, 60u, 3u);

    CHECK(ring.count() == 4u);
    CHECK(ring.total_recorded() == 6u);
    CHECK(std::string_view{ring.at(0u).name} == "e2");
    CHECK(std::string_view{ring.at(3u).name} == "e5 \"quoted\"");

    const std::string trace_json = ring.export_chrome_trace_json(42u);
    json::Value doc;
    json::ParseError perr;
    CHECK(json::parse(trace_json, doc, perr));
    CHECK(doc.is_object());

    const json::Value* events = doc.find("traceEvents");
    CHECK(events != nullptr && events->is_array());
    if (events != nullptr && events->is_array()) {
        CHECK(events->size() == 4u);
        const json::Value& first = (*events)[0u];
        CHECK(first.string_at("name") == "e2");
        CHECK(first.string_at("ph") == "X");
        CHECK(first.find("ts") != nullptr && first.find("ts")->as_number() == 130.0);
        CHECK(first.find("dur") != nullptr && first.find("dur")->as_number() == 30.0);
        CHECK(first.find("pid") != nullptr && first.find("pid")->as_number() == 42.0);
        CHECK(first.find("tid") != nullptr && first.find("tid")->as_number() == 2.0);

        const json::Value& last = (*events)[3u];
        CHECK(last.string_at("name") == "e5 \"quoted\"");
        CHECK(last.find("ts") != nullptr && last.find("ts")->as_number() == 250.0);
    }

    ring.clear();
    CHECK(ring.count() == 0u);
    CHECK(ring.export_chrome_trace_json() == "{\"traceEvents\":[]}");

    // Default FrameProfiler alias check.
    FrameProfiler prof;
    prof.record("physics", 1000u, 450u, 0u);
    prof.record("render", 1450u, 800u, 0u);
    CHECK(prof.count() == 2u);
    json::Value doc2;
    CHECK(json::parse(prof.export_chrome_trace_json(), doc2, perr));
}

}  // namespace

int main() {
    test_camera_2d_deadzone_and_follow();
    test_camera_2d_lookahead_bounds_and_trauma();
    test_camera_2d_target_group();
    test_camera_3d_orbit();
    test_i18n_locale_table();
    test_frame_profiler();
    return ::test::finish("test_camera_i18n");
}
