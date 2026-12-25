#include "geai/analytics.hpp"
#include "geai/json.hpp"
#include "test_support.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

bool approx_eq(geai::f64 a, geai::f64 b, geai::f64 eps = 1e-4) noexcept {
    return std::fabs(a - b) <= eps;
}

void test_heatmap_basic_and_hotspot() {
    geai::analytics::Heatmap2D hm;
    hm.init(4u, 4u, 0.0f, 0.0f, 40.0f, 40.0f);

    CHECK(hm.width() == 4u);
    CHECK(hm.height() == 4u);
    CHECK(!hm.empty());
    CHECK(hm.max_value() == 0.0f);

    geai::f32 hx = -1.0f;
    geai::f32 hy = -1.0f;
    CHECK(!hm.hotspot(hx, hy));
    CHECK(hx == 0.0f && hy == 0.0f);

    // Cell (0, 0) covers [0, 10) x [0, 10) -> center (5, 5)
    hm.record(2.0f, 3.0f, 1.0f);
    // Cell (2, 1) covers [20, 30) x [10, 20) -> center (25, 15)
    hm.record(22.0f, 14.0f, 3.0f);
    hm.record(28.0f, 19.0f, 2.5f);
    // Boundary max point (40, 40) clamps to cell (3, 3)
    hm.record(40.0f, 40.0f, 2.0f);

    // Out-of-bounds, negative weight, and NaN must be ignored
    hm.record(-5.0f, 5.0f, 10.0f);
    hm.record(50.0f, 5.0f, 10.0f);
    hm.record(5.0f, 5.0f, -3.0f);
    hm.record(std::numeric_limits<geai::f32>::quiet_NaN(), 5.0f, 10.0f);

    CHECK(approx_eq(hm.sample(0u, 0u), 1.0));
    CHECK(approx_eq(hm.sample(2u, 1u), 5.5));
    CHECK(approx_eq(hm.sample(3u, 3u), 2.0));
    CHECK(hm.sample(99u, 99u) == 0.0f);
    CHECK(approx_eq(hm.max_value(), 5.5));

    CHECK(hm.hotspot(hx, hy));
    CHECK(approx_eq(hx, 25.0));
    CHECK(approx_eq(hy, 15.0));

    hm.clear();
    CHECK(hm.max_value() == 0.0f);
    CHECK(!hm.hotspot(hx, hy));
}

void test_heatmap_thermal_rgb_and_png() {
    // Verify thermal ramp endpoints: blue -> cyan -> yellow -> red
    geai::u8 r = 0u, g = 0u, b = 0u;
    geai::analytics::thermal_color_rgb24(0.0f, r, g, b);
    CHECK(r == 0u && g == 0u && b == 255u);

    geai::analytics::thermal_color_rgb24(1.0f / 3.0f, r, g, b);
    CHECK(r == 0u && g == 255u && b == 255u);

    geai::analytics::thermal_color_rgb24(2.0f / 3.0f, r, g, b);
    CHECK(r == 255u && g == 255u && b == 0u);

    geai::analytics::thermal_color_rgb24(1.0f, r, g, b);
    CHECK(r == 255u && g == 0u && b == 0u);

    geai::analytics::Heatmap2D hm;
    hm.init(4u, 2u, 0.0f, 0.0f, 4.0f, 2.0f);
    // Row 0: weights 0, 1, 2, 3 (normalized: 0, 1/3, 2/3, 1)
    hm.record(1.5f, 0.5f, 1.0f);
    hm.record(2.5f, 0.5f, 2.0f);
    hm.record(3.5f, 0.5f, 3.0f);

    std::vector<geai::u8> rgb;
    hm.render_rgb24(rgb);
    CHECK(rgb.size() == 4u * 2u * 3u);

    // Pixel (0, 0) -> blue (0, 0, 255)
    CHECK(rgb[0] == 0u && rgb[1] == 0u && rgb[2] == 255u);
    // Pixel (1, 0) -> cyan (0, 255, 255)
    CHECK(rgb[3] == 0u && rgb[4] == 255u && rgb[5] == 255u);
    // Pixel (2, 0) -> yellow (255, 255, 0)
    CHECK(rgb[6] == 255u && rgb[7] == 255u && rgb[8] == 0u);
    // Pixel (3, 0) -> red (255, 0, 0)
    CHECK(rgb[9] == 255u && rgb[10] == 0u && rgb[11] == 0u);

    // Export PNG and validate PNG signature
    const std::filesystem::path png_path =
        std::filesystem::temp_directory_path() / "geai_test_analytics_heatmap.png";
    const std::string path_str = png_path.string();
    CHECK(hm.save_png(path_str.c_str()));

    std::ifstream ifs(png_path, std::ios::binary);
    CHECK(ifs.good());
    unsigned char sig[8]{};
    ifs.read(reinterpret_cast<char*>(sig), 8);
    CHECK(ifs.gcount() == 8);
    CHECK(sig[0] == 0x89u && sig[1] == 0x50u && sig[2] == 0x4Eu && sig[3] == 0x47u &&
          sig[4] == 0x0Du && sig[5] == 0x0Au && sig[6] == 0x1Au && sig[7] == 0x0Au);
    ifs.close();

    std::error_code ec;
    std::filesystem::remove(png_path, ec);
}

void test_match_telemetry_and_json() {
    geai::analytics::MatchTelemetry t;
    t.tick_rate_hz = 60.0f;
    t.stuck_epsilon = 1e-3f;

    // Initial state
    CHECK(t.ticks == 0u);
    CHECK(t.dps() == 0.0);
    CHECK(t.kd_ratio() == 0.0);
    CHECK(t.stuck_ratio() == 0.0);
    CHECK(t.net_gold_flow() == 0);

    // 120 ticks = 2.0 seconds at 60 Hz:
    // - 12 stuck ticks (move_input_held = true, moved_dist < eps)
    // - 48 idle ticks (move_input_held = false, moved_dist = 0 -> NOT stuck)
    // - 60 moving ticks (move_input_held = true, moved_dist = 0.25 -> NOT stuck)
    for (int i = 0; i < 12; ++i) {
        t.record_tick(0.0002f, true);
    }
    for (int i = 0; i < 48; ++i) {
        t.record_tick(0.0f, false);
    }
    for (int i = 0; i < 60; ++i) {
        t.record_tick(0.25f, true);
    }

    CHECK(t.ticks == 120u);
    CHECK(t.stuck_ticks == 12u);
    CHECK(approx_eq(t.stuck_ratio(), 0.1));

    // Damage & DPS
    t.record_damage(200.0f, 35.0f);
    t.record_damage(100.0f, 15.0f);
    t.record_damage(-50.0f, std::numeric_limits<geai::f32>::quiet_NaN());
    CHECK(approx_eq(t.damage_dealt, 300.0));
    CHECK(approx_eq(t.damage_taken, 50.0));
    CHECK(approx_eq(t.dps(), 150.0));

    // Kills & deaths
    t.record_kill();
    t.record_kill();
    t.record_kill();
    CHECK(approx_eq(t.kd_ratio(), 3.0));  // 0 deaths -> returns kills
    t.record_death();
    t.record_death();
    CHECK(approx_eq(t.kd_ratio(), 1.5));

    // Pickups & economy
    t.record_pickup(4u);
    t.record_economy(250);
    t.record_economy(-100);
    t.record_economy(0);
    CHECK(t.pickups == 4u);
    CHECK(t.gold_earned == 250);
    CHECK(t.gold_spent == 100);
    CHECK(t.net_gold_flow() == 150);

    // Export JSON and validate with strict RFC 8259 parser
    const std::string json_text = t.export_json();
    geai::json::Value doc;
    geai::json::ParseError err;
    CHECK(geai::json::parse(json_text, doc, err));
    CHECK(doc.is_object());

    const auto check_num = [&](const char* key, geai::f64 expected) {
        const geai::json::Value* val = doc.find(key);
        CHECK(val != nullptr && val->is_number());
        if (val != nullptr && val->is_number()) {
            CHECK(approx_eq(val->as_number(), expected));
        }
    };

    check_num("ticks", 120.0);
    check_num("tick_rate_hz", 60.0);
    check_num("damage_dealt", 300.0);
    check_num("damage_taken", 50.0);
    check_num("dps", 150.0);
    check_num("kills", 3.0);
    check_num("deaths", 2.0);
    check_num("kd_ratio", 1.5);
    check_num("stuck_ticks", 12.0);
    check_num("stuck_ratio", 0.1);
    check_num("pickups", 4.0);
    check_num("gold_earned", 250.0);
    check_num("gold_spent", 100.0);
    check_num("net_gold_flow", 150.0);

    t.reset();
    CHECK(t.ticks == 0u);
    CHECK(t.kills == 0u);
    CHECK(t.net_gold_flow() == 0);
}

}  // namespace

int main() {
    test_heatmap_basic_and_hotspot();
    test_heatmap_thermal_rgb_and_png();
    test_match_telemetry_and_json();
    return ::test::finish("test_analytics");
}
