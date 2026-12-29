#include "geai/anti_slop.hpp"
#include "geai/style.hpp"
#include "geai/vector_art.hpp"
#include "test_support.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace {

using namespace geai;

void test_style_presets_and_json_roundtrip() {
    const char* presets[] = {
        "tactical_clean", "pixel_art", "noir", "cozy_pastel", "retro_crt", "cyberpunk", "custom"
    };
    for (const char* name : presets) {
        CHECK(style::is_valid_preset(name));
        const style::StyleProfile p = style::make_preset(name);
        const std::string text = style::serialize_style_json(p);
        style::StyleProfile parsed{};
        std::string err;
        CHECK(style::parse_style_json(text, parsed, err));
        CHECK(err.empty());
        CHECK(parsed.preset == p.preset);
        CHECK(parsed.pixel_art == p.pixel_art);
        CHECK(std::fabs(parsed.ambient - p.ambient) < 0.01f);
        CHECK(std::fabs(parsed.primary.r - p.primary.r) < 0.01f);
        CHECK(std::fabs(parsed.screen_shake_scale - p.screen_shake_scale) < 0.01f);
        CHECK(parsed.qa.min_unique_colors == p.qa.min_unique_colors);

        const GeaiArtStyle c_style = style::to_c_art_style(parsed);
        CHECK(c_style.pixel_art == (parsed.pixel_art ? 1u : 0u));
        CHECK(c_style.ambient >= 0.0f && c_style.ambient <= 1.0f);
    }

    // Invalid preset must be rejected cleanly
    style::StyleProfile bad{};
    std::string err;
    CHECK(!style::parse_style_json("{\"preset\":\"unknown_slop_xyz\"}", bad, err));
    CHECK(!err.empty());
}

void test_visual_audit_catches_slop_and_passes_detailed_frames() {
    const style::StyleProfile prof = style::make_preset("tactical_clean");

    // 1. Pitch-black image must fail with BLACK_SCREEN
    std::vector<u8> black(64u * 64u * 4u, 0u);
    for (usize i = 0u; i < 64u * 64u; ++i) black[i * 4u + 3u] = 255u;
    const qa::VisualAuditReport rep_black = qa::audit_rgba8_strip(black.data(), 64u, 64u, 1u, prof.qa);
    CHECK(!rep_black.pass);
    CHECK(rep_black.quality_score < 40u);
    bool has_black_flag = false;
    for (const auto& f : rep_black.slop_flags) {
        if (f == "BLACK_SCREEN") has_black_flag = true;
    }
    CHECK(has_black_flag);

    // 2. Identical 2-frame strip must trigger FROZEN_FRAMES
    u32 tw = 0u, th = 0u;
    std::vector<u8> brick;
    CHECK(assets::generate_procedural_rgba8("brick", 64u, 42u, prof, tw, th, brick));
    CHECK(tw == 64u && th == 64u);

    std::vector<u8> frozen_strip(128u * 64u * 4u, 255u);
    for (u32 y = 0u; y < 64u; ++y) {
        for (u32 x = 0u; x < 64u; ++x) {
            const usize src = (static_cast<usize>(y) * 64u + x) * 4u;
            const usize dst0 = (static_cast<usize>(y) * 128u + x) * 4u;
            const usize dst1 = (static_cast<usize>(y) * 128u + (64u + x)) * 4u;
            for (usize c = 0u; c < 4u; ++c) {
                frozen_strip[dst0 + c] = brick[src + c];
                frozen_strip[dst1 + c] = brick[src + c];
            }
        }
    }
    const qa::VisualAuditReport rep_frozen = qa::audit_rgba8_strip(frozen_strip.data(), 128u, 64u, 2u, prof.qa);
    bool has_frozen_flag = false;
    for (const auto& f : rep_frozen.slop_flags) {
        if (f == "FROZEN_FRAMES") has_frozen_flag = true;
    }
    CHECK(has_frozen_flag);

    // 3. Multi-frame animated hero_sheet must generate cleanly and show inter-frame motion
    u32 sw = 0u, sh = 0u;
    std::vector<u8> hero;
    CHECK(assets::generate_procedural_rgba8("hero_sheet", 32u, 7u, prof, sw, sh, hero));
    CHECK(sw == 128u && sh == 32u);
    const qa::VisualAuditReport rep_hero = qa::audit_rgba8_strip(hero.data(), sw, sh, 4u, prof.qa);
    CHECK(rep_hero.inter_frame_motion_pct > 1.0f);
    CHECK(rep_hero.edge_density > 0.05f);

    // 4. 2-frame KeyframeStrip with 2px RGB(16,18,24) divider must NOT misalign to d=0 (#32)
    const u32 ks_w = 64u + 2u + 64u;
    std::vector<u8> ks_frozen(static_cast<usize>(ks_w) * 64u * 4u, 255u);
    for (u32 y = 0u; y < 64u; ++y) {
        for (u32 x = 0u; x < 64u; ++x) {
            const usize src = (static_cast<usize>(y) * 64u + x) * 4u;
            const usize d0 = (static_cast<usize>(y) * ks_w + x) * 4u;
            const usize d1 = (static_cast<usize>(y) * ks_w + (66u + x)) * 4u;
            for (usize c = 0u; c < 4u; ++c) {
                ks_frozen[d0 + c] = brick[src + c];
                ks_frozen[d1 + c] = brick[src + c];
            }
        }
        for (u32 dx = 0u; dx < 2u; ++dx) {
            const usize sep = (static_cast<usize>(y) * ks_w + (64u + dx)) * 4u;
            ks_frozen[sep + 0u] = 16u;
            ks_frozen[sep + 1u] = 18u;
            ks_frozen[sep + 2u] = 24u;
            ks_frozen[sep + 3u] = 255u;
        }
    }
    const qa::VisualAuditReport rep_ks_frozen = qa::audit_rgba8_strip(ks_frozen.data(), ks_w, 64u, 2u, prof.qa);
    CHECK(rep_ks_frozen.inter_frame_motion_pct == 0.0f);
    bool ks_has_frozen = false;
    for (const auto& f : rep_ks_frozen.slop_flags) {
        if (f == "FROZEN_FRAMES") ks_has_frozen = true;
    }
    CHECK(ks_has_frozen);
}

void test_all_procedural_asset_generators_deterministic() {
    const style::StyleProfile prof = style::make_preset("pixel_art");
    const char* kinds[] = {"brick", "metal", "wood", "grass", "water", "grid", "hero_sheet", "enemy_sheet"};
    for (const char* k : kinds) {
        u32 w1 = 0u, h1 = 0u, w2 = 0u, h2 = 0u;
        std::vector<u8> a, b;
        CHECK(assets::generate_procedural_rgba8(k, 32u, 99u, prof, w1, h1, a));
        CHECK(assets::generate_procedural_rgba8(k, 32u, 99u, prof, w2, h2, b));
        CHECK(w1 == w2 && h1 == h2 && a == b);
    }
    u32 wx = 0u, hx = 0u;
    std::vector<u8> bad;
    CHECK(!assets::generate_procedural_rgba8("invalid_kind", 32u, 1u, prof, wx, hx, bad));
}

void test_hd_vector_art_and_json_rasterizer() {
    const style::StyleProfile prof = style::make_preset("tactical_clean");
    CHECK(!prof.pixel_art);  // Default must be smooth HD, not pixel_art

    const char* hd_kinds[] = {"hd_hero", "hd_enemy", "hd_orb", "hd_tile", "hd_crate"};
    for (const char* k : hd_kinds) {
        u32 w = 0u, h = 0u;
        std::vector<u8> rgba;
        CHECK(art::generate_hd_vector_rgba8(k, 128u, prof, w, h, rgba));
        CHECK(w == 128u && h == 128u && rgba.size() == 128u * 128u * 4u);
    }

    // Declarative JSON vector art recipe
    const char* recipe = R"JSON({
        "bg": [0.05, 0.07, 0.11, 1.0],
        "shapes": [
            {"type":"circle","cx":0.5,"cy":0.5,"r":0.34,"fill":[0.2,0.85,0.75,1.0],"stroke_width":0.03,"shadow":0.04},
            {"type":"capsule","ax":0.36,"ay":0.45,"bx":0.64,"by":0.45,"r":0.05,"fill":[1.0,0.78,0.2,1.0]}
        ]
    })JSON";
    u32 vw = 0u, vh = 0u;
    std::vector<u8> vrgba;
    std::string verr;
    CHECK(art::rasterize_vector_json(recipe, 128u, vw, vh, vrgba, verr));
    CHECK(verr.empty() && vw == 128u && vh == 128u);
    const qa::VisualAuditReport rep = qa::audit_rgba8_strip(vrgba.data(), vw, vh, 1u, prof.qa);
    CHECK(rep.pass);
    CHECK(rep.quality_score == 100u);
}

}  // namespace

int main() {
    test_style_presets_and_json_roundtrip();
    test_visual_audit_catches_slop_and_passes_detailed_frames();
    test_all_procedural_asset_generators_deterministic();
    test_hd_vector_art_and_json_rasterizer();
    return ::test::finish("test_style_audit");
}
