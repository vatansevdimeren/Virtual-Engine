#pragma once

#include "geai/style.hpp"
#include "geai/types.hpp"

#include <sstream>
#include <string>
#include <string_view>

namespace geai::templates {

// ============================================================================
// Genre-Specific Zero-Slop Game Template Generator (ABI v4.11)
// ============================================================================

enum class GenreTemplate : u8 {
    TopDown = 0,
    Platformer = 1,
    Fps3D = 2,
    Racing3D = 3
};

struct GeneratedGameFiles {
    std::string style_json;
    std::string state_hpp;
    std::string module_cpp;
    std::string manifest_json;
    std::string scenario_json;
    std::string cmake_lists;
    std::string input_map_json;
};

inline const char* template_name(GenreTemplate genre) noexcept {
    switch (genre) {
        case GenreTemplate::TopDown: return "topdown";
        case GenreTemplate::Platformer: return "platformer";
        case GenreTemplate::Fps3D: return "fps3d";
        case GenreTemplate::Racing3D: return "racing3d";
    }
    return "topdown";
}

inline bool is_valid_template(std::string_view name) noexcept {
    return name == "topdown" ||
           name == "platformer" ||
           name == "fps3d" ||
           name == "racing3d";
}

inline GenreTemplate parse_template_name(std::string_view name) noexcept {
    if (name == "platformer") return GenreTemplate::Platformer;
    if (name == "fps3d") return GenreTemplate::Fps3D;
    if (name == "racing3d") return GenreTemplate::Racing3D;
    return GenreTemplate::TopDown;
}

namespace detail {

inline std::string sanitize_ident(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char ch : s) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_') {
            out.push_back(static_cast<char>(ch));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        out = "game";
    }
    if (out[0] >= '0' && out[0] <= '9') {
        out.insert(out.begin(), '_');
    }
    return out;
}

inline std::string escape_json(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch >= 0x20u) out.push_back(static_cast<char>(ch));
                break;
        }
    }
    return out;
}

inline std::string make_style_json(GenreTemplate genre, std::string_view style_preset) {
    const std::string_view preset = style_preset.empty() ? std::string_view("tactical_clean") : style_preset;
    style::StyleProfile s = style::make_preset(preset);
    if (genre == GenreTemplate::Fps3D || genre == GenreTemplate::Racing3D) {
        s.fog_enabled = true;
        if (genre == GenreTemplate::Racing3D) {
            s.fog_start = 24.0f;
            s.fog_end = 110.0f;
        }
    }
    return style::serialize_style_json(s);
}

inline std::string make_state_hpp(std::string_view ident, GenreTemplate genre) {
    std::ostringstream os;
    os << "#pragma once\n"
       << "\n"
       << "#include <cstddef>\n"
       << "#include <cstdint>\n"
       << "#include <cstring>\n"
       << "#include <new>\n"
       << "\n"
       << "namespace " << ident << "_game {\n"
       << "\n"
       << "inline constexpr uint64_t kFnvOffset = 14695981039346656037ULL;\n"
       << "inline constexpr uint64_t kFnvPrime  = 1099511628211ULL;\n"
       << "\n"
       << "inline uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) noexcept {\n"
       << "    const auto* p = static_cast<const uint8_t*>(data);\n"
       << "    for (size_t i = 0; i < n; ++i) {\n"
       << "        h ^= static_cast<uint64_t>(p[i]);\n"
       << "        h *= kFnvPrime;\n"
       << "    }\n"
       << "    return h;\n"
       << "}\n"
       << "\n"
       << "struct Vec2f {\n"
       << "    float x = 0.0f;\n"
       << "    float y = 0.0f;\n"
       << "};\n"
       << "\n"
       << "struct State {\n"
       << "    uint64_t tick = 0u;\n"
       << "    uint32_t initialized = 0u;\n"
       << "    uint32_t score = 0u;\n"
       << "    uint32_t health = 100u;\n"
       << "    float shake_timer = 0.0f;\n"
       << "    float action_cooldown = 0.0f;\n"
       << "    float dash_cooldown = 0.0f;\n"
       << "    float flash_timer = 0.0f;\n";

    if (genre == GenreTemplate::TopDown) {
        os << "    float player_x = 0.0f;\n"
           << "    float player_y = 0.0f;\n"
           << "    float player_vx = 0.0f;\n"
           << "    float player_vy = 0.0f;\n"
           << "    float aim_x = 1.0f;\n"
           << "    float aim_y = 0.0f;\n"
           << "    float bolt_x = 0.0f;\n"
           << "    float bolt_y = 0.0f;\n"
           << "    float bolt_vx = 0.0f;\n"
           << "    float bolt_vy = 0.0f;\n"
           << "    uint32_t bolt_active = 0u;\n"
           << "    float enemy_angle = 0.0f;\n"
           << "    float pickup_x = 140.0f;\n"
           << "    float pickup_y = -60.0f;\n"
           << "    uint32_t pickup_active = 1u;\n";
    } else if (genre == GenreTemplate::Platformer) {
        os << "    float player_x = -120.0f;\n"
           << "    float player_y = -40.0f;\n"
           << "    float player_vx = 0.0f;\n"
           << "    float player_vy = 0.0f;\n"
           << "    float coyote_timer = 0.0f;\n"
           << "    float jump_buffer = 0.0f;\n"
           << "    uint32_t grounded = 0u;\n"
           << "    uint32_t facing = 1u;\n"
           << "    uint32_t gem_collected = 0u;\n"
           << "    uint32_t prev_jump = 0u;\n";
    } else if (genre == GenreTemplate::Fps3D) {
        os << "    float cam_x = 0.0f;\n"
           << "    float cam_y = 1.65f;\n"
           << "    float cam_z = -9.0f;\n"
           << "    float yaw = 0.0f;\n"
           << "    float pitch = 0.0f;\n"
           << "    float muzzle_timer = 0.0f;\n"
           << "    float bob_phase = 0.0f;\n"
           << "    uint32_t shots_fired = 0u;\n"
           << "    float target_angle = 0.0f;\n";
    } else {
        os << "    float car_x = 0.0f;\n"
           << "    float car_z = 0.0f;\n"
           << "    float car_speed = 18.0f;\n"
           << "    float car_heading = 0.0f;\n"
           << "    float boost_energy = 1.0f;\n"
           << "    float steer_smooth = 0.0f;\n"
           << "    float track_progress = 0.0f;\n"
           << "    uint32_t lap = 1u;\n";
    }

    os << "};\n"
       << "\n"
       << "inline uint64_t hash_state(const State& s) noexcept {\n"
       << "    return fnv1a_bytes(kFnvOffset, &s, sizeof(State));\n"
       << "}\n"
       << "\n"
       << "}  // namespace " << ident << "_game\n";
    return os.str();
}

inline void write_module_header(std::ostringstream& os, std::string_view ident, std::string_view state_hdr) {
    os << "#include \"" << state_hdr << "\"\n"
       << "#include \"geai/module_api.h\"\n"
       << "\n"
       << "#include <algorithm>\n"
       << "#include <cmath>\n"
       << "#include <cstdio>\n"
       << "#include <cstring>\n"
       << "\n"
       << "namespace {\n"
       << "\n"
       << "using State = " << ident << "_game::State;\n"
       << "\n"
       << "inline GeaiArtStyle resolve_style(const GeaiHostContext* ctx) noexcept {\n"
       << "    if (ctx && ctx->art_style) {\n"
       << "        return *ctx->art_style;\n"
       << "    }\n"
       << "    GeaiArtStyle s{};\n"
       << "    s.bg_r = 0.06f; s.bg_g = 0.08f; s.bg_b = 0.11f;\n"
       << "    s.primary_r = 0.20f; s.primary_g = 0.78f; s.primary_b = 0.72f;\n"
       << "    s.secondary_r = 0.85f; s.secondary_g = 0.88f; s.secondary_b = 0.92f;\n"
       << "    s.accent_r = 0.96f; s.accent_g = 0.68f; s.accent_b = 0.22f;\n"
       << "    s.danger_r = 0.92f; s.danger_g = 0.26f; s.danger_b = 0.30f;\n"
       << "    s.ambient = 0.24f;\n"
       << "    s.bloom_intensity = 0.35f;\n"
       << "    s.exposure = 1.08f;\n"
       << "    s.vignette = 0.20f;\n"
       << "    s.screen_shake_scale = 1.0f;\n"
       << "    s.hitstop_ms = 35.0f;\n"
       << "    s.particle_density = 1.0f;\n"
       << "    s.camera_smoothing = 8.0f;\n"
       << "    return s;\n"
       << "}\n"
       << "\n"
       << "inline State* get_state(GeaiHostContext* ctx) noexcept {\n"
       << "    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(State)) {\n"
       << "        return nullptr;\n"
       << "    }\n"
       << "    return static_cast<State*>(ctx->persistent_state);\n"
       << "}\n"
       << "\n"
       << "inline const State* get_state_const(const GeaiHostContext* ctx) noexcept {\n"
       << "    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(State)) {\n"
       << "        return nullptr;\n"
       << "    }\n"
       << "    return static_cast<const State*>(ctx->persistent_state);\n"
       << "}\n"
       << "\n"
       << "inline void emit_quad(GeaiHostContext* ctx, float x, float y, float w, float h,\n"
       << "                      float r, float g, float b, float a, float emissive = 0.0f) noexcept {\n"
       << "    if (!ctx || !ctx->emit_quad) return;\n"
       << "    GeaiDrawQuad q{};\n"
       << "    q.x = x; q.y = y; q.w = w; q.h = h;\n"
       << "    q.r = r; q.g = g; q.b = b; q.a = a;\n"
       << "    q.emissive = emissive;\n"
       << "    ctx->emit_quad(ctx->render_user, &q);\n"
       << "}\n"
       << "\n"
       << "inline void emit_text(GeaiHostContext* ctx, float x, float y, float scale,\n"
       << "                      float r, float g, float b, const char* msg) noexcept {\n"
       << "    if (!ctx || !ctx->emit_text || !msg) return;\n"
       << "    GeaiDrawText t{};\n"
       << "    t.x = x; t.y = y; t.scale = scale;\n"
       << "    t.r = r; t.g = g; t.b = b; t.a = 1.0f; t.text = msg;\n"
       << "    ctx->emit_text(ctx->render_user, &t);\n"
       << "}\n"
       << "\n"
       << "inline void emit_sfx(GeaiHostContext* ctx, GeaiSfxId id, float vol, float pitch) noexcept {\n"
       << "    if (!ctx || !ctx->emit_sfx) return;\n"
       << "    ctx->emit_sfx(ctx->render_user, id, vol, pitch);\n"
       << "}\n"
       << "\n"
       << "inline bool action_down(const GeaiHostContext* ctx, const char* action, uint32_t fallback_btn) noexcept {\n"
       << "    if (ctx && ctx->is_action_down && action && ctx->is_action_down(ctx->render_user, action) != 0) {\n"
       << "        return true;\n"
       << "    }\n"
       << "    return ctx && ((ctx->buttons & fallback_btn) != 0u);\n"
       << "}\n"
       << "\n"
       << "inline void report_meta(GeaiHostContext* ctx, uint32_t entity_id, const char* name, const char* tag,\n"
       << "                        float x, float y, float z, float radius, float health, uint32_t flags = 0u) noexcept {\n"
       << "    if (!ctx || !ctx->report_entity_meta) return;\n"
       << "    GeaiEntityMeta meta{entity_id, name, tag, x, y, z, radius, health, flags};\n"
       << "    ctx->report_entity_meta(ctx->render_user, &meta);\n"
       << "}\n"
       << "\n";
}

inline void write_topdown_body(std::ostringstream& os, std::string_view game_name) {
    os << "inline void emit_light2d(GeaiHostContext* ctx, float x, float y, float radius,\n"
       << "                         float intensity, float r, float g, float b) noexcept {\n"
       << "    if (!ctx || !ctx->emit_light) return;\n"
       << "    GeaiPointLight l{x, y, radius, intensity, r, g, b};\n"
       << "    ctx->emit_light(ctx->render_user, &l);\n"
       << "}\n\n"
       << "int mod_init(GeaiHostContext* ctx) {\n"
       << "    State* s = get_state(ctx);\n"
       << "    if (!s) return -1;\n"
       << "    std::memset(s, 0, sizeof(*s));\n"
       << "    new (s) State{};\n"
       << "    s->initialized = 1u;\n"
       << "    if (ctx->load_input_map) {\n"
       << "        ctx->load_input_map(ctx->render_user, \"input_map.json\");\n"
       << "    }\n"
       << "    return 0;\n"
       << "}\n\n"
       << "int mod_tick(GeaiHostContext* ctx) {\n"
       << "    State* s = get_state(ctx);\n"
       << "    if (!s) return -1;\n"
       << "    if (!s->initialized) { mod_init(ctx); }\n"
       << "    const float dt = std::clamp(ctx->dt, 0.001f, 0.05f);\n"
       << "    const GeaiArtStyle art = resolve_style(ctx);\n"
       << "    s->tick += 1u;\n"
       << "    s->action_cooldown = std::max(0.0f, s->action_cooldown - dt);\n"
       << "    s->dash_cooldown = std::max(0.0f, s->dash_cooldown - dt);\n"
       << "    s->shake_timer = std::max(0.0f, s->shake_timer - dt);\n"
       << "    s->flash_timer = std::max(0.0f, s->flash_timer - dt);\n\n"
       << "    float mx = 0.0f, my = 0.0f;\n"
       << "    if (action_down(ctx, \"move_left\", GEAI_BTN_LEFT))   mx -= 1.0f;\n"
       << "    if (action_down(ctx, \"move_right\", GEAI_BTN_RIGHT)) mx += 1.0f;\n"
       << "    if (action_down(ctx, \"move_up\", GEAI_BTN_UP))       my += 1.0f;\n"
       << "    if (action_down(ctx, \"move_down\", GEAI_BTN_DOWN))   my -= 1.0f;\n"
       << "    const float mlen = std::sqrt(mx * mx + my * my);\n"
       << "    if (mlen > 0.001f) {\n"
       << "        mx /= mlen; my /= mlen;\n"
       << "        s->aim_x = mx; s->aim_y = my;\n"
       << "    }\n\n"
       << "    float speed = 190.0f;\n"
       << "    if (action_down(ctx, \"dash\", GEAI_BTN_DASH) && s->dash_cooldown <= 0.0f) {\n"
       << "        speed = 540.0f;\n"
       << "        s->dash_cooldown = 0.75f;\n"
       << "        s->shake_timer = 0.14f;\n"
       << "        emit_sfx(ctx, GEAI_SFX_DASH, 0.55f, 1.15f);\n"
       << "    }\n"
       << "    s->player_vx = mx * speed;\n"
       << "    s->player_vy = my * speed;\n"
       << "    s->player_x = std::clamp(s->player_x + s->player_vx * dt, -260.0f, 260.0f);\n"
       << "    s->player_y = std::clamp(s->player_y + s->player_vy * dt, -135.0f, 135.0f);\n\n"
       << "    if (action_down(ctx, \"action\", GEAI_BTN_ACTION) && s->action_cooldown <= 0.0f) {\n"
       << "        s->action_cooldown = 0.22f;\n"
       << "        s->bolt_active = 1u;\n"
       << "        s->bolt_x = s->player_x + s->aim_x * 16.0f;\n"
       << "        s->bolt_y = s->player_y + s->aim_y * 16.0f;\n"
       << "        s->bolt_vx = s->aim_x * 460.0f;\n"
       << "        s->bolt_vy = s->aim_y * 460.0f;\n"
       << "        s->shake_timer = 0.08f;\n"
       << "        s->flash_timer = 0.08f;\n"
       << "        emit_sfx(ctx, GEAI_SFX_SHOOT, 0.45f, 1.05f);\n"
       << "    }\n\n"
       << "    if (s->bolt_active) {\n"
       << "        s->bolt_x += s->bolt_vx * dt;\n"
       << "        s->bolt_y += s->bolt_vy * dt;\n"
       << "        if (std::fabs(s->bolt_x) > 300.0f || std::fabs(s->bolt_y) > 165.0f) {\n"
       << "            s->bolt_active = 0u;\n"
       << "        }\n"
       << "    }\n"
       << "    s->enemy_angle += dt * 1.4f;\n"
       << "    const float ex = std::cos(s->enemy_angle) * 115.0f;\n"
       << "    const float ey = std::sin(s->enemy_angle * 1.3f) * 65.0f;\n\n"
       << "    const float dxp = s->player_x - s->pickup_x;\n"
       << "    const float dyp = s->player_y - s->pickup_y;\n"
       << "    if (s->pickup_active && (dxp * dxp + dyp * dyp) < 28.0f * 28.0f) {\n"
       << "        s->score += 100u;\n"
       << "        s->pickup_x = -s->pickup_x * 0.85f;\n"
       << "        s->pickup_y = -s->pickup_y * 0.85f;\n"
       << "        emit_sfx(ctx, GEAI_SFX_PICKUP, 0.60f, 1.25f);\n"
       << "    }\n\n"
       << "    const float shake = s->shake_timer * 18.0f * art.screen_shake_scale;\n"
       << "    const float cam_x = s->player_x * 0.15f + std::sin(static_cast<float>(s->tick) * 1.9f) * shake;\n"
       << "    const float cam_y = s->player_y * 0.15f + std::cos(static_cast<float>(s->tick) * 2.3f) * shake;\n"
       << "    if (ctx->set_camera_2d) {\n"
       << "        ctx->set_camera_2d(ctx->render_user, cam_x, cam_y, 640.0f, 360.0f, art.ambient);\n"
       << "    }\n"
       << "    if (ctx->set_post_process_v2) {\n"
       << "        GeaiPostProcessV2 pp{1u, 0.88f, art.bloom_intensity, art.exposure, art.vignette, 0.20f, 1.08f, 1.05f, 0.04f, 0.02f, 0.03f};\n"
       << "        ctx->set_post_process_v2(ctx->render_user, &pp);\n"
       << "    } else if (ctx->set_post_process) {\n"
       << "        GeaiPostProcess pp{1u, 0.88f, art.bloom_intensity, art.exposure, art.vignette};\n"
       << "        ctx->set_post_process(ctx->render_user, &pp);\n"
       << "    }\n"
       << "    if (ctx->set_audio_reverb && s->tick == 1u) {\n"
       << "        ctx->set_audio_reverb(ctx->render_user, 0.42f, 0.55f, 0.16f);\n"
       << "    }\n\n"
       << "    // Layered arena floor + architectural pillars with 2D shadow occluders.\n"
       << "    emit_quad(ctx, 0.0f, 0.0f, 620.0f, 340.0f, art.bg_r, art.bg_g, art.bg_b, 1.0f);\n"
       << "    emit_quad(ctx, 0.0f, 0.0f, 540.0f, 270.0f, art.bg_r * 1.45f, art.bg_g * 1.45f, art.bg_b * 1.45f, 1.0f);\n"
       << "    emit_quad(ctx, -140.0f, -55.0f, 56.0f, 24.0f, art.secondary_r * 0.45f, art.secondary_g * 0.45f, art.secondary_b * 0.45f, 1.0f);\n"
       << "    emit_quad(ctx, 135.0f, 62.0f, 44.0f, 44.0f, art.secondary_r * 0.45f, art.secondary_g * 0.45f, art.secondary_b * 0.45f, 1.0f);\n"
       << "    if (ctx->emit_occluder_2d) {\n"
       << "        ctx->emit_occluder_2d(ctx->render_user, -168.0f, -67.0f, -112.0f, -43.0f);\n"
       << "        ctx->emit_occluder_2d(ctx->render_user, 113.0f, 40.0f, 157.0f, 84.0f);\n"
       << "    }\n"
       << "    emit_quad(ctx, s->pickup_x, s->pickup_y, 16.0f, 16.0f, art.accent_r, art.accent_g, art.accent_b, 1.0f, 0.85f);\n"
       << "    emit_quad(ctx, ex, ey, 22.0f, 22.0f, art.danger_r, art.danger_g, art.danger_b, 1.0f, 0.55f);\n"
       << "    emit_quad(ctx, s->player_x, s->player_y, 20.0f, 20.0f, art.primary_r, art.primary_g, art.primary_b, 1.0f, 0.65f);\n"
       << "    if (s->bolt_active) {\n"
       << "        emit_quad(ctx, s->bolt_x, s->bolt_y, 10.0f, 10.0f, art.accent_r, art.accent_g, art.accent_b, 1.0f, 1.2f);\n"
       << "        emit_light2d(ctx, s->bolt_x, s->bolt_y, 110.0f, 1.2f, art.accent_r, art.accent_g, art.accent_b);\n"
       << "    }\n"
       << "    emit_light2d(ctx, s->player_x, s->player_y, 210.0f, 1.35f + s->flash_timer * 4.0f, art.primary_r, art.primary_g, art.primary_b);\n"
       << "    emit_light2d(ctx, ex, ey, 160.0f, 1.0f, art.danger_r, art.danger_g, art.danger_b);\n"
       << "    report_meta(ctx, 1u, \"player\", \"player\", s->player_x, s->player_y, 0.0f, 12.0f, static_cast<float>(s->health));\n"
       << "    report_meta(ctx, 2u, \"enemy\", \"enemy\", ex, ey, 0.0f, 14.0f, 100.0f);\n"
       << "    if (s->pickup_active) {\n"
       << "        report_meta(ctx, 3u, \"pickup\", \"pickup\", s->pickup_x, s->pickup_y, 0.0f, 10.0f, 1.0f);\n"
       << "    }\n\n"
       << "    if (ctx->emit_ui_rect) {\n"
       << "        ctx->emit_ui_rect(ctx->render_user, 16.0f, 16.0f, 128.0f, 10.0f, 0.12f, 0.14f, 0.18f, 0.85f);\n"
       << "        ctx->emit_ui_rect(ctx->render_user, 18.0f, 18.0f, 1.24f * static_cast<float>(s->health), 6.0f, art.primary_r, art.primary_g, art.primary_b, 1.0f);\n"
       << "    }\n"
       << "    char hud[96];\n"
       << "    std::snprintf(hud, sizeof(hud), \"%s  SCORE %u  HP %u\", \"" << escape_json(game_name) << "\", s->score, s->health);\n"
       << "    emit_text(ctx, 16.0f, 34.0f, 1.5f, art.secondary_r, art.secondary_g, art.secondary_b, hud);\n"
       << "    return 0;\n"
       << "}\n\n";
}

inline void write_platformer_body(std::ostringstream& os, std::string_view game_name) {
    os << "inline void emit_light2d(GeaiHostContext* ctx, float x, float y, float radius,\n"
       << "                         float intensity, float r, float g, float b) noexcept {\n"
       << "    if (!ctx || !ctx->emit_light) return;\n"
       << "    GeaiPointLight l{x, y, radius, intensity, r, g, b};\n"
       << "    ctx->emit_light(ctx->render_user, &l);\n"
       << "}\n\n"
       << "int mod_init(GeaiHostContext* ctx) {\n"
       << "    State* s = get_state(ctx);\n"
       << "    if (!s) return -1;\n"
       << "    std::memset(s, 0, sizeof(*s));\n"
       << "    new (s) State{};\n"
       << "    s->initialized = 1u;\n"
       << "    if (ctx->load_input_map) {\n"
       << "        ctx->load_input_map(ctx->render_user, \"input_map.json\");\n"
       << "    }\n"
       << "    return 0;\n"
       << "}\n\n"
       << "int mod_tick(GeaiHostContext* ctx) {\n"
       << "    State* s = get_state(ctx);\n"
       << "    if (!s) return -1;\n"
       << "    if (!s->initialized) { mod_init(ctx); }\n"
       << "    const float dt = std::clamp(ctx->dt, 0.001f, 0.05f);\n"
       << "    const GeaiArtStyle art = resolve_style(ctx);\n"
       << "    s->tick += 1u;\n"
       << "    s->dash_cooldown = std::max(0.0f, s->dash_cooldown - dt);\n"
       << "    s->shake_timer = std::max(0.0f, s->shake_timer - dt);\n"
       << "    s->coyote_timer = std::max(0.0f, s->coyote_timer - dt);\n"
       << "    s->jump_buffer = std::max(0.0f, s->jump_buffer - dt);\n\n"
       << "    float move = 0.0f;\n"
       << "    if (action_down(ctx, \"move_left\", GEAI_BTN_LEFT))   { move -= 1.0f; s->facing = 0u; }\n"
       << "    if (action_down(ctx, \"move_right\", GEAI_BTN_RIGHT)) { move += 1.0f; s->facing = 1u; }\n"
       << "    float target_vx = move * 210.0f;\n"
       << "    if (action_down(ctx, \"dash\", GEAI_BTN_DASH) && s->dash_cooldown <= 0.0f) {\n"
       << "        target_vx = (s->facing ? 1.0f : -1.0f) * 460.0f;\n"
       << "        s->dash_cooldown = 0.85f;\n"
       << "        s->shake_timer = 0.12f;\n"
       << "        emit_sfx(ctx, GEAI_SFX_DASH, 0.50f, 1.2f);\n"
       << "    }\n"
       << "    s->player_vx += (target_vx - s->player_vx) * std::min(1.0f, dt * 14.0f);\n\n"
       << "    const bool jump_pressed = action_down(ctx, \"jump\", GEAI_BTN_JUMP | GEAI_BTN_UP | GEAI_BTN_ACTION);\n"
       << "    if (jump_pressed && s->prev_jump == 0u) {\n"
       << "        s->jump_buffer = 0.12f;\n"
       << "    }\n"
       << "    s->prev_jump = jump_pressed ? 1u : 0u;\n"
       << "    if (s->jump_buffer > 0.0f && s->coyote_timer > 0.0f) {\n"
       << "        s->player_vy = 340.0f;\n"
       << "        s->grounded = 0u;\n"
       << "        s->coyote_timer = 0.0f;\n"
       << "        s->jump_buffer = 0.0f;\n"
       << "        emit_sfx(ctx, GEAI_SFX_SHOOT, 0.40f, 1.35f);\n"
       << "    }\n"
       << "    s->player_vy = std::max(-560.0f, s->player_vy - 820.0f * dt);\n"
       << "    s->player_x = std::clamp(s->player_x + s->player_vx * dt, -280.0f, 280.0f);\n"
       << "    s->player_y += s->player_vy * dt;\n\n"
       << "    // Ground + mid platform collisions (+Y UP).\n"
       << "    if (s->player_y <= -100.0f) {\n"
       << "        s->player_y = -100.0f; s->player_vy = 0.0f;\n"
       << "        s->grounded = 1u; s->coyote_timer = 0.12f;\n"
       << "    }\n"
       << "    if (s->player_vy <= 0.0f && s->player_x > -30.0f && s->player_x < 130.0f &&\n"
       << "        s->player_y <= -34.0f && s->player_y >= -52.0f) {\n"
       << "        s->player_y = -34.0f; s->player_vy = 0.0f;\n"
       << "        s->grounded = 1u; s->coyote_timer = 0.12f;\n"
       << "    }\n"
       << "    if (!s->gem_collected && std::fabs(s->player_x - 50.0f) < 24.0f && std::fabs(s->player_y + 6.0f) < 26.0f) {\n"
       << "        s->gem_collected = 1u; s->score += 250u;\n"
       << "        emit_sfx(ctx, GEAI_SFX_PICKUP, 0.65f, 1.3f);\n"
       << "    }\n\n"
       << "    const float shake = s->shake_timer * 14.0f * art.screen_shake_scale;\n"
       << "    if (ctx->set_camera_2d) {\n"
       << "        ctx->set_camera_2d(ctx->render_user, s->player_x * 0.18f + shake, 10.0f, 640.0f, 360.0f, art.ambient);\n"
       << "    }\n"
       << "    if (ctx->set_post_process_v2) {\n"
       << "        GeaiPostProcessV2 pp{1u, 0.90f, art.bloom_intensity, art.exposure, art.vignette, 0.16f, 1.06f, 1.04f, 0.06f, 0.0f, 0.02f};\n"
       << "        ctx->set_post_process_v2(ctx->render_user, &pp);\n"
       << "    } else if (ctx->set_post_process) {\n"
       << "        GeaiPostProcess pp{1u, 0.90f, art.bloom_intensity, art.exposure, art.vignette};\n"
       << "        ctx->set_post_process(ctx->render_user, &pp);\n"
       << "    }\n\n"
       << "    if (ctx->set_audio_reverb && s->tick == 1u) {\n"
       << "        ctx->set_audio_reverb(ctx->render_user, 0.35f, 0.60f, 0.14f);\n"
       << "    }\n\n"
       << "    // Sky backdrop, parallax bands, platforms, occluders (+Y UP).\n"
       << "    emit_quad(ctx, 0.0f, 0.0f, 640.0f, 360.0f, art.bg_r, art.bg_g, art.bg_b, 1.0f);\n"
       << "    emit_quad(ctx, -s->player_x * 0.06f, -35.0f, 700.0f, 120.0f, art.bg_r * 1.35f, art.bg_g * 1.35f, art.bg_b * 1.35f, 1.0f);\n"
       << "    emit_quad(ctx, 0.0f, -138.0f, 640.0f, 52.0f, art.secondary_r * 0.35f, art.secondary_g * 0.35f, art.secondary_b * 0.35f, 1.0f);\n"
       << "    emit_quad(ctx, 50.0f, -56.0f, 160.0f, 20.0f, art.secondary_r * 0.50f, art.secondary_g * 0.50f, art.secondary_b * 0.50f, 1.0f);\n"
       << "    if (ctx->emit_occluder_2d) {\n"
       << "        ctx->emit_occluder_2d(ctx->render_user, -30.0f, -66.0f, 130.0f, -46.0f);\n"
       << "        ctx->emit_occluder_2d(ctx->render_user, -320.0f, -164.0f, 320.0f, -112.0f);\n"
       << "    }\n"
       << "    emit_quad(ctx, 210.0f, -102.0f, 36.0f, 20.0f, art.danger_r, art.danger_g, art.danger_b, 1.0f, 0.55f);\n"
       << "    if (!s->gem_collected) {\n"
       << "        const float bob = std::sin(static_cast<float>(s->tick) * 0.08f) * 5.0f;\n"
       << "        emit_quad(ctx, 50.0f, -6.0f + bob, 16.0f, 16.0f, art.accent_r, art.accent_g, art.accent_b, 1.0f, 0.95f);\n"
       << "        emit_light2d(ctx, 50.0f, -6.0f + bob, 140.0f, 1.1f, art.accent_r, art.accent_g, art.accent_b);\n"
       << "    }\n"
       << "    emit_quad(ctx, s->player_x, s->player_y, 20.0f, 24.0f, art.primary_r, art.primary_g, art.primary_b, 1.0f, 0.55f);\n"
       << "    emit_light2d(ctx, s->player_x, s->player_y + 4.0f, 220.0f, 1.25f, art.primary_r, art.primary_g, art.primary_b);\n"
       << "    report_meta(ctx, 1u, \"player\", \"player\", s->player_x, s->player_y, 0.0f, 12.0f, static_cast<float>(s->health));\n"
       << "    report_meta(ctx, 2u, \"hazard\", \"enemy\", 210.0f, -102.0f, 0.0f, 18.0f, 100.0f);\n"
       << "    if (!s->gem_collected) {\n"
       << "        report_meta(ctx, 3u, \"gem\", \"pickup\", 50.0f, -6.0f, 0.0f, 12.0f, 1.0f);\n"
       << "    }\n\n"
       << "    if (ctx->emit_ui_rect) {\n"
       << "        ctx->emit_ui_rect(ctx->render_user, 16.0f, 16.0f, 128.0f, 10.0f, 0.12f, 0.14f, 0.18f, 0.85f);\n"
       << "        ctx->emit_ui_rect(ctx->render_user, 18.0f, 18.0f, 1.24f * static_cast<float>(s->health), 6.0f, art.primary_r, art.primary_g, art.primary_b, 1.0f);\n"
       << "    }\n"
       << "    char hud[96];\n"
       << "    std::snprintf(hud, sizeof(hud), \"%s  SCORE %u  %s\", \"" << escape_json(game_name) << "\", s->score, s->grounded ? \"GROUND\" : \"AIR\");\n"
       << "    emit_text(ctx, 16.0f, 34.0f, 1.5f, art.secondary_r, art.secondary_g, art.secondary_b, hud);\n"
       << "    return 0;\n"
       << "}\n\n";
}

inline void write_fps3d_body(std::ostringstream& os, std::string_view game_name) {
    os << "inline void emit_pbr3d(GeaiHostContext* ctx, uint32_t mesh_id,\n"
       << "                       float px, float py, float pz, float sx, float sy, float sz,\n"
       << "                       float r, float g, float b,\n"
       << "                       float roughness = 0.42f, float metallic = 0.15f,\n"
       << "                       float emissive = 0.0f, uint32_t cast_shadow = 1u) noexcept {\n"
       << "    if (!ctx) return;\n"
       << "    if (ctx->emit_mesh_3d_pbr_v2) {\n"
       << "        GeaiMesh3DPbrV2Instance m{};\n"
       << "        m.mesh_id = mesh_id;\n"
       << "        m.model_mat4[0] = sx; m.model_mat4[5] = sy; m.model_mat4[10] = sz; m.model_mat4[15] = 1.0f;\n"
       << "        m.model_mat4[12] = px; m.model_mat4[13] = py; m.model_mat4[14] = pz;\n"
       << "        m.r = r; m.g = g; m.b = b; m.a = 1.0f;\n"
       << "        m.roughness = roughness; m.metallic = metallic;\n"
       << "        m.emissive = emissive; m.normal_scale = 1.0f;\n"
       << "        m.cast_shadow = cast_shadow;\n"
       << "        m.alpha_mode = 0u;\n"
       << "        m.alpha_cutoff = 0.5f;\n"
       << "        m.double_sided = 0u;\n"
       << "        ctx->emit_mesh_3d_pbr_v2(ctx->render_user, &m);\n"
       << "    } else if (ctx->emit_mesh_3d_pbr) {\n"
       << "        GeaiMesh3DPbrInstance m{};\n"
       << "        m.mesh_id = mesh_id;\n"
       << "        m.model_mat4[0] = sx; m.model_mat4[5] = sy; m.model_mat4[10] = sz; m.model_mat4[15] = 1.0f;\n"
       << "        m.model_mat4[12] = px; m.model_mat4[13] = py; m.model_mat4[14] = pz;\n"
       << "        m.r = r; m.g = g; m.b = b; m.a = 1.0f;\n"
       << "        m.roughness = roughness; m.metallic = metallic;\n"
       << "        m.emissive = emissive; m.normal_scale = 1.0f;\n"
       << "        m.cast_shadow = cast_shadow;\n"
       << "        ctx->emit_mesh_3d_pbr(ctx->render_user, &m);\n"
       << "    } else if (ctx->emit_mesh_3d) {\n"
       << "        GeaiMesh3DInstance m{};\n"
       << "        m.mesh_id = mesh_id;\n"
       << "        m.model_mat4[0] = sx; m.model_mat4[5] = sy; m.model_mat4[10] = sz; m.model_mat4[15] = 1.0f;\n"
       << "        m.model_mat4[12] = px; m.model_mat4[13] = py; m.model_mat4[14] = pz;\n"
       << "        m.r = r; m.g = g; m.b = b; m.a = 1.0f;\n"
       << "        ctx->emit_mesh_3d(ctx->render_user, &m);\n"
       << "    }\n"
       << "}\n\n"
       << "inline void emit_light3d(GeaiHostContext* ctx, float x, float y, float z, float radius,\n"
       << "                         float r, float g, float b, float intensity) noexcept {\n"
       << "    if (!ctx || !ctx->emit_light_3d) return;\n"
       << "    GeaiPointLight3D l{x, y, z, radius, r, g, b, intensity};\n"
       << "    ctx->emit_light_3d(ctx->render_user, &l);\n"
       << "}\n\n"
       << "int mod_init(GeaiHostContext* ctx) {\n"
       << "    State* s = get_state(ctx);\n"
       << "    if (!s) return -1;\n"
       << "    std::memset(s, 0, sizeof(*s));\n"
       << "    new (s) State{};\n"
       << "    s->initialized = 1u;\n"
       << "    if (ctx->load_input_map) {\n"
       << "        ctx->load_input_map(ctx->render_user, \"input_map.json\");\n"
       << "    }\n"
       << "    if (ctx->physics_3d_clear) {\n"
       << "        ctx->physics_3d_clear(ctx->render_user);\n"
       << "    }\n"
       << "    if (ctx->physics_3d_add_box) {\n"
       << "        ctx->physics_3d_add_box(ctx->render_user, -16.0f, -0.5f, -16.0f, 16.0f, 0.0f, 16.0f, 1u);\n"
       << "        ctx->physics_3d_add_box(ctx->render_user, -1.1f, 0.0f, 4.9f, 1.1f, 1.6f, 7.1f, 1u);\n"
       << "        ctx->physics_3d_add_box(ctx->render_user, -14.0f, 0.0f, 13.5f, 14.0f, 4.4f, 14.5f, 1u);\n"
       << "    }\n"
       << "    return 0;\n"
       << "}\n\n"
       << "int mod_tick(GeaiHostContext* ctx) {\n"
       << "    State* s = get_state(ctx);\n"
       << "    if (!s) return -1;\n"
       << "    if (!s->initialized) { mod_init(ctx); }\n"
       << "    const float dt = std::clamp(ctx->dt, 0.001f, 0.05f);\n"
       << "    const GeaiArtStyle art = resolve_style(ctx);\n"
       << "    s->tick += 1u;\n"
       << "    s->action_cooldown = std::max(0.0f, s->action_cooldown - dt);\n"
       << "    s->muzzle_timer = std::max(0.0f, s->muzzle_timer - dt);\n"
       << "    s->shake_timer = std::max(0.0f, s->shake_timer - dt);\n\n"
       << "    if (action_down(ctx, \"move_left\", GEAI_BTN_LEFT))   s->yaw -= dt * 1.9f;\n"
       << "    if (action_down(ctx, \"move_right\", GEAI_BTN_RIGHT)) s->yaw += dt * 1.9f;\n"
       << "    const float fwd_x = std::sin(s->yaw);\n"
       << "    const float fwd_z = std::cos(s->yaw);\n"
       << "    const float move_speed = action_down(ctx, \"dash\", GEAI_BTN_DASH) ? 10.5f : 5.5f;\n"
       << "    float moving = 0.0f;\n"
       << "    if (action_down(ctx, \"move_up\", GEAI_BTN_UP))     { s->cam_x += fwd_x * move_speed * dt; s->cam_z += fwd_z * move_speed * dt; moving = 1.0f; }\n"
       << "    if (action_down(ctx, \"move_down\", GEAI_BTN_DOWN)) { s->cam_x -= fwd_x * move_speed * dt; s->cam_z -= fwd_z * move_speed * dt; moving = 1.0f; }\n"
       << "    s->cam_x = std::clamp(s->cam_x, -12.0f, 12.0f);\n"
       << "    s->cam_z = std::clamp(s->cam_z, -12.0f, 12.0f);\n"
       << "    s->bob_phase += dt * (moving > 0.0f ? 9.0f : 1.5f);\n"
       << "    s->target_angle += dt * 1.1f;\n\n"
       << "    if (action_down(ctx, \"action\", GEAI_BTN_ACTION) && s->action_cooldown <= 0.0f) {\n"
       << "        s->action_cooldown = 0.25f;\n"
       << "        s->muzzle_timer = 0.09f;\n"
       << "        s->shake_timer = 0.10f;\n"
       << "        s->shots_fired += 1u;\n"
       << "        s->score += 25u;\n"
       << "        if (ctx->physics_3d_raycast) {\n"
       << "            GeaiRaycastHit3D hit{};\n"
       << "            if (ctx->physics_3d_raycast(ctx->render_user, s->cam_x, s->cam_y, s->cam_z, fwd_x, 0.0f, fwd_z, 24.0f, 1u, &hit) != 0 && hit.hit) {\n"
       << "                s->score += 10u;\n"
       << "            }\n"
       << "        }\n"
       << "        emit_sfx(ctx, GEAI_SFX_SHOOT, 0.55f, 0.95f);\n"
       << "    }\n\n"
       << "    const float shake = s->shake_timer * 0.25f * art.screen_shake_scale;\n"
       << "    const float eye_y = s->cam_y + std::sin(s->bob_phase) * 0.05f * moving + shake;\n"
       << "    if (ctx->set_camera_3d) {\n"
       << "        GeaiCamera3D cam{s->cam_x, eye_y, s->cam_z, s->cam_x + fwd_x * 6.0f, eye_y + s->pitch, s->cam_z + fwd_z * 6.0f, 0.0f, 1.0f, 0.0f, 68.0f, 0.1f, 120.0f};\n"
       << "        ctx->set_camera_3d(ctx->render_user, &cam);\n"
       << "    }\n"
       << "    if (ctx->set_audio_listener_3d) {\n"
       << "        GeaiAudioListener3D l3d{s->cam_x, eye_y, s->cam_z, 0.0f, 0.0f, 0.0f, fwd_x, 0.0f, fwd_z, 0.0f, 1.0f, 0.0f};\n"
       << "        ctx->set_audio_listener_3d(ctx->render_user, &l3d);\n"
       << "    }\n"
       << "    if (ctx->set_audio_reverb && s->tick == 1u) {\n"
       << "        ctx->set_audio_reverb(ctx->render_user, 0.58f, 0.45f, 0.24f);\n"
       << "    }\n"
       << "    if (ctx->set_skybox_3d) {\n"
       << "        GeaiSkybox3D sky{1u, art.bg_r * 0.6f, art.bg_g * 0.9f, std::min(1.0f, art.bg_b * 1.8f + 0.12f),\n"
       << "                         art.bg_r * 1.8f + 0.14f, art.bg_g * 2.0f + 0.16f, art.bg_b * 2.2f + 0.20f,\n"
       << "                         art.bg_r * 0.5f, art.bg_g * 0.5f, art.bg_b * 0.5f,\n"
       << "                         0.45f, 0.78f, -0.42f, 1.0f, 0.94f, 0.84f, 2.2f};\n"
       << "        ctx->set_skybox_3d(ctx->render_user, &sky);\n"
       << "    }\n"
       << "    if (ctx->set_shadow_config_3d) {\n"
       << "        GeaiShadowConfig3D scfg{1u, 32.0f, 0.5f, 120.0f, 0.0025f, 0.72f};\n"
       << "        ctx->set_shadow_config_3d(ctx->render_user, &scfg);\n"
       << "    }\n"
       << "    if (ctx->set_fog_3d) {\n"
       << "        GeaiFog3D fog{1u, 14.0f, 52.0f, art.bg_r, art.bg_g, art.bg_b};\n"
       << "        ctx->set_fog_3d(ctx->render_user, &fog);\n"
       << "    }\n"
       << "    if (ctx->set_post_process_v2) {\n"
       << "        GeaiPostProcessV2 pp{1u, 0.86f, art.bloom_intensity, art.exposure, art.vignette, 0.36f, 1.06f, 1.05f, 0.03f, 0.02f, 0.03f};\n"
       << "        ctx->set_post_process_v2(ctx->render_user, &pp);\n"
       << "    } else if (ctx->set_post_process) {\n"
       << "        GeaiPostProcess pp{1u, 0.86f, art.bloom_intensity, art.exposure, art.vignette};\n"
       << "        ctx->set_post_process(ctx->render_user, &pp);\n"
       << "    }\n\n"
       << "    // Multi-mesh PBR 3D arena floor, pillars, pedestal, orbiting drone target, decals, water, and billboards.\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_PLANE, 0.0f, 0.0f, 0.0f, 32.0f, 1.0f, 32.0f, art.bg_r * 1.6f, art.bg_g * 1.6f, art.bg_b * 1.6f, 0.72f, 0.08f, 0.0f, 0u);\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CYLINDER, -6.0f, 2.5f, 4.0f, 1.2f, 5.0f, 1.2f, art.secondary_r * 0.5f, art.secondary_g * 0.5f, art.secondary_b * 0.5f, 0.45f, 0.35f);\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CYLINDER, 6.0f, 2.5f, 4.0f, 1.2f, 5.0f, 1.2f, art.secondary_r * 0.5f, art.secondary_g * 0.5f, art.secondary_b * 0.5f, 0.45f, 0.35f);\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CUBE, 0.0f, 0.8f, 6.0f, 2.2f, 1.6f, 2.2f, art.primary_r, art.primary_g, art.primary_b, 0.32f, 0.55f, 0.12f);\n"
       << "    const float tx = std::cos(s->target_angle) * 4.5f;\n"
       << "    const float tz = 6.0f + std::sin(s->target_angle) * 3.5f;\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_SPHERE, tx, 2.3f, tz, 1.1f, 1.1f, 1.1f, art.danger_r, art.danger_g, art.danger_b, 0.25f, 0.65f, 0.45f);\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CUBE, 0.0f, 2.2f, 14.0f, 28.0f, 4.4f, 1.0f, art.secondary_r * 0.35f, art.secondary_g * 0.35f, art.secondary_b * 0.35f, 0.68f, 0.12f);\n"
       << "    if (ctx->emit_decal_3d) {\n"
       << "        GeaiDecal3D dc{0.0f, 0.02f, 6.0f, 4.5f, 4.5f, 0.0f, art.accent_r * 0.4f, art.accent_g * 0.4f, art.accent_b * 0.4f, 0.72f, 0u};\n"
       << "        ctx->emit_decal_3d(ctx->render_user, &dc);\n"
       << "    }\n"
       << "    if (ctx->emit_water_3d) {\n"
       << "        GeaiWaterPlane3D wp{0.0f, -0.04f, -15.0f, 28.0f, 10.0f, 0.08f, 0.65f, 0.08f, 0.44f, 0.54f, 0.02f, 0.12f, 0.24f, 0.84f};\n"
       << "        ctx->emit_water_3d(ctx->render_user, &wp);\n"
       << "    }\n"
       << "    if (ctx->emit_billboard_3d) {\n"
       << "        GeaiBillboard3D bb{tx, 2.3f, tz, 1.9f, art.danger_r, art.danger_g, art.danger_b, 0.55f, 1.2f, 0u, GEAI_BLEND_ADDITIVE};\n"
       << "        ctx->emit_billboard_3d(ctx->render_user, &bb);\n"
       << "        if (s->muzzle_timer > 0.0f) {\n"
       << "            GeaiBillboard3D mf{s->cam_x + fwd_x * 1.2f, eye_y - 0.12f, s->cam_z + fwd_z * 1.2f, 0.65f, art.accent_r, art.accent_g, art.accent_b, 0.9f, 2.0f, 0u, GEAI_BLEND_ADDITIVE};\n"
       << "            ctx->emit_billboard_3d(ctx->render_user, &mf);\n"
       << "        }\n"
       << "    }\n\n"
       << "    emit_light3d(ctx, 0.0f, 4.5f, 5.0f, 22.0f, art.primary_r, art.primary_g, art.primary_b, 2.0f);\n"
       << "    emit_light3d(ctx, tx, 3.0f, tz, 14.0f, art.danger_r, art.danger_g, art.danger_b, 1.6f);\n"
       << "    if (s->muzzle_timer > 0.0f) {\n"
       << "        emit_light3d(ctx, s->cam_x + fwd_x * 1.4f, eye_y - 0.1f, s->cam_z + fwd_z * 1.4f, 12.0f, art.accent_r, art.accent_g, art.accent_b, 3.0f);\n"
       << "    }\n"
       << "    report_meta(ctx, 1u, \"player\", \"player\", s->cam_x, eye_y, s->cam_z, 0.6f, static_cast<float>(s->health));\n"
       << "    report_meta(ctx, 2u, \"target_drone\", \"enemy\", tx, 2.3f, tz, 1.1f, 100.0f);\n"
       << "    report_meta(ctx, 3u, \"beacon\", \"objective\", 0.0f, 0.8f, 6.0f, 1.4f, 100.0f);\n\n"
       << "    if (ctx->emit_ui_rect) {\n"
       << "        ctx->emit_ui_rect(ctx->render_user, 318.0f, 174.0f, 4.0f, 12.0f, art.accent_r, art.accent_g, art.accent_b, 0.9f);\n"
       << "        ctx->emit_ui_rect(ctx->render_user, 314.0f, 178.0f, 12.0f, 4.0f, art.accent_r, art.accent_g, art.accent_b, 0.9f);\n"
       << "    }\n"
       << "    char hud[96];\n"
       << "    std::snprintf(hud, sizeof(hud), \"%s  SCORE %u  SHOTS %u\", \"" << escape_json(game_name) << "\", s->score, s->shots_fired);\n"
       << "    emit_text(ctx, 16.0f, 20.0f, 1.5f, art.secondary_r, art.secondary_g, art.secondary_b, hud);\n"
       << "    return 0;\n"
       << "}\n\n";
}

inline void write_racing3d_body(std::ostringstream& os, std::string_view game_name) {
    os << "inline void emit_pbr3d(GeaiHostContext* ctx, uint32_t mesh_id,\n"
       << "                       float px, float py, float pz, float sx, float sy, float sz,\n"
       << "                       float r, float g, float b,\n"
       << "                       float roughness = 0.38f, float metallic = 0.25f,\n"
       << "                       float emissive = 0.0f, uint32_t cast_shadow = 1u) noexcept {\n"
       << "    if (!ctx) return;\n"
       << "    if (ctx->emit_mesh_3d_pbr_v2) {\n"
       << "        GeaiMesh3DPbrV2Instance m{};\n"
       << "        m.mesh_id = mesh_id;\n"
       << "        m.model_mat4[0] = sx; m.model_mat4[5] = sy; m.model_mat4[10] = sz; m.model_mat4[15] = 1.0f;\n"
       << "        m.model_mat4[12] = px; m.model_mat4[13] = py; m.model_mat4[14] = pz;\n"
       << "        m.r = r; m.g = g; m.b = b; m.a = 1.0f;\n"
       << "        m.roughness = roughness; m.metallic = metallic;\n"
       << "        m.emissive = emissive; m.normal_scale = 1.0f;\n"
       << "        m.cast_shadow = cast_shadow;\n"
       << "        m.alpha_mode = 0u;\n"
       << "        m.alpha_cutoff = 0.5f;\n"
       << "        m.double_sided = 0u;\n"
       << "        ctx->emit_mesh_3d_pbr_v2(ctx->render_user, &m);\n"
       << "    } else if (ctx->emit_mesh_3d_pbr) {\n"
       << "        GeaiMesh3DPbrInstance m{};\n"
       << "        m.mesh_id = mesh_id;\n"
       << "        m.model_mat4[0] = sx; m.model_mat4[5] = sy; m.model_mat4[10] = sz; m.model_mat4[15] = 1.0f;\n"
       << "        m.model_mat4[12] = px; m.model_mat4[13] = py; m.model_mat4[14] = pz;\n"
       << "        m.r = r; m.g = g; m.b = b; m.a = 1.0f;\n"
       << "        m.roughness = roughness; m.metallic = metallic;\n"
       << "        m.emissive = emissive; m.normal_scale = 1.0f;\n"
       << "        m.cast_shadow = cast_shadow;\n"
       << "        ctx->emit_mesh_3d_pbr(ctx->render_user, &m);\n"
       << "    } else if (ctx->emit_mesh_3d) {\n"
       << "        GeaiMesh3DInstance m{};\n"
       << "        m.mesh_id = mesh_id;\n"
       << "        m.model_mat4[0] = sx; m.model_mat4[5] = sy; m.model_mat4[10] = sz; m.model_mat4[15] = 1.0f;\n"
       << "        m.model_mat4[12] = px; m.model_mat4[13] = py; m.model_mat4[14] = pz;\n"
       << "        m.r = r; m.g = g; m.b = b; m.a = 1.0f;\n"
       << "        ctx->emit_mesh_3d(ctx->render_user, &m);\n"
       << "    }\n"
       << "}\n\n"
       << "inline void emit_light3d(GeaiHostContext* ctx, float x, float y, float z, float radius,\n"
       << "                         float r, float g, float b, float intensity) noexcept {\n"
       << "    if (!ctx || !ctx->emit_light_3d) return;\n"
       << "    GeaiPointLight3D l{x, y, z, radius, r, g, b, intensity};\n"
       << "    ctx->emit_light_3d(ctx->render_user, &l);\n"
       << "}\n\n"
       << "int mod_init(GeaiHostContext* ctx) {\n"
       << "    State* s = get_state(ctx);\n"
       << "    if (!s) return -1;\n"
       << "    std::memset(s, 0, sizeof(*s));\n"
       << "    new (s) State{};\n"
       << "    s->initialized = 1u;\n"
       << "    if (ctx->load_input_map) {\n"
       << "        ctx->load_input_map(ctx->render_user, \"input_map.json\");\n"
       << "    }\n"
       << "    if (ctx->physics_3d_clear) {\n"
       << "        ctx->physics_3d_clear(ctx->render_user);\n"
       << "    }\n"
       << "    if (ctx->physics_3d_add_box) {\n"
       << "        ctx->physics_3d_add_box(ctx->render_user, -9.0f, -0.5f, -20.0f, 9.0f, 0.0f, 500.0f, 1u);\n"
       << "        ctx->physics_3d_add_box(ctx->render_user, -8.2f, 0.0f, -20.0f, -7.4f, 1.2f, 500.0f, 1u);\n"
       << "        ctx->physics_3d_add_box(ctx->render_user, 7.4f, 0.0f, -20.0f, 8.2f, 1.2f, 500.0f, 1u);\n"
       << "    }\n"
       << "    return 0;\n"
       << "}\n\n"
       << "int mod_tick(GeaiHostContext* ctx) {\n"
       << "    State* s = get_state(ctx);\n"
       << "    if (!s) return -1;\n"
       << "    if (!s->initialized) { mod_init(ctx); }\n"
       << "    const float dt = std::clamp(ctx->dt, 0.001f, 0.05f);\n"
       << "    const GeaiArtStyle art = resolve_style(ctx);\n"
       << "    s->tick += 1u;\n"
       << "    s->shake_timer = std::max(0.0f, s->shake_timer - dt);\n\n"
       << "    float steer = 0.0f;\n"
       << "    if (action_down(ctx, \"move_left\", GEAI_BTN_LEFT))   steer -= 1.0f;\n"
       << "    if (action_down(ctx, \"move_right\", GEAI_BTN_RIGHT)) steer += 1.0f;\n"
       << "    s->steer_smooth += (steer - s->steer_smooth) * std::min(1.0f, dt * 10.0f);\n\n"
       << "    float max_speed = 32.0f;\n"
       << "    if ((action_down(ctx, \"dash\", GEAI_BTN_DASH) || action_down(ctx, \"action\", GEAI_BTN_ACTION)) && s->boost_energy > 0.1f) {\n"
       << "        max_speed = 54.0f;\n"
       << "        s->boost_energy = std::max(0.0f, s->boost_energy - dt * 0.45f);\n"
       << "        if (s->shake_timer <= 0.0f) {\n"
       << "            s->shake_timer = 0.10f;\n"
       << "            emit_sfx(ctx, GEAI_SFX_DASH, 0.50f, 1.35f);\n"
       << "        }\n"
       << "    } else {\n"
       << "        s->boost_energy = std::min(1.0f, s->boost_energy + dt * 0.22f);\n"
       << "    }\n"
       << "    const float accel = action_down(ctx, \"move_down\", GEAI_BTN_DOWN) ? -18.0f : (action_down(ctx, \"move_up\", GEAI_BTN_UP) ? 22.0f : 8.0f);\n"
       << "    s->car_speed = std::clamp(s->car_speed + accel * dt, 6.0f, max_speed);\n"
       << "    s->car_x = std::clamp(s->car_x + s->steer_smooth * 11.0f * dt, -5.8f, 5.8f);\n"
       << "    s->car_z += s->car_speed * dt;\n"
       << "    s->track_progress += s->car_speed * dt;\n"
       << "    if (ctx->physics_3d_raycast) {\n"
       << "        GeaiRaycastHit3D ground_hit{};\n"
       << "        (void)ctx->physics_3d_raycast(ctx->render_user, s->car_x, 1.5f, s->car_z, 0.0f, -1.0f, 0.0f, 4.0f, 1u, &ground_hit);\n"
       << "    }\n"
       << "    if (s->track_progress >= 400.0f) {\n"
       << "        s->track_progress -= 400.0f;\n"
       << "        s->car_z = s->track_progress;\n"
       << "        s->lap += 1u;\n"
       << "        s->score += 500u;\n"
       << "        emit_sfx(ctx, GEAI_SFX_LEVEL_UP, 0.65f, 1.1f);\n"
       << "    }\n\n"
       << "    const float shake = s->shake_timer * 0.18f * art.screen_shake_scale;\n"
       << "    if (ctx->set_camera_3d) {\n"
       << "        GeaiCamera3D cam{s->car_x * 0.65f, 3.6f + shake, s->car_z - 8.5f, s->car_x * 0.85f, 1.0f, s->car_z + 18.0f, 0.0f, 1.0f, 0.0f, 64.0f + s->car_speed * 0.25f, 0.2f, 180.0f};\n"
       << "        ctx->set_camera_3d(ctx->render_user, &cam);\n"
       << "    }\n"
       << "    if (ctx->set_audio_listener_3d) {\n"
       << "        GeaiAudioListener3D l3d{s->car_x * 0.65f, 3.6f, s->car_z - 8.5f, 0.0f, 0.0f, s->car_speed, 0.0f, -0.1f, 1.0f, 0.0f, 1.0f, 0.0f};\n"
       << "        ctx->set_audio_listener_3d(ctx->render_user, &l3d);\n"
       << "    }\n"
       << "    if (ctx->set_audio_reverb && s->tick == 1u) {\n"
       << "        ctx->set_audio_reverb(ctx->render_user, 0.30f, 0.65f, 0.12f);\n"
       << "    }\n"
       << "    if (ctx->set_skybox_3d) {\n"
       << "        GeaiSkybox3D sky{1u, 0.07f, 0.16f, 0.38f, 0.55f, 0.70f, 0.88f, 0.12f, 0.15f, 0.18f,\n"
       << "                         0.35f, 0.65f, 0.62f, 1.0f, 0.92f, 0.78f, 2.4f};\n"
       << "        ctx->set_skybox_3d(ctx->render_user, &sky);\n"
       << "    }\n"
       << "    if (ctx->set_shadow_config_3d) {\n"
       << "        GeaiShadowConfig3D scfg{1u, 42.0f, 0.5f, 160.0f, 0.0025f, 0.70f};\n"
       << "        ctx->set_shadow_config_3d(ctx->render_user, &scfg);\n"
       << "    }\n"
       << "    if (ctx->set_fog_3d) {\n"
       << "        GeaiFog3D fog{1u, 22.0f, 105.0f, art.bg_r, art.bg_g, art.bg_b};\n"
       << "        ctx->set_fog_3d(ctx->render_user, &fog);\n"
       << "    }\n"
       << "    if (ctx->set_post_process_v2) {\n"
       << "        GeaiPostProcessV2 pp{1u, 0.84f, art.bloom_intensity, art.exposure, art.vignette, 0.30f, 1.12f, 1.06f, 0.08f, 0.03f, 0.02f};\n"
       << "        ctx->set_post_process_v2(ctx->render_user, &pp);\n"
       << "    } else if (ctx->set_post_process) {\n"
       << "        GeaiPostProcess pp{1u, 0.84f, art.bloom_intensity, art.exposure, art.vignette};\n"
       << "        ctx->set_post_process(ctx->render_user, &pp);\n"
       << "    }\n\n"
       << "    // Roadway, side barriers, overhead arches, player PBR chassis, rival car, skid decals, coastal water, and boost billboards.\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_PLANE, 0.0f, 0.0f, s->car_z + 30.0f, 18.0f, 1.0f, 160.0f, art.bg_r * 1.6f, art.bg_g * 1.6f, art.bg_b * 1.6f, 0.82f, 0.04f, 0.0f, 0u);\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CUBE, -7.8f, 0.6f, s->car_z + 30.0f, 0.8f, 1.2f, 160.0f, art.danger_r, art.danger_g, art.danger_b, 0.45f, 0.35f);\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CUBE, 7.8f, 0.6f, s->car_z + 30.0f, 0.8f, 1.2f, 160.0f, art.danger_r, art.danger_g, art.danger_b, 0.45f, 0.35f);\n"
       << "    const float arch_z = std::floor(s->car_z / 28.0f) * 28.0f + 28.0f;\n"
       << "    for (int i = 0; i < 3; ++i) {\n"
       << "        const float az = arch_z + static_cast<float>(i) * 28.0f;\n"
       << "        emit_pbr3d(ctx, GEAI_MESH_CUBE, 0.0f, 5.2f, az, 16.4f, 0.7f, 1.2f, art.accent_r, art.accent_g, art.accent_b, 0.25f, 0.60f, 0.35f);\n"
       << "        emit_light3d(ctx, 0.0f, 4.6f, az, 26.0f, art.accent_r, art.accent_g, art.accent_b, 1.6f);\n"
       << "    }\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CUBE, s->car_x, 0.55f, s->car_z, 1.8f, 0.75f, 3.6f, art.primary_r, art.primary_g, art.primary_b, 0.20f, 0.75f, 0.10f);\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CUBE, s->car_x, 1.05f, s->car_z - 0.25f, 1.2f, 0.55f, 1.6f, art.secondary_r, art.secondary_g, art.secondary_b, 0.15f, 0.85f);\n"
       << "    emit_pbr3d(ctx, GEAI_MESH_CUBE, -2.5f, 0.55f, s->car_z + 18.0f, 1.8f, 0.75f, 3.6f, art.danger_r, art.danger_g, art.danger_b, 0.22f, 0.72f, 0.10f);\n"
       << "    if (ctx->emit_decal_3d) {\n"
       << "        GeaiDecal3D skid{s->car_x, 0.02f, s->car_z - 2.4f, 1.6f, 4.2f, 0.0f, 0.06f, 0.06f, 0.07f, 0.65f, 0u};\n"
       << "        ctx->emit_decal_3d(ctx->render_user, &skid);\n"
       << "    }\n"
       << "    if (ctx->emit_water_3d) {\n"
       << "        GeaiWaterPlane3D coast{22.0f, -0.25f, s->car_z + 35.0f, 26.0f, 140.0f, 0.14f, 0.42f, 0.08f, 0.50f, 0.60f, 0.02f, 0.14f, 0.28f, 0.88f};\n"
       << "        ctx->emit_water_3d(ctx->render_user, &coast);\n"
       << "    }\n"
       << "    if (ctx->emit_billboard_3d) {\n"
       << "        GeaiBillboard3D exhaust{s->car_x, 0.48f, s->car_z - 2.0f, 0.75f + (s->car_speed > 34.0f ? 0.5f : 0.0f), art.accent_r, art.accent_g, art.accent_b, 0.82f, 1.6f, 0u, GEAI_BLEND_ADDITIVE};\n"
       << "        ctx->emit_billboard_3d(ctx->render_user, &exhaust);\n"
       << "    }\n"
       << "    emit_light3d(ctx, s->car_x, 1.2f, s->car_z + 4.0f, 22.0f, art.primary_r, art.primary_g, art.primary_b, 2.2f);\n"
       << "    report_meta(ctx, 1u, \"player_car\", \"player\", s->car_x, 0.55f, s->car_z, 1.8f, static_cast<float>(s->health));\n"
       << "    report_meta(ctx, 2u, \"rival_car\", \"enemy\", -2.5f, 0.55f, s->car_z + 18.0f, 1.8f, 100.0f);\n\n"
       << "    if (ctx->emit_ui_rect) {\n"
       << "        ctx->emit_ui_rect(ctx->render_user, 16.0f, 16.0f, 128.0f, 10.0f, 0.12f, 0.14f, 0.18f, 0.85f);\n"
       << "        ctx->emit_ui_rect(ctx->render_user, 18.0f, 18.0f, 124.0f * s->boost_energy, 6.0f, art.accent_r, art.accent_g, art.accent_b, 1.0f);\n"
       << "    }\n"
       << "    char hud[96];\n"
       << "    std::snprintf(hud, sizeof(hud), \"%s  KMH %d  LAP %u\", \"" << escape_json(game_name) << "\", static_cast<int>(s->car_speed * 3.6f), s->lap);\n"
       << "    emit_text(ctx, 16.0f, 34.0f, 1.5f, art.secondary_r, art.secondary_g, art.secondary_b, hud);\n"
       << "    return 0;\n"
       << "}\n\n";
}

inline std::string make_module_cpp(std::string_view game_name,
                                   std::string_view ident,
                                   GenreTemplate genre,
                                   std::string_view state_hdr) {
    std::ostringstream os;
    write_module_header(os, ident, state_hdr);
    switch (genre) {
        case GenreTemplate::TopDown: write_topdown_body(os, game_name); break;
        case GenreTemplate::Platformer: write_platformer_body(os, game_name); break;
        case GenreTemplate::Fps3D: write_fps3d_body(os, game_name); break;
        case GenreTemplate::Racing3D: write_racing3d_body(os, game_name); break;
    }

    const bool is_3d = (genre == GenreTemplate::Fps3D || genre == GenreTemplate::Racing3D);
    os << "int mod_hot_reload(GeaiHostContext* ctx) {\n"
       << "    return get_state(ctx) ? 0 : -1;\n"
       << "}\n\n"
       << "void mod_shutdown(GeaiHostContext*) {}\n\n"
       << "uint64_t mod_state_hash(const GeaiHostContext* ctx) {\n"
       << "    const State* s = get_state_const(ctx);\n"
       << "    return s ? " << ident << "_game::hash_state(*s) : 0ULL;\n"
       << "}\n\n"
       << "const GeaiSystemManifest kManifests[] = {\n"
       << "    {\n"
       << "        \"" << ident << "_core\",\n"
       << "        \"agent-" << ident << "\",\n"
       << "        GEAI_PHASE_SIMULATION,\n"
       << "        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_CAMERA,\n"
       << "        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_LIGHT | GEAI_COMP_AUDIO | GEAI_COMP_UI,\n"
       << "        nullptr,\n"
       << "        nullptr,\n"
       << "        &mod_tick,\n"
       << "        nullptr,\n"
       << "        nullptr\n"
       << "    }\n"
       << "};\n\n"
       << "const GeaiSystemManifest* mod_get_manifest(uint32_t idx) {\n"
       << "    return idx < 1u ? &kManifests[idx] : nullptr;\n"
       << "}\n\n"
       << "const GeaiModuleExports kExports = {\n"
       << "    GEAI_MODULE_API_VERSION,\n"
       << "    \"" << escape_json(game_name) << "\",\n"
       << "    1u,\n"
       << "    &mod_get_manifest,\n"
       << "    &mod_init,\n"
       << "    &mod_tick,\n"
       << "    &mod_hot_reload,\n"
       << "    &mod_shutdown,\n"
       << "    &mod_state_hash\n"
       << "};\n\n"
       << "}  // namespace\n\n"
       << "extern \"C\" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {\n"
       << "    // ABI v4.11 " << (is_3d ? "3D" : "2D") << " template: " << template_name(genre) << "\n"
       << "    return &kExports;\n"
       << "}\n";
    return os.str();
}

inline std::string make_manifest_json(std::string_view ident,
                                      std::string_view rel_module_path) {
    const std::string owned = rel_module_path.empty()
                                  ? ("games/" + std::string(ident) + "/systems/" + std::string(ident) + "_module.cpp")
                                  : std::string(rel_module_path);
    std::ostringstream os;
    os << "{\n"
       << "  \"name\": \"" << escape_json(ident) << "_core\",\n"
       << "  \"owner_agent\": \"agent-" << escape_json(ident) << "\",\n"
       << "  \"phase\": \"simulation\",\n"
       << "  \"reads\": [\"transform\", \"velocity\", \"camera\"],\n"
       << "  \"writes\": [\"transform\", \"velocity\", \"light\", \"audio\", \"ui\"],\n"
       << "  \"after\": [],\n"
       << "  \"owned_files\": [\"" << escape_json(owned) << "\"]\n"
       << "}\n";
    return os.str();
}

inline std::string make_scenario_json(std::string_view ident, GenreTemplate genre) {
    const bool is_3d = (genre == GenreTemplate::Fps3D || genre == GenreTemplate::Racing3D);
    std::ostringstream os;
    os << "{\n"
       << "  \"name\": \"" << escape_json(ident) << "_smoke\",\n"
       << "  \"ticks\": 180,\n"
       << "  \"inputs\": [\n";
    if (genre == GenreTemplate::TopDown) {
        os << "    { \"start_tick\": 10, \"end_tick\": 70, \"actions\": [\"move_right\", \"move_up\"] },\n"
           << "    { \"start_tick\": 35, \"end_tick\": 45, \"actions\": [\"fire\"] },\n"
           << "    { \"start_tick\": 80, \"end_tick\": 110, \"actions\": [\"dash\", \"move_left\"] }\n";
    } else if (genre == GenreTemplate::Platformer) {
        os << "    { \"start_tick\": 5, \"end_tick\": 85, \"actions\": [\"move_right\"] },\n"
           << "    { \"start_tick\": 25, \"end_tick\": 35, \"actions\": [\"jump\"] },\n"
           << "    { \"start_tick\": 90, \"end_tick\": 120, \"actions\": [\"dash\", \"move_right\"] }\n";
    } else if (genre == GenreTemplate::Fps3D) {
        os << "    { \"start_tick\": 10, \"end_tick\": 75, \"actions\": [\"move_up\"] },\n"
           << "    { \"start_tick\": 30, \"end_tick\": 55, \"actions\": [\"move_right\", \"fire\"] },\n"
           << "    { \"start_tick\": 90, \"end_tick\": 130, \"actions\": [\"dash\", \"move_up\"] }\n";
    } else {
        os << "    { \"start_tick\": 10, \"end_tick\": 65, \"actions\": [\"move_up\", \"move_right\"] },\n"
           << "    { \"start_tick\": 70, \"end_tick\": 125, \"actions\": [\"dash\", \"move_left\"] }\n";
    }
    os << "  ],\n"
       << "  \"assertions\": {\n"
       << "    \"min_quads\": " << (is_3d ? 0 : 4) << ",\n"
       << "    \"min_meshes_3d\": " << (is_3d ? 4 : 0) << ",\n"
       << "    \"min_lights\": 1,\n"
       << "    \"min_sfx\": 1,\n"
       << "    \"max_anomalies\": 0,\n"
       << "    \"require_state_change\": true,\n"
       << "    \"require_deterministic\": true\n"
       << "  }\n"
       << "}\n";
    return os.str();
}

inline std::string make_cmake_lists(std::string_view ident, std::string_view /*game_name*/) {
    std::ostringstream os;
    os << "cmake_minimum_required(VERSION 3.20)\n"
       << "set(CMAKE_MSVC_RUNTIME_LIBRARY \"MultiThreaded$<$<CONFIG:Debug>:Debug>\")\n"
       << "project(" << ident << " LANGUAGES CXX)\n"
       << "\n"
       << "set(CMAKE_CXX_STANDARD 20)\n"
       << "set(CMAKE_CXX_STANDARD_REQUIRED ON)\n"
       << "set(CMAKE_CXX_EXTENSIONS OFF)\n"
       << "\n"
       << "if(NOT DEFINED GEAI_ENGINE_INCLUDE)\n"
       << "    set(GEAI_ENGINE_INCLUDE \"${CMAKE_CURRENT_SOURCE_DIR}/../../engine/include\")\n"
       << "endif()\n"
       << "\n"
       << "file(GLOB " << ident << "_SYSTEMS CONFIGURE_DEPENDS \"${CMAKE_CURRENT_SOURCE_DIR}/systems/*.cpp\")\n"
       << "add_library(" << ident << " SHARED " << ident << "_module.cpp ${" << ident << "_SYSTEMS})\n"
       << "set_target_properties(" << ident << " PROPERTIES PREFIX \"\")\n"
       << "target_include_directories(" << ident << " PRIVATE \"${CMAKE_CURRENT_SOURCE_DIR}\" \"${GEAI_ENGINE_INCLUDE}\")\n"
       << "\n"
       << "if(MSVC)\n"
       << "    target_compile_options(" << ident << " PRIVATE /W4 /WX /permissive- /fp:precise)\n"
       << "    target_compile_definitions(" << ident << " PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)\n"
       << "else()\n"
       << "    target_compile_options(" << ident << " PRIVATE -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off)\n"
       << "endif()\n";
    return os.str();
}

inline std::string make_input_map_json(std::string_view ident) {
    std::ostringstream os;
    os << "{\n"
       << "  \"name\": \"" << escape_json(ident) << "_controls\",\n"
       << "  \"actions\": {\n"
       << "    \"move_up\": [\"W\", \"Up\", \"GamepadUp\"],\n"
       << "    \"move_down\": [\"S\", \"Down\", \"GamepadDown\"],\n"
       << "    \"move_left\": [\"A\", \"Left\", \"GamepadLeft\"],\n"
       << "    \"move_right\": [\"D\", \"Right\", \"GamepadRight\"],\n"
       << "    \"action\": [\"Space\", \"LMB\", \"GamepadA\"],\n"
       << "    \"dash\": [\"Shift\", \"GamepadB\"],\n"
       << "    \"jump\": [\"Space\", \"GamepadY\"]\n"
       << "  }\n"
       << "}\n";
    return os.str();
}

}  // namespace detail

inline GeneratedGameFiles generate_game_template(std::string_view game_name,
                                                   GenreTemplate genre,
                                                   std::string_view style_preset = "tactical_clean",
                                                   std::string_view rel_module_path = "") {
    const std::string ident = detail::sanitize_ident(game_name);
    const std::string state_hdr = ident + "_state.hpp";

    GeneratedGameFiles out{};
    out.style_json = detail::make_style_json(genre, style_preset);
    out.state_hpp = detail::make_state_hpp(ident, genre);
    out.module_cpp = detail::make_module_cpp(game_name, ident, genre, state_hdr);
    out.manifest_json = detail::make_manifest_json(ident, rel_module_path);
    out.scenario_json = detail::make_scenario_json(ident, genre);
    out.cmake_lists = detail::make_cmake_lists(ident, game_name);
    out.input_map_json = detail::make_input_map_json(ident);
    return out;
}

}  // namespace geai::templates
