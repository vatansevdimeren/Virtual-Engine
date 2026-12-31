// ============================================================================
// Bastion Cove 3D — Hero Input, Gamepad & 3D Screen-to-Ray Aiming
// ============================================================================

#include "../bastion_cove_state.hpp"

namespace bastion_cove {
namespace {

constexpr uint32_t kVkReturn = 0x0Du;
constexpr uint32_t kVkShift  = 0x10u;
constexpr uint32_t kVkSpace  = 0x20u;
constexpr uint32_t kVkLeft   = 0x25u;
constexpr uint32_t kVkUp     = 0x26u;
constexpr uint32_t kVkRight  = 0x27u;
constexpr uint32_t kVkDown   = 0x28u;
constexpr uint32_t kVkA      = 0x41u;
constexpr uint32_t kVkC      = 0x43u;
constexpr uint32_t kVkD      = 0x44u;
constexpr uint32_t kVkF      = 0x46u;
constexpr uint32_t kVkL      = 0x4Cu;
constexpr uint32_t kVkQ      = 0x51u;
constexpr uint32_t kVkR      = 0x52u;
constexpr uint32_t kVkS      = 0x53u;
constexpr uint32_t kVkW      = 0x57u;
constexpr uint32_t kVkLShift = 0xA0u;
constexpr uint32_t kVkRShift = 0xA1u;

constexpr uint32_t kPadDpadUp    = 0x0001u;
constexpr uint32_t kPadDpadDown  = 0x0002u;
constexpr uint32_t kPadDpadLeft  = 0x0004u;
constexpr uint32_t kPadDpadRight = 0x0008u;
constexpr uint32_t kPadA         = 0x1000u;
constexpr uint32_t kPadB         = 0x2000u;
constexpr uint32_t kPadX         = 0x4000u;
constexpr uint32_t kPadY         = 0x8000u;

constexpr uint32_t kLayerProps = 1u << 1;

bool key_down(const GeaiInputState* in, uint32_t vk) noexcept {
    return in != nullptr && vk < 256u && in->keys[vk] != 0u;
}

bool key_pressed(const GeaiInputState* in, uint32_t vk) noexcept {
    return in != nullptr && vk < 256u && in->keys_pressed[vk] != 0u;
}

bool btn_edge(const GeaiHostContext* ctx, uint32_t bit) noexcept {
    return (ctx->buttons & bit) != 0u && (ctx->prev_buttons & bit) == 0u;
}

bool intersect_island_ray(float ox, float oy, float oz,
                          float dx, float dy, float dz,
                          float& out_x, float& out_y, float& out_z) noexcept {
    if (dy >= -1e-4f) {
        return false;
    }

    // 1. Check elevated fortress courtyard plane first (y = kCourtyardY).
    const float t_court = (kCourtyardY - oy) / dy;
    if (t_court > 0.25f && t_court < 140.0f) {
        const float hx = ox + dx * t_court;
        const float hz = oz + dz * t_court;
        if (hz >= kRampEndZ && hz <= 18.0f && hx >= -13.0f && hx <= 13.0f) {
            out_x = hx;
            out_y = kCourtyardY;
            out_z = hz;
            return true;
        }
    }

    // 2. Check lower beach / water plane (y = kBeachY).
    const float t_beach = (kBeachY - oy) / dy;
    if (t_beach <= 0.25f || t_beach >= 150.0f) {
        return false;
    }
    float hx = ox + dx * t_beach;
    float hz = oz + dz * t_beach;
    if (hx < -28.0f || hx > 28.0f || hz < -34.0f || hz > 22.0f) {
        return false;
    }

    // Refine intersection if the ray crosses the sloped ramp band [kRampStartZ..kRampEndZ].
    float lo = (t_court > 0.25f && t_court < t_beach) ? t_court : 0.25f;
    float hi = t_beach;
    const float hx_lo = ox + dx * lo;
    const float hz_lo = oz + dz * lo;
    const bool touches_ramp =
        (hz_lo >= -1.0f && hz_lo <= 7.0f && std::fabs(hx_lo) <= kRampHalfW + 1.5f) ||
        (hz >= -1.0f && hz <= 7.0f && std::fabs(hx) <= kRampHalfW + 1.5f);
    if (touches_ramp && hi > lo) {
        for (uint32_t iter = 0u; iter < 6u; ++iter) {
            const float mid = 0.5f * (lo + hi);
            const float mx = ox + dx * mid;
            const float my = oy + dy * mid;
            const float mz = oz + dz * mid;
            if (my > island_ground_height(mx, mz)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const float t_hit = 0.5f * (lo + hi);
        hx = ox + dx * t_hit;
        hz = oz + dz * t_hit;
    }

    out_x = clampf(hx, -26.0f, 26.0f);
    out_z = clampf(hz, -32.0f, 20.0f);
    out_y = island_ground_height(out_x, out_z);
    return true;
}

void compute_fallback_aim(const CoveState& st, float& out_x, float& out_y, float& out_z) noexcept {
    // Prefer nearest active raider within sight range for crisp headless & gamepad auto-aim.
    float best_d2 = 36.0f * 36.0f;
    bool found = false;
    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        const Raider3D& r = st.raiders[i];
        if (r.active == 0u) continue;
        const float dx = r.x - st.hx;
        const float dz = r.z - st.hz;
        const float d2 = dx * dx + dz * dz;
        if (d2 < best_d2) {
            best_d2 = d2;
            out_x = r.x;
            out_y = r.y + 0.85f;
            out_z = r.z;
            found = true;
        }
    }
    if (found) {
        return;
    }

    // Secondary auto-aim target: nearest explosive powder keg so idle shots create spectacle!
    best_d2 = 28.0f * 28.0f;
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        const DestructProp3D& p = st.props[i];
        if (p.active == 0u || p.kind != kPropPowderKeg) continue;
        const float dx = p.x - st.hx;
        const float dz = p.z - st.hz;
        const float d2 = dx * dx + dz * dz;
        if (d2 < best_d2) {
            best_d2 = d2;
            out_x = p.x;
            out_y = p.y;
            out_z = p.z;
            found = true;
        }
    }
    if (found) {
        return;
    }

    // Otherwise aim straight ahead along hero yaw.
    const float fx = std::sin(st.hyaw);
    const float fz = std::cos(st.hyaw);
    out_x = st.hx + fx * 12.0f;
    out_z = st.hz + fz * 12.0f;
    out_y = island_ground_height(out_x, out_z) + 0.5f;
}

} // namespace

int bc_tick_hero_input(GeaiHostContext* ctx) {
    CoveState* st = get_state(ctx);
    if (!st) return -1;

    const GeaiInputState* in = GEAI_HOST_HAS(ctx, input_state) ? ctx->input_state : nullptr;
    const GeaiWindowInfo* win = GEAI_HOST_HAS(ctx, window_info) ? ctx->window_info : nullptr;

    // Clear per-tick input requests.
    st->move_x = 0.0f;
    st->move_z = 0.0f;
    st->req_jump = 0u;
    st->req_fire = 0u;
    st->req_mortar = 0u;
    st->req_dash = 0u;
    st->req_restart = 0u;
    st->req_cam_cycle = 0u;
    st->req_tod_cycle = 0u;
    st->has_aim_hit = 0u;

    // Camera & lighting preset hotkeys remain responsive even on end screens.
    const bool pad_y = (in != nullptr) && ((in->gamepad_buttons & kPadY) != 0u);
    if (key_pressed(in, kVkC) || (pad_y && (ctx->tick % 18u == 0u))) {
        st->camera_mode = static_cast<uint8_t>((static_cast<uint32_t>(st->camera_mode) + 1u) % 3u);
    }
    if (key_pressed(in, kVkL)) {
        st->time_of_day = static_cast<uint8_t>((static_cast<uint32_t>(st->time_of_day) + 1u) % 3u);
    }

    // Restart request ('R', or Enter/Action on end screens).
    if (key_pressed(in, kVkR) ||
        ((st->game_over != 0u || st->victory != 0u) &&
         (key_pressed(in, kVkReturn) || btn_edge(ctx, GEAI_BTN_INTERACT)))) {
        st->req_restart = 1u;
    }

    // Movement axes matching DX11 left-handed camera at (+Z) looking toward (-Z):
    //   forward = (0, 0, -1), screen_right = up x forward = (-1, 0, 0)
    //   W / Up -> -Z, S / Down -> +Z, D / Right -> -X, A / Left -> +X
    float mx = 0.0f;
    float mz = 0.0f;

    if (key_down(in, kVkW) || key_down(in, kVkUp) || (ctx->buttons & GEAI_BTN_UP) != 0u ||
        (in != nullptr && (in->gamepad_buttons & kPadDpadUp) != 0u)) {
        mz -= 1.0f;
    }
    if (key_down(in, kVkS) || key_down(in, kVkDown) || (ctx->buttons & GEAI_BTN_DOWN) != 0u ||
        (in != nullptr && (in->gamepad_buttons & kPadDpadDown) != 0u)) {
        mz += 1.0f;
    }
    if (key_down(in, kVkD) || key_down(in, kVkRight) || (ctx->buttons & GEAI_BTN_RIGHT) != 0u ||
        (in != nullptr && (in->gamepad_buttons & kPadDpadRight) != 0u)) {
        mx -= 1.0f;
    }
    if (key_down(in, kVkA) || key_down(in, kVkLeft) || (ctx->buttons & GEAI_BTN_LEFT) != 0u ||
        (in != nullptr && (in->gamepad_buttons & kPadDpadLeft) != 0u)) {
        mx += 1.0f;
    }

    if (in != nullptr) {
        if (std::fabs(in->gamepad_lx) > 0.18f) {
            mx -= in->gamepad_lx;
        }
        if (std::fabs(in->gamepad_ly) > 0.18f) {
            mz -= in->gamepad_ly;
        }
    }

    const float mlen_sq = mx * mx + mz * mz;
    if (mlen_sq > 1.0f) {
        const float inv = 1.0f / std::sqrt(mlen_sq);
        mx *= inv;
        mz *= inv;
    }
    st->move_x = mx;
    st->move_z = mz;

    // Action triggers (keyboard, mouse, gamepad, and GEAI_BTN_* scenario fallback).
    const bool jump_req = key_pressed(in, kVkSpace) || btn_edge(ctx, GEAI_BTN_JUMP) ||
                          (in != nullptr && (in->gamepad_buttons & kPadA) != 0u);
    const bool dash_req = key_pressed(in, kVkShift) || key_pressed(in, kVkLShift) ||
                          key_pressed(in, kVkRShift) || btn_edge(ctx, GEAI_BTN_DASH) ||
                          (in != nullptr && (in->gamepad_buttons & kPadB) != 0u);
    const bool fire_req = key_down(in, kVkF) || key_down(in, kVkReturn) ||
                          (ctx->buttons & GEAI_BTN_ACTION) != 0u ||
                          (ctx->mouse_buttons & GEAI_MOUSE_LMB) != 0u ||
                          (in != nullptr && in->gamepad_rt > 0.35f);
    const bool mortar_req = key_down(in, kVkQ) ||
                            (ctx->mouse_buttons & GEAI_MOUSE_RMB) != 0u ||
                            (in != nullptr && (in->gamepad_lt > 0.40f ||
                                               (in->gamepad_buttons & kPadX) != 0u));

    if (st->game_over == 0u && st->victory == 0u) {
        st->req_jump = jump_req ? 1u : 0u;
        st->req_dash = dash_req ? 1u : 0u;
        st->req_fire = fire_req ? 1u : 0u;
        st->req_mortar = mortar_req ? 1u : 0u;
    }

    // 3D screen-to-ray mouse aiming against destructible props & island surfaces.
    bool got_ray_aim = false;
    const bool mouse_active =
        (ctx->mouse_x > 1.0f || ctx->mouse_y > 1.0f ||
         (ctx->mouse_buttons & (GEAI_MOUSE_LMB | GEAI_MOUSE_RMB)) != 0u);
    const float fb_w = (win != nullptr && win->framebuffer_w > 0u)
                           ? static_cast<float>(win->framebuffer_w)
                           : 640.0f;
    const float fb_h = (win != nullptr && win->framebuffer_h > 0u)
                           ? static_cast<float>(win->framebuffer_h)
                           : 360.0f;
    const bool mouse_inside =
        (ctx->mouse_x >= 0.0f && ctx->mouse_x < fb_w &&
         ctx->mouse_y >= 0.0f && ctx->mouse_y < fb_h);

    if (mouse_active && mouse_inside &&
        GEAI_HOST_HAS(ctx, camera_screen_to_ray_3d) &&
        ctx->camera_screen_to_ray_3d != nullptr) {
        float ox = 0.0f, oy = 0.0f, oz = 0.0f;
        float dx = 0.0f, dy = 0.0f, dz = 0.0f;
        if (ctx->camera_screen_to_ray_3d(ctx->render_user,
                                         ctx->mouse_x, ctx->mouse_y,
                                         &ox, &oy, &oz,
                                         &dx, &dy, &dz) != 0) {
            if (GEAI_HOST_HAS(ctx, physics_3d_raycast) && ctx->physics_3d_raycast != nullptr) {
                GeaiRaycastHit3D hit{};
                if (ctx->physics_3d_raycast(ctx->render_user, ox, oy, oz,
                                            dx, dy, dz, 120.0f, kLayerProps, &hit) != 0 &&
                    hit.hit != 0u) {
                    st->aim_tx = hit.px;
                    st->aim_ty = hit.py;
                    st->aim_tz = hit.pz;
                    st->has_aim_hit = 1u;
                    got_ray_aim = true;
                }
            }
            if (!got_ray_aim) {
                float tx = 0.0f, ty = 0.0f, tz = 0.0f;
                if (intersect_island_ray(ox, oy, oz, dx, dy, dz, tx, ty, tz)) {
                    st->aim_tx = tx;
                    st->aim_ty = ty;
                    st->aim_tz = tz;
                    st->has_aim_hit = 1u;
                    got_ray_aim = true;
                }
            }
        }
    }

    if (!got_ray_aim) {
        float tx = 0.0f, ty = 0.0f, tz = 0.0f;
        compute_fallback_aim(*st, tx, ty, tz);
        st->aim_tx = tx;
        st->aim_ty = ty;
        st->aim_tz = tz;
    }

    return 0;
}

} // namespace bastion_cove
