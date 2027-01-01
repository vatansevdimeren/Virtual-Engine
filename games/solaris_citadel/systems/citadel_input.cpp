#include "../solaris_citadel_state.hpp"

namespace solaris {

namespace {

constexpr uint8_t kVkTab     = 0x09u;
constexpr uint8_t kVkReturn  = 0x0Du;
constexpr uint8_t kVkShift   = 0x10u;
constexpr uint8_t kVkAlt     = 0x12u;
constexpr uint8_t kVkEscape  = 0x1Bu;
constexpr uint8_t kVkSpace   = 0x20u;
constexpr uint8_t kVkLeft    = 0x25u;
constexpr uint8_t kVkUp      = 0x26u;
constexpr uint8_t kVkRight   = 0x27u;
constexpr uint8_t kVkDown    = 0x28u;
constexpr uint8_t kVk1       = 0x31u;
constexpr uint8_t kVk2       = 0x32u;
constexpr uint8_t kVk3       = 0x33u;
constexpr uint8_t kVkA       = 0x41u;
constexpr uint8_t kVkC       = 0x43u;
constexpr uint8_t kVkD       = 0x44u;
constexpr uint8_t kVkE       = 0x45u;
constexpr uint8_t kVkF       = 0x46u;
constexpr uint8_t kVkG       = 0x47u;
constexpr uint8_t kVkH       = 0x48u;
constexpr uint8_t kVkQ       = 0x51u;
constexpr uint8_t kVkR       = 0x52u;
constexpr uint8_t kVkS       = 0x53u;
constexpr uint8_t kVkT       = 0x54u;
constexpr uint8_t kVkV       = 0x56u;
constexpr uint8_t kVkW       = 0x57u;
constexpr uint8_t kVkF11     = 0x7Au;
constexpr uint8_t kVkPlus    = 0xBBu;
constexpr uint8_t kVkMinus   = 0xBDu;
constexpr uint8_t kVkAdd     = 0x6Bu;
constexpr uint8_t kVkSub     = 0x6Du;

inline bool key_down(const GeaiInputState* inp, uint8_t vk) {
    return inp != nullptr && inp->keys[vk] != 0u;
}

inline bool key_pressed(const GeaiInputState* inp, uint8_t vk) {
    return inp != nullptr && inp->keys_pressed[vk] != 0u;
}

inline void compute_look_dir(float yaw, float pitch, float& out_x, float& out_y, float& out_z) {
    const float cp = std::cos(pitch);
    out_x = std::sin(yaw) * cp;
    out_y = -std::sin(pitch);
    out_z = std::cos(yaw) * cp;
}

inline float cycle_time_of_day(float current) {
    // Cycle: 10.5 (morning) -> 17.5 (golden hour) -> 21.5 (twilight/night) -> 6.8 (dawn) -> 10.5
    if (current < 9.0f)       return 10.5f;
    if (current < 14.0f)      return 17.5f;
    if (current < 19.5f)      return 21.5f;
    return 6.8f;
}

inline bool near_closed_chest(const SolarisState* st) {
    for (uint32_t i = 0u; i < kMaxChests; ++i) {
        if (!st->chests[i].opened) {
            const float dx = st->chests[i].x - st->hx;
            const float dz = st->chests[i].z - st->hz;
            const float dy = std::fabs(st->chests[i].y - st->hy);
            if (dx * dx + dz * dz <= 3.6f * 3.6f && dy < 2.2f) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

int solaris_tick_input(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 1;

    const float dt = clampf(ctx->dt > 0.0f ? ctx->dt : (1.0f / 60.0f), 0.001f, 0.05f);
    st->world_time += dt;

    // Cooldowns & timers
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (st->cooldown[i] > 0.0f) {
            st->cooldown[i] = (st->cooldown[i] > dt) ? (st->cooldown[i] - dt) : 0.0f;
        }
    }
    if (st->attack_timer > 0.0f) {
        st->attack_timer = (st->attack_timer > dt) ? (st->attack_timer - dt) : 0.0f;
    }
    if (st->dash_timer > 0.0f) {
        st->dash_timer = (st->dash_timer > dt) ? (st->dash_timer - dt) : 0.0f;
    }
    if (st->invuln_timer > 0.0f) {
        st->invuln_timer = (st->invuln_timer > dt) ? (st->invuln_timer - dt) : 0.0f;
    }
    if (st->shake_timer > 0.0f) {
        st->shake_timer = (st->shake_timer > dt) ? (st->shake_timer - dt) : 0.0f;
        if (st->shake_timer <= 0.0f) {
            st->shake_amp = 0.0f;
        }
    }

    const GeaiInputState* inp = (GEAI_HOST_HAS(ctx, input_state)) ? ctx->input_state : nullptr;
    const uint32_t buttons = ctx->buttons;
    const uint32_t prev_buttons = ctx->prev_buttons;
    const uint32_t pressed_buttons = buttons & (~prev_buttons);
    const uint32_t mouse_btn = ctx->mouse_buttons;

    // --------------------------------------------------------------------
    // Camera mode cycling (C key)
    // --------------------------------------------------------------------
    if (key_pressed(inp, kVkC)) {
        const uint32_t next_mode = (st->cam_mode + 1u) % kCamModeCount;
        if (next_mode == kCamFreeFly && st->cam_mode != kCamFreeFly) {
            st->free_px = st->cam_px;
            st->free_py = (st->cam_py > terrain_height_at(st->cam_px, st->cam_pz) + 1.5f)
                              ? st->cam_py
                              : (st->hy + 4.5f);
            st->free_pz = st->cam_pz;
        }
        st->cam_mode = next_mode;
        if (next_mode == kCamOrbit3P)          { st->cam_fov = 62.0f; }
        else if (next_mode == kCamShoulderAim) { st->cam_fov = 50.0f; }
        else if (next_mode == kCamFirstPerson) { st->cam_fov = 72.0f; }
        else                                   { st->cam_fov = 68.0f; }
        emit_event_safe(ctx, EV_MODE_CHANGED, 0u, static_cast<float>(st->cam_mode),
                        static_cast<float>(st->shading_mode), st->time_of_day, 0.0f);
    }

    // --------------------------------------------------------------------
    // World / Showcase Toggles
    // --------------------------------------------------------------------
    if (key_pressed(inp, kVkV)) {
        st->shading_mode = (st->shading_mode == GEAI_SHADING_PBR)
                               ? GEAI_SHADING_TOON
                               : GEAI_SHADING_PBR;
        emit_event_safe(ctx, EV_MODE_CHANGED, 0u, static_cast<float>(st->cam_mode),
                        static_cast<float>(st->shading_mode), st->time_of_day, 1.0f);
    }
    if (key_pressed(inp, kVkT)) {
        st->time_of_day = cycle_time_of_day(st->time_of_day);
        emit_event_safe(ctx, EV_MODE_CHANGED, 0u, static_cast<float>(st->cam_mode),
                        static_cast<float>(st->shading_mode), st->time_of_day, 2.0f);
    }
    if (key_pressed(inp, kVkH)) {
        st->show_studio_panel = st->show_studio_panel ? 0u : 1u;
    }
    if (key_pressed(inp, kVkG)) {
        st->show_debug_gizmos = st->show_debug_gizmos ? 0u : 1u;
    }
    if (key_pressed(inp, kVk1)) { st->selected_ability = kAbilitySolarBolt; }
    if (key_pressed(inp, kVk2)) { st->selected_ability = kAbilityForcePush; }
    if (key_pressed(inp, kVk3)) { st->selected_ability = kAbilityMeteorOrb; }

    if (key_pressed(inp, kVkR)) {
        if (st->game_over || st->victory || key_down(inp, kVkShift)) {
            st->restart_req = 1u;
        }
    }

    // --------------------------------------------------------------------
    // Fullscreen Toggle (F11 or Alt+Enter)
    // --------------------------------------------------------------------
    const bool fs_toggle = key_pressed(inp, kVkF11) ||
                           (key_down(inp, kVkAlt) && key_pressed(inp, kVkReturn));
    if (fs_toggle && GEAI_HOST_HAS(ctx, set_fullscreen) && ctx->set_fullscreen) {
        const uint32_t cur_fs = (GEAI_HOST_HAS(ctx, window_info) && ctx->window_info != nullptr)
                                    ? ctx->window_info->is_fullscreen
                                    : 0u;
        ctx->set_fullscreen(ctx->render_user, cur_fs ? 0u : 1u);
    }

    // --------------------------------------------------------------------
    // Automatic Cursor Lock & Mouse-Look (no RMB hold required)
    // --------------------------------------------------------------------
    static bool s_auto_lock_init = false;
    static bool s_user_unlocked = false;
    static bool s_prev_host_locked = false;
    static uint32_t s_prev_studio = 0u;
    static uint32_t s_prev_ended = 0u;
    static uint32_t s_prev_lmb = 0u;

    const bool is_live_window = (GEAI_HOST_HAS(ctx, window_info) &&
                                 ctx->window_info != nullptr &&
                                 ctx->window_info->framebuffer_w > 0u);
    const uint32_t ended = (st->game_over || st->victory) ? 1u : 0u;

    // Edge-detect LMB once so both click-to-recapture and ability casting share it.
    const uint32_t cur_lmb = (mouse_btn & GEAI_MOUSE_LMB) ? 1u : 0u;
    bool lmb_pressed = (cur_lmb != 0u && s_prev_lmb == 0u);
    s_prev_lmb = cur_lmb;

    if (is_live_window && !s_auto_lock_init) {
        s_auto_lock_init = true;
        s_user_unlocked = false;
        st->cursor_locked = 1u;
        s_prev_host_locked = true;
        if (GEAI_HOST_HAS(ctx, set_fullscreen) && ctx->set_fullscreen &&
            ctx->window_info->is_fullscreen == 0u) {
            ctx->set_fullscreen(ctx->render_user, 1u);
        }
        if (GEAI_HOST_HAS(ctx, set_cursor_locked) && ctx->set_cursor_locked) {
            ctx->set_cursor_locked(ctx->render_user, 1u);
        }
    } else if (is_live_window) {
        // Sync with host window cursor state (host unlocks cursor on ESC / focus loss)
        const bool host_locked = (ctx->window_info->cursor_locked != 0u);
        st->cursor_locked = host_locked ? 1u : 0u;
        if (!host_locked && s_prev_host_locked && st->show_studio_panel == 0u && ended == 0u) {
            s_user_unlocked = true;
        }
    }

    // Unlock automatically when Studio Panel opens or match ends; re-lock when closed
    if (is_live_window && (st->show_studio_panel != s_prev_studio || ended != s_prev_ended)) {
        const bool want_lock = (st->show_studio_panel == 0u && ended == 0u && !s_user_unlocked);
        st->cursor_locked = want_lock ? 1u : 0u;
        if (GEAI_HOST_HAS(ctx, set_cursor_locked) && ctx->set_cursor_locked) {
            ctx->set_cursor_locked(ctx->render_user, st->cursor_locked);
        }
    }
    s_prev_studio = st->show_studio_panel;
    s_prev_ended = ended;

    bool toggle_cursor = false;
    if (st->cursor_toggle_req != 0u) {
        toggle_cursor = true;
        st->cursor_toggle_req = 0u;
    }
    if (key_pressed(inp, kVkTab)) {
        toggle_cursor = true;
    }
    if (key_pressed(inp, kVkEscape)) {
        if (s_prev_host_locked) {
            s_user_unlocked = true;
            st->cursor_locked = 0u;
            if (GEAI_HOST_HAS(ctx, set_cursor_locked) && ctx->set_cursor_locked) {
                ctx->set_cursor_locked(ctx->render_user, 0u);
            }
        } else if (st->show_studio_panel == 0u && ended == 0u) {
            // Pressing ESC again while unlocked re-locks cursor so mouse-look resumes immediately
            s_user_unlocked = false;
            st->cursor_locked = 1u;
            if (GEAI_HOST_HAS(ctx, set_cursor_locked) && ctx->set_cursor_locked) {
                ctx->set_cursor_locked(ctx->render_user, 1u);
            }
        }
    }
    if (toggle_cursor) {
        st->cursor_locked = st->cursor_locked ? 0u : 1u;
        s_user_unlocked = (st->cursor_locked == 0u);
        if (GEAI_HOST_HAS(ctx, set_cursor_locked) && ctx->set_cursor_locked) {
            ctx->set_cursor_locked(ctx->render_user, st->cursor_locked);
        }
    }

    // Click-to-recapture when unlocked during gameplay (skip top-right Studio button region)
    if (is_live_window && s_user_unlocked && st->show_studio_panel == 0u && ended == 0u && lmb_pressed) {
        const float ui_x = ctx->mouse_x * 640.0f / static_cast<float>(ctx->window_info->framebuffer_w);
        const float ui_y = ctx->mouse_y * 360.0f / static_cast<float>(ctx->window_info->framebuffer_h);
        const bool over_studio_btn = (ui_x >= 550.0f && ui_y <= 105.0f);
        if (!over_studio_btn) {
            s_user_unlocked = false;
            st->cursor_locked = 1u;
            if (GEAI_HOST_HAS(ctx, set_cursor_locked) && ctx->set_cursor_locked) {
                ctx->set_cursor_locked(ctx->render_user, 1u);
            }
            lmb_pressed = false; // Consume recapture click so it does not fire accidentally
        }
    }
    s_prev_host_locked = (st->cursor_locked != 0u);

    // --------------------------------------------------------------------
    // Camera Rotation (Automatic mouse-look, Arrow keys, right stick)
    // RMB no longer rotates camera; Q/E no longer rotate camera (E = interact).
    // --------------------------------------------------------------------
    const float mouse_sens = 0.0052f;
    if (inp != nullptr && st->show_studio_panel == 0u && ended == 0u && !s_user_unlocked) {
        const float dx = clampf(inp->mouse_dx, -120.0f, 120.0f);
        const float dy = clampf(inp->mouse_dy, -120.0f, 120.0f);
        st->cam_yaw = wrap_angle(st->cam_yaw + dx * mouse_sens);
        st->cam_pitch += dy * mouse_sens;
    }

    const float orbit_speed = 1.85f;
    if (key_down(inp, kVkLeft))  { st->cam_yaw = wrap_angle(st->cam_yaw - orbit_speed * dt); }
    if (key_down(inp, kVkRight)) { st->cam_yaw = wrap_angle(st->cam_yaw + orbit_speed * dt); }
    if (key_down(inp, kVkUp))    { st->cam_pitch -= 1.25f * dt; }
    if (key_down(inp, kVkDown))  { st->cam_pitch += 1.25f * dt; }

    if (inp != nullptr) {
        const float rx = inp->gamepad_rx;
        const float ry = inp->gamepad_ry;
        if (std::fabs(rx) > 0.12f) {
            st->cam_yaw = wrap_angle(st->cam_yaw + rx * 2.4f * dt);
        }
        if (std::fabs(ry) > 0.12f) {
            st->cam_pitch -= ry * 1.6f * dt;
        }
    }

    const float min_pitch = (st->cam_mode == kCamFreeFly) ? -1.25f : -0.35f;
    const float max_pitch = (st->cam_mode == kCamFreeFly) ?  1.25f :  1.15f;
    st->cam_pitch = clampf(st->cam_pitch, min_pitch, max_pitch);

    // --------------------------------------------------------------------
    // Camera Zoom (mouse wheel + +/- keys)
    // --------------------------------------------------------------------
    if (std::fabs(ctx->mouse_wheel) > 0.001f) {
        st->cam_dist -= ctx->mouse_wheel * 1.35f;
    }
    if (key_down(inp, kVkPlus) || key_down(inp, kVkAdd)) {
        st->cam_dist -= 10.0f * dt;
    }
    if (key_down(inp, kVkMinus) || key_down(inp, kVkSub)) {
        st->cam_dist += 10.0f * dt;
    }
    st->cam_dist = clampf(st->cam_dist, 4.0f, 26.0f);

    // --------------------------------------------------------------------
    // Movement Input (WASD + ctx->buttons + Gamepad left stick)
    // --------------------------------------------------------------------
    float move_x = 0.0f;
    float move_z = 0.0f;
    if (key_down(inp, kVkA) || (buttons & GEAI_BTN_LEFT) != 0u)  { move_x -= 1.0f; }
    if (key_down(inp, kVkD) || (buttons & GEAI_BTN_RIGHT) != 0u) { move_x += 1.0f; }
    if (key_down(inp, kVkW) || (buttons & GEAI_BTN_UP) != 0u)    { move_z += 1.0f; }
    if (key_down(inp, kVkS) || (buttons & GEAI_BTN_DOWN) != 0u)  { move_z -= 1.0f; }

    if (inp != nullptr) {
        if (std::fabs(inp->gamepad_lx) > 0.14f) { move_x += inp->gamepad_lx; }
        if (std::fabs(inp->gamepad_ly) > 0.14f) { move_z += inp->gamepad_ly; }
    }

    const float move_len = std::sqrt(move_x * move_x + move_z * move_z);
    if (move_len > 1.0f) {
        move_x /= move_len;
        move_z /= move_len;
    }

    const float fwd_x = std::sin(st->cam_yaw);
    const float fwd_z = std::cos(st->cam_yaw);
    const float right_x = std::cos(st->cam_yaw);
    const float right_z = -std::sin(st->cam_yaw);

    if (st->cam_mode == kCamFreeFly) {
        const float fly_speed = 13.5f;
        st->free_px += (fwd_x * move_z + right_x * move_x) * fly_speed * dt;
        st->free_pz += (fwd_z * move_z + right_z * move_x) * fly_speed * dt;
        if (key_down(inp, kVkSpace) || key_down(inp, kVkE)) { st->free_py += fly_speed * dt; }
        if (key_down(inp, kVkShift) || key_down(inp, kVkQ)) { st->free_py -= fly_speed * dt; }
        st->free_px = clampf(st->free_px, -65.0f, 65.0f);
        st->free_pz = clampf(st->free_pz, -65.0f, 65.0f);
        const float min_fly_y = terrain_height_at(st->free_px, st->free_pz) + 0.8f;
        st->free_py = clampf(st->free_py, min_fly_y, 48.0f);
        // Hero stays still in FreeFly mode
        st->hvx = 0.0f;
        st->hvz = 0.0f;
    } else if (!st->game_over && !st->victory) {
        const bool sprint = key_down(inp, kVkShift) || (buttons & GEAI_BTN_DASH) != 0u;
        const float speed = sprint ? 9.6f : 7.0f;
        const float wish_x = fwd_x * move_z + right_x * move_x;
        const float wish_z = fwd_z * move_z + right_z * move_x;
        st->hvx = wish_x * speed;
        st->hvz = wish_z * speed;

        if (move_len > 0.08f) {
            const float target_yaw = std::atan2(wish_x, wish_z);
            st->hyaw = lerp_angle(st->hyaw, target_yaw, clampf(12.0f * dt, 0.0f, 1.0f));
            st->anim_phase += dt * (sprint ? 11.5f : 8.2f);
        } else {
            st->anim_phase += dt * 1.4f;
        }

        // Single-purpose controls:
        // Space ONLY jumps (never fires even if host maps Space -> GEAI_BTN_ACTION).
        const bool space_active = key_down(inp, kVkSpace) || key_pressed(inp, kVkSpace);
        const bool jump_req = key_pressed(inp, kVkSpace) || (pressed_buttons & GEAI_BTN_JUMP) != 0u;
        if (jump_req && st->grounded != 0u) {
            st->hvy = 8.4f;
            st->grounded = 0u;
        }

        // Ability casting: edge-triggered LMB click, F key, or scripted GEAI_BTN_ACTION (without Space).
        const bool mouse_in_top_right = (ctx->mouse_x >= 470.0f && ctx->mouse_y <= 90.0f);
        const bool lmb_cast = lmb_pressed &&
                              st->show_studio_panel == 0u &&
                              (st->cursor_locked != 0u || !mouse_in_top_right);
        const bool action_btn = ((pressed_buttons & GEAI_BTN_ACTION) != 0u) && !space_active;
        const bool action_cast = action_btn || key_pressed(inp, kVkF) || lmb_cast;
        if (action_cast) {
            if (st->cam_mode == kCamShoulderAim || st->cam_mode == kCamFirstPerson) {
                st->hyaw = st->cam_yaw;
            }
            emit_event_safe(ctx, EV_ABILITY_CAST, 1u,
                            static_cast<float>(st->selected_ability),
                            st->hx, st->hy + 1.35f, st->hz);
        }

        // Interact with nearby Relic Chest (E)
        if (key_pressed(inp, kVkE) || (pressed_buttons & GEAI_BTN_INTERACT) != 0u) {
            if (near_closed_chest(st)) {
                emit_event_safe(ctx, EV_INTERACT, 1u, st->hx, st->hy, st->hz, 0.0f);
            }
        }
    } else {
        st->hvx = 0.0f;
        st->hvz = 0.0f;
    }

    // --------------------------------------------------------------------
    // Compute Camera Position, Target & Forward Aim Vector
    // --------------------------------------------------------------------
    float look_x = 0.0f, look_y = 0.0f, look_z = 1.0f;
    compute_look_dir(st->cam_yaw, st->cam_pitch, look_x, look_y, look_z);
    st->aim_dir_x = look_x;
    st->aim_dir_y = look_y;
    st->aim_dir_z = look_z;

    float px = 0.0f, py = 5.0f, pz = -12.0f;
    float tx = st->hx, ty = st->hy + 1.6f, tz = st->hz;

    if (st->cam_mode == kCamOrbit3P) {
        tx = st->hx;
        ty = st->hy + 1.6f;
        tz = st->hz;
        px = tx - look_x * st->cam_dist;
        py = ty - look_y * st->cam_dist;
        pz = tz - look_z * st->cam_dist;
    } else if (st->cam_mode == kCamShoulderAim) {
        const float shoulder_dist = 4.6f;
        const float shoulder_right = 1.05f;
        tx = st->hx + right_x * shoulder_right + look_x * 6.0f;
        ty = st->hy + 1.85f + look_y * 6.0f;
        tz = st->hz + right_z * shoulder_right + look_z * 6.0f;
        const float anchor_x = st->hx + right_x * shoulder_right;
        const float anchor_y = st->hy + 1.85f;
        const float anchor_z = st->hz + right_z * shoulder_right;
        px = anchor_x - look_x * shoulder_dist;
        py = anchor_y - look_y * shoulder_dist;
        pz = anchor_z - look_z * shoulder_dist;
    } else if (st->cam_mode == kCamFirstPerson) {
        px = st->hx;
        py = st->hy + 1.65f;
        pz = st->hz;
        tx = px + look_x * 12.0f;
        ty = py + look_y * 12.0f;
        tz = pz + look_z * 12.0f;
    } else {
        px = st->free_px;
        py = st->free_py;
        pz = st->free_pz;
        tx = px + look_x * 12.0f;
        ty = py + look_y * 12.0f;
        tz = pz + look_z * 12.0f;
    }

    // Wall-collision prevention for 3rd-person cameras
    if ((st->cam_mode == kCamOrbit3P || st->cam_mode == kCamShoulderAim) &&
        GEAI_HOST_HAS(ctx, physics_3d_raycast) && ctx->physics_3d_raycast && st->phys_ready != 0u) {
        const float anchor_x = (st->cam_mode == kCamShoulderAim) ? (st->hx + right_x * 1.05f) : st->hx;
        const float anchor_y = (st->cam_mode == kCamShoulderAim) ? (st->hy + 1.85f) : (st->hy + 1.6f);
        const float anchor_z = (st->cam_mode == kCamShoulderAim) ? (st->hz + right_z * 1.05f) : st->hz;
        const float vx = px - anchor_x;
        const float vy = py - anchor_y;
        const float vz = pz - anchor_z;
        const float dist = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (dist > 0.5f) {
            GeaiRaycastHit3D hit{};
            if (ctx->physics_3d_raycast(ctx->render_user,
                                        anchor_x, anchor_y, anchor_z,
                                        vx / dist, vy / dist, vz / dist,
                                        dist, kLayerStatic, &hit) != 0 &&
                hit.hit != 0u) {
                const float pull = clampf(hit.t - 0.35f, 1.4f, dist);
                px = anchor_x + (vx / dist) * pull;
                py = anchor_y + (vy / dist) * pull;
                pz = anchor_z + (vz / dist) * pull;
            }
        }
        const float ground_y = terrain_height_at(px, pz) + 0.6f;
        if (py < ground_y) {
            py = ground_y;
        }
    }

    // Deterministic screen shake offset
    if (st->shake_timer > 0.0f && st->shake_amp > 0.001f) {
        const float phase = st->world_time * 47.0f;
        const float s = st->shake_amp * clampf(st->shake_timer * 3.0f, 0.0f, 1.0f);
        px += std::sin(phase) * s;
        py += std::cos(phase * 1.37f) * s * 0.7f;
    }

    st->cam_px = px;
    st->cam_py = py;
    st->cam_pz = pz;
    st->cam_tx = tx;
    st->cam_ty = ty;
    st->cam_tz = tz;

    // --------------------------------------------------------------------
    // 3D Audio Listener
    // --------------------------------------------------------------------
    if (GEAI_HOST_HAS(ctx, set_audio_listener_3d) && ctx->set_audio_listener_3d) {
        GeaiAudioListener3D listener{};
        listener.px = st->cam_px;
        listener.py = st->cam_py;
        listener.pz = st->cam_pz;
        listener.vx = st->hvx;
        listener.vy = st->hvy;
        listener.vz = st->hvz;
        listener.fx = look_x;
        listener.fy = look_y;
        listener.fz = look_z;
        listener.ux = 0.0f;
        listener.uy = 1.0f;
        listener.uz = 0.0f;
        ctx->set_audio_listener_3d(ctx->render_user, &listener);
    }

    return 0;
}

} // namespace solaris
