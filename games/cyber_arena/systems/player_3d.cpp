// ============================================================================
// Cyber Arena 3D — System: player_3d (Phase: simulation)
// ============================================================================
// Owns: games/cyber_arena/systems/player_3d.cpp
// Reads: transform, velocity, collider, health, ai
// Writes: transform, velocity, audio
// ============================================================================

#include "../cyber_arena_state.hpp"

namespace cyber_arena {

namespace {

int find_nearest_drone(const CyberArenaState& s, float px, float pz) noexcept {
    int best = -1;
    float best_d2 = 1e9f;
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        if (!s.drones[i].active) continue;
        const float dx = s.drones[i].x - px;
        const float dz = s.drones[i].z - pz;
        const float d2 = dx * dx + dz * dz;
        if (d2 < best_d2) {
            best_d2 = d2;
            best = static_cast<int>(i);
        }
    }
    return best;
}

void fire_player_bolt(GeaiHostContext* ctx,
                      CyberArenaState& s,
                      float dir_x,
                      float dir_z) noexcept {
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        if (s.player_bolts[i].active) continue;
        Bolt3D& b = s.player_bolts[i];
        b.x = s.player_x + dir_x * 0.95f;
        b.y = s.player_y + 0.12f;
        b.z = s.player_z + dir_z * 0.95f;
        b.vx = dir_x * kBoltSpeed;
        b.vz = dir_z * kBoltSpeed;
        b.life = kBoltLife;
        b.active = 1u;

        s.player_fire_cd = kPlayerFireCD;
        s.flash_x = b.x;
        s.flash_y = b.y + 0.25f;
        s.flash_z = b.z;
        s.flash_r = 0.15f;
        s.flash_g = 0.95f;
        s.flash_b = 1.0f;
        s.flash_intensity = 1.8f;

        play_sfx_3d(ctx, GEAI_SFX_SHOOT, b.x, b.z, 0.55f, 1.05f);
        break;
    }
}

} // namespace

int ca_tick_player_3d(GeaiHostContext* ctx) {
    CyberArenaState* s = ensure_state(ctx);
    if (!s) return -1;

    const float dt = safe_dt(ctx);
    ++s->sim_tick;
    s->elapsed_sec += dt;

    // Decay transient camera/flash timers
    if (s->camera_shake > 0.0f) {
        s->camera_shake = clampf(s->camera_shake - dt * 2.8f, 0.0f, 1.0f);
    }
    if (s->flash_intensity > 0.0f) {
        s->flash_intensity = clampf(s->flash_intensity - dt * 7.5f, 0.0f, 3.0f);
    }

    // One-time 3D static collision world setup (floor, walls, obelisk, cover pillars)
    if (s->physics_initialized == 0u && ctx->physics_3d_clear && ctx->physics_3d_add_box) {
        ctx->physics_3d_clear(ctx->render_user);
        constexpr float kFloorPad = 1.0f;
        constexpr float kWallThick = 1.0f;
        constexpr float kWallHeight = 4.0f;

        // Arena floor: y in [-1.0f, 0.0f]
        (void)ctx->physics_3d_add_box(ctx->render_user,
                                      -kArenaHalfSize - kFloorPad, -1.0f, -kArenaHalfSize - kFloorPad,
                                       kArenaHalfSize + kFloorPad,  0.0f,  kArenaHalfSize + kFloorPad,
                                      1u);

        // 4 perimeter arena walls
        (void)ctx->physics_3d_add_box(ctx->render_user,
                                      -kArenaHalfSize - kWallThick, 0.0f,  kArenaHalfSize,
                                       kArenaHalfSize + kWallThick, kWallHeight,  kArenaHalfSize + kWallThick,
                                      1u);
        (void)ctx->physics_3d_add_box(ctx->render_user,
                                      -kArenaHalfSize - kWallThick, 0.0f, -kArenaHalfSize - kWallThick,
                                       kArenaHalfSize + kWallThick, kWallHeight, -kArenaHalfSize,
                                      1u);
        (void)ctx->physics_3d_add_box(ctx->render_user,
                                      -kArenaHalfSize - kWallThick, 0.0f, -kArenaHalfSize,
                                      -kArenaHalfSize, kWallHeight,  kArenaHalfSize,
                                      1u);
        (void)ctx->physics_3d_add_box(ctx->render_user,
                                       kArenaHalfSize, 0.0f, -kArenaHalfSize,
                                       kArenaHalfSize + kWallThick, kWallHeight,  kArenaHalfSize,
                                      1u);

        // Central energy obelisk base
        (void)ctx->physics_3d_add_box(ctx->render_user,
                                      -kObeliskRadius, 0.0f, -kObeliskRadius,
                                       kObeliskRadius, 4.5f,  kObeliskRadius,
                                      1u);

        // 4 corner cover pillars
        for (uint32_t pi = 0u; pi < kPillarCount; ++pi) {
            const float px = kPillarPositions[pi].x;
            const float pz = kPillarPositions[pi].y;
            (void)ctx->physics_3d_add_box(ctx->render_user,
                                          px - kPillarRadius, 0.0f, pz - kPillarRadius,
                                          px + kPillarRadius, 5.0f, pz + kPillarRadius,
                                          1u);
        }
        s->physics_initialized = 1u;
    }

    // Handle game-over auto-restart (with 30-tick lockout before manual restart)
    if (s->game_over != 0u) {
        if (s->restart_timer > 0u) {
            --s->restart_timer;
        }
        const bool lockout_done = (s->restart_timer <= (kRestartDelayTicks - 30u));
        const bool action_edge = ((ctx->buttons & GEAI_BTN_ACTION) != 0u) &&
                                 ((ctx->prev_buttons & GEAI_BTN_ACTION) == 0u);
        const bool click_restart = (ctx->mouse_buttons & GEAI_MOUSE_LMB) != 0u;
        if (s->restart_timer == 0u || (lockout_done && (action_edge || click_restart))) {
            const uint32_t reloads = s->reload_count;
            const uint32_t mesh_id = s->hero_skinned_mesh_id;
            const uint32_t phys_init = s->physics_initialized;
            init_fresh_state(s);
            s->reload_count = reloads;
            s->hero_skinned_mesh_id = mesh_id;
            s->physics_initialized = phys_init;
        }
        return 0;
    }

    // Tick player cooldowns
    if (s->player_fire_cd > 0.0f) s->player_fire_cd = clampf(s->player_fire_cd - dt, 0.0f, 5.0f);
    if (s->player_dash_cd > 0.0f) s->player_dash_cd = clampf(s->player_dash_cd - dt, 0.0f, 5.0f);
    if (s->player_dash_timer > 0.0f) s->player_dash_timer = clampf(s->player_dash_timer - dt, 0.0f, 2.0f);
    if (s->player_invuln > 0.0f) s->player_invuln = clampf(s->player_invuln - dt, 0.0f, 2.0f);
    if (s->player_hurt_flash > 0.0f) s->player_hurt_flash = clampf(s->player_hurt_flash - dt * 4.0f, 0.0f, 1.0f);

    // Input vs deterministic autopilot selection
    const uint32_t btns = ctx->buttons;
    const uint32_t mbtns = ctx->mouse_buttons;
    const bool has_manual = (btns != 0u) || (mbtns != 0u);
    if (has_manual) {
        s->autopilot_active = 0u;
        s->manual_cooldown_ticks = 240u;
    } else if (s->manual_cooldown_ticks > 0u) {
        --s->manual_cooldown_ticks;
    } else {
        s->autopilot_active = 1u;
    }

    float move_x = 0.0f;
    float move_z = 0.0f;
    bool want_fire = false;
    bool want_dash = false;

    const int target_idx = find_nearest_drone(*s, s->player_x, s->player_z);

    if (s->autopilot_active == 0u) {
        if ((btns & GEAI_BTN_LEFT)  != 0u) move_x -= 1.0f;
        if ((btns & GEAI_BTN_RIGHT) != 0u) move_x += 1.0f;
        if ((btns & GEAI_BTN_UP)    != 0u) move_z += 1.0f;
        if ((btns & GEAI_BTN_DOWN)  != 0u) move_z -= 1.0f;
        want_fire = ((btns & GEAI_BTN_ACTION) != 0u) || ((mbtns & GEAI_MOUSE_LMB) != 0u);
        want_dash = (((btns & GEAI_BTN_DASH) != 0u) && ((ctx->prev_buttons & GEAI_BTN_DASH) == 0u)) ||
                    ((mbtns & GEAI_MOUSE_RMB) != 0u);
    } else {
        // Smart deterministic arena-orbit autopilot
        s->autopilot_angle += 0.92f * dt;
        const float desired_r = 7.4f + 1.25f * std::sin(s->elapsed_sec * 1.15f);
        const float goal_x = std::cos(s->autopilot_angle) * desired_r;
        const float goal_z = std::sin(s->autopilot_angle) * desired_r;
        move_x = goal_x - s->player_x;
        move_z = goal_z - s->player_z;

        // Evade incoming enemy plasma orbs
        for (uint32_t i = 0u; i < kMaxEnemyOrbs; ++i) {
            if (!s->enemy_orbs[i].active) continue;
            const float dx = s->player_x - s->enemy_orbs[i].x;
            const float dz = s->player_z - s->enemy_orbs[i].z;
            const float d2 = dx * dx + dz * dz;
            if (d2 < 9.0f && d2 > 1e-4f) {
                const float inv_d = 1.0f / std::sqrt(d2);
                move_x += dx * inv_d * 3.8f;
                move_z += dz * inv_d * 3.8f;
                if (d2 < 4.4f && s->player_dash_cd <= 0.0f) {
                    want_dash = true;
                }
            }
        }
        want_fire = (target_idx >= 0);
    }

    // Normalize movement vector
    const float move_len_sq = move_x * move_x + move_z * move_z;
    if (move_len_sq > 1e-5f) {
        const float inv = 1.0f / std::sqrt(move_len_sq);
        move_x *= inv;
        move_z *= inv;
    }

    // Dash activation
    if (want_dash && s->player_dash_cd <= 0.0f) {
        s->player_dash_timer = kPlayerDashTime;
        s->player_dash_cd = kPlayerDashCD;
        s->player_invuln = kPlayerDashTime + 0.12f;
        if (move_len_sq > 1e-5f) {
            s->dash_dir_x = move_x;
            s->dash_dir_z = move_z;
        } else {
            s->dash_dir_x = std::sin(s->player_yaw);
            s->dash_dir_z = std::cos(s->player_yaw);
        }
        play_sfx_3d(ctx, GEAI_SFX_DASH, s->player_x, s->player_z, 0.65f, 1.1f);
        spawn_spark_burst(*s, s->player_x, s->player_y, s->player_z,
                          0.15f, 0.95f, 1.0f, 8u, 0.9f);
    }

    // Apply velocity
    if (s->player_dash_timer > 0.0f) {
        s->player_vx = s->dash_dir_x * kPlayerDashSpeed;
        s->player_vz = s->dash_dir_z * kPlayerDashSpeed;
    } else {
        s->player_vx = move_x * kPlayerSpeed;
        s->player_vz = move_z * kPlayerSpeed;
    }

    // Jump impulse when grounded (GEAI_BTN_JUMP edge or VK_SPACE key press)
    const bool jump_btn_edge = ((btns & GEAI_BTN_JUMP) != 0u) &&
                               ((ctx->prev_buttons & GEAI_BTN_JUMP) == 0u);
    const bool space_edge = (ctx->input_state != nullptr) &&
                            (ctx->input_state->keys_pressed[0x20u] != 0u);
    if ((jump_btn_edge || space_edge) && s->player_grounded != 0u) {
        s->player_vy = kPlayerJumpSpeed;
        s->player_grounded = 0u;
        play_sfx_3d(ctx, GEAI_SFX_DASH, s->player_x, s->player_z, 0.45f, 1.35f);
    }

    // 3D capsule move-and-slide controller (ABI v4.11) with safe fallback
    bool used_char_controller = false;
    if (ctx->character_3d_move_and_slide) {
        GeaiCharMoveResult3D move_res{};
        const int ok = ctx->character_3d_move_and_slide(
            ctx->render_user,
            s->player_x, s->player_y, s->player_z,
            s->player_vx, s->player_vy, s->player_vz,
            kPlayerCapsuleRadius, kPlayerCapsuleHalfHeight,
            dt, kPlayerGravity, kPlayerStepHeight,
            1u,
            &move_res);
        if (ok != 0 &&
            std::isfinite(move_res.x) && std::isfinite(move_res.y) && std::isfinite(move_res.z) &&
            std::isfinite(move_res.vy)) {
            s->player_x = clampf(move_res.x, -kArenaPlayLimit + kPlayerRadius, kArenaPlayLimit - kPlayerRadius);
            s->player_y = clampf(move_res.y, kPlayerCapsuleFeetOffset, 12.0f);
            s->player_z = clampf(move_res.z, -kArenaPlayLimit + kPlayerRadius, kArenaPlayLimit - kPlayerRadius);
            s->player_vy = move_res.vy;
            s->player_grounded = (move_res.grounded != 0u) ? 1u : 0u;
            used_char_controller = true;
        }
    }
    if (!used_char_controller) {
        s->player_x += s->player_vx * dt;
        s->player_z += s->player_vz * dt;
        resolve_arena_obstacles(s->player_x, s->player_z, kPlayerRadius);
        s->player_vy += kPlayerGravity * dt;
        s->player_y += s->player_vy * dt;
        if (s->player_y <= kPlayerCapsuleFeetOffset) {
            s->player_y = kPlayerCapsuleFeetOffset;
            s->player_vy = 0.0f;
            s->player_grounded = 1u;
        }
    }

    // Advance deterministic walk cycle phase from horizontal speed
    const float hspeed = std::sqrt(s->player_vx * s->player_vx + s->player_vz * s->player_vz);
    if (hspeed > 0.20f) {
        s->walk_phase += hspeed * dt * 1.15f;
        if (s->walk_phase > kTwoPi * 1024.0f) {
            s->walk_phase -= kTwoPi * 1024.0f;
        }
    }

    // Compute aiming direction (auto-track nearest drone when firing or moving)
    float aim_x = std::sin(s->player_yaw);
    float aim_z = std::cos(s->player_yaw);
    if (target_idx >= 0) {
        const Drone3D& td = s->drones[target_idx];
        const float dx = td.x - s->player_x;
        const float dz = td.z - s->player_z;
        const float d2 = dx * dx + dz * dz;
        if (d2 > 1e-5f) {
            const float inv = 1.0f / std::sqrt(d2);
            aim_x = dx * inv;
            aim_z = dz * inv;
            s->player_yaw = std::atan2(aim_x, aim_z);
        }
    } else if (move_len_sq > 1e-5f) {
        aim_x = move_x;
        aim_z = move_z;
        s->player_yaw = std::atan2(aim_x, aim_z);
    }

    // Fire glowing cyan plasma bolt
    if (want_fire && s->player_fire_cd <= 0.0f) {
        fire_player_bolt(ctx, *s, aim_x, aim_z);
    }

    // Integrate active player plasma bolts
    for (uint32_t i = 0u; i < kMaxPlayerBolts; ++i) {
        Bolt3D& b = s->player_bolts[i];
        if (!b.active) continue;
        b.x += b.vx * dt;
        b.z += b.vz * dt;
        b.life -= dt;

        // Deactivate if expired, outside arena, hitting central obelisk, or hitting corner pillars
        const float ob_d2 = b.x * b.x + b.z * b.z;
        if (b.life <= 0.0f ||
            std::fabs(b.x) > kArenaHalfSize ||
            std::fabs(b.z) > kArenaHalfSize ||
            ob_d2 < (kObeliskRadius * kObeliskRadius)) {
            b.active = 0u;
            continue;
        }

        const float pillar_hit_r = kPillarRadius + kBoltRadius;
        const float pillar_hit_r2 = pillar_hit_r * pillar_hit_r;
        for (uint32_t pi = 0u; pi < kPillarCount; ++pi) {
            const float pdx = b.x - kPillarPositions[pi].x;
            const float pdz = b.z - kPillarPositions[pi].y;
            if (pdx * pdx + pdz * pdz <= pillar_hit_r2) {
                b.active = 0u;
                spawn_spark_burst(*s, b.x, b.y, b.z, 0.20f, 0.95f, 1.0f, 5u, 0.75f);
                break;
            }
        }
    }

    return 0;
}

} // namespace cyber_arena
