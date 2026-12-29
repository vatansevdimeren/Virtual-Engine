// ============================================================================
// Apex Horizon 3D — System: vehicle_sim (Phase: simulation)
// ============================================================================
// Owns: games/apex_horizon/systems/vehicle_sim.cpp
// Reads: transform, velocity, collider, particles
// Writes: transform, velocity, particles, audio
// After: (none)
// ============================================================================

#include "../apex_horizon_state.hpp"

namespace apex_horizon {

int ah_tick_vehicle_sim(GeaiHostContext* ctx) {
    ApexHorizonState* s = ensure_state(ctx);
    if (!s) return -1;

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.1f) ? ctx->dt : (1.0f / 60.0f);
    s->elapsed_sec += dt;
    ++s->tick_count;

    // Build an obstacle-aware canyon NavMesh grid on tick 1 or after a snapshot restore
    // leaves the host NavMesh empty (ABI v4.9).
    if (ctx->nav_3d_clear && ctx->nav_3d_add_poly) {
        constexpr int kNavGrid = 8;
        constexpr float kHalf = 36.0f;
        constexpr float kCell = (kHalf * 2.0f) / static_cast<float>(kNavGrid);
        constexpr float kOasisX = 0.0f;
        constexpr float kOasisZ = -1.5f;
        constexpr float kOasisBlockR = 7.0f;

        auto cell_is_blocked = [&](int gx, int gz) noexcept -> bool {
            const float cx = -kHalf + (static_cast<float>(gx) + 0.5f) * kCell;
            const float cz = -kHalf + (static_cast<float>(gz) + 0.5f) * kCell;
            const float odx = cx - kOasisX;
            const float odz = cz - kOasisZ;
            if (odx * odx + odz * odz < kOasisBlockR * kOasisBlockR) {
                return true;
            }
            for (uint32_t i = 0u; i < kBoulderCount; ++i) {
                const float br = s->boulders[i].radius + 2.2f;
                const float bdx = cx - s->boulders[i].x;
                const float bdz = cz - s->boulders[i].z;
                if (bdx * bdx + bdz * bdz < br * br) {
                    return true;
                }
            }
            return false;
        };

        bool need_nav_rebuild = (s->tick_count == 1u);
        if (!need_nav_rebuild && ctx->nav_3d_find_path) {
            float probe_pts[6]{};
            for (int gz = 0; gz < kNavGrid && !need_nav_rebuild; ++gz) {
                for (int gx = 0; gx < kNavGrid; ++gx) {
                    if (!cell_is_blocked(gx, gz)) {
                        const float px = -kHalf + (static_cast<float>(gx) + 0.5f) * kCell;
                        const float pz = -kHalf + (static_cast<float>(gz) + 0.5f) * kCell;
                        if (ctx->nav_3d_find_path(ctx->render_user, px, 0.0f, pz, px, 0.0f, pz, probe_pts, 2u) == 0u) {
                            need_nav_rebuild = true;
                        }
                        gz = kNavGrid;
                        break;
                    }
                }
            }
        }
        if (need_nav_rebuild) {
            ctx->nav_3d_clear(ctx->render_user);
            for (int gz = 0; gz < kNavGrid; ++gz) {
                for (int gx = 0; gx < kNavGrid; ++gx) {
                    if (cell_is_blocked(gx, gz)) continue;
                    const float x0 = -kHalf + static_cast<float>(gx) * kCell;
                    const float z0 = -kHalf + static_cast<float>(gz) * kCell;
                    const float x1 = x0 + kCell;
                    const float z1 = z0 + kCell;
                    const float quad[12] = {
                        x0, 0.0f, z0,
                        x1, 0.0f, z0,
                        x1, 0.0f, z1,
                        x0, 0.0f, z1,
                    };
                    (void)ctx->nav_3d_add_poly(ctx->render_user, quad, 4u);
                }
            }
        }
    }

    if (s->beacon_flash > 0.0f) {
        s->beacon_flash = (s->beacon_flash > dt) ? (s->beacon_flash - dt) : 0.0f;
    }

    // ------------------------------------------------------------------------
    // 1. Controls (Manual Input vs. Showcase Auto-Drive)
    // ------------------------------------------------------------------------
    const uint32_t btn  = ctx->buttons;
    const uint32_t prev = ctx->prev_buttons;

    const bool move_left  = (btn & GEAI_BTN_LEFT)  != 0u;
    const bool move_right = (btn & GEAI_BTN_RIGHT) != 0u;
    const bool move_up    = (btn & GEAI_BTN_UP)    != 0u;
    const bool move_down  = (btn & GEAI_BTN_DOWN)  != 0u;
    const bool boost_key  = (btn & (GEAI_BTN_DASH | GEAI_BTN_ACTION | GEAI_BTN_JUMP)) != 0u;
    const bool boost_edge = boost_key && ((prev & (GEAI_BTN_DASH | GEAI_BTN_ACTION | GEAI_BTN_JUMP)) == 0u);

    const bool any_manual = move_left || move_right || move_up || move_down || boost_key;

    float throttle = 0.0f;
    float steer = 0.0f;
    bool want_nitro = false;

    if (any_manual) {
        s->manual_override = 1u;
        if (move_up)    throttle += 1.0f;
        if (move_down)  throttle -= 0.75f;
        if (move_left)  steer -= 1.0f;
        if (move_right) steer += 1.0f;
        want_nitro = boost_key;
    } else {
        // Auto-drive toward the nearest uncollected beacon along the valley loop
        uint32_t best_idx = 0u;
        float best_dist_sq = 1e12f;
        bool found = false;
        for (uint32_t i = 0u; i < kBeaconCount; ++i) {
            if (s->beacons[i].collected) continue;
            const float dx = s->beacons[i].x - s->rover_x;
            const float dz = s->beacons[i].z - s->rover_z;
            const float d2 = dx * dx + dz * dz;
            if (d2 < best_dist_sq) {
                best_dist_sq = d2;
                best_idx = i;
                found = true;
            }
        }
        if (found) {
            s->target_beacon_idx = best_idx;
            float goal_x = s->beacons[best_idx].x;
            float goal_z = s->beacons[best_idx].z;
            // Query deterministic 3D waypoint path toward the active target beacon (ABI v4.9).
            if (ctx->nav_3d_find_path) {
                float nav_pts[8 * 3]{};
                const uint32_t n_pts = ctx->nav_3d_find_path(
                    ctx->render_user,
                    s->rover_x, 0.0f, s->rover_z,
                    goal_x, 0.0f, goal_z,
                    nav_pts, 8u);
                if (n_pts >= 2u) {
                    goal_x = nav_pts[3];
                    goal_z = nav_pts[5];
                }
            }
            const float dx = goal_x - s->rover_x;
            const float dz = goal_z - s->rover_z;
            const float desired_yaw = std::atan2(dx, dz);
            const float err = wrap_angle(desired_yaw - s->rover_yaw);
            steer = clampf(err * 1.45f, -1.0f, 1.0f);
            throttle = (std::fabs(err) > 1.25f) ? 0.55f : 0.88f;
        } else {
            throttle = 0.72f;
            steer = 0.35f;
        }

        // Periodic showcase nitro pulse for dynamic cyan trail & dust
        const uint32_t cycle = s->tick_count % 150u;
        if (cycle >= 65u && cycle < 98u && s->nitro > 0.25f) {
            want_nitro = true;
        }
    }

    // ------------------------------------------------------------------------
    // 2. Nitro Boost & Audio
    // ------------------------------------------------------------------------
    const bool prev_nitro = (s->nitro_active > 0.5f);
    if (want_nitro && s->nitro > 0.08f) {
        s->nitro_active = 1.0f;
        s->nitro = clampf(s->nitro - dt * 0.42f, 0.0f, 1.0f);
        if (!prev_nitro || boost_edge) {
            play_sfx_3d(ctx, GEAI_SFX_DASH, s->rover_x, s->rover_z, 0.48f, 1.15f);
        }
    } else {
        s->nitro_active = 0.0f;
        s->nitro = clampf(s->nitro + dt * 0.28f, 0.0f, 1.0f);
    }

    // ------------------------------------------------------------------------
    // 3. Vehicle Kinematics & Steering
    // ------------------------------------------------------------------------
    const float max_spd = (s->nitro_active > 0.5f) ? kRoverBoostSpeed : kRoverMaxSpeed;
    const float accel = (s->nitro_active > 0.5f) ? (kRoverAccel * 1.85f) : kRoverAccel;

    s->rover_speed += throttle * accel * dt;
    s->rover_speed -= s->rover_speed * kRoverDrag * dt;
    s->rover_speed = clampf(s->rover_speed, -8.0f, max_spd);

    const float turn_scale = clampf(std::fabs(s->rover_speed) / 4.5f, 0.30f, 1.0f);
    const float dir_sign = (s->rover_speed >= -0.05f) ? 1.0f : -1.0f;
    s->rover_yaw = wrap_angle(s->rover_yaw + steer * kRoverTurnRate * turn_scale * dir_sign * dt);
    s->steer_angle = lerpf(s->steer_angle, steer * 0.48f, clampf(dt * 12.0f, 0.0f, 1.0f));

    const float fwd_x = std::sin(s->rover_yaw);
    const float fwd_z = std::cos(s->rover_yaw);
    s->rover_vx = fwd_x * s->rover_speed;
    s->rover_vz = fwd_z * s->rover_speed;

    s->rover_x += s->rover_vx * dt;
    s->rover_z += s->rover_vz * dt;

    // World rim containment
    const float r_dist = std::sqrt(s->rover_x * s->rover_x + s->rover_z * s->rover_z);
    if (r_dist > kWorldPlayLimit) {
        const float inv = kWorldPlayLimit / r_dist;
        s->rover_x *= inv;
        s->rover_z *= inv;
        s->rover_speed *= 0.85f;
    }

    // Soft elastic boulder collision resolution
    for (uint32_t i = 0u; i < kBoulderCount; ++i) {
        const Prop3D& b = s->boulders[i];
        const float min_d = kRoverRadius + b.radius;
        const float dx = s->rover_x - b.x;
        const float dz = s->rover_z - b.z;
        const float d2 = dx * dx + dz * dz;
        if (d2 < min_d * min_d && d2 > 1e-6f) {
            const float d = std::sqrt(d2);
            const float push = min_d - d;
            s->rover_x += (dx / d) * push;
            s->rover_z += (dz / d) * push;
            s->rover_speed *= 0.72f;
        }
    }

    // Terrain height & pitch/roll alignment
    s->rover_y = terrain_height(s->rover_x, s->rover_z);
    float nx = 0.0f;
    float ny = 1.0f;
    float nz = 0.0f;
    terrain_normal(s->rover_x, s->rover_z, nx, ny, nz);

    const float right_x = std::cos(s->rover_yaw);
    const float right_z = -std::sin(s->rover_yaw);
    const float slope_fwd   = nx * fwd_x + nz * fwd_z;
    const float slope_right = nx * right_x + nz * right_z;

    const float target_pitch = clampf(-std::asin(clampf(slope_fwd, -0.7f, 0.7f)), -0.45f, 0.45f);
    const float target_roll  = clampf(std::asin(clampf(slope_right, -0.7f, 0.7f)) - steer * 0.06f, -0.35f, 0.35f);
    const float align_lerp   = clampf(dt * 9.0f, 0.0f, 1.0f);
    s->rover_pitch = lerpf(s->rover_pitch, target_pitch, align_lerp);
    s->rover_roll  = lerpf(s->rover_roll, target_roll, align_lerp);

    // Wheel spin accumulation
    s->wheel_spin = std::fmod(s->wheel_spin + (s->rover_speed / kRoverWheelRadius) * dt, kTwoPi * 100.0f);

    // ------------------------------------------------------------------------
    // 4. Beacon Collection
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kBeaconCount; ++i) {
        Beacon3D& b = s->beacons[i];
        if (b.collected) continue;
        const float dx = s->rover_x - b.x;
        const float dz = s->rover_z - b.z;
        if (dx * dx + dz * dz <= kBeaconPickupDist * kBeaconPickupDist) {
            b.collected = 1u;
            ++s->beacons_collected;
            s->total_score += 250u;
            s->nitro = clampf(s->nitro + 0.35f, 0.0f, 1.0f);
            s->beacon_flash = 0.55f;
            play_sfx_3d(ctx, GEAI_SFX_PICKUP, b.x, b.z, 0.72f, 1.0f + static_cast<float>(s->beacons_collected) * 0.04f);

            // Golden celebration spark burst
            for (uint32_t k = 0u; k < 6u; ++k) {
                const float ang = rand_range(*s, 0.0f, kTwoPi);
                const float spd = rand_range(*s, 2.0f, 5.5f);
                spawn_particle(*s,
                               b.x, b.y, b.z,
                               std::cos(ang) * spd, rand_range(*s, 2.8f, 6.0f), std::sin(ang) * spd,
                               1.0f, 0.82f, 0.25f,
                               rand_range(*s, 0.30f, 0.55f),
                               rand_range(*s, 0.38f, 0.75f),
                               1u);
            }

            if (s->beacons_collected >= kBeaconCount) {
                ++s->lap_count;
                s->total_score += 1000u;
                populate_beacons(s);
                play_sfx_3d(ctx, GEAI_SFX_LEVEL_UP, s->rover_x, s->rover_z, 0.85f, 1.0f);
            }
            break;
        }
    }

    // ------------------------------------------------------------------------
    // 5. Dust & Cyan Nitro Billboard Particles
    // ------------------------------------------------------------------------
    s->dust_timer += dt;
    const float abs_spd = std::fabs(s->rover_speed);
    if (abs_spd > 2.0f && s->dust_timer >= 0.055f) {
        s->dust_timer = 0.0f;
        const float side = (s->tick_count & 1u) ? 0.78f : -0.78f;
        const float px = s->rover_x - fwd_x * 1.45f + right_x * side;
        const float pz = s->rover_z - fwd_z * 1.45f + right_z * side;
        const float py = s->rover_y + 0.24f;

        spawn_particle(*s,
                       px, py, pz,
                       -fwd_x * rand_range(*s, 0.8f, 2.0f) + rand_range(*s, -0.7f, 0.7f),
                       rand_range(*s, 0.9f, 2.1f),
                       -fwd_z * rand_range(*s, 0.8f, 2.0f) + rand_range(*s, -0.7f, 0.7f),
                       0.86f, 0.68f, 0.44f,
                       rand_range(*s, 0.42f, 0.78f),
                       rand_range(*s, 0.45f, 0.85f),
                       0u);

        if (s->nitro_active > 0.5f) {
            spawn_particle(*s,
                           s->rover_x - fwd_x * 1.75f,
                           s->rover_y + 0.72f,
                           s->rover_z - fwd_z * 1.75f,
                           -fwd_x * rand_range(*s, 3.5f, 7.0f) + rand_range(*s, -0.9f, 0.9f),
                           rand_range(*s, 0.2f, 1.4f),
                           -fwd_z * rand_range(*s, 3.5f, 7.0f) + rand_range(*s, -0.9f, 0.9f),
                           0.15f, 0.92f, 1.0f,
                           rand_range(*s, 0.28f, 0.52f),
                           rand_range(*s, 0.22f, 0.42f),
                           1u);
        }
    }

    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        Particle3D& p = s->particles[i];
        if (!p.active) continue;
        p.life -= dt;
        if (p.life <= 0.0f) {
            p.active = 0u;
            continue;
        }
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        if (p.additive) {
            p.vy -= 4.2f * dt;
        } else {
            p.vx *= 0.95f;
            p.vz *= 0.95f;
            p.vy += 0.6f * dt;
            p.size += dt * 0.45f;
        }
    }

    // ------------------------------------------------------------------------
    // 6. Smooth Follow Camera Kinematics
    // ------------------------------------------------------------------------
    const float cam_dist = (s->nitro_active > 0.5f) ? 10.6f : 9.4f;
    const float desired_cx = s->rover_x - fwd_x * cam_dist;
    const float desired_cz = s->rover_z - fwd_z * cam_dist;
    const float ground_at_cam = terrain_height(desired_cx, desired_cz);
    const float desired_cy = ((s->rover_y + 4.4f) > (ground_at_cam + 2.6f))
                                 ? (s->rover_y + 4.4f)
                                 : (ground_at_cam + 2.6f);

    const float cam_smooth = clampf(dt * 6.5f, 0.0f, 1.0f);
    s->cam_x = lerpf(s->cam_x, desired_cx, cam_smooth);
    s->cam_y = lerpf(s->cam_y, desired_cy, cam_smooth);
    s->cam_z = lerpf(s->cam_z, desired_cz, cam_smooth);

    const float target_tx = s->rover_x + fwd_x * 4.2f;
    const float target_ty = s->rover_y + 1.05f;
    const float target_tz = s->rover_z + fwd_z * 4.2f;
    s->cam_tx = lerpf(s->cam_tx, target_tx, clampf(dt * 9.0f, 0.0f, 1.0f));
    s->cam_ty = lerpf(s->cam_ty, target_ty, clampf(dt * 9.0f, 0.0f, 1.0f));
    s->cam_tz = lerpf(s->cam_tz, target_tz, clampf(dt * 9.0f, 0.0f, 1.0f));

    return 0;
}

} // namespace apex_horizon
