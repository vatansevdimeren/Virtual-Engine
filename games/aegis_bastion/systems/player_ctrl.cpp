#include "../aegis_bastion_state.hpp"

#include <cmath>

namespace aegis_bastion {

static void detonate_at(GeaiHostContext* ctx, AegisState& st, float ex, float ey, float ez,
                        float radius, float max_dmg, int depth = 0) noexcept {
    if (depth > 3) return;
    spawn_decal(st, ex, 0.02f, ez, 3.6f, 0u);
    for (uint32_t k = 0u; k < 14u; ++k) {
        const float a = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        const float spd = rand_range(st.rng_state, 2.5f, 8.5f);
        spawn_particle(st, ex, ey + 0.3f, ez,
                       std::cos(a) * spd, rand_range(st.rng_state, 2.5f, 7.5f), std::sin(a) * spd,
                       rand_range(st.rng_state, 0.45f, 1.15f),
                       1.0f, rand_range(st.rng_state, 0.35f, 0.75f), 0.12f,
                       rand_range(st.rng_state, 0.35f, 0.85f), 1u);
    }

    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        Enemy& e = st.enemies[i];
        if (!e.active) continue;
        const float dx = e.x - ex;
        const float dy = e.y - ey;
        const float dz = e.z - ez;
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dist < radius) {
            const float falloff = 1.0f - (dist / radius);
            e.hp -= max_dmg * (0.35f + 0.65f * falloff);
            e.hit_flash = 1.0f;
            if (e.hp <= 0.0f) {
                e.active = 0u;
                st.kills++;
                st.combo = (st.combo_timer > 0.0f) ? (st.combo + 1u) : 1u;
                st.combo_timer = 4.0f;
                st.score += (100u + static_cast<uint32_t>(e.archetype) * 75u) * st.combo;
                if (GEAI_HOST_HAS(ctx, publish_event) && ctx->publish_event != nullptr) {
                    GeaiEvent ev{};
                    ev.type_id = kEvtEnemyKilled;
                    ev.sender_id = i + 100u;
                    ev.a = e.x; ev.b = e.y; ev.c = e.z;
                    ctx->publish_event(ctx->event_user, &ev);
                    st.events_published_total++;
                }
            }
        }
    }

    // Radial damage, physics impulses & chain-detonation on crates/barrels
    uint32_t chain_indices[kMaxProps]{};
    uint32_t chain_count = 0u;
    const bool has_imp = GEAI_HOST_HAS(ctx, physics_3d_apply_impulse_at_point) &&
                         ctx->physics_3d_apply_impulse_at_point != nullptr;
    const bool has_rm = GEAI_HOST_HAS(ctx, physics_3d_remove_body) &&
                        ctx->physics_3d_remove_body != nullptr;
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        DynamicProp& pr = st.props[i];
        if (!pr.active) continue;
        const float dx = pr.x - ex;
        const float dy = pr.y - ey;
        const float dz = pr.z - ez;
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dist >= radius) continue;
        const float falloff = 1.0f - (dist / radius);
        if (has_imp && pr.phys_body_id != kInvalidBodyId && dist > 1e-4f) {
            const float imp = 85.0f * falloff;
            ctx->physics_3d_apply_impulse_at_point(
                ctx->render_user, pr.phys_body_id,
                (dx / dist) * imp, (dy / dist + 0.6f) * imp, (dz / dist) * imp,
                pr.x, pr.y - pr.half_ext * 0.25f, pr.z);
        }
        pr.hp -= max_dmg * (0.35f + 0.65f * falloff);
        pr.flash = 1.0f;
        if (pr.hp <= 0.0f) {
            pr.active = 0u;
            if (pr.phys_body_id != kInvalidBodyId && has_rm) {
                ctx->physics_3d_remove_body(ctx->render_user, pr.phys_body_id);
            }
            pr.phys_body_id = kInvalidBodyId;
            if (pr.kind == 1u && chain_count < kMaxProps) {
                chain_indices[chain_count++] = i;
            } else {
                st.score += 25u;
            }
        }
    }

    st.camera_shake = std::max(st.camera_shake, 0.45f);
    if (GEAI_HOST_HAS(ctx, publish_event) && ctx->publish_event != nullptr) {
        GeaiEvent ev{};
        ev.type_id = kEvtExplosion;
        ev.sender_id = 1u;
        ev.a = ex; ev.b = ey; ev.c = ez; ev.d = radius;
        ctx->publish_event(ctx->event_user, &ev);
        st.events_published_total++;
    }
    if (ctx->emit_sfx_spatial != nullptr) {
        ctx->emit_sfx_spatial(ctx->render_user, GEAI_SFX_EXPLOSION, ex * 10.0f, ez * 10.0f, 0.65f, 0.92f);
    }

    for (uint32_t k = 0u; k < chain_count; ++k) {
        const DynamicProp& bp = st.props[chain_indices[k]];
        detonate_at(ctx, st, bp.x, bp.y, bp.z, 7.5f, 110.0f, depth + 1);
    }
}

static void fire_player_weapon(GeaiHostContext* ctx, AegisState& st) noexcept {
    const float fx = std::sin(st.pyaw) * std::cos(st.ppitch);
    const float fy = std::sin(st.ppitch);
    const float fz = std::cos(st.pyaw) * std::cos(st.ppitch);
    const float ox = st.px;
    const float oy = st.py + 0.55f;
    const float oz = st.pz;

    float best_t = 48.0f;
    int hit_enemy = -1;
    int hit_prop = -1;

    // 1. Check 3D raycast against static physics world
    if (GEAI_HOST_HAS(ctx, physics_3d_raycast) && ctx->physics_3d_raycast != nullptr) {
        GeaiRaycastHit3D hit{};
        if (ctx->physics_3d_raycast(ctx->render_user, ox, oy, oz, fx, fy, fz, best_t, kLayerWorld, &hit) && hit.hit) {
            best_t = hit.t;
        }
    }

    // 2. Ray-sphere check against enemies
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        const Enemy& e = st.enemies[i];
        if (!e.active) continue;
        const float ex = e.x - ox;
        const float ey = e.y - oy;
        const float ez = e.z - oz;
        const float proj = ex * fx + ey * fy + ez * fz;
        if (proj <= 0.0f || proj >= best_t) continue;
        const float px = ex - fx * proj;
        const float py = ey - fy * proj;
        const float pz = ez - fz * proj;
        const float r = e.radius + 0.45f;
        if (px * px + py * py + pz * pz <= r * r) {
            best_t = proj;
            hit_enemy = static_cast<int>(i);
            hit_prop = -1;
        }
    }

    // 3. Ray-sphere check against volatile barrels / crates
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        const DynamicProp& pr = st.props[i];
        if (!pr.active) continue;
        const float ex = pr.x - ox;
        const float ey = pr.y - oy;
        const float ez = pr.z - oz;
        const float proj = ex * fx + ey * fy + ez * fz;
        if (proj <= 0.0f || proj >= best_t) continue;
        const float px = ex - fx * proj;
        const float py = ey - fy * proj;
        const float pz = ez - fz * proj;
        const float r = pr.half_ext + 0.25f;
        if (px * px + py * py + pz * pz <= r * r) {
            best_t = proj;
            hit_prop = static_cast<int>(i);
            hit_enemy = -1;
        }
    }

    const float hx = ox + fx * best_t;
    const float hy = oy + fy * best_t;
    const float hz = oz + fz * best_t;
    st.last_hit_dist = best_t;
    spawn_tracer(st, ox + fx * 0.9f, oy - 0.15f, oz + fz * 0.9f, hx, hy, hz, 0u);

    if (hit_enemy >= 0) {
        Enemy& e = st.enemies[hit_enemy];
        e.hp -= 28.0f;
        e.hit_flash = 1.0f;
        if (ctx->publish_event != nullptr) {
            GeaiEvent ev{};
            ev.type_id = kEvtEnemyHit;
            ev.sender_id = static_cast<uint32_t>(hit_enemy) + 100u;
            ev.a = hx; ev.b = hy; ev.c = hz;
            ctx->publish_event(ctx->event_user, &ev);
            st.events_published_total++;
        }
        if (e.hp <= 0.0f) {
            e.active = 0u;
            st.kills++;
            st.combo = (st.combo_timer > 0.0f) ? (st.combo + 1u) : 1u;
            st.combo_timer = 4.0f;
            st.score += (100u + static_cast<uint32_t>(e.archetype) * 75u) * st.combo;
            spawn_decal(st, e.x, 0.02f, e.z, 2.2f, 1u);
            if (ctx->publish_event != nullptr) {
                GeaiEvent ev{};
                ev.type_id = kEvtEnemyKilled;
                ev.sender_id = static_cast<uint32_t>(hit_enemy) + 100u;
                ev.a = e.x; ev.b = e.y; ev.c = e.z;
                ctx->publish_event(ctx->event_user, &ev);
                st.events_published_total++;
            }
        }
    } else if (hit_prop >= 0) {
        DynamicProp& pr = st.props[hit_prop];
        pr.hp -= 20.0f;
        pr.flash = 1.0f;
        if (pr.hp <= 0.0f) {
            pr.active = 0u;
            if (pr.phys_body_id != kInvalidBodyId &&
                GEAI_HOST_HAS(ctx, physics_3d_remove_body) && ctx->physics_3d_remove_body != nullptr) {
                ctx->physics_3d_remove_body(ctx->render_user, pr.phys_body_id);
            }
            pr.phys_body_id = kInvalidBodyId;
            if (pr.kind == 1u) {
                detonate_at(ctx, st, pr.x, pr.y, pr.z, 7.5f, 110.0f);
            } else {
                st.score += 25u;
            }
        }
    }

    if (ctx->publish_event != nullptr) {
        GeaiEvent ev{};
        ev.type_id = kEvtShotFired;
        ev.sender_id = 1u;
        ev.a = hx; ev.b = hy; ev.c = hz;
        ctx->publish_event(ctx->event_user, &ev);
        st.events_published_total++;
    }
    if (ctx->emit_sfx != nullptr) {
        ctx->emit_sfx(ctx->render_user, GEAI_SFX_SHOOT, 0.35f, 1.15f);
    }
}

int ab_tick_player_ctrl(GeaiHostContext* ctx) {
    AegisState* st = get_state(ctx);
    if (st == nullptr) return 1;

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.1f) ? ctx->dt : (1.0f / 60.0f);

    // Consume events (demonstrates subscriber side of ABI v5.0 Event Bus)
    if (GEAI_HOST_HAS(ctx, poll_events) && ctx->poll_events != nullptr) {
        const GeaiEvent* events = nullptr;
        const uint32_t ev_count = ctx->poll_events(ctx->event_user, &events);
        st->events_consumed_total += ev_count;
    }

    if (st->combo_timer > 0.0f) {
        st->combo_timer = std::max(0.0f, st->combo_timer - dt);
        if (st->combo_timer <= 0.0f) st->combo = 0u;
    }
    if (st->damage_flash > 0.0f) st->damage_flash = std::max(0.0f, st->damage_flash - dt * 2.5f);
    if (st->camera_shake > 0.0f) st->camera_shake = std::max(0.0f, st->camera_shake - dt * 2.2f);
    if (st->fire_cd > 0.0f) st->fire_cd = std::max(0.0f, st->fire_cd - dt);
    if (st->dash_cd > 0.0f) st->dash_cd = std::max(0.0f, st->dash_cd - dt);
    if (st->grenade_cd > 0.0f) st->grenade_cd = std::max(0.0f, st->grenade_cd - dt);

    // Weapon cooling & shield regeneration
    st->weapon_heat = std::max(0.0f, st->weapon_heat - dt * (st->overheated ? 0.42f : 0.28f));
    if (st->overheated && st->weapon_heat <= 0.15f) st->overheated = 0u;
    if (st->shield_regen_delay > 0.0f) {
        st->shield_regen_delay = std::max(0.0f, st->shield_regen_delay - dt);
    } else {
        st->player_shield = std::min(st->player_max_shield, st->player_shield + dt * 14.0f);
    }

    // Check for manual keyboard/mouse input
    const bool has_btn_input = (ctx->buttons != 0u) || (ctx->mouse_buttons != 0u);
    bool key_c_pressed = false;
    bool key_q_pressed = false;
    if (GEAI_HOST_HAS(ctx, input_state) && ctx->input_state != nullptr) {
        if (std::fabs(ctx->input_state->mouse_dx) > 0.01f || std::fabs(ctx->input_state->mouse_dy) > 0.01f) {
            st->manual_control = 1u;
            st->pyaw = wrap_angle(st->pyaw + ctx->input_state->mouse_dx * 0.0045f);
            st->ppitch = clampf(st->ppitch - ctx->input_state->mouse_dy * 0.0035f, -0.65f, 0.55f);
        }
        key_c_pressed = (ctx->input_state->keys_pressed['C'] != 0u);
        key_q_pressed = (ctx->input_state->keys_pressed['Q'] != 0u);
    }
    if (has_btn_input) st->manual_control = 1u;
    if (key_c_pressed) st->third_person = st->third_person ? 0u : 1u;

    float move_f = 0.0f;
    float move_r = 0.0f;
    bool want_jump = false;
    bool want_dash = false;
    bool want_fire = false;
    bool want_grenade = key_q_pressed;

    if (st->manual_control) {
        if (ctx->buttons & GEAI_BTN_UP)    move_f += 1.0f;
        if (ctx->buttons & GEAI_BTN_DOWN)  move_f -= 1.0f;
        if (ctx->buttons & GEAI_BTN_RIGHT) move_r += 1.0f;
        if (ctx->buttons & GEAI_BTN_LEFT)  move_r -= 1.0f;
        want_jump = (ctx->buttons & GEAI_BTN_JUMP) != 0u;
        want_dash = (ctx->buttons & GEAI_BTN_DASH) != 0u;
        want_fire = ((ctx->buttons & GEAI_BTN_ACTION) != 0u) || ((ctx->mouse_buttons & GEAI_MOUSE_LMB) != 0u);
        if (ctx->mouse_buttons & GEAI_MOUSE_RMB) want_grenade = true;
    } else {
        // Deterministic tactical autopilot for lively headless QA & showcase
        const float orbit_a = st->time_sec * 0.42f;
        const float target_px = std::cos(orbit_a) * 11.5f;
        const float target_pz = std::sin(orbit_a) * 11.5f;
        const float mdx = target_px - st->px;
        const float mdz = target_pz - st->pz;
        const float mlen = std::sqrt(mdx * mdx + mdz * mdz);

        // Aim smoothly at nearest active enemy
        int nearest = -1;
        float best_d2 = 1e9f;
        for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
            if (!st->enemies[i].active) continue;
            const float dx = st->enemies[i].x - st->px;
            const float dz = st->enemies[i].z - st->pz;
            const float d2 = dx * dx + dz * dz;
            if (d2 < best_d2) {
                best_d2 = d2;
                nearest = static_cast<int>(i);
            }
        }
        if (nearest >= 0) {
            const Enemy& ne = st->enemies[nearest];
            const float aim_yaw = std::atan2(ne.x - st->px, ne.z - st->pz);
            const float aim_dy = (ne.y - (st->py + 0.5f));
            const float aim_dist = std::sqrt(std::max(best_d2, 0.1f));
            const float aim_pitch = clampf(std::atan2(aim_dy, aim_dist), -0.35f, 0.45f);
            st->pyaw = wrap_angle(st->pyaw + wrap_angle(aim_yaw - st->pyaw) * std::min(1.0f, dt * 6.5f));
            st->ppitch = st->ppitch + (aim_pitch - st->ppitch) * std::min(1.0f, dt * 6.5f);
            want_fire = true;
            if (st->grenade_cd <= 0.0f && st->tick_count > 45u && (st->tick_count % 140u == 0u)) {
                want_grenade = true;
            }
        }

        if (mlen > 0.25f) {
            const float fx = std::sin(st->pyaw);
            const float fz = std::cos(st->pyaw);
            const float rx = std::cos(st->pyaw);
            const float rz = -std::sin(st->pyaw);
            const float wx = mdx / mlen;
            const float wz = mdz / mlen;
            move_f = wx * fx + wz * fz;
            move_r = wx * rx + wz * rz;
        }
        if ((st->tick_count % 180u) == 90u && st->grounded) want_jump = true;
    }

    const float fx = std::sin(st->pyaw);
    const float fz = std::cos(st->pyaw);
    const float rx = std::cos(st->pyaw);
    const float rz = -std::sin(st->pyaw);
    float wish_x = fx * move_f + rx * move_r;
    float wish_z = fz * move_f + rz * move_r;
    const float wlen = std::sqrt(wish_x * wish_x + wish_z * wish_z);
    if (wlen > 1.0f) { wish_x /= wlen; wish_z /= wlen; }

    float speed = 9.5f;
    if (want_dash && st->dash_cd <= 0.0f) {
        speed = 24.0f;
        st->dash_cd = 1.6f;
    }
    st->pvx = wish_x * speed;
    st->pvz = wish_z * speed;
    if (want_jump && st->grounded) {
        st->pvy = 8.8f;
        st->grounded = 0u;
    }

    // Move player using ABI v4.11+ Capsule Character Controller
    if (GEAI_HOST_HAS(ctx, character_3d_move_and_slide) && ctx->character_3d_move_and_slide != nullptr) {
        GeaiCharMoveResult3D res{};
        if (ctx->character_3d_move_and_slide(
                ctx->render_user,
                st->px, st->py, st->pz,
                st->pvx, st->pvy, st->pvz,
                0.55f, 0.9f, dt, -22.0f, 0.85f, kLayerWorld, &res)) {
            st->px = res.x; st->py = res.y; st->pz = res.z;
            st->pvx = res.vx; st->pvy = res.vy; st->pvz = res.vz;
            st->grounded = res.grounded;
        }
    } else {
        st->px = clampf(st->px + st->pvx * dt, -(kArenaHalf - 1.5f), kArenaHalf - 1.5f);
        st->pz = clampf(st->pz + st->pvz * dt, -(kArenaHalf - 1.5f), kArenaHalf - 1.5f);
        st->py = 1.35f;
        st->grounded = 1u;
    }

    // Keep player safely on the citadel deck
    st->px = clampf(st->px, -(kArenaHalf - 1.5f), kArenaHalf - 1.5f);
    st->pz = clampf(st->pz, -(kArenaHalf - 1.5f), kArenaHalf - 1.5f);
    if (st->py < 0.9f) { st->py = 1.35f; st->pvy = 0.0f; st->grounded = 1u; }

    // Fire hitscan plasma rifle
    if (want_fire && st->fire_cd <= 0.0f && !st->overheated) {
        st->fire_cd = 0.14f;
        st->weapon_heat = std::min(1.0f, st->weapon_heat + 0.075f);
        if (st->weapon_heat >= 0.99f) st->overheated = 1u;
        fire_player_weapon(ctx, *st);
    }

    // Launch physics plasma grenade
    if (want_grenade && st->grenade_cd <= 0.0f) {
        st->grenade_cd = 3.0f;
        for (uint32_t i = 0u; i < kMaxGrenades; ++i) {
            Grenade& g = st->grenades[i];
            if (g.active) continue;
            g.active = 1u;
            g.fuse = 1.35f;
            g.x = st->px + fx * 1.1f;
            g.y = st->py + 0.6f;
            g.z = st->pz + fz * 1.1f;
            g.phys_body_id = kInvalidBodyId;
            if (GEAI_HOST_HAS(ctx, physics_3d_add_sphere) && ctx->physics_3d_add_sphere != nullptr) {
                g.phys_body_id = ctx->physics_3d_add_sphere(ctx->render_user, g.x, g.y, g.z, 0.28f, 2.0f, kLayerGrenade);
                if (g.phys_body_id != kInvalidBodyId &&
                    GEAI_HOST_HAS(ctx, physics_3d_set_body_vel) && ctx->physics_3d_set_body_vel != nullptr) {
                    ctx->physics_3d_set_body_vel(ctx->render_user, g.phys_body_id, fx * 15.0f, 6.5f, fz * 15.0f);
                }
            }
            break;
        }
    }

    // Update active grenades
    for (uint32_t i = 0u; i < kMaxGrenades; ++i) {
        Grenade& g = st->grenades[i];
        if (!g.active) continue;
        g.fuse -= dt;
        if (g.phys_body_id != kInvalidBodyId &&
            GEAI_HOST_HAS(ctx, physics_3d_get_body_pos) && ctx->physics_3d_get_body_pos != nullptr) {
            ctx->physics_3d_get_body_pos(ctx->render_user, g.phys_body_id, &g.x, &g.y, &g.z);
        }
        if (g.fuse <= 0.0f) {
            g.active = 0u;
            if (g.phys_body_id != kInvalidBodyId &&
                GEAI_HOST_HAS(ctx, physics_3d_remove_body) && ctx->physics_3d_remove_body != nullptr) {
                ctx->physics_3d_remove_body(ctx->render_user, g.phys_body_id);
                g.phys_body_id = kInvalidBodyId;
            }
            detonate_at(ctx, *st, g.x, std::max(g.y, 0.2f), g.z, 8.5f, 130.0f);
        }
    }

    return 0;
}

} // namespace aegis_bastion
