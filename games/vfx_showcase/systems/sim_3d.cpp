// ============================================================================
// PyroForge VFX Showcase — System: sim_3d (Phase: simulation)
// ============================================================================

#include "../vfx_showcase_state.hpp"

namespace vfx_showcase {

namespace {

constexpr uint32_t kBlastCounts[kBlastEmitterCount] = {18u, 30u, 24u, 20u};

void destroy_all_emitters(GeaiHostContext* ctx, VfxShowcaseState* s) noexcept {
    if (ctx && GEAI_HOST_HAS(ctx, particle_3d_destroy_emitter) && ctx->particle_3d_destroy_emitter) {
        for (uint32_t i = 0u; i < kStationEmitterMax; ++i) {
            if (s->station_emitters[i] != 0u) {
                (void)ctx->particle_3d_destroy_emitter(ctx->render_user, s->station_emitters[i]);
                s->station_emitters[i] = 0u;
            }
        }
        for (uint32_t i = 0u; i < kBlastEmitterCount; ++i) {
            if (s->blast_emitters[i] != 0u) {
                (void)ctx->particle_3d_destroy_emitter(ctx->render_user, s->blast_emitters[i]);
                s->blast_emitters[i] = 0u;
            }
        }
    } else {
        std::memset(s->station_emitters, 0, sizeof(s->station_emitters));
        std::memset(s->blast_emitters, 0, sizeof(s->blast_emitters));
    }
    s->emitters_initialized = 0u;
    // Fast-forward clear any lingering live particles by stepping? No — leave host clean on toggle.
    if (ctx && GEAI_HOST_HAS(ctx, particle_3d_step) && ctx->particle_3d_step) {
        for (int k = 0; k < 25; ++k) {
            ctx->particle_3d_step(ctx->render_user, 0.1f);
        }
    }
}

void create_all_emitters(GeaiHostContext* ctx, VfxShowcaseState* s) noexcept {
    if (!ctx || !GEAI_HOST_HAS(ctx, particle_3d_create_emitter) || !ctx->particle_3d_create_emitter) {
        return;
    }
    destroy_all_emitters(ctx, s);
    for (uint32_t i = 0u; i < kStationEmitterMax; ++i) {
        uint32_t mesh_id = 0xFFFFFFFFu;
        const GeaiParticleEmitter3DDesc desc = make_station_emitter(i, mesh_id);
        s->station_emitters[i] = ctx->particle_3d_create_emitter(ctx->render_user, &desc);
    }
    for (uint32_t i = 0u; i < kBlastEmitterCount; ++i) {
        uint32_t mesh_id = 0xFFFFFFFFu;
        const GeaiParticleEmitter3DDesc desc = make_blast_emitter(i, mesh_id);
        s->blast_emitters[i] = ctx->particle_3d_create_emitter(ctx->render_user, &desc);
    }
    s->emitters_initialized = 1u;
}

void trigger_explosion(GeaiHostContext* ctx, VfxShowcaseState* s, float x, float y, float z) noexcept {
    s->blast_x = x;
    s->blast_y = y;
    s->blast_z = z;
    s->blast_light_timer = 0.55f;
    ++s->blast_count;

    play_sfx(ctx, GEAI_SFX_HIT, x, z, 0.85f, 0.78f);

    if (s->vfx_enabled == 0u || !ctx) {
        return;
    }
    if (GEAI_HOST_HAS(ctx, particle_3d_update_emitter) && ctx->particle_3d_update_emitter &&
        GEAI_HOST_HAS(ctx, particle_3d_burst) && ctx->particle_3d_burst) {
        for (uint32_t i = 0u; i < kBlastEmitterCount; ++i) {
            const uint32_t eid = s->blast_emitters[i];
            if (eid == 0u) continue;
            (void)ctx->particle_3d_update_emitter(ctx->render_user, eid, x, y, z, 0.0f, 1.0f, 0.0f, 0.0f);
            (void)ctx->particle_3d_burst(ctx->render_user, eid, kBlastCounts[i]);
        }
    }
}

void fire_bolt(GeaiHostContext* ctx, VfxShowcaseState* s) noexcept {
    // Aim toward nearest alive drone
    int best = -1;
    float best_d2 = 1e9f;
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        if (!s->drones[i].alive) continue;
        const float dx = s->drones[i].x - s->px;
        const float dz = s->drones[i].z - s->pz;
        const float d2 = dx * dx + dz * dz;
        if (d2 < best_d2) {
            best_d2 = d2;
            best = static_cast<int>(i);
        }
    }

    float dx = std::sin(s->yaw);
    float dy = 0.0f;
    float dz = std::cos(s->yaw);
    if (best >= 0) {
        const Drone& d = s->drones[best];
        dx = d.x - s->px;
        dy = d.y - 1.15f;
        dz = d.z - s->pz;
        const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (len > 1e-4f) {
            dx /= len;
            dy /= len;
            dz /= len;
            s->yaw = std::atan2(dx, dz);
        }
    }

    for (uint32_t i = 0u; i < kMaxBolts; ++i) {
        if (s->bolts[i].active) continue;
        Bolt& b = s->bolts[i];
        b.active = 1u;
        b.x = s->px + dx * 0.75f;
        b.y = 1.15f;
        b.z = s->pz + dz * 0.75f;
        b.vx = dx * 18.0f;
        b.vy = dy * 18.0f;
        b.vz = dz * 18.0f;
        b.life = 1.4f;
        s->fire_cooldown = 0.28f;
        play_sfx(ctx, GEAI_SFX_SHOOT, b.x, b.z, 0.55f, 1.1f);
        break;
    }
}

} // namespace

int vs_tick_sim_3d(GeaiHostContext* ctx) {
    VfxShowcaseState* s = ensure_state(ctx);
    if (!s) return -1;

    const float dt = safe_dt(ctx);
    ++s->tick;

    if (s->fire_cooldown > 0.0f) s->fire_cooldown = clampf(s->fire_cooldown - dt, 0.0f, 5.0f);
    if (s->blast_light_timer > 0.0f) s->blast_light_timer = clampf(s->blast_light_timer - dt, 0.0f, 2.0f);

    // Keyboard edge checks (Win32 VK codes: 'V'=0x56, 'E'=0x45, Space=0x20)
    const uint8_t v_down = (ctx->input_state) ? ctx->input_state->keys[0x56] : 0u;
    const uint8_t e_down = (ctx->input_state) ? ctx->input_state->keys[0x45] : 0u;
    const bool v_edge = (v_down != 0u) && (s->prev_v_down == 0u);
    const bool e_edge = (e_down != 0u) && (s->prev_e_down == 0u);
    s->prev_v_down = v_down;
    s->prev_e_down = e_down;

    if (v_edge) {
        s->user_toggled_vfx = 1u;
        s->vfx_enabled = s->vfx_enabled ? 0u : 1u;
    } else if (s->user_toggled_vfx == 0u && s->tick == kAutoToggleOnTick) {
        // Automatic deterministic BEFORE -> AFTER reveal at tick 80
        s->vfx_enabled = 1u;
    }

    // Apply emitter lifecycle transition cleanly whenever toggle state changes
    if (s->vfx_enabled != s->vfx_applied) {
        if (s->vfx_enabled != 0u) {
            create_all_emitters(ctx, s);
            // Pre-warm stations slightly? No, let particles bloom in naturally!
            trigger_explosion(ctx, s, 0.0f, 1.35f, 0.0f);
        } else {
            destroy_all_emitters(ctx, s);
        }
        s->vfx_applied = s->vfx_enabled;
    }

    // Player movement
    float mx = 0.0f, mz = 0.0f;
    if ((ctx->buttons & GEAI_BTN_LEFT)  != 0u) mx -= 1.0f;
    if ((ctx->buttons & GEAI_BTN_RIGHT) != 0u) mx += 1.0f;
    if ((ctx->buttons & GEAI_BTN_UP)    != 0u) mz -= 1.0f;
    if ((ctx->buttons & GEAI_BTN_DOWN)  != 0u) mz += 1.0f;
    const float mlen = std::sqrt(mx * mx + mz * mz);
    if (mlen > 1e-4f) {
        mx /= mlen;
        mz /= mlen;
        s->px = clampf(s->px + mx * 6.5f * dt, -kArenaPlayLimit, kArenaPlayLimit);
        s->pz = clampf(s->pz + mz * 6.5f * dt, -kArenaPlayLimit, kArenaPlayLimit);
        s->yaw = std::atan2(mx, mz);
        s->bob_phase += dt * 10.0f;
    }

    // Manual fire / blast or deterministic showcase cadence
    const bool manual_fire = ((ctx->buttons & GEAI_BTN_ACTION) != 0u) ||
                             ((ctx->mouse_buttons & GEAI_MOUSE_LMB) != 0u);
    const bool manual_blast = e_edge || ((ctx->mouse_buttons & GEAI_MOUSE_RMB) != 0u);

    if (manual_fire && s->fire_cooldown <= 0.0f) {
        fire_bolt(ctx, s);
    } else if (s->tick == 25u || s->tick == 112u || s->tick == 165u || s->tick == 210u) {
        fire_bolt(ctx, s);
    }

    if (manual_blast) {
        trigger_explosion(ctx, s, 0.0f, 1.35f, 0.0f);
    } else if (s->tick == 135u || s->tick == 190u) {
        const float bx = (s->tick == 135u) ? -1.4f : 1.3f;
        const float bz = (s->tick == 135u) ? 0.5f : -0.6f;
        trigger_explosion(ctx, s, bx, 1.35f, bz);
    }

    // Update orbiting drones
    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        Drone& d = s->drones[i];
        if (!d.alive) {
            d.respawn_timer -= dt;
            if (d.respawn_timer <= 0.0f) {
                d.alive = 1u;
                d.flash_timer = 0.0f;
            }
            continue;
        }
        d.angle += d.speed * dt;
        d.x = std::cos(d.angle) * d.radius;
        d.y = d.height + std::sin(d.angle * 2.0f) * 0.22f;
        d.z = std::sin(d.angle) * d.radius;
        if (d.flash_timer > 0.0f) d.flash_timer = clampf(d.flash_timer - dt * 4.0f, 0.0f, 1.0f);
    }

    // Update plasma bolts & check drone impacts
    for (uint32_t i = 0u; i < kMaxBolts; ++i) {
        Bolt& b = s->bolts[i];
        if (!b.active) continue;
        b.life -= dt;
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.z += b.vz * dt;
        if (b.life <= 0.0f || std::fabs(b.x) > kArenaHalfSize || std::fabs(b.z) > kArenaHalfSize) {
            b.active = 0u;
            continue;
        }
        for (uint32_t di = 0u; di < kMaxDrones; ++di) {
            Drone& d = s->drones[di];
            if (!d.alive) continue;
            const float dx = b.x - d.x;
            const float dy = b.y - d.y;
            const float dz = b.z - d.z;
            if (dx * dx + dy * dy + dz * dz < 1.05f * 1.05f) {
                b.active = 0u;
                d.alive = 0u;
                d.respawn_timer = 1.15f;
                s->score += 100u;
                trigger_explosion(ctx, s, d.x, d.y, d.z);
                break;
            }
        }
    }

    // Advance persistent 3D particle simulation when VFX are active
    if (s->vfx_enabled != 0u && GEAI_HOST_HAS(ctx, particle_3d_step) && ctx->particle_3d_step) {
        ctx->particle_3d_step(ctx->render_user, dt);
    }

    return 0;
}

} // namespace vfx_showcase
