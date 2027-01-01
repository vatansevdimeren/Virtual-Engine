#include "../aegis_bastion_state.hpp"

#include <cmath>

namespace aegis_bastion {

static void build_arena_physics_and_nav(GeaiHostContext* ctx, AegisState& st) noexcept {
    // 1. Static 3D physics arena (platform, walls, ramps, central dais, pillars)
    if (GEAI_HOST_HAS(ctx, physics_3d_clear) && GEAI_HOST_HAS(ctx, physics_3d_add_box) &&
        ctx->physics_3d_clear != nullptr && ctx->physics_3d_add_box != nullptr) {
        ctx->physics_3d_clear(ctx->render_user);
        // Main citadel deck (top surface at y = 0, bottom at y = -2)
        ctx->physics_3d_add_box(ctx->render_user,
                                -kArenaHalf, -2.0f, -kArenaHalf,
                                 kArenaHalf,  0.0f,  kArenaHalf, kLayerWorld);
        // Low perimeter battlements (center y=0.9, half_ext y=0.9 -> [0.0, 1.8])
        ctx->physics_3d_add_box(ctx->render_user,
                                -(kArenaHalf + 0.8f), 0.0f, -kArenaHalf - 0.7f,
                                 (kArenaHalf + 0.8f), 1.8f, -kArenaHalf + 0.7f, kLayerWorld);
        ctx->physics_3d_add_box(ctx->render_user,
                                -(kArenaHalf + 0.8f), 0.0f,  kArenaHalf - 0.7f,
                                 (kArenaHalf + 0.8f), 1.8f,  kArenaHalf + 0.7f, kLayerWorld);
        ctx->physics_3d_add_box(ctx->render_user,
                                -kArenaHalf - 0.7f, 0.0f, -(kArenaHalf + 0.8f),
                                -kArenaHalf + 0.7f, 1.8f,  (kArenaHalf + 0.8f), kLayerWorld);
        ctx->physics_3d_add_box(ctx->render_user,
                                 kArenaHalf - 0.7f, 0.0f, -(kArenaHalf + 0.8f),
                                 kArenaHalf + 0.7f, 1.8f,  (kArenaHalf + 0.8f), kLayerWorld);
        // Central elevated bastion core dais (step-up friendly: y=[0.0, 0.7])
        ctx->physics_3d_add_box(ctx->render_user, -3.6f, 0.0f, -3.6f, 3.6f, 0.7f, 3.6f, kLayerWorld);
        // Eight architectural pillars (y=[0.0, p.height])
        for (uint32_t i = 0u; i < kArenaPillars; ++i) {
            const PillarDef& p = kPillars[i];
            ctx->physics_3d_add_box(ctx->render_user,
                                    p.x - p.half_w, 0.0f, p.z - p.half_w,
                                    p.x + p.half_w, p.height, p.z + p.half_w,
                                    kLayerWorld);
        }
    }

    // 2. Dynamic physics crates & volatile fuel barrels (preserve active props on hot-reload)
    const bool has_dyn = GEAI_HOST_HAS(ctx, physics_3d_add_dynamic_box) &&
                         ctx->physics_3d_add_dynamic_box != nullptr;
    if (st.wave_initialized == 0u) {
        for (uint32_t i = 0u; i < kMaxProps; ++i) {
            DynamicProp& pr = st.props[i];
            pr.active = 1u;
            pr.kind = (i % 3u == 0u) ? 1u : 0u;
            const float angle = (static_cast<float>(i) / static_cast<float>(kMaxProps)) * 2.0f * kPi;
            const float ring = (pr.kind == 1u) ? 8.2f : 6.4f;
            pr.x = std::cos(angle) * ring;
            pr.z = std::sin(angle) * ring;
            pr.half_ext = (pr.kind == 1u) ? 0.55f : 0.65f;
            pr.y = pr.half_ext + (has_dyn ? 0.2f : 0.0f);
            pr.hp = (pr.kind == 1u) ? 30.0f : 60.0f;
            pr.flash = 0.0f;
            pr.phys_body_id = has_dyn
                ? ctx->physics_3d_add_dynamic_box(
                      ctx->render_user, pr.x, pr.y, pr.z,
                      pr.half_ext, pr.half_ext, pr.half_ext,
                      (pr.kind == 1u) ? 18.0f : 35.0f,
                      kLayerProp)
                : kInvalidBodyId;
        }
    } else {
        for (uint32_t i = 0u; i < kMaxProps; ++i) {
            DynamicProp& pr = st.props[i];
            if (!pr.active) {
                pr.phys_body_id = kInvalidBodyId;
                continue;
            }
            pr.phys_body_id = has_dyn
                ? ctx->physics_3d_add_dynamic_box(
                      ctx->render_user, pr.x, pr.y, pr.z,
                      pr.half_ext, pr.half_ext, pr.half_ext,
                      (pr.kind == 1u) ? 18.0f : 35.0f,
                      kLayerProp)
                : kInvalidBodyId;
        }
    }

    // 3. Live 3D NavMesh convex grid covering the citadel deck (4x4 quads)
    if (GEAI_HOST_HAS(ctx, nav_3d_clear) && GEAI_HOST_HAS(ctx, nav_3d_add_poly) &&
        ctx->nav_3d_clear != nullptr && ctx->nav_3d_add_poly != nullptr) {
        ctx->nav_3d_clear(ctx->render_user);
        const float cell = 9.5f;
        for (int gz = -2; gz < 2; ++gz) {
            for (int gx = -2; gx < 2; ++gx) {
                const float x0 = static_cast<float>(gx) * cell;
                const float z0 = static_cast<float>(gz) * cell;
                const float x1 = x0 + cell;
                const float z1 = z0 + cell;
                const float quad[12] = {
                    x0, 0.0f, z0,
                    x1, 0.0f, z0,
                    x1, 0.0f, z1,
                    x0, 0.0f, z1
                };
                ctx->nav_3d_add_poly(ctx->render_user, quad, 4u);
            }
        }
    }

    // 4. Configure coastal open-air reverb
    if (GEAI_HOST_HAS(ctx, set_audio_reverb) && ctx->set_audio_reverb != nullptr) {
        ctx->set_audio_reverb(ctx->render_user, 0.58f, 0.42f, 0.18f);
    }

    st.world_built = 1u;
}

static void spawn_wave(GeaiHostContext* ctx, AegisState& st, uint32_t wave_num) noexcept {
    st.wave = wave_num;
    const uint32_t count = (wave_num == 1u) ? 6u : ((6u + wave_num <= kMaxEnemies) ? (6u + wave_num) : kMaxEnemies);
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        Enemy& e = st.enemies[i];
        e.active = 0u;
        e.phys_body_id = kInvalidBodyId;
        if (i >= count) continue;

        const float angle = (static_cast<float>(i) / static_cast<float>(count)) * 2.0f * kPi + static_cast<float>(wave_num) * 0.45f;
        const float dist = rand_range(st.rng_state, 14.0f, 18.5f);
        e.active = 1u;
        if (i % 4u == 3u) {
            e.archetype = kArchetypeHeavy;
            e.max_hp = 120.0f + static_cast<float>(wave_num) * 20.0f;
            e.radius = 1.05f;
            e.y = 1.15f;
        } else if (i % 2u == 0u) {
            e.archetype = kArchetypeScout;
            e.max_hp = 45.0f + static_cast<float>(wave_num) * 8.0f;
            e.radius = 0.65f;
            e.y = 2.6f;
        } else {
            e.archetype = kArchetypeTrooper;
            e.max_hp = 70.0f + static_cast<float>(wave_num) * 12.0f;
            e.radius = 0.75f;
            e.y = 0.95f;
        }
        e.hp = e.max_hp;
        e.x = std::cos(angle) * dist;
        e.z = std::sin(angle) * dist;
        e.vx = 0.0f; e.vy = 0.0f; e.vz = 0.0f;
        e.yaw = std::atan2(-e.x, -e.z);
        e.fire_cd = rand_range(st.rng_state, 0.8f, 2.2f);
        e.hit_flash = 0.0f;
        e.path_len = 0u;
        e.path_idx = 0u;
        e.path_timer = 0.0f;
    }

    if (GEAI_HOST_HAS(ctx, publish_event) && ctx->publish_event != nullptr) {
        GeaiEvent ev{};
        ev.type_id = kEvtWaveStarted;
        ev.sender_id = 1u;
        ev.a = static_cast<float>(wave_num);
        ev.b = static_cast<float>(count);
        ctx->publish_event(ctx->event_user, &ev);
        st.events_published_total++;
    }
    if (ctx->emit_sfx != nullptr) {
        ctx->emit_sfx(ctx->render_user, GEAI_SFX_PICKUP, 0.45f, 0.9f);
    }
}

int ab_tick_world_sim(GeaiHostContext* ctx) {
    AegisState* st = get_state(ctx);
    if (st == nullptr) return 1;

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.1f) ? ctx->dt : (1.0f / 60.0f);
    st->time_sec += dt;
    st->tick_count++;
    st->turret_angle += dt * 0.65f;

    if (!st->world_built) {
        build_arena_physics_and_nav(ctx, *st);
        if (!st->wave_initialized) {
            spawn_wave(ctx, *st, 1u);
            st->wave_initialized = 1u;
        }
    }

    // Step 3D dynamic physics world (crates, barrels, grenades)
    if (GEAI_HOST_HAS(ctx, physics_3d_step) && ctx->physics_3d_step != nullptr) {
        ctx->physics_3d_step(ctx->render_user, dt, -19.6f);
    }

    // Sync dynamic prop positions from physics bodies
    if (GEAI_HOST_HAS(ctx, physics_3d_get_body_pos) && ctx->physics_3d_get_body_pos != nullptr) {
        for (uint32_t i = 0u; i < kMaxProps; ++i) {
            DynamicProp& pr = st->props[i];
            if (!pr.active || pr.phys_body_id == kInvalidBodyId) continue;
            float bx = pr.x, by = pr.y, bz = pr.z;
            if (ctx->physics_3d_get_body_pos(ctx->render_user, pr.phys_body_id, &bx, &by, &bz)) {
                pr.x = bx;
                pr.y = by;
                pr.z = bz;
            }
            if (pr.flash > 0.0f) pr.flash = std::max(0.0f, pr.flash - dt * 4.0f);
        }
    }

    // Count active enemies and spawn next wave when cleared
    uint32_t alive = 0u;
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        if (st->enemies[i].active) alive++;
    }
    st->active_enemies = alive;
    if (alive == 0u) {
        spawn_wave(ctx, *st, st->wave + 1u);
    }

    // Update audio listener to match camera orientation
    if (GEAI_HOST_HAS(ctx, set_audio_listener_3d) && ctx->set_audio_listener_3d != nullptr) {
        float fx = st->cam_tx - st->cam_x;
        float fy = st->cam_ty - st->cam_y;
        float fz = st->cam_tz - st->cam_z;
        const float flen = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (flen > 1e-4f) {
            fx /= flen; fy /= flen; fz /= flen;
        } else {
            fx = 0.0f; fy = 0.0f; fz = 1.0f;
        }
        GeaiAudioListener3D listener{};
        listener.px = st->cam_x; listener.py = st->cam_y; listener.pz = st->cam_z;
        listener.vx = st->pvx;   listener.vy = st->pvy;   listener.vz = st->pvz;
        listener.fx = fx;        listener.fy = fy;        listener.fz = fz;
        listener.ux = 0.0f;      listener.uy = 1.0f;      listener.uz = 0.0f;
        ctx->set_audio_listener_3d(ctx->render_user, &listener);
    }

    return 0;
}

} // namespace aegis_bastion
