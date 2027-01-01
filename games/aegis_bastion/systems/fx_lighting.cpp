#include "../aegis_bastion_state.hpp"

#include <cmath>

namespace aegis_bastion {

int ab_tick_fx_lighting(GeaiHostContext* ctx) {
    AegisState* st = get_state(ctx);
    if (st == nullptr) return 1;

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.1f) ? ctx->dt : (1.0f / 60.0f);

    // 1. Update 3D particles & tracers & decal fade
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        Particle3D& p = st->particles[i];
        if (!p.active) continue;
        p.life -= dt;
        if (p.life <= 0.0f) {
            p.active = 0u;
            continue;
        }
        p.vy -= 9.8f * dt * (p.additive ? 0.35f : 0.9f);
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        if (p.y < 0.1f) { p.y = 0.1f; p.vy *= -0.3f; }
    }
    for (uint32_t i = 0u; i < kMaxTracers; ++i) {
        TracerBeam& tr = st->tracers[i];
        if (!tr.active) continue;
        tr.life -= dt;
        if (tr.life <= 0.0f) tr.active = 0u;
    }
    for (uint32_t i = 0u; i < kMaxDecals; ++i) {
        DecalMark& d = st->decals[i];
        if (!d.active) continue;
        d.alpha -= dt * 0.04f;
        if (d.alpha <= 0.05f) d.active = 0u;
    }

    // 2. Ambient glowing energy sparks around the central Bastion Core
    if ((st->tick_count % 6u) == 0u) {
        const float a = rand_range(st->rng_state, 0.0f, 2.0f * kPi);
        const float r = rand_range(st->rng_state, 1.0f, 2.4f);
        spawn_particle(*st,
                       std::cos(a) * r, 1.2f, std::sin(a) * r,
                       std::cos(a) * 0.4f, rand_range(st->rng_state, 1.6f, 3.2f), std::sin(a) * 0.4f,
                       rand_range(st->rng_state, 0.22f, 0.42f),
                       0.22f, 0.85f, 1.0f,
                       rand_range(st->rng_state, 0.8f, 1.4f), 1u);
    }

    // 3. Emit dynamic 3D Point Lights
    if (ctx->emit_light_3d != nullptr) {
        // Central cyan Bastion Core beacon
        GeaiPointLight3D core{};
        core.x = 0.0f; core.y = 3.2f; core.z = 0.0f;
        core.radius = 24.0f;
        core.r = 0.20f; core.g = 0.82f; core.b = 1.0f;
        core.intensity = 3.4f + std::sin(st->time_sec * 3.5f) * 0.6f;
        ctx->emit_light_3d(ctx->render_user, &core);

        // Four corner amber brazier lights
        const float corners[4][2] = {{-16.0f, -16.0f}, {16.0f, -16.0f}, {-16.0f, 16.0f}, {16.0f, 16.0f}};
        for (int c = 0; c < 4; ++c) {
            GeaiPointLight3D bl{};
            bl.x = corners[c][0]; bl.y = 3.8f; bl.z = corners[c][1];
            bl.radius = 16.0f;
            bl.r = 1.0f; bl.g = 0.56f; bl.b = 0.18f;
            bl.intensity = 2.6f + std::sin(st->time_sec * 5.0f + static_cast<float>(c)) * 0.35f;
            ctx->emit_light_3d(ctx->render_user, &bl);
        }

        // Player shoulder tactical light
        GeaiPointLight3D pl{};
        pl.x = st->px; pl.y = st->py + 1.2f; pl.z = st->pz;
        pl.radius = 12.0f;
        pl.r = 0.55f; pl.g = 0.88f; pl.b = 1.0f;
        pl.intensity = 1.8f;
        ctx->emit_light_3d(ctx->render_user, &pl);
    }

    // 4. Emit sweeping 3D Spot Lights (ABI v4.11+)
    if (GEAI_HOST_HAS(ctx, emit_spot_light_3d) && ctx->emit_spot_light_3d != nullptr) {
        for (int s = 0; s < 2; ++s) {
            const float a = st->turret_angle + static_cast<float>(s) * kPi;
            GeaiSpotLight3D sp{};
            sp.x = std::cos(a) * 1.4f;
            sp.y = 6.6f;
            sp.z = std::sin(a) * 1.4f;
            sp.dir_x = std::cos(a) * 0.78f;
            sp.dir_y = -0.62f;
            sp.dir_z = std::sin(a) * 0.78f;
            sp.range = 28.0f;
            sp.inner_cos = 0.90f;
            sp.outer_cos = 0.76f;
            sp.r = (s == 0) ? 0.30f : 1.0f;
            sp.g = (s == 0) ? 0.90f : 0.62f;
            sp.b = (s == 0) ? 1.0f  : 0.25f;
            sp.intensity = 4.2f;
            ctx->emit_spot_light_3d(ctx->render_user, &sp);
        }
    }

    // 5. Emit decals, billboards, tracers & Set-of-Mark entity metadata
    if (GEAI_HOST_HAS(ctx, emit_decal_3d) && ctx->emit_decal_3d != nullptr) {
        for (uint32_t i = 0u; i < kMaxDecals; ++i) {
            const DecalMark& d = st->decals[i];
            if (!d.active) continue;
            GeaiDecal3D dec{};
            dec.x = d.x; dec.y = d.y; dec.z = d.z;
            dec.width = d.size; dec.depth = d.size;
            dec.rotation_y = d.rot_y;
            if (d.kind == 0u) {
                dec.r = 0.14f; dec.g = 0.10f; dec.b = 0.08f;
            } else {
                dec.r = 0.15f; dec.g = 0.85f; dec.b = 1.0f;
            }
            dec.a = d.alpha;
            ctx->emit_decal_3d(ctx->render_user, &dec);
        }
    }

    if (GEAI_HOST_HAS(ctx, emit_billboard_3d) && ctx->emit_billboard_3d != nullptr) {
        for (uint32_t i = 0u; i < kMaxParticles; ++i) {
            const Particle3D& p = st->particles[i];
            if (!p.active) continue;
            const float t = clampf(p.life / p.max_life, 0.0f, 1.0f);
            GeaiBillboard3D bb{};
            bb.x = p.x; bb.y = p.y; bb.z = p.z;
            bb.size = p.size * (0.4f + 0.6f * t);
            bb.r = p.r; bb.g = p.g; bb.b = p.b;
            bb.a = t;
            bb.emissive = p.additive ? 1.8f : 0.1f;
            bb.blend_mode = p.additive ? GEAI_BLEND_ADDITIVE : GEAI_BLEND_ALPHA;
            ctx->emit_billboard_3d(ctx->render_user, &bb);
        }
    }

    if (GEAI_HOST_HAS(ctx, emit_line_3d) && ctx->emit_line_3d != nullptr) {
        for (uint32_t i = 0u; i < kMaxTracers; ++i) {
            const TracerBeam& tr = st->tracers[i];
            if (!tr.active) continue;
            if (tr.is_enemy) {
                ctx->emit_line_3d(ctx->render_user, tr.ax, tr.ay, tr.az, tr.bx, tr.by, tr.bz, 1.0f, 0.25f, 0.18f);
            } else {
                ctx->emit_line_3d(ctx->render_user, tr.ax, tr.ay, tr.az, tr.bx, tr.by, tr.bz, 0.25f, 0.95f, 1.0f);
            }
        }
    }

    if (GEAI_HOST_HAS(ctx, report_entity_meta) && ctx->report_entity_meta != nullptr) {
        GeaiEntityMeta pmeta{};
        pmeta.entity_id = 1u;
        pmeta.name = "AegisOperator";
        pmeta.tag = "player";
        pmeta.x = st->px; pmeta.y = st->py; pmeta.z = st->pz;
        pmeta.radius = 0.7f;
        pmeta.health = st->player_hp;
        pmeta.flags = 1u;
        ctx->report_entity_meta(ctx->render_user, &pmeta);

        for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
            const Enemy& e = st->enemies[i];
            if (!e.active) continue;
            GeaiEntityMeta em{};
            em.entity_id = 100u + i;
            em.name = (e.archetype == kArchetypeHeavy) ? "BastionMech" :
                      (e.archetype == kArchetypeScout) ? "ScoutDrone" : "FlankTrooper";
            em.tag = "enemy";
            em.x = e.x; em.y = e.y; em.z = e.z;
            em.radius = e.radius;
            em.health = e.hp;
            em.flags = static_cast<uint32_t>(e.archetype);
            ctx->report_entity_meta(ctx->render_user, &em);
        }
    }

    return 0;
}

} // namespace aegis_bastion
