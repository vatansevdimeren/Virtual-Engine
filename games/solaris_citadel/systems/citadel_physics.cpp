#include "../solaris_citadel_state.hpp"

namespace solaris {

namespace {

struct SolarisSaveData {
    uint32_t magic;
    uint32_t high_score;
    uint32_t best_wave;
};

constexpr uint32_t kSaveMagic = 0x534F4C31u; // 'SOL1'
constexpr const char* kSaveSlot = "solaris_citadel_hs";

void load_save_once(GeaiHostContext* ctx, SolarisState* st) {
    if (st->save_loaded) return;
    st->save_loaded = 1u;
    if (!GEAI_HOST_HAS(ctx, save_read) || !ctx->save_read) return;
    SolarisSaveData data{};
    size_t out_sz = 0u;
    if (ctx->save_read(ctx->render_user, kSaveSlot, &data, sizeof(data), &out_sz) == 0 &&
        out_sz == sizeof(data) && data.magic == kSaveMagic) {
        if (data.high_score > st->high_score) st->high_score = data.high_score;
        if (data.best_wave > st->best_wave)   st->best_wave  = data.best_wave;
    }
}

void persist_save(GeaiHostContext* ctx, const SolarisState* st) {
    if (!GEAI_HOST_HAS(ctx, save_write) || !ctx->save_write) return;
    SolarisSaveData data{};
    data.magic = kSaveMagic;
    data.high_score = st->high_score;
    data.best_wave = st->best_wave;
    ctx->save_write(ctx->render_user, kSaveSlot, &data, sizeof(data));
}

void load_audio_once(GeaiHostContext* ctx, SolarisState* st) {
    if (st->assets.audio_ready) return;
    if (GEAI_HOST_HAS(ctx, load_wav_clip) && ctx->load_wav_clip) {
        auto load_wav_fallback = [&](const char* local_path, const char* repo_path) -> uint32_t {
            uint32_t id = ctx->load_wav_clip(ctx->render_user, local_path);
            if (id == 0u) {
                id = ctx->load_wav_clip(ctx->render_user, repo_path);
            }
            return id;
        };
        st->assets.wav_bolt   = load_wav_fallback("assets/sfx_bolt.wav",   "games/solaris_citadel/assets/sfx_bolt.wav");
        st->assets.wav_push   = load_wav_fallback("assets/sfx_push.wav",   "games/solaris_citadel/assets/sfx_push.wav");
        st->assets.wav_boom   = load_wav_fallback("assets/sfx_boom.wav",   "games/solaris_citadel/assets/sfx_boom.wav");
        st->assets.wav_hit    = load_wav_fallback("assets/sfx_hit.wav",    "games/solaris_citadel/assets/sfx_hit.wav");
        st->assets.wav_pickup = load_wav_fallback("assets/sfx_pickup.wav", "games/solaris_citadel/assets/sfx_pickup.wav");
    }
    if (GEAI_HOST_HAS(ctx, set_audio_reverb) && ctx->set_audio_reverb) {
        ctx->set_audio_reverb(ctx->render_user, 0.55f, 0.35f, 0.22f);
    }
    st->assets.audio_ready = 1u;
}

void play_wav_3d_safe(GeaiHostContext* ctx, uint32_t clip_id, float x, float y, float z,
                      float min_d, float max_d, float vol, GeaiSfxId fallback_sfx) {
    if (clip_id != 0u && GEAI_HOST_HAS(ctx, play_wav_clip_3d) && ctx->play_wav_clip_3d) {
        ctx->play_wav_clip_3d(ctx->render_user, clip_id, x, y, z, min_d, max_d, vol, 0u);
    } else if (ctx->emit_sfx) {
        ctx->emit_sfx(ctx->render_user, fallback_sfx, vol, 1.0f);
    }
}

void add_static_box(GeaiHostContext* ctx,
                    float min_x, float min_y, float min_z,
                    float max_x, float max_y, float max_z) {
    ctx->physics_3d_add_box(ctx->render_user, min_x, min_y, min_z, max_x, max_y, max_z, kLayerStatic);
}

void add_prop_body(GeaiHostContext* ctx, DynProp& p) {
    if (!GEAI_HOST_HAS(ctx, physics_3d_add_dynamic_box) || !ctx->physics_3d_add_dynamic_box) {
        p.body_id = kInvalidBodyId;
        return;
    }
    float mass = 10.0f;
    if (p.kind == kPropCrate)       mass = 6.0f;
    if (p.kind == kPropMarbleBlock) mass = 16.0f;
    if (p.kind == kPropBronzeUrn)   mass = 4.5f;
    if (p.kind == kPropSolarBarrel) mass = 8.0f;
    p.body_id = ctx->physics_3d_add_dynamic_box(
        ctx->render_user, p.x, p.y, p.z, p.hx, p.hy, p.hz, mass, kLayerProp);
    if (p.body_id != kInvalidBodyId) {
        if (GEAI_HOST_HAS(ctx, physics_3d_set_body_rot) && ctx->physics_3d_set_body_rot) {
            ctx->physics_3d_set_body_rot(ctx->render_user, p.body_id, p.qx, p.qy, p.qz, p.qw);
        }
        if (GEAI_HOST_HAS(ctx, physics_3d_set_body_vel) && ctx->physics_3d_set_body_vel) {
            ctx->physics_3d_set_body_vel(ctx->render_user, p.body_id, p.vx, p.vy, p.vz);
        }
        if (GEAI_HOST_HAS(ctx, physics_3d_set_body_ang_vel) && ctx->physics_3d_set_body_ang_vel) {
            ctx->physics_3d_set_body_ang_vel(ctx->render_user, p.body_id, p.wx, p.wy, p.wz);
        }
        if (p.sleeping != 0u && GEAI_HOST_HAS(ctx, physics_3d_set_body_sleeping) && ctx->physics_3d_set_body_sleeping) {
            ctx->physics_3d_set_body_sleeping(ctx->render_user, p.body_id, 1u);
        }
    }
}

uint32_t spawn_prop(GeaiHostContext* ctx, SolarisState* st, uint32_t kind,
                    float x, float y, float z, float hx, float hy, float hz) {
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        DynProp& p = st->props[i];
        if (!p.alive) {
            std::memset(&p, 0, sizeof(p));
            p.kind = kind;
            p.alive = 1u;
            p.x = x; p.y = y; p.z = z;
            p.qw = 1.0f;
            p.hx = hx; p.hy = hy; p.hz = hz;
            p.hp = (kind == kPropSolarBarrel) ? 20.0f : 40.0f;
            add_prop_body(ctx, p);
            return 1u;
        }
    }
    return 0u;
}

void spawn_initial_props(GeaiHostContext* ctx, SolarisState* st) {
    // Left courtyard crate pyramid (3 + 2 + 1)
    const float ch = 0.45f;
    const float lx = -6.8f;
    const float lz = -1.5f;
    for (int i = 0; i < 3; ++i) {
        const float ox = (static_cast<float>(i) - 1.0f) * (ch * 2.04f);
        spawn_prop(ctx, st, kPropCrate, lx + ox, ch, lz, ch, ch, ch);
    }
    for (int i = 0; i < 2; ++i) {
        const float ox = (static_cast<float>(i) - 0.5f) * (ch * 2.04f);
        spawn_prop(ctx, st, kPropCrate, lx + ox, ch * 3.0f, lz, ch, ch, ch);
    }
    spawn_prop(ctx, st, kPropCrate, lx, ch * 5.0f, lz, ch, ch, ch);

    // Right courtyard marble column stack + 2 bronze urns
    const float rx = 6.8f;
    const float rz = -1.5f;
    spawn_prop(ctx, st, kPropMarbleBlock, rx, 0.55f, rz, 0.55f, 0.55f, 0.55f);
    spawn_prop(ctx, st, kPropMarbleBlock, rx, 1.65f, rz, 0.52f, 0.55f, 0.52f);
    spawn_prop(ctx, st, kPropMarbleBlock, rx, 2.70f, rz, 0.48f, 0.50f, 0.48f);
    spawn_prop(ctx, st, kPropBronzeUrn, rx + 1.45f, 0.45f, rz - 0.8f, 0.30f, 0.45f, 0.30f);
    spawn_prop(ctx, st, kPropBronzeUrn, rx - 1.45f, 0.45f, rz + 0.9f, 0.30f, 0.45f, 0.30f);

    // 4 explosive Solar Barrels near crate stacks & viaduct choke point
    spawn_prop(ctx, st, kPropSolarBarrel, lx + 1.8f,  0.52f, lz + 0.6f, 0.36f, 0.52f, 0.36f);
    spawn_prop(ctx, st, kPropSolarBarrel, lx - 1.8f,  0.52f, lz - 0.4f, 0.36f, 0.52f, 0.36f);
    spawn_prop(ctx, st, kPropSolarBarrel, -1.6f,      0.52f, -12.6f,    0.36f, 0.52f, 0.36f);
    spawn_prop(ctx, st, kPropSolarBarrel,  1.6f,      0.52f, -12.6f,    0.36f, 0.52f, 0.36f);
}

void spawn_tower_in_front(GeaiHostContext* ctx, SolarisState* st) {
    const float fx = std::sin(st->hyaw);
    const float fz = std::cos(st->hyaw);
    const float rx = std::cos(st->hyaw);
    const float rz = -std::sin(st->hyaw);
    const float bx = clampf(st->hx + fx * 5.2f, -14.0f, 14.0f);
    const float bz = clampf(st->hz + fz * 5.2f, -12.0f, 12.0f);
    const float by = terrain_height_at(bx, bz);
    const float ch = 0.45f;

    // 3-tier crate + explosive barrel tower
    spawn_prop(ctx, st, kPropCrate, bx - rx * 0.95f, by + ch, bz - rz * 0.95f, ch, ch, ch);
    spawn_prop(ctx, st, kPropCrate, bx + rx * 0.95f, by + ch, bz + rz * 0.95f, ch, ch, ch);
    spawn_prop(ctx, st, kPropSolarBarrel, bx, by + 0.52f, bz, 0.36f, 0.52f, 0.36f);
    spawn_prop(ctx, st, kPropCrate, bx - rx * 0.5f, by + ch * 3.0f, bz - rz * 0.5f, ch, ch, ch);
    spawn_prop(ctx, st, kPropCrate, bx + rx * 0.5f, by + ch * 3.0f, bz + rz * 0.5f, ch, ch, ch);
    spawn_prop(ctx, st, kPropSolarBarrel, bx, by + ch * 4.0f + 0.52f, bz, 0.36f, 0.52f, 0.36f);
    push_popup(st, bx, by + 2.8f, bz, "TOWER SPAWNED", 0.95f, 0.85f, 0.45f);
}

void rebuild_physics_world(GeaiHostContext* ctx, SolarisState* st) {
    if (!GEAI_HOST_HAS(ctx, physics_3d_clear) || !ctx->physics_3d_clear ||
        !GEAI_HOST_HAS(ctx, physics_3d_add_box) || !ctx->physics_3d_add_box) {
        st->phys_ready = 1u;
        return;
    }

    ctx->physics_3d_clear(ctx->render_user);

    // Main platforms matching terrain_height_at & world geometry
    // South Viaduct
    add_static_box(ctx, -kViaductHalfW, -2.0f, kViaductZMin, kViaductHalfW, 0.0f, kViaductZMax);
    // Courtyard Plaza
    add_static_box(ctx, -kPlazaHalfW, -2.0f, kPlazaZMin, kPlazaHalfW, 0.0f, kPlazaZMax);
    // West & East Flank Terraces
    add_static_box(ctx, -kFlankOuterX, -2.0f, kFlankZMin, -kFlankInnerX, 0.0f, kFlankZMax);
    add_static_box(ctx,  kFlankInnerX, -2.0f, kFlankZMin,  kFlankOuterX, 0.0f, kFlankZMax);
    // Grand Stairs (stepped slabs so physics/raycasts climb smoothly)
    const int steps = 4;
    const float dz = (kStairZMax - kStairZMin) / static_cast<float>(steps);
    const float dy = kUpperY / static_cast<float>(steps);
    for (int s = 0; s < steps; ++s) {
        const float z0 = kStairZMin + dz * static_cast<float>(s);
        const float z1 = z0 + dz;
        const float top = dy * static_cast<float>(s + 1);
        add_static_box(ctx, -kStairHalfW, -2.0f, z0, kStairHalfW, top, z1);
    }
    // Upper Sanctuary
    add_static_box(ctx, -kUpperHalfW, -2.0f, kUpperZMin, kUpperHalfW, kUpperY, kUpperZMax);

    // Obelisk Plinth
    add_static_box(ctx, kObeliskX - 1.35f, kUpperY, kObeliskZ - 1.35f,
                        kObeliskX + 1.35f, kUpperY + 2.4f, kObeliskZ + 1.35f);

    // Sanctuary Columns (4 pillars around obelisk)
    const float col_x[4] = { -8.5f, 8.5f, -8.5f, 8.5f };
    const float col_z[4] = { 20.5f, 20.5f, 27.5f, 27.5f };
    for (int i = 0; i < 4; ++i) {
        add_static_box(ctx, col_x[i] - 0.65f, kUpperY, col_z[i] - 0.65f,
                            col_x[i] + 0.65f, kUpperY + 6.5f, col_z[i] + 0.65f);
    }

    // Re-add courtyard balustrade low walls
    add_static_box(ctx, -kPlazaHalfW, 0.0f, kPlazaZMin - 0.4f, -kViaductHalfW, 1.15f, kPlazaZMin + 0.25f);
    add_static_box(ctx,  kViaductHalfW, 0.0f, kPlazaZMin - 0.4f,  kPlazaHalfW, 1.15f, kPlazaZMin + 0.25f);

    // Spawn initial props if none exist yet, else re-add alive props with saved state
    uint32_t any_prop = 0u;
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        if (st->props[i].alive || st->props[i].exploded) {
            any_prop = 1u;
            break;
        }
    }
    if (!any_prop) {
        spawn_initial_props(ctx, st);
    } else {
        for (uint32_t i = 0u; i < kMaxProps; ++i) {
            if (st->props[i].alive) {
                add_prop_body(ctx, st->props[i]);
            }
        }
    }

    st->phys_ready = 1u;
}

void push_scorch_decal(SolarisState* st, float x, float z, float size) {
    for (uint32_t i = 0u; i < kMaxDecals; ++i) {
        Decal& d = st->decals[i];
        if (!d.alive) {
            d.x = x;
            d.y = terrain_height_at(x, z) + 0.04f;
            d.z = z;
            d.width = size;
            d.depth = size;
            d.rot_y = rng_range(st, 0.0f, kTwoPi);
            d.r = 0.14f; d.g = 0.11f; d.b = 0.09f; d.a = 0.82f;
            d.life = 18.0f;
            d.kind = 0u;
            d.alive = 1u;
            return;
        }
    }
}

void add_score(GeaiHostContext* ctx, SolarisState* st, uint32_t pts) {
    st->score += pts;
    if (st->score > st->high_score) {
        st->high_score = st->score;
        persist_save(ctx, st);
    }
}

void trigger_explosion(GeaiHostContext* ctx, SolarisState* st,
                       float ex, float ey, float ez,
                       float radius, float damage, float impulse_mag,
                       int depth) {
    if (depth > 3) return;

    emit_event_safe(ctx, EV_EXPLOSION_FX, 0u, ex, ey, ez, radius);
    push_scorch_decal(st, ex, ez, radius * 1.1f);
    play_wav_3d_safe(ctx, st->assets.wav_boom, ex, ey, ez, 2.5f, 36.0f, 0.95f, GEAI_SFX_EXPLOSION);
    st->shake_timer = 0.42f;
    st->shake_amp = clampf(st->shake_amp + 0.32f, 0.0f, 0.55f);

    const float r2 = radius * radius;
    const bool has_imp = GEAI_HOST_HAS(ctx, physics_3d_apply_impulse_at_point) &&
                         ctx->physics_3d_apply_impulse_at_point != nullptr;

    // Damage enemies
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        EnemyEntity& e = st->enemies[i];
        if (!e.alive) continue;
        const float dx = e.x - ex;
        const float dy = (e.y + 0.9f) - ey;
        const float dz = e.z - ez;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= r2) {
            const float d = std::sqrt(d2);
            const float falloff = 1.0f - clampf(d / radius, 0.0f, 0.8f);
            e.hp -= damage * falloff;
            e.hit_flash = 0.25f;
            if (e.hp <= 0.0f) {
                e.alive = 0u;
                ++st->kills;
                add_score(ctx, st, e.kind == kEnemySkyDrake ? 180u : 120u);
                push_popup(st, e.x, e.y + 2.0f, e.z,
                           e.kind == kEnemySkyDrake ? "+180" : "+120", 1.0f, 0.78f, 0.25f);
            }
        }
    }

    // Push props & chain-react explosive Solar Barrels
    uint32_t chain_list[kMaxProps];
    uint32_t chain_count = 0u;
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        DynProp& p = st->props[i];
        if (!p.alive) continue;
        const float dx = p.x - ex;
        const float dy = p.y - ey;
        const float dz = p.z - ez;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= r2) {
            const float d = std::sqrt(d2) + 0.001f;
            const float falloff = 1.0f - clampf(d / radius, 0.0f, 0.85f);
            if (has_imp && p.body_id != kInvalidBodyId) {
                const float imp = impulse_mag * falloff;
                ctx->physics_3d_apply_impulse_at_point(
                    ctx->render_user, p.body_id,
                    (dx / d) * imp, ((dy / d) + 0.65f) * imp, (dz / d) * imp,
                    p.x, p.y - p.hy * 0.35f, p.z);
            }
            if (p.kind == kPropSolarBarrel && !p.exploded) {
                p.hp -= damage * falloff;
                if (p.hp <= 0.0f) {
                    p.exploded = 1u;
                    p.alive = 0u;
                    if (GEAI_HOST_HAS(ctx, physics_3d_remove_body) && ctx->physics_3d_remove_body && p.body_id != kInvalidBodyId) {
                        ctx->physics_3d_remove_body(ctx->render_user, p.body_id);
                    }
                    p.body_id = kInvalidBodyId;
                    if (chain_count < kMaxProps) {
                        chain_list[chain_count++] = i;
                    }
                }
            }
        }
    }

    for (uint32_t k = 0u; k < chain_count; ++k) {
        const DynProp& bp = st->props[chain_list[k]];
        trigger_explosion(ctx, st, bp.x, bp.y + 0.4f, bp.z, 5.2f, 52.0f, 95.0f, depth + 1);
    }
}

void spawn_projectile(SolarisState* st, uint32_t kind,
                      float ox, float oy, float oz,
                      float dx, float dy, float dz) {
    for (uint32_t i = 0u; i < kMaxProjs; ++i) {
        Projectile& p = st->projs[i];
        if (!p.alive) {
            std::memset(&p, 0, sizeof(p));
            p.kind = kind;
            p.alive = 1u;
            p.x = ox; p.y = oy; p.z = oz;
            const float speed = (kind == kProjSolarBolt) ? 30.0f : 15.5f;
            p.vx = dx * speed;
            p.vy = dy * speed + ((kind == kProjMeteorOrb) ? 5.2f : 0.0f);
            p.vz = dz * speed;
            p.radius = (kind == kProjSolarBolt) ? 0.28f : 0.52f;
            p.life = (kind == kProjSolarBolt) ? 2.4f : 4.2f;
            return;
        }
    }
}

void handle_ability_cast(GeaiHostContext* ctx, SolarisState* st, uint32_t ability_id) {
    if (ability_id >= 3u) return;
    if (st->cooldown[ability_id] > 0.0f) return;

    float dx = st->aim_dir_x;
    float dy = st->aim_dir_y;
    float dz = st->aim_dir_z;
    const float dl = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dl > 1e-4f) {
        dx /= dl; dy /= dl; dz /= dl;
    } else {
        dx = std::sin(st->hyaw); dy = 0.0f; dz = std::cos(st->hyaw);
    }

    const float spawn_x = st->hx + dx * 0.9f;
    const float spawn_y = st->hy + 1.35f;
    const float spawn_z = st->hz + dz * 0.9f;

    if (ability_id == kAbilitySolarBolt) {
        st->cooldown[0] = kAbilityCooldown[0];
        st->attack_timer = 0.22f;
        spawn_projectile(st, kProjSolarBolt, spawn_x, spawn_y, spawn_z, dx, dy, dz);
        play_wav_3d_safe(ctx, st->assets.wav_bolt, spawn_x, spawn_y, spawn_z, 1.5f, 24.0f, 0.72f, GEAI_SFX_SHOOT);
    } else if (ability_id == kAbilityForcePush) {
        if (st->energy < 18.0f) return;
        st->energy -= 18.0f;
        st->cooldown[1] = kAbilityCooldown[1];
        st->attack_timer = 0.30f;

        const float cx = st->hx + dx * 3.2f;
        const float cy = st->hy + 1.1f;
        const float cz = st->hz + dz * 3.2f;
        const float push_radius = 5.4f;

        if (GEAI_HOST_HAS(ctx, physics_3d_sphere_overlap) && ctx->physics_3d_sphere_overlap) {
            uint32_t dummy_id = 0u;
            (void)ctx->physics_3d_sphere_overlap(ctx->render_user, cx, cy, cz, push_radius, kLayerProp, &dummy_id);
        }

        const bool has_imp = GEAI_HOST_HAS(ctx, physics_3d_apply_impulse_at_point) &&
                             ctx->physics_3d_apply_impulse_at_point != nullptr;
        for (uint32_t i = 0u; i < kMaxProps; ++i) {
            DynProp& p = st->props[i];
            if (!p.alive || p.body_id == kInvalidBodyId) continue;
            const float px = p.x - st->hx;
            const float py = p.y - st->hy;
            const float pz = p.z - st->hz;
            if (px * px + py * py + pz * pz <= (push_radius + 2.5f) * (push_radius + 2.5f)) {
                if (has_imp) {
                    ctx->physics_3d_apply_impulse_at_point(
                        ctx->render_user, p.body_id,
                        dx * 95.0f, 42.0f, dz * 95.0f,
                        p.x, p.y - 0.15f, p.z);
                }
            }
        }
        for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
            EnemyEntity& e = st->enemies[i];
            if (!e.alive) continue;
            const float ex = e.x - st->hx;
            const float ez = e.z - st->hz;
            if (ex * ex + ez * ez <= (push_radius + 2.2f) * (push_radius + 2.2f)) {
                e.x += dx * 2.8f;
                e.z += dz * 2.8f;
                e.hp -= 16.0f;
                e.hit_flash = 0.2f;
                if (e.hp <= 0.0f) {
                    e.alive = 0u;
                    ++st->kills;
                    add_score(ctx, st, 100u);
                    push_popup(st, e.x, e.y + 1.8f, e.z, "+100", 0.45f, 0.9f, 1.0f);
                }
            }
        }
        emit_event_safe(ctx, EV_IMPACT_FX, 1u, cx, cy, cz, 1.5f);
        play_wav_3d_safe(ctx, st->assets.wav_push, cx, cy, cz, 2.0f, 28.0f, 0.85f, GEAI_SFX_DASH);
        st->shake_timer = 0.22f;
        st->shake_amp = 0.18f;
    } else if (ability_id == kAbilityMeteorOrb) {
        if (st->energy < 28.0f) return;
        st->energy -= 28.0f;
        st->cooldown[2] = kAbilityCooldown[2];
        st->attack_timer = 0.35f;
        spawn_projectile(st, kProjMeteorOrb, spawn_x, spawn_y + 0.35f, spawn_z, dx, dy, dz);
        play_wav_3d_safe(ctx, st->assets.wav_bolt, spawn_x, spawn_y, spawn_z, 2.0f, 30.0f, 0.9f, GEAI_SFX_SHOOT);
    }
}

void handle_interact(GeaiHostContext* ctx, SolarisState* st) {
    for (uint32_t i = 0u; i < kMaxChests; ++i) {
        RelicChest& c = st->chests[i];
        if (c.opened) continue;
        const float dx = c.x - st->hx;
        const float dz = c.z - st->hz;
        const float dy = std::fabs(c.y - st->hy);
        if (dx * dx + dz * dz <= 3.6f * 3.6f && dy < 2.2f) {
            c.opened = 1u;
            st->gold += 100u;
            st->hp = clampf(st->hp + 25.0f, 0.0f, st->max_hp);
            st->energy = clampf(st->energy + 50.0f, 0.0f, st->max_energy);
            add_score(ctx, st, 200u);
            push_popup(st, c.x, c.y + 1.8f, c.z, "+100G +25HP", 1.0f, 0.88f, 0.32f);
            play_wav_3d_safe(ctx, st->assets.wav_pickup, c.x, c.y, c.z, 2.0f, 24.0f, 0.85f, GEAI_SFX_PICKUP);
            return;
        }
    }
}

} // namespace

static uint64_t g_seen_host_tick = 0xFFFFFFFFFFFFFFFFull;

void solaris_reset_host_tick_tracker() {
    g_seen_host_tick = 0xFFFFFFFFFFFFFFFFull;
}

int solaris_tick_physics(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 1;

    const float dt = clampf(ctx->dt > 0.0f ? ctx->dt : (1.0f / 60.0f), 0.001f, 0.05f);

    load_save_once(ctx, st);
    load_audio_once(ctx, st);

    // Snapshot-rollback resync: rebuild host PhysicsWorld3D whenever state jumped or first tick
    const bool host_jumped = (g_seen_host_tick != 0xFFFFFFFFFFFFFFFFull &&
                              g_seen_host_tick + 1ull != ctx->tick);
    if (!st->phys_ready || ctx->tick == 0ull || (st->last_phys_tick + 1ull != ctx->tick) || host_jumped) {
        rebuild_physics_world(ctx, st);
    }
    g_seen_host_tick = ctx->tick;

    if (st->spawn_tower_req != 0u) {
        st->spawn_tower_req = 0u;
        spawn_tower_in_front(ctx, st);
    }

    // Regenerate energy smoothly
    st->energy = clampf(st->energy + 11.5f * dt, 0.0f, st->max_energy);

    // --------------------------------------------------------------------
    // Poll events (ability cast, interact)
    // --------------------------------------------------------------------
    if (ctx->poll_events) {
        const GeaiEvent* evs = nullptr;
        const uint32_t count = ctx->poll_events(ctx->event_user, &evs);
        for (uint32_t i = 0u; i < count; ++i) {
            if (evs[i].type_id == EV_ABILITY_CAST) {
                const uint32_t ab = static_cast<uint32_t>(evs[i].a + 0.5f);
                handle_ability_cast(ctx, st, ab);
            } else if (evs[i].type_id == EV_INTERACT) {
                handle_interact(ctx, st);
            }
        }
    }

    // --------------------------------------------------------------------
    // Hero Character Controller (move_and_slide)
    // --------------------------------------------------------------------
    if (!st->game_over && !st->victory) {
        const float radius = 0.45f;
        const float half_h = 0.85f;
        if (GEAI_HOST_HAS(ctx, character_3d_move_and_slide) && ctx->character_3d_move_and_slide) {
            GeaiCharMoveResult3D res{};
            const int ok = ctx->character_3d_move_and_slide(
                ctx->render_user,
                st->hx, st->hy + half_h, st->hz,
                st->hvx, st->hvy, st->hvz,
                radius, half_h,
                dt, -20.0f, 0.55f,
                kLayerStatic, &res);
            if (ok != 0) {
                st->hx = res.x;
                st->hy = res.y - half_h;
                st->hz = res.z;
                st->hvy = res.vy;
                st->grounded = res.grounded;
            }
        } else {
            st->hx += st->hvx * dt;
            st->hz += st->hvz * dt;
            st->hvy -= 20.0f * dt;
            st->hy += st->hvy * dt;
            const float floor_y = terrain_height_at(st->hx, st->hz);
            if (st->hy <= floor_y) {
                st->hy = floor_y;
                st->hvy = 0.0f;
                st->grounded = 1u;
            }
        }

        // Keep hero inside playable sanctuary bounds
        st->hx = clampf(st->hx, -21.2f, 21.2f);
        st->hz = clampf(st->hz, -27.2f, 29.0f);
        const float min_floor = terrain_height_at(st->hx, st->hz);
        if (st->hy < min_floor) {
            st->hy = min_floor;
            st->hvy = 0.0f;
            st->grounded = 1u;
        }

        // Jump Pads launch hero upward & north toward Upper Sanctuary
        for (int i = 0; i < 2; ++i) {
            const float jdx = st->hx - kJumpPadX[i];
            const float jdz = st->hz - kJumpPadZ[i];
            if (jdx * jdx + jdz * jdz < 1.35f * 1.35f && std::fabs(st->hy) < 0.85f && st->hvy < 4.0f) {
                st->hvy = 13.5f;
                st->hz += 0.9f;
                st->grounded = 0u;
                play_wav_3d_safe(ctx, st->assets.wav_push, st->hx, st->hy, st->hz, 2.0f, 20.0f, 0.7f, GEAI_SFX_DASH);
                emit_event_safe(ctx, EV_IMPACT_FX, 0u, kJumpPadX[i], 0.35f, kJumpPadZ[i], 1.1f);
            }
        }
    }

    // --------------------------------------------------------------------
    // Aim Raycast (center of screen -> world target for HUD reticle)
    // --------------------------------------------------------------------
    st->aim_has_hit = 0u;
    if (GEAI_HOST_HAS(ctx, camera_screen_to_ray_3d) && ctx->camera_screen_to_ray_3d &&
        GEAI_HOST_HAS(ctx, physics_3d_raycast) && ctx->physics_3d_raycast) {
        float ox = st->cam_px, oy = st->cam_py, oz = st->cam_pz;
        float dx = st->aim_dir_x, dy = st->aim_dir_y, dz = st->aim_dir_z;
        const int r_ok = ctx->camera_screen_to_ray_3d(
            ctx->render_user, 320.0f, 180.0f, &ox, &oy, &oz, &dx, &dy, &dz);
        if (r_ok != 0) {
            GeaiRaycastHit3D hit{};
            if (ctx->physics_3d_raycast(ctx->render_user, ox, oy, oz, dx, dy, dz, 75.0f,
                                        kLayerStatic | kLayerProp, &hit) != 0 &&
                hit.hit != 0u) {
                st->aim_hit_x = hit.px;
                st->aim_hit_y = hit.py;
                st->aim_hit_z = hit.pz;
                st->aim_has_hit = 1u;
            }
        }
    }

    // --------------------------------------------------------------------
    // Step Dynamic 3D Physics World & Sync Positions/Quaternions
    // --------------------------------------------------------------------
    if (GEAI_HOST_HAS(ctx, physics_3d_step) && ctx->physics_3d_step) {
        ctx->physics_3d_step(ctx->render_user, dt, -9.81f);
    }

    const bool has_get_pos = GEAI_HOST_HAS(ctx, physics_3d_get_body_pos) && ctx->physics_3d_get_body_pos != nullptr;
    const bool has_get_vel = GEAI_HOST_HAS(ctx, physics_3d_get_body_vel) && ctx->physics_3d_get_body_vel != nullptr;
    const bool has_get_rot = GEAI_HOST_HAS(ctx, physics_3d_get_body_rot) && ctx->physics_3d_get_body_rot != nullptr;
    const bool has_get_ang_vel = GEAI_HOST_HAS(ctx, physics_3d_get_body_ang_vel) && ctx->physics_3d_get_body_ang_vel != nullptr;
    const bool has_is_sleeping = GEAI_HOST_HAS(ctx, physics_3d_is_body_sleeping) && ctx->physics_3d_is_body_sleeping != nullptr;

    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        DynProp& p = st->props[i];
        if (!p.alive || p.body_id == kInvalidBodyId) continue;
        if (has_get_pos) {
            float px = p.x, py = p.y, pz = p.z;
            if (ctx->physics_3d_get_body_pos(ctx->render_user, p.body_id, &px, &py, &pz) != 0) {
                if (!has_get_vel) {
                    p.vx = (px - p.x) / dt;
                    p.vy = (py - p.y) / dt;
                    p.vz = (pz - p.z) / dt;
                }
                p.x = px; p.y = py; p.z = pz;
            }
        }
        if (has_get_vel) {
            float vx = p.vx, vy = p.vy, vz = p.vz;
            if (ctx->physics_3d_get_body_vel(ctx->render_user, p.body_id, &vx, &vy, &vz) != 0) {
                p.vx = vx; p.vy = vy; p.vz = vz;
            }
        }
        if (has_get_rot) {
            float qx = p.qx, qy = p.qy, qz = p.qz, qw = p.qw;
            if (ctx->physics_3d_get_body_rot(ctx->render_user, p.body_id, &qx, &qy, &qz, &qw) != 0) {
                p.qx = qx; p.qy = qy; p.qz = qz; p.qw = qw;
            }
        }
        if (has_get_ang_vel) {
            float wx = p.wx, wy = p.wy, wz = p.wz;
            if (ctx->physics_3d_get_body_ang_vel(ctx->render_user, p.body_id, &wx, &wy, &wz) != 0) {
                p.wx = wx; p.wy = wy; p.wz = wz;
            }
        }
        if (has_is_sleeping) {
            const int sl = ctx->physics_3d_is_body_sleeping(ctx->render_user, p.body_id);
            p.sleeping = (sl > 0) ? 1u : 0u;
        }
        if (p.y < kWaterLevel - 6.0f) {
            p.alive = 0u;
            if (GEAI_HOST_HAS(ctx, physics_3d_remove_body) && ctx->physics_3d_remove_body) {
                ctx->physics_3d_remove_body(ctx->render_user, p.body_id);
            }
            p.body_id = kInvalidBodyId;
        }
    }

    // Poll rigid-body contacts (ABI v5.1) for impact sparks & sound
    if (GEAI_HOST_HAS(ctx, physics_3d_poll_contacts) && ctx->physics_3d_poll_contacts) {
        GeaiPhysicsContact3D contacts[64];
        const uint32_t nc = ctx->physics_3d_poll_contacts(ctx->render_user, contacts, 64u);
        for (uint32_t i = 0u; i < nc; ++i) {
            if (contacts[i].normal_impulse > 18.0f) {
                emit_event_safe(ctx, EV_IMPACT_FX, 0u,
                                contacts[i].px, contacts[i].py, contacts[i].pz, 0.35f);
                if (contacts[i].normal_impulse > 38.0f) {
                    play_wav_3d_safe(ctx, st->assets.wav_hit,
                                     contacts[i].px, contacts[i].py, contacts[i].pz,
                                     2.0f, 20.0f, 0.45f, GEAI_SFX_HIT);
                }
            }
        }
    }

    // --------------------------------------------------------------------
    // Projectiles Update & Collisions
    // --------------------------------------------------------------------
    const bool has_imp = GEAI_HOST_HAS(ctx, physics_3d_apply_impulse_at_point) &&
                         ctx->physics_3d_apply_impulse_at_point != nullptr;

    for (uint32_t i = 0u; i < kMaxProjs; ++i) {
        Projectile& pr = st->projs[i];
        if (!pr.alive) continue;

        pr.life -= dt;
        if (pr.kind == kProjMeteorOrb) {
            pr.vy -= 14.0f * dt;
        }
        pr.x += pr.vx * dt;
        pr.y += pr.vy * dt;
        pr.z += pr.vz * dt;

        bool hit = (pr.life <= 0.0f);
        if (!hit && pr.y <= terrain_height_at(pr.x, pr.z) + pr.radius * 0.5f) {
            hit = true;
        }

        // Hit enemies
        if (!hit) {
            for (uint32_t e_idx = 0u; e_idx < kMaxEnemies; ++e_idx) {
                EnemyEntity& e = st->enemies[e_idx];
                if (!e.alive) continue;
                const float ex = pr.x - e.x;
                const float ey = pr.y - (e.y + (e.kind == kEnemySkyDrake ? 0.5f : 1.0f));
                const float ez = pr.z - e.z;
                const float hr = (e.kind == kEnemySkyDrake ? 1.25f : 1.05f) + pr.radius;
                if (ex * ex + ey * ey + ez * ez <= hr * hr) {
                    hit = true;
                    if (pr.kind == kProjSolarBolt) {
                        e.hp -= 28.0f;
                        e.hit_flash = 0.2f;
                        play_wav_3d_safe(ctx, st->assets.wav_hit, pr.x, pr.y, pr.z, 2.0f, 24.0f, 0.7f, GEAI_SFX_HIT);
                        emit_event_safe(ctx, EV_IMPACT_FX, 1u, pr.x, pr.y, pr.z, 0.65f);
                        if (e.hp <= 0.0f) {
                            e.alive = 0u;
                            ++st->kills;
                            add_score(ctx, st, e.kind == kEnemySkyDrake ? 180u : 120u);
                            push_popup(st, e.x, e.y + 2.0f, e.z,
                                       e.kind == kEnemySkyDrake ? "+180" : "+120", 1.0f, 0.85f, 0.3f);
                        }
                    }
                    break;
                }
            }
        }

        // Hit dynamic props (barrels & crates)
        if (!hit) {
            for (uint32_t p_idx = 0u; p_idx < kMaxProps; ++p_idx) {
                DynProp& p = st->props[p_idx];
                if (!p.alive) continue;
                const float px = std::fabs(pr.x - p.x);
                const float py = std::fabs(pr.y - p.y);
                const float pz = std::fabs(pr.z - p.z);
                if (px <= p.hx + pr.radius && py <= p.hy + pr.radius && pz <= p.hz + pr.radius) {
                    hit = true;
                    if (has_imp && p.body_id != kInvalidBodyId) {
                        ctx->physics_3d_apply_impulse_at_point(
                            ctx->render_user, p.body_id,
                            pr.vx * 1.4f, pr.vy * 1.4f + 8.0f, pr.vz * 1.4f,
                            pr.x, pr.y, pr.z);
                    }
                    if (p.kind == kPropSolarBarrel && !p.exploded) {
                        p.hp -= 25.0f;
                        if (p.hp <= 0.0f) {
                            p.exploded = 1u;
                            p.alive = 0u;
                            if (GEAI_HOST_HAS(ctx, physics_3d_remove_body) && ctx->physics_3d_remove_body && p.body_id != kInvalidBodyId) {
                                ctx->physics_3d_remove_body(ctx->render_user, p.body_id);
                            }
                            p.body_id = kInvalidBodyId;
                            if (pr.kind != kProjMeteorOrb) {
                                trigger_explosion(ctx, st, p.x, p.y + 0.4f, p.z, 5.2f, 52.0f, 95.0f, 0);
                            }
                        }
                    } else {
                        emit_event_safe(ctx, EV_IMPACT_FX, 0u, pr.x, pr.y, pr.z, 0.5f);
                        play_wav_3d_safe(ctx, st->assets.wav_hit, pr.x, pr.y, pr.z, 2.0f, 22.0f, 0.6f, GEAI_SFX_HIT);
                    }
                    break;
                }
            }
        }

        if (hit) {
            if (pr.kind == kProjMeteorOrb) {
                trigger_explosion(ctx, st, pr.x, pr.y, pr.z, 5.8f, 65.0f, 110.0f, 0);
            }
            pr.alive = 0u;
        }
    }

    // --------------------------------------------------------------------
    // Enemy movement & attacks on Hero / Sun Obelisk
    // --------------------------------------------------------------------
    if (!st->game_over && !st->victory) {
        for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
            EnemyEntity& e = st->enemies[i];
            if (!e.alive) continue;

            e.x += e.vx * dt;
            e.z += e.vz * dt;
            if (e.kind == kEnemyObsidianGolem) {
                e.y = terrain_height_at(e.x, e.z);
            } else {
                e.y += e.vy * dt;
            }

            // Attack Hero
            const float dhx = st->hx - e.x;
            const float dhy = st->hy - e.y;
            const float dhz = st->hz - e.z;
            if (e.kind == kEnemyObsidianGolem &&
                dhx * dhx + dhz * dhz < 1.75f * 1.75f &&
                std::fabs(dhy) < 1.8f && e.attack_cd <= 0.0f) {
                e.attack_cd = 1.25f;
                if (st->invuln_timer <= 0.0f) {
                    st->hp -= 10.0f;
                    st->invuln_timer = 0.55f;
                    st->shake_timer = 0.25f;
                    st->shake_amp = 0.22f;
                    push_popup(st, st->hx, st->hy + 2.1f, st->hz, "-10 HP", 1.0f, 0.3f, 0.25f);
                    play_wav_3d_safe(ctx, st->assets.wav_hit, st->hx, st->hy, st->hz, 1.0f, 18.0f, 0.8f, GEAI_SFX_HIT);
                }
            }

            // Attack Sun Obelisk
            const float dox = kObeliskX - e.x;
            const float doz = kObeliskZ - e.z;
            if (e.kind == kEnemyObsidianGolem &&
                dox * dox + doz * doz < 2.6f * 2.6f && e.attack_cd <= 0.0f) {
                e.attack_cd = 1.45f;
                st->obelisk_hp -= 8.0f;
                push_popup(st, kObeliskX, kObeliskY + 3.4f, kObeliskZ, "-8 OBELISK", 1.0f, 0.55f, 0.22f);
                emit_event_safe(ctx, EV_IMPACT_FX, 0u, kObeliskX, kObeliskY + 1.5f, kObeliskZ, 0.8f);
            }
        }

        if (st->hp <= 0.0f || st->obelisk_hp <= 0.0f) {
            st->hp = (st->hp < 0.0f) ? 0.0f : st->hp;
            st->obelisk_hp = (st->obelisk_hp < 0.0f) ? 0.0f : st->obelisk_hp;
            st->game_over = 1u;
            persist_save(ctx, st);
            if (ctx->emit_sfx) {
                ctx->emit_sfx(ctx->render_user, GEAI_SFX_GAME_OVER, 0.9f, 1.0f);
            }
        }
    }

    // --------------------------------------------------------------------
    // Floating text & decal decay
    // --------------------------------------------------------------------
    for (uint32_t i = 0u; i < kMaxPopups; ++i) {
        FloatText& f = st->popups[i];
        if (!f.alive) continue;
        f.life += dt;
        f.y += f.vy * dt;
        if (f.life >= f.max_life) {
            f.alive = 0u;
        }
    }
    for (uint32_t i = 0u; i < kMaxDecals; ++i) {
        Decal& d = st->decals[i];
        if (!d.alive) continue;
        d.life -= dt;
        if (d.life <= 0.0f) {
            d.alive = 0u;
        }
    }

    st->astrolabe_angle = wrap_angle(st->astrolabe_angle + dt * 0.65f);

    // --------------------------------------------------------------------
    // Live Semantic Entity Telemetry
    // --------------------------------------------------------------------
    if (GEAI_HOST_HAS(ctx, report_entity_meta) && ctx->report_entity_meta) {
        GeaiEntityMeta hero_meta{ 1u, "SolarisHero", "hero", st->hx, st->hy, st->hz, 0.55f, st->hp, 1u };
        ctx->report_entity_meta(ctx->render_user, &hero_meta);

        GeaiEntityMeta ob_meta{ 2u, "SunObelisk", "objective", kObeliskX, kObeliskY, kObeliskZ, 1.4f, st->obelisk_hp, 2u };
        ctx->report_entity_meta(ctx->render_user, &ob_meta);

        for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
            const EnemyEntity& e = st->enemies[i];
            if (!e.alive) continue;
            GeaiEntityMeta em{
                e.id,
                (e.kind == kEnemySkyDrake) ? "SkyDrake" : "ObsidianGolem",
                "enemy",
                e.x, e.y, e.z,
                (e.kind == kEnemySkyDrake) ? 1.15f : 0.9f,
                e.hp,
                4u
            };
            ctx->report_entity_meta(ctx->render_user, &em);
        }
    }

    st->last_phys_tick = ctx->tick;
    return 0;
}

} // namespace solaris
