// ============================================================================
// Bastion Cove 3D — Combat, Rigid-Body Physics3D, Explosions & Wave Progression
// ============================================================================

#include "../bastion_cove_state.hpp"

namespace bastion_cove {
namespace {

constexpr uint32_t kLayerStatic     = 1u << 0;
constexpr uint32_t kLayerProps      = 1u << 1;
constexpr uint32_t kLayerProjectile = 1u << 2;

constexpr uint32_t kSaveMagic = 0x42435631u; // "BCV1"

constexpr float kCannonRadius   = 0.26f;
constexpr float kMortarRadius   = 0.38f;

uint64_t g_seen_host_tick = 0xFFFFFFFFFFFFFFFFull;

struct HighScoreSave {
    uint32_t magic;
    uint32_t highscore;
};

struct BlastReq {
    float x, y, z;
    float radius;
    float dmg;
    float impulse;
    uint32_t direct_prop_body;
    uint8_t is_keg;
    uint8_t is_mortar;
    uint8_t pad[2];
};

float maxf(float a, float b) noexcept {
    return (a > b) ? a : b;
}

float minf(float a, float b) noexcept {
    return (a < b) ? a : b;
}

float wrap_angle(float a) noexcept {
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

void emit_event(GeaiHostContext* ctx, uint32_t type_id,
                float a, float b, float c, float d,
                uint64_t payload = 0ULL) noexcept {
    if (ctx->publish_event == nullptr) return;
    GeaiEvent ev{};
    ev.type_id = type_id;
    ev.sender_id = 0x4243u;
    ev.a = a;
    ev.b = b;
    ev.c = c;
    ev.d = d;
    ev.payload = payload;
    (void)ctx->publish_event(ctx->event_user, &ev);
}

void play_sfx_3d(GeaiHostContext* ctx, GeaiSfxId sfx,
                 float wx, float wz, float vol, float pitch) noexcept {
    if (ctx->emit_sfx_spatial != nullptr) {
        ctx->emit_sfx_spatial(ctx->render_user, sfx, wx, wz, vol, pitch);
    } else if (ctx->emit_sfx != nullptr) {
        ctx->emit_sfx(ctx->render_user, sfx, vol, pitch);
    }
}

void spawn_popup(CoveState& st, uint8_t kind,
                 float x, float y, float z,
                 uint32_t value,
                 float r, float g, float b) noexcept {
    const uint32_t idx = st.popup_cursor % kMaxPopups;
    st.popup_cursor = (st.popup_cursor + 1u) % kMaxPopups;
    FloatPopup& p = st.popups[idx];
    p.active = 1u;
    p.kind = kind;
    p.pad[0] = 0u;
    p.pad[1] = 0u;
    p.x = x;
    p.y = y;
    p.z = z;
    p.vy = (kind == kPopBoom) ? 2.4f : 1.75f;
    p.max_life = (kind == kPopBoom) ? 1.15f : 0.90f;
    p.life = p.max_life;
    p.value = value;
    p.r = r;
    p.g = g;
    p.b = b;
}

void spawn_scorch(CoveState& st, float x, float z, float size) noexcept {
    const uint32_t idx = st.decal_cursor % kMaxDecals;
    st.decal_cursor = (st.decal_cursor + 1u) % kMaxDecals;
    ScorchDecal3D& d = st.decals[idx];
    d.active = 1u;
    d.pad[0] = 0u;
    d.pad[1] = 0u;
    d.pad[2] = 0u;
    d.x = x;
    d.y = island_ground_height(x, z) + 0.03f;
    d.z = z;
    d.size = size;
    d.rot_y = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
    d.alpha = 0.88f;
}

void persist_highscore_if_beaten(GeaiHostContext* ctx, CoveState& st) noexcept {
    if (st.score <= st.highscore) {
        return;
    }
    st.highscore = st.score;
    if (GEAI_HOST_HAS(ctx, save_write) && ctx->save_write != nullptr) {
        HighScoreSave data{};
        data.magic = kSaveMagic;
        data.highscore = st.highscore;
        (void)ctx->save_write(ctx->render_user, "bastion_cove_hs", &data, sizeof(data));
    }
}

void load_highscore_once(GeaiHostContext* ctx, CoveState& st) noexcept {
    if (st.save_loaded != 0u) return;
    st.save_loaded = 1u;
    if (!GEAI_HOST_HAS(ctx, save_read) || ctx->save_read == nullptr) {
        return;
    }
    HighScoreSave data{};
    size_t got = 0u;
    if (ctx->save_read(ctx->render_user, "bastion_cove_hs", &data, sizeof(data), &got) == 0) {
        if (got == sizeof(HighScoreSave) && data.magic == kSaveMagic) {
            if (data.highscore > st.highscore) {
                st.highscore = data.highscore;
            }
        } else if (got == sizeof(uint32_t)) {
            uint32_t legacy = 0u;
            std::memcpy(&legacy, &data, sizeof(uint32_t));
            if (legacy > st.highscore && legacy < 100000000u) {
                st.highscore = legacy;
            }
        }
    }
}

void update_audio_env(GeaiHostContext* ctx, const CoveState& st, bool apply_reverb) noexcept {
    if (GEAI_HOST_HAS(ctx, set_audio_listener_3d) && ctx->set_audio_listener_3d != nullptr) {
        GeaiAudioListener3D listener{};
        if (st.cam_init != 0u) {
            listener.px = st.cam_x;
            listener.py = st.cam_y;
            listener.pz = st.cam_z;
            float fx = st.cam_tx - st.cam_x;
            float fy = st.cam_ty - st.cam_y;
            float fz = st.cam_tz - st.cam_z;
            const float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
            if (fl > 1e-4f) {
                fx /= fl; fy /= fl; fz /= fl;
            } else {
                fx = 0.0f; fy = 0.0f; fz = -1.0f;
            }
            listener.fx = fx;
            listener.fy = fy;
            listener.fz = fz;
        } else {
            listener.px = st.hx;
            listener.py = st.hy + 1.4f;
            listener.pz = st.hz;
            listener.fx = std::sin(st.hyaw);
            listener.fy = 0.0f;
            listener.fz = std::cos(st.hyaw);
        }
        listener.vx = st.hvx;
        listener.vy = st.hvy;
        listener.vz = st.hvz;
        listener.ux = 0.0f;
        listener.uy = 1.0f;
        listener.uz = 0.0f;
        ctx->set_audio_listener_3d(ctx->render_user, &listener);
    }

    if (apply_reverb && GEAI_HOST_HAS(ctx, set_audio_reverb) && ctx->set_audio_reverb != nullptr) {
        ctx->set_audio_reverb(ctx->render_user, 0.45f, 0.55f, 0.22f);
    }
}

void rebuild_physics_world(GeaiHostContext* ctx, CoveState& st) noexcept {
    st.phys_dirty = 0u;
    if (!GEAI_HOST_HAS(ctx, physics_3d_clear) || !GEAI_HOST_HAS(ctx, physics_3d_add_box) ||
        ctx->physics_3d_clear == nullptr || ctx->physics_3d_add_box == nullptr) {
        st.ground_body_id = kInvalidBodyId;
        for (uint32_t i = 0u; i < kMaxProps; ++i) st.props[i].body_id = kInvalidBodyId;
        for (uint32_t i = 0u; i < kMaxProjectiles; ++i) st.projectiles[i].body_id = kInvalidBodyId;
        return;
    }

    void* u = ctx->render_user;
    ctx->physics_3d_clear(u);

    // Static island terrain, ramp steps, fortress courtyard, lighthouse keep & watchtowers.
    st.ground_body_id = ctx->physics_3d_add_box(u, -17.0f, -2.0f, -15.0f,  17.0f,  0.0f,   0.0f, kLayerStatic);
    (void)ctx->physics_3d_add_box(u,  -2.2f, -1.0f, -24.0f,   2.2f,  0.15f, -13.0f, kLayerStatic);
    (void)ctx->physics_3d_add_box(u, -11.5f, -2.0f,   5.5f,  11.5f,  1.8f,   16.5f, kLayerStatic);
    (void)ctx->physics_3d_add_box(u,  -2.1f,  1.8f,  11.7f,   2.1f, 12.0f,   15.9f, kLayerStatic);
    // Flanking watchtower bases
    (void)ctx->physics_3d_add_box(u, -10.35f, 1.8f,  11.85f, -7.65f, 8.5f,   14.55f, kLayerStatic);
    (void)ctx->physics_3d_add_box(u,   7.65f, 1.8f,  11.85f, 10.35f, 8.5f,   14.55f, kLayerStatic);
    // 3 stepped ramp slabs (0.45m rise each) so character_3d_move_and_slide walks smoothly up!
    (void)ctx->physics_3d_add_box(u, -4.0f, -1.0f, 0.0f,  4.0f, 0.45f, 1.85f, kLayerStatic);
    (void)ctx->physics_3d_add_box(u, -4.0f, -1.0f, 1.80f, 4.0f, 0.90f, 3.65f, kLayerStatic);
    (void)ctx->physics_3d_add_box(u, -4.0f, -1.0f, 3.60f, 4.0f, 1.35f, 5.55f, kLayerStatic);

    // Destructible props: static-until-hit for rock-solid stacking & determinism.
    const bool has_dyn = GEAI_HOST_HAS(ctx, physics_3d_add_dynamic_box) &&
                         ctx->physics_3d_add_dynamic_box != nullptr;
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        DestructProp3D& p = st.props[i];
        p.body_id = kInvalidBodyId;
        if (p.active == 0u) continue;
        if (p.sleeping != 0u || !has_dyn) {
            p.body_id = ctx->physics_3d_add_box(u,
                                                p.x - p.hx, p.y - p.hy, p.z - p.hz,
                                                p.x + p.hx, p.y + p.hy, p.z + p.hz,
                                                kLayerProps);
        } else {
            p.body_id = ctx->physics_3d_add_dynamic_box(u,
                                                        p.x, p.y, p.z,
                                                        p.hx, p.hy, p.hz,
                                                        p.mass, kLayerProps);
            if (p.body_id != kInvalidBodyId &&
                GEAI_HOST_HAS(ctx, physics_3d_set_body_vel) &&
                ctx->physics_3d_set_body_vel != nullptr) {
                (void)ctx->physics_3d_set_body_vel(u, p.body_id, p.vx, p.vy, p.vz);
            }
        }
    }

    // Active cannonballs & mortar shells (dynamic spheres with swept-sphere CCD).
    if (GEAI_HOST_HAS(ctx, physics_3d_add_sphere) && ctx->physics_3d_add_sphere != nullptr) {
        for (uint32_t i = 0u; i < kMaxProjectiles; ++i) {
            Projectile3D& pr = st.projectiles[i];
            pr.body_id = kInvalidBodyId;
            if (pr.active == 0u) continue;
            const float rad = (pr.is_mortar != 0u) ? kMortarRadius : kCannonRadius;
            const float mass = (pr.is_mortar != 0u) ? 5.5f : 2.8f;
            pr.body_id = ctx->physics_3d_add_sphere(u, pr.x, pr.y, pr.z, rad, mass, kLayerProjectile);
            if (pr.body_id != kInvalidBodyId &&
                GEAI_HOST_HAS(ctx, physics_3d_set_body_vel) &&
                ctx->physics_3d_set_body_vel != nullptr) {
                (void)ctx->physics_3d_set_body_vel(u, pr.body_id, pr.vx, pr.vy, pr.vz);
            }
        }
    }
}

void wake_prop(GeaiHostContext* ctx, DestructProp3D& p) noexcept {
    if (p.active == 0u || p.sleeping == 0u) return;
    p.sleeping = 0u;
    p.rest_timer = 0.0f;
    if (!GEAI_HOST_HAS(ctx, physics_3d_add_dynamic_box) ||
        ctx->physics_3d_add_dynamic_box == nullptr) {
        return;
    }
    void* u = ctx->render_user;
    if (p.body_id != kInvalidBodyId &&
        GEAI_HOST_HAS(ctx, physics_3d_remove_body) &&
        ctx->physics_3d_remove_body != nullptr) {
        (void)ctx->physics_3d_remove_body(u, p.body_id);
        p.body_id = kInvalidBodyId;
    }
    p.body_id = ctx->physics_3d_add_dynamic_box(u,
                                                p.x, p.y, p.z,
                                                p.hx, p.hy, p.hz,
                                                p.mass, kLayerProps);
}

void wake_props_above(GeaiHostContext* ctx, CoveState& st, float x, float y, float z) noexcept {
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        DestructProp3D& q = st.props[i];
        if (q.active == 0u || q.sleeping == 0u) continue;
        const float dx = q.x - x;
        const float dz = q.z - z;
        if (dx * dx + dz * dz < 1.35f * 1.35f && q.y > y + 0.1f && q.y < y + 2.6f) {
            wake_prop(ctx, q);
        }
    }
}

void remove_body_safe(GeaiHostContext* ctx, uint32_t& body_id) noexcept {
    if (body_id == kInvalidBodyId) return;
    if (GEAI_HOST_HAS(ctx, physics_3d_remove_body) && ctx->physics_3d_remove_body != nullptr) {
        (void)ctx->physics_3d_remove_body(ctx->render_user, body_id);
    }
    body_id = kInvalidBodyId;
}

void clamp_actor_to_island(float prev_z, float& x, float& z, float margin) noexcept {
    const float max_z = 15.2f - margin;
    const float min_z = -23.4f + margin;
    z = clampf(z, min_z, max_z);

    if (z < -13.2f) {
        x = clampf(x, -2.0f + margin, 2.0f - margin);
    } else if (z >= kRampEndZ) {
        x = clampf(x, -10.8f + margin, 10.8f - margin);
        // Keep clear of Lighthouse masonry base at (0, 13.8), radius ~2.1m.
        const float lx = x - kLighthouseX;
        const float lz = z - kLighthouseZ;
        const float min_lh = 2.15f + margin;
        const float d2 = lx * lx + lz * lz;
        if (d2 < min_lh * min_lh && d2 > 1e-6f) {
            const float d = std::sqrt(d2);
            x = kLighthouseX + (lx / d) * min_lh;
            z = kLighthouseZ + (lz / d) * min_lh;
        }
    } else if (z > 0.0f && std::fabs(x) > kRampHalfW - margin) {
        if (prev_z <= 0.05f) {
            z = 0.0f;
            x = clampf(x, -14.2f + margin, 14.2f - margin);
        } else {
            x = clampf(x, -kRampHalfW + margin, kRampHalfW - margin);
        }
    } else {
        x = clampf(x, -14.2f + margin, 14.2f - margin);
    }
}

void fire_projectile(GeaiHostContext* ctx, CoveState& st, uint8_t is_mortar) noexcept {
    int slot = -1;
    for (uint32_t i = 0u; i < kMaxProjectiles; ++i) {
        if (st.projectiles[i].active == 0u) {
            slot = static_cast<int>(i);
            break;
        }
    }
    if (slot < 0) return;

    float aim_dx = st.aim_tx - st.hx;
    float aim_dz = st.aim_tz - st.hz;
    const float aim_d = std::sqrt(aim_dx * aim_dx + aim_dz * aim_dz);
    if (aim_d > 0.25f) {
        st.hyaw = std::atan2(aim_dx, aim_dz);
    }

    const float fwd_x = std::sin(st.hyaw);
    const float fwd_z = std::cos(st.hyaw);
    const float mx = st.hx + fwd_x * 0.92f;
    const float my = st.hy + 0.35f;
    const float mz = st.hz + fwd_z * 0.92f;

    const float dx = st.aim_tx - mx;
    const float dy = (st.aim_ty + 0.40f) - my;
    const float dz = st.aim_tz - mz;
    const float d_xz = maxf(std::sqrt(dx * dx + dz * dz), 1.5f);

    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    if (is_mortar != 0u) {
        const float t_est = clampf(d_xz / 14.5f, 0.55f, 1.45f);
        vx = dx / t_est;
        vz = dz / t_est;
        vy = (dy - 0.5f * kGravity * t_est * t_est) / t_est;
    } else {
        const float speed = 28.0f;
        const float t_est = clampf(d_xz / speed, 0.08f, 1.35f);
        vx = (dx / d_xz) * speed;
        vz = (dz / d_xz) * speed;
        vy = clampf((dy - 0.5f * kGravity * t_est * t_est) / t_est, -8.0f, 16.0f);
    }

    Projectile3D& pr = st.projectiles[slot];
    pr.active = 1u;
    pr.is_mortar = is_mortar;
    pr.pad[0] = 0u;
    pr.pad[1] = 0u;
    pr.body_id = kInvalidBodyId;
    pr.x = mx;
    pr.y = my;
    pr.z = mz;
    pr.vx = vx;
    pr.vy = vy;
    pr.vz = vz;
    pr.life = (is_mortar != 0u) ? 4.0f : 3.5f;

    if (GEAI_HOST_HAS(ctx, physics_3d_add_sphere) && ctx->physics_3d_add_sphere != nullptr) {
        const float rad = (is_mortar != 0u) ? kMortarRadius : kCannonRadius;
        const float mass = (is_mortar != 0u) ? 5.5f : 2.8f;
        pr.body_id = ctx->physics_3d_add_sphere(ctx->render_user, mx, my, mz, rad, mass, kLayerProjectile);
        if (pr.body_id != kInvalidBodyId &&
            GEAI_HOST_HAS(ctx, physics_3d_set_body_vel) &&
            ctx->physics_3d_set_body_vel != nullptr) {
            (void)ctx->physics_3d_set_body_vel(ctx->render_user, pr.body_id, vx, vy, vz);
        }
    }

    if (is_mortar != 0u) {
        st.mortar_cd = kMortarCooldown;
        st.recoil_timer = 0.26f;
        st.camera_shake = maxf(st.camera_shake, 0.36f);
        play_sfx_3d(ctx, GEAI_SFX_SHOOT, mx, mz, 0.95f, 0.58f);
    } else {
        st.fire_cd = kCannonCooldown;
        st.recoil_timer = 0.16f;
        st.camera_shake = maxf(st.camera_shake, 0.22f);
        play_sfx_3d(ctx, GEAI_SFX_SHOOT, mx, mz, 0.72f, 0.92f + rand_range(st.rng_state, -0.06f, 0.08f));
    }

    emit_event(ctx, kEvtCannonFire, mx, my, mz, is_mortar != 0u ? 1.0f : 0.0f, static_cast<uint64_t>(is_mortar));
}

void process_blast_queue(GeaiHostContext* ctx, CoveState& st,
                         BlastReq* queue, uint32_t& head, uint32_t& tail,
                         uint32_t cap) noexcept {
    while (head < tail) {
        const BlastReq b = queue[head++];

        if (b.is_keg != 0u || b.is_mortar != 0u) {
            spawn_scorch(st, b.x, b.z, b.is_keg != 0u ? 3.2f : 2.6f);
            st.blast_x = b.x;
            st.blast_y = b.y + 0.45f;
            st.blast_z = b.z;
            st.blast_intensity = 1.0f;
            st.camera_shake = clampf(st.camera_shake + (b.is_keg != 0u ? 0.55f : 0.42f), 0.0f, 1.0f);
            play_sfx_3d(ctx, GEAI_SFX_EXPLOSION, b.x, b.z, b.is_keg != 0u ? 1.0f : 0.88f,
                        b.is_keg != 0u ? 0.82f : 0.95f);
        } else {
            st.blast_x = b.x;
            st.blast_y = b.y + 0.25f;
            st.blast_z = b.z;
            st.blast_intensity = maxf(st.blast_intensity, 0.65f);
            st.camera_shake = clampf(st.camera_shake + 0.20f, 0.0f, 1.0f);
            play_sfx_3d(ctx, GEAI_SFX_EXPLOSION, b.x, b.z, 0.55f, 1.25f);
        }

        if (b.is_keg != 0u) {
            emit_event(ctx, kEvtKegExplode, b.x, b.y, b.z, b.radius);
            spawn_popup(st, kPopBoom, b.x, b.y + 1.4f, b.z, 0u, 1.0f, 0.62f, 0.14f);
        }

        // Affect destructible props with real Physics3D wakeup & rotational impulses.
        for (uint32_t i = 0u; i < kMaxProps; ++i) {
            DestructProp3D& p = st.props[i];
            if (p.active == 0u) continue;
            const float dx = p.x - b.x;
            const float dy = p.y - b.y;
            const float dz = p.z - b.z;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            const bool is_direct = (b.direct_prop_body != kInvalidBodyId && p.body_id == b.direct_prop_body);
            if (!is_direct && dist > b.radius + 0.65f) continue;

            wake_prop(ctx, p);
            const float falloff = is_direct ? 1.0f : clampf(1.0f - 0.55f * (dist / maxf(b.radius, 0.1f)), 0.25f, 1.0f);
            const float dmg = b.dmg * falloff;
            p.hp -= dmg;
            p.hit_flash = 0.22f;

            // Off-center impulse causes dramatic crate/keg tumbling & rotation!
            float dir_x = (dist > 1e-3f) ? (dx / dist) : rand_range(st.rng_state, -0.5f, 0.5f);
            float dir_z = (dist > 1e-3f) ? (dz / dist) : rand_range(st.rng_state, -0.5f, 0.5f);
            const float hlen = std::sqrt(dir_x * dir_x + dir_z * dir_z);
            if (hlen > 1e-3f) {
                dir_x /= hlen;
                dir_z /= hlen;
            }
            const float imp_mag = b.impulse * falloff;
            if (p.body_id != kInvalidBodyId &&
                GEAI_HOST_HAS(ctx, physics_3d_apply_impulse_at_point) &&
                ctx->physics_3d_apply_impulse_at_point != nullptr) {
                (void)ctx->physics_3d_apply_impulse_at_point(ctx->render_user,
                                                             p.body_id,
                                                             dir_x * imp_mag,
                                                             (0.65f + (is_direct ? 0.2f : 0.35f)) * imp_mag,
                                                             dir_z * imp_mag,
                                                             p.x - dir_x * 0.22f,
                                                             p.y - 0.18f,
                                                             p.z - dir_z * 0.22f);
            } else {
                const float inv_m = 1.0f / maxf(p.mass, 0.5f);
                p.vx += dir_x * imp_mag * inv_m;
                p.vy += 0.65f * imp_mag * inv_m;
                p.vz += dir_z * imp_mag * inv_m;
            }

            if (p.hp <= 0.0f) {
                const float px = p.x;
                const float py = p.y;
                const float pz = p.z;
                const uint8_t kind = p.kind;
                remove_body_safe(ctx, p.body_id);
                p.active = 0u;
                wake_props_above(ctx, st, px, py, pz);
                emit_event(ctx, kEvtPropBreak, px, py, pz, static_cast<float>(kind), static_cast<uint64_t>(kind));

                if (kind == kPropPowderKeg) {
                    if (tail < cap) {
                        BlastReq chain{};
                        chain.x = px;
                        chain.y = py;
                        chain.z = pz;
                        chain.radius = 5.4f;
                        chain.dmg = 110.0f;
                        chain.impulse = 105.0f;
                        chain.direct_prop_body = kInvalidBodyId;
                        chain.is_keg = 1u;
                        chain.is_mortar = 0u;
                        queue[tail++] = chain;
                    }
                    st.score += 50u;
                    spawn_popup(st, kPopScore, px, py + 0.9f, pz, 50u, 1.0f, 0.85f, 0.32f);
                } else if (kind == kPropChest) {
                    st.gold += 100u;
                    st.score += 100u;
                    spawn_popup(st, kPopGold, px, py + 1.0f, pz, 100u, 1.0f, 0.84f, 0.16f);
                    play_sfx_3d(ctx, GEAI_SFX_PICKUP, px, pz, 0.85f, 1.08f);
                } else {
                    const uint32_t pts = (kind == kPropMerlon) ? 25u : 15u;
                    st.score += pts;
                    spawn_popup(st, kPopScore, px, py + 0.8f, pz, pts, 0.95f, 0.90f, 0.72f);
                }
            }
        }

        // Affect Skeleton Pirate Raiders with damage & knockback.
        for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
            Raider3D& r = st.raiders[i];
            if (r.active == 0u) continue;
            const float dx = r.x - b.x;
            const float dy = (r.y + 0.9f) - b.y;
            const float dz = r.z - b.z;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            const float hit_pad = (r.kind == kRaiderBrute) ? 0.9f : 0.7f;
            if (dist > b.radius + hit_pad) continue;

            const float falloff = clampf(1.0f - 0.50f * (dist / maxf(b.radius, 0.1f)), 0.35f, 1.0f);
            const float dmg = b.dmg * falloff;
            r.hp -= dmg;
            r.hit_flash = 0.24f;
            if (dist > 1e-3f) {
                const float kb = (b.is_keg != 0u ? 4.2f : 2.1f) * falloff;
                const float prev_z = r.z;
                r.x += (dx / dist) * kb * 0.18f;
                r.z += (dz / dist) * kb * 0.18f;
                clamp_actor_to_island(prev_z, r.x, r.z, 0.45f);
                r.y = island_ground_height(r.x, r.z);
            }

            emit_event(ctx, kEvtRaiderHit, r.x, r.y + 1.0f, r.z, dmg);
            spawn_popup(st, kPopDamage, r.x, r.y + 2.0f, r.z,
                        static_cast<uint32_t>(dmg + 0.5f), 1.0f, 0.35f, 0.22f);

            if (r.hp <= 0.0f) {
                const float rx = r.x;
                const float ry = r.y;
                const float rz = r.z;
                const uint8_t rkind = r.kind;
                r.active = 0u;
                const uint32_t pts = (rkind == kRaiderBrute) ? 240u : (rkind == kRaiderSapper ? 160u : 120u);
                const uint32_t gld = (rkind == kRaiderBrute) ? 35u  : (rkind == kRaiderSapper ? 25u  : 18u);
                st.score += pts;
                st.gold += gld;
                spawn_popup(st, kPopScore, rx, ry + 1.5f, rz, pts, 1.0f, 0.94f, 0.55f);
                spawn_popup(st, kPopGold, rx + 0.35f, ry + 2.1f, rz, gld, 1.0f, 0.80f, 0.18f);
                emit_event(ctx, kEvtRaiderDefeat, rx, ry + 0.9f, rz, static_cast<float>(rkind),
                           static_cast<uint64_t>(rkind));
                play_sfx_3d(ctx, GEAI_SFX_HIT, rx, rz, 0.85f, rkind == kRaiderBrute ? 0.68f : 1.02f);
            }
        }
    }
}

} // namespace

void bc_reset_host_tick_tracker() noexcept {
    g_seen_host_tick = 0xFFFFFFFFFFFFFFFFull;
}

int bc_tick_combat_physics(GeaiHostContext* ctx) {
    CoveState* st = get_state(ctx);
    if (!st) return -1;

    load_highscore_once(ctx, *st);

    if (st->req_restart != 0u) {
        init_fresh_state(*st);
    }

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.1f) ? ctx->dt : kFixedDt;
    void* u = ctx->render_user;

    // Rebuild static+dynamic Physics3D world on init, hot-reload, restart, or snapshot rollback.
    const bool host_jumped = (g_seen_host_tick != 0xFFFFFFFFFFFFFFFFull &&
                              g_seen_host_tick + 1ULL != ctx->tick);
    const bool needs_rebuild = (st->phys_dirty != 0u) || host_jumped ||
                               (ctx->tick > 0u && st->last_phys_tick + 1ULL != ctx->tick);
    if (needs_rebuild) {
        rebuild_physics_world(ctx, *st);
    }
    g_seen_host_tick = ctx->tick;

    update_audio_env(ctx, *st, needs_rebuild || ctx->tick == 0u);

    // Advance simulation clock & rotating lighthouse beacon even during end screens.
    st->time_sec += dt;
    st->beacon_angle += dt * 1.15f;
    if (st->beacon_angle > 2.0f * kPi) {
        st->beacon_angle -= 2.0f * kPi;
    }

    st->blast_intensity = maxf(0.0f, st->blast_intensity - dt * 3.8f);
    st->camera_shake = maxf(0.0f, st->camera_shake - dt * 2.4f);
    st->hit_vignette = maxf(0.0f, st->hit_vignette - dt * 2.2f);
    st->fire_cd = maxf(0.0f, st->fire_cd - dt);
    st->mortar_cd = maxf(0.0f, st->mortar_cd - dt);
    st->recoil_timer = maxf(0.0f, st->recoil_timer - dt);
    st->dash_timer = maxf(0.0f, st->dash_timer - dt);

    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        if (st->props[i].hit_flash > 0.0f) {
            st->props[i].hit_flash = maxf(0.0f, st->props[i].hit_flash - dt);
        }
    }
    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        if (st->raiders[i].hit_flash > 0.0f) {
            st->raiders[i].hit_flash = maxf(0.0f, st->raiders[i].hit_flash - dt);
        }
        if (st->raiders[i].attack_cd > 0.0f) {
            st->raiders[i].attack_cd = maxf(0.0f, st->raiders[i].attack_cd - dt);
        }
    }
    for (uint32_t i = 0u; i < kMaxPopups; ++i) {
        FloatPopup& fp = st->popups[i];
        if (fp.active == 0u) continue;
        fp.y += fp.vy * dt;
        fp.vy *= (1.0f - 1.2f * dt);
        fp.life -= dt;
        if (fp.life <= 0.0f) {
            fp.active = 0u;
        }
    }

    if (st->game_over != 0u || st->victory != 0u) {
        persist_highscore_if_beaten(ctx, *st);
        st->last_phys_tick = ctx->tick;
        return 0;
    }

    // Hero dash, movement, jump & character_3d_move_and_slide.
    if (st->req_dash != 0u && st->dash_timer <= 0.0f) {
        st->dash_timer = 0.24f;
        play_sfx_3d(ctx, GEAI_SFX_DASH, st->hx, st->hz, 0.72f, 1.05f);
        emit_event(ctx, kEvtHeroDash, st->hx, st->hy, st->hz, st->hyaw);
    }

    float move_dx = st->move_x;
    float move_dz = st->move_z;
    const float mlen = std::sqrt(move_dx * move_dx + move_dz * move_dz);
    if (st->dash_timer > 0.0f && mlen < 0.05f) {
        move_dx = std::sin(st->hyaw);
        move_dz = std::cos(st->hyaw);
    }

    const float target_speed = (st->dash_timer > 0.0f) ? kHeroDashSpeed : kHeroSpeed;
    st->hvx = move_dx * target_speed;
    st->hvz = move_dz * target_speed;

    if (st->req_jump != 0u && st->grounded != 0u) {
        st->hvy = 10.2f;
        st->grounded = 0u;
    }

    const float prev_hz = st->hz;
    if (GEAI_HOST_HAS(ctx, character_3d_move_and_slide) &&
        ctx->character_3d_move_and_slide != nullptr) {
        GeaiCharMoveResult3D move_res{};
        if (ctx->character_3d_move_and_slide(u,
                                             st->hx, st->hy, st->hz,
                                             st->hvx, st->hvy, st->hvz,
                                             kHeroRadius, kHeroHalfHeight,
                                             dt, kGravity, 0.55f,
                                             kLayerStatic | kLayerProps,
                                             &move_res) != 0) {
            st->hx = move_res.x;
            st->hy = move_res.y;
            st->hz = move_res.z;
            st->hvx = move_res.vx;
            st->hvz = move_res.vz;
            st->hvy = move_res.vy;
            st->grounded = (move_res.grounded != 0u) ? 1u : 0u;
        }
    } else {
        st->hvy += kGravity * dt;
        st->hx += st->hvx * dt;
        st->hy += st->hvy * dt;
        st->hz += st->hvz * dt;
    }

    clamp_actor_to_island(prev_hz, st->hx, st->hz, kHeroRadius);
    const float char_hy = kHeroHalfHeight + kHeroRadius;
    const float floor_y = island_ground_height(st->hx, st->hz) + char_hy;
    if (st->hy < floor_y) {
        st->hy = floor_y;
        if (st->hvy < 0.0f) st->hvy = 0.0f;
        st->grounded = 1u;
    }

    // Smooth hero facing toward aim point when targeting/firing, else movement direction.
    float desired_yaw = st->hyaw;
    const float hspeed = std::sqrt(st->hvx * st->hvx + st->hvz * st->hvz);
    if (st->req_fire != 0u || st->req_mortar != 0u ||
        st->recoil_timer > 0.05f || st->has_aim_hit != 0u) {
        const float ax = st->aim_tx - st->hx;
        const float az = st->aim_tz - st->hz;
        if (ax * ax + az * az > 0.04f) {
            desired_yaw = std::atan2(ax, az);
        }
    } else if (hspeed > 0.45f) {
        desired_yaw = std::atan2(st->hvx, st->hvz);
    }
    const float dyaw = wrap_angle(desired_yaw - st->hyaw);
    st->hyaw = wrap_angle(st->hyaw + dyaw * clampf(dt * 14.0f, 0.0f, 1.0f));

    if (hspeed > 0.25f && st->grounded != 0u) {
        st->run_phase += dt * (hspeed * 1.45f);
    }

    // Cannonball & mortar firing.
    if (st->req_mortar != 0u && st->mortar_cd <= 0.0f) {
        fire_projectile(ctx, *st, 1u);
    } else if (st->req_fire != 0u && st->fire_cd <= 0.0f) {
        fire_projectile(ctx, *st, 0u);
    }

    // Step Physics3D (2 deterministic sub-steps when projectiles or awake props exist).
    bool has_dyn_work = false;
    for (uint32_t i = 0u; i < kMaxProjectiles; ++i) {
        if (st->projectiles[i].active != 0u) {
            has_dyn_work = true;
            break;
        }
    }
    if (!has_dyn_work) {
        for (uint32_t i = 0u; i < kMaxProps; ++i) {
            if (st->props[i].active != 0u && st->props[i].sleeping == 0u) {
                has_dyn_work = true;
                break;
            }
        }
    }

    BlastReq blast_q[16]{};
    uint32_t blast_head = 0u;
    uint32_t blast_tail = 0u;

    if (has_dyn_work && GEAI_HOST_HAS(ctx, physics_3d_step) && ctx->physics_3d_step != nullptr) {
        ctx->physics_3d_step(u, dt * 0.5f, kGravity);
        ctx->physics_3d_step(u, dt * 0.5f, kGravity);

        if (GEAI_HOST_HAS(ctx, physics_3d_poll_contacts) &&
            ctx->physics_3d_poll_contacts != nullptr) {
            GeaiPhysicsContact3D contacts[128]{};
            const uint32_t n_c = ctx->physics_3d_poll_contacts(u, contacts, 128u);
            for (uint32_t ci = 0u; ci < n_c; ++ci) {
                const GeaiPhysicsContact3D& c = contacts[ci];
                int proj_idx = -1;
                uint32_t other_body = kInvalidBodyId;
                for (uint32_t pi = 0u; pi < kMaxProjectiles; ++pi) {
                    const Projectile3D& pr = st->projectiles[pi];
                    if (pr.active == 0u || pr.body_id == kInvalidBodyId) continue;
                    if (c.body_a == pr.body_id) {
                        proj_idx = static_cast<int>(pi);
                        other_body = c.body_b;
                        break;
                    }
                    if (c.body_b == pr.body_id) {
                        proj_idx = static_cast<int>(pi);
                        other_body = c.body_a;
                        break;
                    }
                }
                if (proj_idx < 0) continue;

                // Ignore projectile-vs-projectile contacts.
                bool other_is_proj = false;
                for (uint32_t pi = 0u; pi < kMaxProjectiles; ++pi) {
                    if (st->projectiles[pi].active != 0u &&
                        st->projectiles[pi].body_id == other_body) {
                        other_is_proj = true;
                        break;
                    }
                }
                if (other_is_proj) continue;

                Projectile3D& pr = st->projectiles[proj_idx];
                if (blast_tail < 16u) {
                    BlastReq req{};
                    req.x = c.px;
                    req.y = c.py;
                    req.z = c.pz;
                    req.radius = (pr.is_mortar != 0u) ? 4.6f : 2.2f;
                    req.dmg = (pr.is_mortar != 0u) ? 78.0f : 55.0f;
                    req.impulse = (pr.is_mortar != 0u) ? 82.0f : 48.0f;
                    req.direct_prop_body = other_body;
                    req.is_keg = 0u;
                    req.is_mortar = pr.is_mortar;
                    blast_q[blast_tail++] = req;
                }
                remove_body_safe(ctx, pr.body_id);
                pr.active = 0u;
            }
        }
    }

    // Sync active projectiles & check raider/ground/water impacts.
    for (uint32_t i = 0u; i < kMaxProjectiles; ++i) {
        Projectile3D& pr = st->projectiles[i];
        if (pr.active == 0u) continue;
        pr.life -= dt;

        if (pr.body_id != kInvalidBodyId &&
            GEAI_HOST_HAS(ctx, physics_3d_get_body_pos) &&
            ctx->physics_3d_get_body_pos != nullptr) {
            float px = pr.x, py = pr.y, pz = pr.z;
            if (ctx->physics_3d_get_body_pos(u, pr.body_id, &px, &py, &pz) != 0) {
                pr.vx = (px - pr.x) / dt;
                pr.vy = (py - pr.y) / dt;
                pr.vz = (pz - pr.z) / dt;
                pr.x = px;
                pr.y = py;
                pr.z = pz;
            }
        } else {
            pr.vy += kGravity * dt;
            pr.x += pr.vx * dt;
            pr.y += pr.vy * dt;
            pr.z += pr.vz * dt;
        }

        const float rad = (pr.is_mortar != 0u) ? kMortarRadius : kCannonRadius;
        bool detonate = (pr.life <= 0.0f) || (pr.y <= kWaterY + rad * 0.5f);
        if (!detonate && pr.x >= -15.5f && pr.x <= 15.5f && pr.z >= -24.0f && pr.z <= 16.0f) {
            if (pr.y <= island_ground_height(pr.x, pr.z) + rad * 0.85f) {
                detonate = true;
            }
        }

        if (!detonate) {
            for (uint32_t ri = 0u; ri < kMaxRaiders; ++ri) {
                const Raider3D& r = st->raiders[ri];
                if (r.active == 0u) continue;
                const float dx = pr.x - r.x;
                const float dz = pr.z - r.z;
                const float hr = rad + ((r.kind == kRaiderBrute) ? 0.85f : 0.65f);
                if (dx * dx + dz * dz <= hr * hr && pr.y >= r.y - 0.1f && pr.y <= r.y + 2.05f) {
                    detonate = true;
                    break;
                }
            }
        }

        if (detonate) {
            if (blast_tail < 16u) {
                BlastReq req{};
                req.x = pr.x;
                req.y = pr.y;
                req.z = pr.z;
                req.radius = (pr.is_mortar != 0u) ? 4.6f : 2.2f;
                req.dmg = (pr.is_mortar != 0u) ? 78.0f : 55.0f;
                req.impulse = (pr.is_mortar != 0u) ? 82.0f : 48.0f;
                req.direct_prop_body = kInvalidBodyId;
                req.is_keg = 0u;
                req.is_mortar = pr.is_mortar;
                blast_q[blast_tail++] = req;
            }
            remove_body_safe(ctx, pr.body_id);
            pr.active = 0u;
        }
    }

    // Resolve explosions & chained powder keg detonations iteratively.
    if (blast_tail > blast_head) {
        process_blast_queue(ctx, *st, blast_q, blast_head, blast_tail, 16u);
    }

    // Sync awake destructible props (position + Physics3D quaternion rotation).
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        DestructProp3D& p = st->props[i];
        if (p.active == 0u || p.sleeping != 0u) continue;
        if (p.body_id != kInvalidBodyId &&
            GEAI_HOST_HAS(ctx, physics_3d_get_body_pos) &&
            ctx->physics_3d_get_body_pos != nullptr) {
            float px = p.x, py = p.y, pz = p.z;
            if (ctx->physics_3d_get_body_pos(u, p.body_id, &px, &py, &pz) != 0) {
                p.vx = (px - p.x) / dt;
                p.vy = (py - p.y) / dt;
                p.vz = (pz - p.z) / dt;
                p.x = px;
                p.y = py;
                p.z = pz;
            }
            if (GEAI_HOST_HAS(ctx, physics_3d_get_body_rot) &&
                ctx->physics_3d_get_body_rot != nullptr) {
                (void)ctx->physics_3d_get_body_rot(u, p.body_id, &p.qx, &p.qy, &p.qz, &p.qw);
            }
        } else {
            p.vy += kGravity * dt;
            p.x += p.vx * dt;
            p.y += p.vy * dt;
            p.z += p.vz * dt;
            const float floor_p = island_ground_height(p.x, p.z) + p.hy;
            if (p.x >= -15.5f && p.x <= 15.5f && p.z >= -24.0f && p.z <= 16.0f && p.y < floor_p) {
                p.y = floor_p;
                p.vy = 0.0f;
                p.vx *= 0.72f;
                p.vz *= 0.72f;
            }
        }

        if (p.y < kWaterY - 0.35f) {
            emit_event(ctx, kEvtPropBreak, p.x, kWaterY, p.z, static_cast<float>(p.kind),
                       static_cast<uint64_t>(p.kind));
            remove_body_safe(ctx, p.body_id);
            p.active = 0u;
        }
    }

    // Integrate Skeleton Pirate Raiders & handle melee / Sapper beacon attacks.
    uint32_t active_raiders = 0u;
    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        Raider3D& r = st->raiders[i];
        if (r.active == 0u) continue;
        ++active_raiders;

        const float prev_rz = r.z;
        r.x += r.vx * dt;
        r.z += r.vz * dt;
        clamp_actor_to_island(prev_rz, r.x, r.z, 0.45f);
        r.y = island_ground_height(r.x, r.z);

        const float rspeed = std::sqrt(r.vx * r.vx + r.vz * r.vz);
        r.anim_phase += dt * (rspeed * 1.6f + 1.2f);

        const float dhx = st->hx - r.x;
        const float dhz = st->hz - r.z;
        const float dh_sq = dhx * dhx + dhz * dhz;
        const float dhy = std::fabs((st->hy - char_hy) - r.y);

        const float dkx = kLighthouseX - r.x;
        const float dkz = kLighthouseZ - r.z;
        const float dk_sq = dkx * dkx + dkz * dkz;

        if (r.kind == kRaiderSapper && dk_sq < 3.4f * 3.4f) {
            const float rx = r.x;
            const float ry = r.y;
            const float rz = r.z;
            r.active = 0u;
            --active_raiders;
            const float dmg = 28.0f;
            st->lighthouse_hp = maxf(0.0f, st->lighthouse_hp - dmg);
            st->camera_shake = clampf(st->camera_shake + 0.50f, 0.0f, 1.0f);
            st->hit_vignette = clampf(st->hit_vignette + 0.45f, 0.0f, 1.0f);
            spawn_scorch(*st, rx, rz, 2.8f);
            emit_event(ctx, kEvtKegExplode, rx, ry + 0.8f, rz, 4.2f);
            emit_event(ctx, kEvtBeaconHit, kLighthouseX, kLighthouseY + 2.2f, kLighthouseZ - 1.5f, dmg);
            play_sfx_3d(ctx, GEAI_SFX_EXPLOSION, rx, rz, 0.95f, 0.85f);
            continue;
        }

        if (r.attack_cd <= 0.0f) {
            const float dmg = (r.kind == kRaiderBrute) ? 18.0f : (r.kind == kRaiderSapper ? 16.0f : 10.0f);
            if (dh_sq < 1.58f * 1.58f && dhy < 1.85f) {
                st->hp = maxf(0.0f, st->hp - dmg);
                st->hit_vignette = clampf(st->hit_vignette + 0.55f, 0.0f, 1.0f);
                st->camera_shake = clampf(st->camera_shake + 0.35f, 0.0f, 1.0f);
                r.attack_cd = 1.05f;
                play_sfx_3d(ctx, GEAI_SFX_HIT, st->hx, st->hz, 0.88f, 0.85f);
            } else if (dk_sq < 3.4f * 3.4f) {
                st->lighthouse_hp = maxf(0.0f, st->lighthouse_hp - dmg);
                st->hit_vignette = clampf(st->hit_vignette + 0.30f, 0.0f, 1.0f);
                st->camera_shake = clampf(st->camera_shake + 0.28f, 0.0f, 1.0f);
                r.attack_cd = 1.20f;
                emit_event(ctx, kEvtBeaconHit, kLighthouseX, kLighthouseY + 2.2f, kLighthouseZ - 1.5f, dmg);
                play_sfx_3d(ctx, GEAI_SFX_HIT, kLighthouseX, kLighthouseZ, 0.85f, 0.72f);
            }
        }
    }

    if (st->hp <= 0.0f || st->lighthouse_hp <= 0.0f) {
        st->game_over = 1u;
        play_sfx_3d(ctx, GEAI_SFX_GAME_OVER, st->hx, st->hz, 0.95f, 1.0f);
    } else if (st->wave_spawns_left == 0u && active_raiders == 0u) {
        emit_event(ctx, kEvtWaveClear, static_cast<float>(st->wave), 0.0f, 0.0f, 0.0f);
        play_sfx_3d(ctx, GEAI_SFX_LEVEL_UP, st->hx, st->hz, 0.90f, 1.0f);
        st->score += 250u * st->wave;
        st->gold += 40u * st->wave;
        if (st->wave >= kMaxWaves) {
            st->victory = 1u;
        } else {
            st->wave += 1u;
            st->wave_spawns_left = 4u + st->wave * 2u;
            st->spawn_timer = 1.5f;
            st->hp = minf(st->max_hp, st->hp + 25.0f);
            st->lighthouse_hp = minf(st->lighthouse_max_hp, st->lighthouse_hp + 20.0f);
            spawn_wave_props(*st);
            st->phys_dirty = 1u;
        }
    }

    persist_highscore_if_beaten(ctx, *st);
    st->last_phys_tick = ctx->tick;
    return 0;
}

} // namespace bastion_cove
