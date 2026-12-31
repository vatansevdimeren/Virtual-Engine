// ============================================================================
// Bastion Cove 3D — 3D NavMesh Builder, Wave Spawner & Skeleton Raider AI
// ============================================================================

#include "../bastion_cove_state.hpp"

namespace bastion_cove {
namespace {

void add_nav_quad(GeaiHostContext* ctx,
                  float x0, float y0, float z0,
                  float x1, float y1, float z1,
                  float x2, float y2, float z2,
                  float x3, float y3, float z3) noexcept {
    const float verts[12] = {
        x0, y0, z0,
        x1, y1, z1,
        x2, y2, z2,
        x3, y3, z3
    };
    (void)ctx->nav_3d_add_poly(ctx->render_user, verts, 4u);
}

void build_island_navmesh(GeaiHostContext* ctx) noexcept {
    if (!GEAI_HOST_HAS(ctx, nav_3d_clear) || !GEAI_HOST_HAS(ctx, nav_3d_add_poly) ||
        ctx->nav_3d_clear == nullptr || ctx->nav_3d_add_poly == nullptr) {
        return;
    }

    ctx->nav_3d_clear(ctx->render_user);

    // Exact welded edges (0.0f gap < 0.01f weld_eps) with zero T-junctions:
    // Pier strip (X [-2..2], Z [-24..-13.5]) -> meets beach seam at Y = 0.0f.
    add_nav_quad(ctx,
                 -2.0f, 0.15f, -24.0f,
                  2.0f, 0.15f, -24.0f,
                  2.0f, 0.0f,  -13.5f,
                 -2.0f, 0.0f,  -13.5f);

    // Beach cove strips (X [-14..14], Z [-13.5..0.0], Y = 0.0f).
    static constexpr float kBeachX[6] = { -14.0f, -4.0f, -2.0f, 2.0f, 4.0f, 14.0f };
    for (uint32_t i = 0u; i < 5u; ++i) {
        add_nav_quad(ctx,
                     kBeachX[i],      kBeachY, -13.5f,
                     kBeachX[i + 1u], kBeachY, -13.5f,
                     kBeachX[i + 1u], kBeachY,   0.0f,
                     kBeachX[i],      kBeachY,   0.0f);
    }

    // Sloped entry ramp strips (X [-4..4], Z [0.0..5.5], Y: 0.0 -> 1.8f).
    static constexpr float kRampX[4] = { -4.0f, -2.0f, 2.0f, 4.0f };
    for (uint32_t i = 0u; i < 3u; ++i) {
        add_nav_quad(ctx,
                     kRampX[i],      kBeachY,     kRampStartZ,
                     kRampX[i + 1u], kBeachY,     kRampStartZ,
                     kRampX[i + 1u], kCourtyardY, kRampEndZ,
                     kRampX[i],      kCourtyardY, kRampEndZ);
    }

    // Fortress courtyard front apron (X [-10..10], Z [5.5..11.6], Y = 1.8f).
    static constexpr float kCourtX[6] = { -10.0f, -4.0f, -2.0f, 2.0f, 4.0f, 10.0f };
    for (uint32_t i = 0u; i < 5u; ++i) {
        add_nav_quad(ctx,
                     kCourtX[i],      kCourtyardY, kRampEndZ,
                     kCourtX[i + 1u], kCourtyardY, kRampEndZ,
                     kCourtX[i + 1u], kCourtyardY, 11.6f,
                     kCourtX[i],      kCourtyardY, 11.6f);
    }

    // Fortress courtyard wings flanking the Lighthouse Keep base (omits [-2..2] x [11.6..15.0]).
    for (uint32_t i = 0u; i < 5u; ++i) {
        if (i == 2u) continue;
        add_nav_quad(ctx,
                     kCourtX[i],      kCourtyardY, 11.6f,
                     kCourtX[i + 1u], kCourtyardY, 11.6f,
                     kCourtX[i + 1u], kCourtyardY, 15.0f,
                     kCourtX[i],      kCourtyardY, 15.0f);
    }
}

float raider_base_speed(uint8_t kind, uint32_t wave) noexcept {
    const float w = static_cast<float>(wave > 0u ? wave - 1u : 0u);
    switch (kind) {
    case kRaiderBrute:  return 2.25f + 0.12f * w;
    case kRaiderSapper: return 4.15f + 0.18f * w;
    default:            return 3.10f + 0.16f * w;
    }
}

float raider_max_hp(uint8_t kind, uint32_t wave) noexcept {
    const float w = static_cast<float>(wave > 0u ? wave - 1u : 0u);
    switch (kind) {
    case kRaiderBrute:  return 88.0f + 16.0f * w;
    case kRaiderSapper: return 36.0f + 6.0f * w;
    default:            return 42.0f + 8.0f * w;
    }
}

int spawn_raider(CoveState& st, uint8_t kind, float x, float y, float z) noexcept {
    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        Raider3D& r = st.raiders[i];
        if (r.active != 0u) continue;
        std::memset(&r, 0, sizeof(Raider3D));
        r.active = 1u;
        r.kind = kind;
        r.x = x;
        r.y = y;
        r.z = z;
        r.yaw = 0.0f; // Faces +Z toward beach/ramp/fortress
        r.max_hp = raider_max_hp(kind, st.wave);
        r.hp = r.max_hp;
        r.anim_phase = rand_range(st.rng_state, 0.0f, 2.0f * kPi);
        r.attack_cd = 0.4f;
        r.repath_timer = 0.0f;
        return static_cast<int>(i);
    }
    return -1;
}

void pick_spawn_pos(CoveState& st, float& out_x, float& out_y, float& out_z) noexcept {
    const float lane = rand01(st.rng_state);
    if (lane < 0.50f) {
        out_x = rand_range(st.rng_state, -1.25f, 1.25f);
        out_z = rand_range(st.rng_state, -21.0f, -17.0f);
        out_y = 0.15f;
    } else if (lane < 0.75f) {
        out_x = rand_range(st.rng_state, -10.8f, -8.8f);
        out_z = rand_range(st.rng_state, -11.8f, -9.8f);
        out_y = kBeachY;
    } else {
        out_x = rand_range(st.rng_state, 8.8f, 10.8f);
        out_z = rand_range(st.rng_state, -11.8f, -9.8f);
        out_y = kBeachY;
    }
}

uint8_t pick_raider_kind(CoveState& st) noexcept {
    const float roll = rand01(st.rng_state);
    if (st.wave <= 1u) {
        return (roll < 0.25f) ? kRaiderSapper : kRaiderDeckhand;
    }
    if (roll < 0.26f) return kRaiderBrute;
    if (roll < 0.52f) return kRaiderSapper;
    return kRaiderDeckhand;
}

void refresh_raider_path(GeaiHostContext* ctx,
                         Raider3D& r,
                         float gx, float gy, float gz,
                         float jitter) noexcept {
    r.wp_count = 0u;
    r.wp_idx = 0u;
    r.repath_timer = 0.55f + jitter;

    if (!GEAI_HOST_HAS(ctx, nav_3d_find_path) || ctx->nav_3d_find_path == nullptr) {
        return;
    }

    float pts[kMaxWaypoints * 3u]{};
    const uint32_t count = ctx->nav_3d_find_path(ctx->render_user,
                                                 r.x, r.y, r.z,
                                                 gx, gy, gz,
                                                 pts, kMaxWaypoints);
    if (count == 0u) {
        return;
    }

    const uint32_t start_idx = (count >= 2u) ? 1u : 0u;
    uint8_t out_n = 0u;
    for (uint32_t i = start_idx; i < count && out_n < kMaxWaypoints; ++i) {
        r.wp_x[out_n] = pts[i * 3u + 0u];
        r.wp_z[out_n] = pts[i * 3u + 2u];
        ++out_n;
    }
    r.wp_count = out_n;
    r.wp_idx = 0u;
}

} // namespace

int bc_tick_raider_nav_ai(GeaiHostContext* ctx) {
    CoveState* st = get_state(ctx);
    if (!st) return -1;

    // Rebuild 3D NavMesh on init, hot-reload, or restart.
    if (st->nav_dirty != 0u || ctx->tick == 0u) {
        build_island_navmesh(ctx);
        st->nav_dirty = 0u;
    }

    if (st->game_over != 0u || st->victory != 0u) {
        for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
            st->raiders[i].vx = 0.0f;
            st->raiders[i].vz = 0.0f;
        }
        return 0;
    }

    const float dt = (ctx->dt > 0.0f && ctx->dt < 0.1f) ? ctx->dt : kFixedDt;

    uint32_t active_count = 0u;
    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        if (st->raiders[i].active != 0u) {
            ++active_count;
        }
    }

    // Opening wave: spawn 2 raiders immediately on tick 0/1 so frame 1 looks alive!
    if (st->wave == 1u && st->time_sec < 0.05f && active_count == 0u && st->wave_spawns_left >= 2u) {
        const int idx0 = spawn_raider(*st, kRaiderDeckhand, 0.0f, 0.15f, -17.5f);
        const int idx1 = spawn_raider(*st, kRaiderDeckhand, -8.8f, kBeachY, -10.5f);
        if (idx0 >= 0) {
            --st->wave_spawns_left;
            ++active_count;
        }
        if (idx1 >= 0) {
            --st->wave_spawns_left;
            ++active_count;
        }
        st->spawn_timer = 2.4f;
    } else if (st->wave_spawns_left > 0u && active_count < kMaxRaiders) {
        st->spawn_timer -= dt;
        if (st->spawn_timer <= 0.0f) {
            float sx = 0.0f, sy = 0.0f, sz = 0.0f;
            pick_spawn_pos(*st, sx, sy, sz);
            const uint8_t kind = pick_raider_kind(*st);
            if (spawn_raider(*st, kind, sx, sy, sz) >= 0) {
                --st->wave_spawns_left;
                ++active_count;
            }
            const float w = static_cast<float>(st->wave > 0u ? st->wave - 1u : 0u);
            st->spawn_timer = clampf(2.85f - 0.35f * w, 1.15f, 2.85f);
        }
    }

    const float keep_x = kLighthouseX;
    const float keep_y = kLighthouseY;
    const float keep_z = kLighthouseZ - 2.2f;

    // Steer active raiders using 3D NavMesh waypoints + gentle crowd separation.
    for (uint32_t i = 0u; i < kMaxRaiders; ++i) {
        Raider3D& r = st->raiders[i];
        if (r.active == 0u) continue;

        const float dhx = st->hx - r.x;
        const float dhz = st->hz - r.z;
        const float dist_hero = std::sqrt(dhx * dhx + dhz * dhz);

        const float dkx = keep_x - r.x;
        const float dkz = keep_z - r.z;
        const float dist_keep = std::sqrt(dkx * dkx + dkz * dkz);

        const float engage_hero_r = (r.kind == kRaiderBrute) ? 10.5f : 8.5f;
        const bool target_hero = (r.kind != kRaiderSapper) &&
                                 (dist_hero < engage_hero_r) &&
                                 (dist_keep > 3.8f || dist_hero < 4.5f);

        const float gx = target_hero ? st->hx : keep_x;
        const float gz = target_hero ? st->hz : keep_z;
        const float gy = island_ground_height(gx, gz);

        r.repath_timer -= dt;
        if (r.repath_timer <= 0.0f || r.wp_count == 0u) {
            refresh_raider_path(ctx, r, gx, gy, gz, rand_range(st->rng_state, 0.0f, 0.25f));
        }

        // Advance past reached waypoints.
        while (r.wp_idx < r.wp_count) {
            const float wx = r.wp_x[r.wp_idx] - r.x;
            const float wz = r.wp_z[r.wp_idx] - r.z;
            if (wx * wx + wz * wz <= 1.15f * 1.15f) {
                ++r.wp_idx;
            } else {
                break;
            }
        }

        // Fallback directly to goal if nav_3d_find_path returned 0 points or path exhausted.
        float tx = gx;
        float tz = gz;
        if (r.wp_idx < r.wp_count) {
            tx = r.wp_x[r.wp_idx];
            tz = r.wp_z[r.wp_idx];
        }

        float dir_x = tx - r.x;
        float dir_z = tz - r.z;
        const float dlen = std::sqrt(dir_x * dir_x + dir_z * dir_z);
        if (dlen > 1e-4f) {
            dir_x /= dlen;
            dir_z /= dlen;
        } else {
            dir_x = 0.0f;
            dir_z = 0.0f;
        }

        // Crowd separation keeps raiders fanned out up the ramp and beach.
        float sep_x = 0.0f;
        float sep_z = 0.0f;
        for (uint32_t j = 0u; j < kMaxRaiders; ++j) {
            if (j == i || st->raiders[j].active == 0u) continue;
            const float sx = r.x - st->raiders[j].x;
            const float sz = r.z - st->raiders[j].z;
            const float s2 = sx * sx + sz * sz;
            constexpr float kSepR = 1.65f;
            if (s2 > 1e-4f && s2 < kSepR * kSepR) {
                const float sd = std::sqrt(s2);
                const float w = (kSepR - sd) / kSepR;
                sep_x += (sx / sd) * w;
                sep_z += (sz / sd) * w;
            }
        }

        float steer_x = dir_x + sep_x * 0.85f;
        float steer_z = dir_z + sep_z * 0.85f;
        const float slen = std::sqrt(steer_x * steer_x + steer_z * steer_z);
        if (slen > 1e-4f) {
            steer_x /= slen;
            steer_z /= slen;
        }

        const float stop_dist = target_hero ? 1.35f : 2.55f;
        const float goal_dist = target_hero ? dist_hero : dist_keep;
        const float speed = (goal_dist <= stop_dist) ? 0.0f : raider_base_speed(r.kind, st->wave);

        r.vx = steer_x * speed;
        r.vz = steer_z * speed;

        if (goal_dist <= stop_dist) {
            const float fx = gx - r.x;
            const float fz = gz - r.z;
            if (fx * fx + fz * fz > 1e-4f) {
                r.yaw = std::atan2(fx, fz);
            }
        } else if (slen > 1e-4f) {
            r.yaw = std::atan2(steer_x, steer_z);
        }
    }

    (void)keep_y;
    return 0;
}

} // namespace bastion_cove
