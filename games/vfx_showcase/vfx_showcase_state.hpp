#pragma once
// ============================================================================
// PyroForge VFX Showcase — Shared POD Persistent State (ABI v5.6)
// ============================================================================
// Demonstrates BEFORE (raw geometry, VFX OFF) vs AFTER (Particle Lab VFX ON)
// using the exact GeaiParticleEmitter3DDesc contract from geai/vfx_lab.hpp.
// Zero heap allocations in on_tick; strictly POD inside ctx->persistent_state.
// ============================================================================

#include "geai/module_api.h"
#include "geai/vfx_lab.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace vfx_showcase {

constexpr uint32_t kStateMagic   = 0x56465853u; // 'VFXS'
constexpr uint32_t kStateVersion = 1u;

constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

constexpr float kArenaHalfSize  = 9.0f;
constexpr float kArenaPlayLimit = 6.8f;

constexpr uint32_t kStationCount       = 4u;
constexpr uint32_t kStationEmitterMax  = 9u; // 3 fire + 2 portal + 2 sparks + 2 smoke
constexpr uint32_t kBlastEmitterCount  = 4u; // flash + fireball + debris + smoke
constexpr uint32_t kMaxDrones          = 4u;
constexpr uint32_t kMaxBolts           = 16u;
constexpr uint32_t kAutoToggleOnTick   = 80u;

struct Vec3 {
    float x;
    float y;
    float z;
};

// 4 elemental showcase pedestals framing the combat ring
constexpr Vec3 kStationPos[kStationCount] = {
    { -4.6f, 0.35f,  2.8f }, // 0: Fire Brazier (fire preset)
    {  4.6f, 0.35f,  2.8f }, // 1: Arcane Portal (magic_portal preset)
    { -4.6f, 0.35f, -2.8f }, // 2: Forge Anvil (sparks preset)
    {  4.6f, 0.35f, -2.8f }  // 3: Steam Vent (smoke preset)
};

struct Drone {
    float angle;
    float radius;
    float height;
    float speed;
    float x;
    float y;
    float z;
    float respawn_timer;
    float flash_timer;
    uint32_t alive;
};

struct Bolt {
    float x;
    float y;
    float z;
    float vx;
    float vy;
    float vz;
    float life;
    uint32_t active;
};

struct VfxShowcaseState {
    uint32_t magic;
    uint32_t version;
    uint32_t tick;
    uint32_t reload_count;
    uint32_t rng_state;

    // Live BEFORE / AFTER comparison toggle
    uint8_t vfx_enabled;
    uint8_t vfx_applied;
    uint8_t user_toggled_vfx;
    uint8_t prev_v_down;
    uint8_t prev_e_down;
    uint8_t pad2;
    uint8_t pad0;
    uint8_t pad1;

    // Player forge-knight state
    float px;
    float pz;
    float yaw;
    float fire_cooldown;
    float bob_phase;

    // Targets & projectiles
    Drone drones[kMaxDrones];
    Bolt bolts[kMaxBolts];

    // Host-side persistent 3D particle emitter handles
    uint32_t station_emitters[kStationEmitterMax];
    uint32_t blast_emitters[kBlastEmitterCount];
    uint32_t emitters_initialized;

    // Explosion dynamic point light flash
    float blast_x;
    float blast_y;
    float blast_z;
    float blast_light_timer;

    // Showcase telemetry
    uint32_t score;
    uint32_t blast_count;
};

static_assert(std::is_trivially_copyable_v<VfxShowcaseState>,
              "VfxShowcaseState must be trivially copyable for snapshot/hot-reload");

inline float clampf(float v, float lo, float hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float safe_dt(const GeaiHostContext* ctx) noexcept {
    if (!ctx || !std::isfinite(ctx->dt) || ctx->dt <= 0.0f) return 1.0f / 60.0f;
    return clampf(ctx->dt, 1.0f / 240.0f, 1.0f / 20.0f);
}

inline void log_line(const GeaiHostContext* ctx, const char* msg) noexcept {
    if (ctx && ctx->log_msg && msg) {
        ctx->log_msg(ctx->render_user, msg);
    }
}

inline void play_sfx(const GeaiHostContext* ctx, GeaiSfxId sfx_id, float x, float z, float gain, float pitch) noexcept {
    if (!ctx) return;
    if (ctx->emit_sfx_spatial) {
        ctx->emit_sfx_spatial(ctx->render_user, sfx_id, x, z, gain, pitch);
    } else if (ctx->emit_sfx) {
        ctx->emit_sfx(ctx->render_user, sfx_id, gain, pitch);
    }
}

// Row-major S * R * T matching Cyber Arena / DirectX 11 convention
struct Mat4 {
    float m[16];
};

inline Mat4 mat4_srt(float sx, float sy, float sz,
                     float rx, float ry, float rz,
                     float tx, float ty, float tz) noexcept {
    const float cx = std::cos(rx), sx_ = std::sin(rx);
    const float cy = std::cos(ry), sy_ = std::sin(ry);
    const float cz = std::cos(rz), sz_ = std::sin(rz);

    const float r00 = cy * cz + sy_ * sx_ * sz_;
    const float r01 = cz * sy_ * sx_ - cy * sz_;
    const float r02 = sy_ * cx;

    const float r10 = cx * sz_;
    const float r11 = cx * cz;
    const float r12 = -sx_;

    const float r20 = cy * sx_ * sz_ - sy_ * cz;
    const float r21 = sy_ * sz_ + cy * cz * sx_;
    const float r22 = cy * cx;

    Mat4 out{};
    out.m[0]  = r00 * sx; out.m[1]  = r10 * sx; out.m[2]  = r20 * sx; out.m[3]  = 0.0f;
    out.m[4]  = r01 * sy; out.m[5]  = r11 * sy; out.m[6]  = r21 * sy; out.m[7]  = 0.0f;
    out.m[8]  = r02 * sz; out.m[9]  = r12 * sz; out.m[10] = r22 * sz; out.m[11] = 0.0f;
    out.m[12] = tx;       out.m[13] = ty;       out.m[14] = tz;       out.m[15] = 1.0f;
    return out;
}

inline VfxShowcaseState* get_state(GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(VfxShowcaseState)) {
        return nullptr;
    }
    return reinterpret_cast<VfxShowcaseState*>(ctx->persistent_state);
}

inline const VfxShowcaseState* get_const_state(const GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(VfxShowcaseState)) {
        return nullptr;
    }
    return reinterpret_cast<const VfxShowcaseState*>(ctx->persistent_state);
}

inline void init_fresh_state(VfxShowcaseState* s) noexcept {
    std::memset(s, 0, sizeof(VfxShowcaseState));
    s->magic = kStateMagic;
    s->version = kStateVersion;
    s->rng_state = 0x51A7BEEFu;

    // Start OFF so headless strips & window startup show BEFORE -> AFTER clearly
    s->vfx_enabled = 0u;
    s->vfx_applied = 0u;
    s->user_toggled_vfx = 0u;

    s->px = 0.0f;
    s->pz = 1.8f;
    s->yaw = kPi;

    for (uint32_t i = 0u; i < kMaxDrones; ++i) {
        Drone& d = s->drones[i];
        d.angle = static_cast<float>(i) * (kTwoPi / static_cast<float>(kMaxDrones)) + 0.35f;
        d.radius = (i % 2u == 0u) ? 2.5f : 3.2f;
        d.height = 1.45f + 0.25f * static_cast<float>(i % 2u);
        d.speed = (i % 2u == 0u) ? 0.95f : -0.78f;
        d.x = std::cos(d.angle) * d.radius;
        d.y = d.height;
        d.z = std::sin(d.angle) * d.radius;
        d.alive = 1u;
    }
}

inline VfxShowcaseState* ensure_state(GeaiHostContext* ctx) noexcept {
    VfxShowcaseState* s = get_state(ctx);
    if (!s) return nullptr;
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
    }
    return s;
}

// ----------------------------------------------------------------------------
// Particle Lab Preset Builders (reusing geai::vfx::to_abi_emitter_desc)
// ----------------------------------------------------------------------------

inline GeaiParticleEmitter3DDesc make_station_emitter(uint32_t slot, uint32_t& out_mesh_id) noexcept {
    geai::vfx::VfxEmitterSpec spec{};
    out_mesh_id = 0xFFFFFFFFu; // billboard default

    switch (slot) {
        // Station 0: Fire Brazier (core_flame, embers, smoke_plume)
        case 0u: {
            spec.pos[0] = kStationPos[0].x; spec.pos[1] = 0.85f; spec.pos[2] = kStationPos[0].z;
            spec.dir[1] = 1.0f; spec.spread_deg = 20.0f;
            spec.speed_min = 1.3f; spec.speed_max = 2.4f;
            spec.life_min = 0.45f; spec.life_max = 0.85f;
            spec.size_start = 0.68f; spec.size_end = 0.12f;
            spec.gravity_y = 1.1f;
            spec.start_color[0] = 1.0f; spec.start_color[1] = 0.52f; spec.start_color[2] = 0.08f; spec.start_color[3] = 0.40f;
            spec.end_color[0] = 0.85f; spec.end_color[1] = 0.08f; spec.end_color[2] = 0.01f; spec.end_color[3] = 0.0f;
            spec.emit_rate = 44.0f;
            spec.additive = true;
            break;
        }
        case 1u: {
            spec.pos[0] = kStationPos[0].x; spec.pos[1] = 1.0f; spec.pos[2] = kStationPos[0].z;
            spec.dir[1] = 1.0f; spec.spread_deg = 34.0f;
            spec.speed_min = 2.0f; spec.speed_max = 4.0f;
            spec.life_min = 0.8f; spec.life_max = 1.5f;
            spec.size_start = 0.12f; spec.size_end = 0.03f;
            spec.gravity_y = 0.4f;
            spec.start_color[0] = 1.0f; spec.start_color[1] = 0.70f; spec.start_color[2] = 0.15f; spec.start_color[3] = 1.0f;
            spec.end_color[0] = 0.90f; spec.end_color[1] = 0.12f; spec.end_color[2] = 0.02f; spec.end_color[3] = 0.0f;
            spec.emit_rate = 22.0f;
            spec.additive = true;
            out_mesh_id = GEAI_MESH_CUBE;
            break;
        }
        case 2u: {
            spec.pos[0] = kStationPos[0].x; spec.pos[1] = 1.45f; spec.pos[2] = kStationPos[0].z;
            spec.dir[1] = 1.0f; spec.spread_deg = 24.0f;
            spec.speed_min = 0.8f; spec.speed_max = 1.4f;
            spec.life_min = 1.0f; spec.life_max = 1.8f;
            spec.size_start = 0.50f; spec.size_end = 1.15f;
            spec.gravity_y = 0.25f;
            spec.start_color[0] = 0.30f; spec.start_color[1] = 0.26f; spec.start_color[2] = 0.24f; spec.start_color[3] = 0.38f;
            spec.end_color[0] = 0.14f; spec.end_color[1] = 0.14f; spec.end_color[2] = 0.18f; spec.end_color[3] = 0.0f;
            spec.emit_rate = 14.0f;
            spec.additive = false;
            break;
        }

        // Station 1: Arcane Portal (spinning torus rings + mist)
        case 3u: {
            spec.pos[0] = kStationPos[1].x; spec.pos[1] = 1.55f; spec.pos[2] = kStationPos[1].z;
            spec.dir[1] = 0.2f; spec.dir[2] = 1.0f; spec.spread_deg = 180.0f;
            spec.speed_min = 0.45f; spec.speed_max = 1.55f;
            spec.life_min = 0.7f; spec.life_max = 1.3f;
            spec.size_start = 0.30f; spec.size_end = 0.07f;
            spec.gravity_y = 0.0f;
            spec.start_color[0] = 0.12f; spec.start_color[1] = 0.92f; spec.start_color[2] = 1.0f; spec.start_color[3] = 1.0f;
            spec.end_color[0] = 0.68f; spec.end_color[1] = 0.18f; spec.end_color[2] = 1.0f; spec.end_color[3] = 0.0f;
            spec.emit_rate = 20.0f;
            spec.additive = true;
            out_mesh_id = GEAI_MESH_TORUS;
            break;
        }
        case 4u: {
            spec.pos[0] = kStationPos[1].x; spec.pos[1] = 1.45f; spec.pos[2] = kStationPos[1].z;
            spec.dir[1] = 1.0f; spec.spread_deg = 135.0f;
            spec.speed_min = 0.6f; spec.speed_max = 1.8f;
            spec.life_min = 0.7f; spec.life_max = 1.25f;
            spec.size_start = 0.48f; spec.size_end = 0.92f;
            spec.gravity_y = 0.15f;
            spec.start_color[0] = 0.10f; spec.start_color[1] = 0.68f; spec.start_color[2] = 1.0f; spec.start_color[3] = 0.28f;
            spec.end_color[0] = 0.85f; spec.end_color[1] = 0.12f; spec.end_color[2] = 0.95f; spec.end_color[3] = 0.0f;
            spec.emit_rate = 26.0f;
            spec.additive = true;
            break;
        }

        // Station 2: Forge Anvil (hot sparks + glow)
        case 5u: {
            spec.pos[0] = kStationPos[2].x; spec.pos[1] = 1.05f; spec.pos[2] = kStationPos[2].z;
            spec.dir[0] = 0.15f; spec.dir[1] = 1.0f; spec.spread_deg = 52.0f;
            spec.speed_min = 3.0f; spec.speed_max = 6.8f;
            spec.life_min = 0.45f; spec.life_max = 1.05f;
            spec.size_start = 0.12f; spec.size_end = 0.03f;
            spec.gravity_y = -9.8f;
            spec.start_color[0] = 1.0f; spec.start_color[1] = 0.94f; spec.start_color[2] = 0.55f; spec.start_color[3] = 1.0f;
            spec.end_color[0] = 1.0f; spec.end_color[1] = 0.28f; spec.end_color[2] = 0.04f; spec.end_color[3] = 0.0f;
            spec.emit_rate = 48.0f;
            spec.additive = true;
            out_mesh_id = GEAI_MESH_CUBE;
            break;
        }
        case 6u: {
            spec.pos[0] = kStationPos[2].x; spec.pos[1] = 1.0f; spec.pos[2] = kStationPos[2].z;
            spec.dir[1] = 1.0f; spec.spread_deg = 180.0f;
            spec.speed_min = 0.1f; spec.speed_max = 0.45f;
            spec.life_min = 0.14f; spec.life_max = 0.30f;
            spec.size_start = 0.52f; spec.size_end = 0.18f;
            spec.start_color[0] = 1.0f; spec.start_color[1] = 0.78f; spec.start_color[2] = 0.32f; spec.start_color[3] = 0.35f;
            spec.end_color[0] = 1.0f; spec.end_color[1] = 0.35f; spec.end_color[2] = 0.08f; spec.end_color[3] = 0.0f;
            spec.emit_rate = 20.0f;
            spec.additive = true;
            break;
        }

        // Station 3: Steam Vent (billboard smoke + sphere puffs)
        case 7u: {
            spec.pos[0] = kStationPos[3].x; spec.pos[1] = 0.85f; spec.pos[2] = kStationPos[3].z;
            spec.dir[1] = 1.0f; spec.spread_deg = 22.0f;
            spec.speed_min = 1.0f; spec.speed_max = 1.9f;
            spec.life_min = 1.2f; spec.life_max = 2.1f;
            spec.size_start = 0.52f; spec.size_end = 1.45f;
            spec.gravity_y = 0.35f;
            spec.start_color[0] = 0.76f; spec.start_color[1] = 0.80f; spec.start_color[2] = 0.86f; spec.start_color[3] = 0.50f;
            spec.end_color[0] = 0.38f; spec.end_color[1] = 0.42f; spec.end_color[2] = 0.48f; spec.end_color[3] = 0.0f;
            spec.emit_rate = 24.0f;
            spec.additive = false;
            break;
        }
        default: {
            spec.pos[0] = kStationPos[3].x; spec.pos[1] = 0.95f; spec.pos[2] = kStationPos[3].z;
            spec.dir[1] = 1.0f; spec.spread_deg = 28.0f;
            spec.speed_min = 1.1f; spec.speed_max = 2.1f;
            spec.life_min = 0.9f; spec.life_max = 1.7f;
            spec.size_start = 0.24f; spec.size_end = 0.58f;
            spec.gravity_y = 0.25f;
            spec.start_color[0] = 0.64f; spec.start_color[1] = 0.68f; spec.start_color[2] = 0.74f; spec.start_color[3] = 0.72f;
            spec.end_color[0] = 0.35f; spec.end_color[1] = 0.38f; spec.end_color[2] = 0.42f; spec.end_color[3] = 0.10f;
            spec.emit_rate = 12.0f;
            spec.additive = false;
            out_mesh_id = GEAI_MESH_SPHERE;
            break;
        }
    }

    return geai::vfx::to_abi_emitter_desc(spec, 0u, out_mesh_id);
}

inline GeaiParticleEmitter3DDesc make_blast_emitter(uint32_t layer, uint32_t& out_mesh_id) noexcept {
    geai::vfx::VfxEmitterSpec spec{};
    spec.emit_rate = 0.0f; // burst-only
    out_mesh_id = 0xFFFFFFFFu;

    switch (layer) {
        case 0u: // flash_core
            spec.spread_deg = 180.0f;
            spec.speed_min = 0.4f; spec.speed_max = 2.0f;
            spec.life_min = 0.20f; spec.life_max = 0.42f;
            spec.size_start = 1.0f; spec.size_end = 2.0f;
            spec.start_color[0] = 1.0f; spec.start_color[1] = 0.65f; spec.start_color[2] = 0.16f; spec.start_color[3] = 0.36f;
            spec.end_color[0] = 0.95f; spec.end_color[1] = 0.14f; spec.end_color[2] = 0.02f; spec.end_color[3] = 0.0f;
            spec.additive = true;
            break;
        case 1u: // fireball spheres
            spec.spread_deg = 180.0f;
            spec.speed_min = 2.2f; spec.speed_max = 5.4f;
            spec.life_min = 0.45f; spec.life_max = 0.95f;
            spec.size_start = 0.48f; spec.size_end = 0.10f;
            spec.gravity_y = -1.6f;
            spec.start_color[0] = 1.0f; spec.start_color[1] = 0.56f; spec.start_color[2] = 0.12f; spec.start_color[3] = 1.0f;
            spec.end_color[0] = 0.48f; spec.end_color[1] = 0.08f; spec.end_color[2] = 0.02f; spec.end_color[3] = 0.0f;
            spec.additive = false;
            out_mesh_id = GEAI_MESH_SPHERE;
            break;
        case 2u: // tumbling debris cubes
            spec.dir[1] = 1.0f; spec.spread_deg = 80.0f;
            spec.speed_min = 3.6f; spec.speed_max = 8.4f;
            spec.life_min = 0.75f; spec.life_max = 1.45f;
            spec.size_start = 0.24f; spec.size_end = 0.12f;
            spec.gravity_y = -9.8f;
            spec.start_color[0] = 0.98f; spec.start_color[1] = 0.52f; spec.start_color[2] = 0.18f; spec.start_color[3] = 1.0f;
            spec.end_color[0] = 0.22f; spec.end_color[1] = 0.18f; spec.end_color[2] = 0.18f; spec.end_color[3] = 0.8f;
            spec.additive = false;
            out_mesh_id = GEAI_MESH_CUBE;
            break;
        default: // rising shock smoke
            spec.dir[1] = 1.0f; spec.spread_deg = 95.0f;
            spec.speed_min = 1.0f; spec.speed_max = 2.8f;
            spec.life_min = 0.85f; spec.life_max = 1.55f;
            spec.size_start = 0.65f; spec.size_end = 1.55f;
            spec.gravity_y = 0.6f;
            spec.start_color[0] = 0.42f; spec.start_color[1] = 0.34f; spec.start_color[2] = 0.30f; spec.start_color[3] = 0.46f;
            spec.end_color[0] = 0.14f; spec.end_color[1] = 0.14f; spec.end_color[2] = 0.18f; spec.end_color[3] = 0.0f;
            spec.additive = false;
            break;
    }

    return geai::vfx::to_abi_emitter_desc(spec, 0u, out_mesh_id);
}

} // namespace vfx_showcase
