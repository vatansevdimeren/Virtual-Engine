// ============================================================================
// Aegis Bastion 3D — Comprehensive ABI v5.0 Showcase Gameplay Module
// ============================================================================

#include "aegis_bastion_state.hpp"

#ifndef GEAI_AEGIS_BASTION_SEPARATE_TUS
#include "systems/world_sim.cpp"
#include "systems/enemy_ai.cpp"
#include "systems/player_ctrl.cpp"
#include "systems/fx_lighting.cpp"
#include "systems/world_render.cpp"
#include "systems/tactical_hud.cpp"
#endif

namespace aegis_bastion {

constexpr uint32_t kSystemCount = 6u;

static const GeaiSystemManifest kSystemManifests[kSystemCount] = {
    {
        "world_sim",
        "agent-world-sim",
        GEAI_PHASE_INPUT,
        0u,
        GEAI_COMP_COLLIDER | GEAI_COMP_CAMERA | GEAI_COMP_AUDIO,
        nullptr,
        "games/aegis_bastion/systems/world_sim.cpp",
        &ab_tick_world_sim,
        "wave_started",
        nullptr
    },
    {
        "enemy_ai",
        "agent-enemy-ai",
        GEAI_PHASE_AI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_COLLIDER | GEAI_COMP_AI,
        GEAI_COMP_AI | GEAI_COMP_VELOCITY | GEAI_COMP_HEALTH | GEAI_COMP_AUDIO,
        "world_sim",
        "games/aegis_bastion/systems/enemy_ai.cpp",
        &ab_tick_enemy_ai,
        "player_damage",
        nullptr
    },
    {
        "player_ctrl",
        "agent-player-ctrl",
        GEAI_PHASE_SIMULATION,
        GEAI_COMP_COLLIDER | GEAI_COMP_CAMERA | GEAI_COMP_AI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY | GEAI_COMP_AUDIO,
        "world_sim,enemy_ai",
        "games/aegis_bastion/systems/player_ctrl.cpp",
        &ab_tick_player_ctrl,
        "shot_fired,enemy_hit,enemy_killed,explosion",
        nullptr
    },
    {
        "fx_lighting",
        "agent-fx-lighting",
        GEAI_PHASE_POST_PHYSICS,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_AI,
        GEAI_COMP_LIGHT | GEAI_COMP_PARTICLES,
        "player_ctrl,enemy_ai",
        "games/aegis_bastion/systems/fx_lighting.cpp,games/aegis_bastion/shaders/aegis_bastion.hlsl",
        &ab_tick_fx_lighting,
        nullptr,
        "shot_fired,enemy_hit,enemy_killed,explosion"
    },
    {
        "world_render",
        "agent-world-render",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_AI | GEAI_COMP_LIGHT | GEAI_COMP_PARTICLES | GEAI_COMP_CAMERA,
        GEAI_COMP_CAMERA,
        "fx_lighting",
        "games/aegis_bastion/systems/world_render.cpp",
        &ab_tick_world_render,
        nullptr,
        nullptr
    },
    {
        "tactical_hud",
        "agent-tactical-hud",
        GEAI_PHASE_UI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY | GEAI_COMP_AI,
        GEAI_COMP_UI,
        "world_render",
        "games/aegis_bastion/systems/tactical_hud.cpp",
        &ab_tick_tactical_hud,
        nullptr,
        nullptr
    },
};

static const GeaiSystemManifest* ab_get_manifest(uint32_t index) {
    if (index >= kSystemCount) return nullptr;
    return &kSystemManifests[index];
}

static int ab_on_init(GeaiHostContext* ctx) {
    AegisState* st = get_state(ctx);
    if (st == nullptr) return 1;

    std::memset(st, 0, sizeof(AegisState));
    for (uint32_t i = 0u; i < kMaxProps; ++i) st->props[i].phys_body_id = kInvalidBodyId;
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) st->enemies[i].phys_body_id = kInvalidBodyId;
    for (uint32_t i = 0u; i < kMaxGrenades; ++i) st->grenades[i].phys_body_id = kInvalidBodyId;
    st->initialized = 1u;
    st->rng_state = 0xAE615B05u;
    st->wave = 1u;
    st->px = 0.0f;
    st->py = 1.6f;
    st->pz = 14.5f;
    st->pyaw = kPi; // Face toward central bastion core
    st->ppitch = -0.06f;
    st->player_max_hp = 100.0f;
    st->player_hp = 100.0f;
    st->player_max_shield = 60.0f;
    st->player_shield = 60.0f;
    st->grounded = 1u;
    st->third_person = 1u;
    {
        const float fx = std::sin(st->pyaw);
        const float fz = std::cos(st->pyaw);
        st->cam_x = st->px - fx * 9.5f;
        st->cam_y = st->py + 5.8f;
        st->cam_z = st->pz - fz * 9.5f;
        st->cam_tx = st->px + fx * 6.0f;
        st->cam_ty = st->py + 1.0f;
        st->cam_tz = st->pz + fz * 6.0f;
    }

    if (GEAI_HOST_HAS(ctx, set_window_title) && ctx->set_window_title != nullptr) {
        ctx->set_window_title(ctx->render_user, "Aegis Bastion 3D — Virtual Engine v10.0.1 / ABI v5.0");
    }
    return 0;
}

static int ab_on_tick(GeaiHostContext* ctx) {
    if (ab_tick_world_sim(ctx) != 0) return 1;
    if (ab_tick_enemy_ai(ctx) != 0) return 1;
    if (ab_tick_player_ctrl(ctx) != 0) return 1;
    if (ab_tick_fx_lighting(ctx) != 0) return 1;
    if (ab_tick_world_render(ctx) != 0) return 1;
    if (ab_tick_tactical_hud(ctx) != 0) return 1;
    return 0;
}

static int ab_on_hot_reload(GeaiHostContext* ctx) {
    AegisState* st = get_state(ctx);
    if (st == nullptr) return 1;
    // Rebuild physics/nav handles after reload while preserving gameplay state
    st->world_built = 0u;
    return 0;
}

static void ab_on_shutdown(GeaiHostContext* ctx) {
    if (ctx != nullptr && GEAI_HOST_HAS(ctx, physics_3d_clear) && ctx->physics_3d_clear != nullptr) {
        ctx->physics_3d_clear(ctx->render_user);
    }
    if (ctx != nullptr && GEAI_HOST_HAS(ctx, nav_3d_clear) && ctx->nav_3d_clear != nullptr) {
        ctx->nav_3d_clear(ctx->render_user);
    }
}

static uint64_t ab_state_hash(const GeaiHostContext* ctx) {
    if (ctx == nullptr || ctx->persistent_state == nullptr ||
        ctx->persistent_capacity < sizeof(AegisState)) {
        return 0ULL;
    }
    return compute_state_hash(*static_cast<const AegisState*>(ctx->persistent_state));
}

static const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "aegis_bastion",
    kSystemCount,
    &ab_get_manifest,
    &ab_on_init,
    &ab_on_tick,
    &ab_on_hot_reload,
    &ab_on_shutdown,
    &ab_state_hash
};

} // namespace aegis_bastion

extern "C" {
#ifdef _WIN32
__declspec(dllexport)
#endif
const GeaiModuleExports* geai_module_exports(void) {
    return &aegis_bastion::kExports;
}
}
