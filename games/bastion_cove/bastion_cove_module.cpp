// ============================================================================
// Bastion Cove 3D (Island Fortress Siege) — ABI v5.1 Gameplay Module
// ============================================================================

#include "bastion_cove_state.hpp"

namespace bastion_cove {

constexpr uint32_t kSystemCount = 6u;

static const GeaiSystemManifest kSystemManifests[kSystemCount] = {
    {
        "hero_input",
        "agent-hero-input",
        GEAI_PHASE_INPUT,
        GEAI_COMP_TRANSFORM | GEAI_COMP_INVENTORY,
        GEAI_COMP_AI | GEAI_COMP_CAMERA,
        nullptr,
        "games/bastion_cove/systems/hero_input.cpp",
        &bc_tick_hero_input,
        nullptr,
        nullptr
    },
    {
        "raider_nav_ai",
        "agent-raider-nav-ai",
        GEAI_PHASE_AI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_AI,
        GEAI_COMP_AI | GEAI_COMP_VELOCITY,
        "hero_input",
        "games/bastion_cove/systems/raider_nav_ai.cpp",
        &bc_tick_raider_nav_ai,
        nullptr,
        nullptr
    },
    {
        "combat_physics",
        "agent-combat-physics",
        GEAI_PHASE_PHYSICS,
        GEAI_COMP_AI | GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_COLLIDER | GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_COLLIDER | GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY | GEAI_COMP_AUDIO,
        "raider_nav_ai",
        "games/bastion_cove/systems/combat_physics.cpp",
        &bc_tick_combat_physics,
        "cannon_fire,keg_explode,prop_break,raider_hit,raider_defeat,beacon_hit,wave_clear,hero_dash",
        nullptr
    },
    {
        "fx_lighting",
        "agent-fx-lighting",
        GEAI_PHASE_POST_PHYSICS,
        GEAI_COMP_TRANSFORM | GEAI_COMP_COLLIDER,
        GEAI_COMP_LIGHT | GEAI_COMP_PARTICLES,
        "combat_physics",
        "games/bastion_cove/systems/fx_lighting.cpp",
        &bc_tick_fx_lighting,
        nullptr,
        "cannon_fire,keg_explode,prop_break,raider_hit,raider_defeat,beacon_hit,hero_dash"
    },
    {
        "world_render",
        "agent-world-render",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_COLLIDER | GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY | GEAI_COMP_LIGHT | GEAI_COMP_PARTICLES | GEAI_COMP_CAMERA,
        GEAI_COMP_CAMERA,
        "fx_lighting",
        "games/bastion_cove/systems/world_render.cpp,games/bastion_cove/systems/cove_models.hpp",
        &bc_tick_world_render,
        nullptr,
        nullptr
    },
    {
        "cove_hud",
        "agent-cove-hud",
        GEAI_PHASE_UI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY,
        GEAI_COMP_UI,
        "world_render",
        "games/bastion_cove/systems/cove_hud.cpp",
        &bc_tick_cove_hud,
        nullptr,
        nullptr
    }
};

static const GeaiSystemManifest* bc_get_manifest(uint32_t index) {
    if (index >= kSystemCount) return nullptr;
    return &kSystemManifests[index];
}

static int bc_on_init(GeaiHostContext* ctx) {
    CoveState* st = get_state(ctx);
    if (!st) return -1;
    bc_reset_host_tick_tracker();
    init_fresh_state(*st);
    if (ctx->set_window_title != nullptr) {
        ctx->set_window_title(ctx->render_user, "Bastion Cove 3D — Island Fortress Siege");
    }
    return 0;
}

static int bc_on_tick(GeaiHostContext* ctx) {
    if (!get_state(ctx)) return -1;
    if (bc_tick_hero_input(ctx) != 0) return -1;
    if (bc_tick_raider_nav_ai(ctx) != 0) return -1;
    if (bc_tick_combat_physics(ctx) != 0) return -1;
    if (bc_tick_fx_lighting(ctx) != 0) return -1;
    if (bc_tick_world_render(ctx) != 0) return -1;
    if (bc_tick_cove_hud(ctx) != 0) return -1;
    return 0;
}

static int bc_on_hot_reload(GeaiHostContext* ctx) {
    CoveState* st = get_state(ctx);
    if (!st) return -1;
    reset_gpu_handles(*st);
    st->phys_dirty = 1u;
    st->nav_dirty = 1u;
    return 0;
}

static void bc_on_shutdown(GeaiHostContext* ctx) {
    (void)ctx;
}

static uint64_t bc_state_hash(const GeaiHostContext* ctx) {
    const CoveState* st = get_const_state(ctx);
    if (!st) return 0ULL;
    return compute_state_hash(*st);
}

static const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "bastion_cove",
    kSystemCount,
    &bc_get_manifest,
    &bc_on_init,
    &bc_on_tick,
    &bc_on_hot_reload,
    &bc_on_shutdown,
    &bc_state_hash
};

} // namespace bastion_cove

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &bastion_cove::kExports;
}
