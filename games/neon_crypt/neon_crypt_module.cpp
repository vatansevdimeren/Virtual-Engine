// ============================================================================
// Neon Crypt — Showcase Action-Roguelike Hot-Reloadable C++20 Module (ABI v5.6)
// ============================================================================
// Rules:
// - Pure C++20, zero third-party dependencies, zero mutable global state.
// - Zero heap allocations during on_tick; entire state lives in
//   ctx->persistent_state and survives on_hot_reload.
// - Deterministic fixed-step simulation with FNV-1a 64-bit state_hash.
// - Zero warnings under MSVC /W4 /WX /permissive- /fp:precise.
// ============================================================================

#include "neon_crypt_state.hpp"

// Compile all 7 real system files into neon_crypt.dll directly when built as
// a single target by CMakeLists.txt. Define GEAI_NEON_CRYPT_SEPARATE_TUS when
// compiling systems/*.cpp as separate translation units instead.
#ifndef GEAI_NEON_CRYPT_SEPARATE_TUS
#include "systems/ai_boss.cpp"
#include "systems/movement.cpp"
#include "systems/combat.cpp"
#include "systems/inventory.cpp"
#include "systems/particles.cpp"
#include "systems/lighting.cpp"
#include "systems/hud.cpp"
#endif

namespace neon_crypt {

// ----------------------------------------------------------------------------
// Conflict-Free System Manifests (1:1 with games/neon_crypt/manifests/*.json)
// ----------------------------------------------------------------------------

constexpr uint32_t kSystemCount = 7u;

static const GeaiSystemManifest kSystemManifests[kSystemCount] = {
    {
        "ai_boss",
        "agent-ai-boss",
        GEAI_PHASE_AI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_TAG | GEAI_COMP_AI,
        GEAI_COMP_AI | GEAI_COMP_VELOCITY | GEAI_COMP_TRANSFORM | GEAI_COMP_PARTICLES | GEAI_COMP_AUDIO | GEAI_COMP_UI,
        nullptr,
        "games/neon_crypt/systems/ai_boss.cpp",
        &nc_tick_ai_boss,
        nullptr,
        nullptr
    },
    {
        "movement",
        "agent-movement",
        GEAI_PHASE_SIMULATION,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_COLLIDER | GEAI_COMP_TAG,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_AI | GEAI_COMP_PARTICLES | GEAI_COMP_AUDIO | GEAI_COMP_UI,
        "ai_boss",
        "games/neon_crypt/systems/movement.cpp",
        &nc_tick_movement,
        nullptr,
        nullptr
    },
    {
        "combat",
        "agent-combat",
        GEAI_PHASE_POST_PHYSICS,
        GEAI_COMP_TRANSFORM | GEAI_COMP_COLLIDER | GEAI_COMP_TAG | GEAI_COMP_HEALTH | GEAI_COMP_AI,
        GEAI_COMP_HEALTH | GEAI_COMP_AUDIO | GEAI_COMP_TRANSFORM | GEAI_COMP_AI | GEAI_COMP_INVENTORY | GEAI_COMP_PARTICLES | GEAI_COMP_UI,
        "movement,ai_boss",
        "games/neon_crypt/systems/combat.cpp",
        &nc_tick_combat,
        "boss_hit",
        nullptr
    },
    {
        "inventory",
        "agent-inventory",
        GEAI_PHASE_POST_PHYSICS,
        GEAI_COMP_TRANSFORM | GEAI_COMP_COLLIDER | GEAI_COMP_TAG | GEAI_COMP_INVENTORY,
        GEAI_COMP_INVENTORY | GEAI_COMP_HEALTH | GEAI_COMP_PARTICLES | GEAI_COMP_AUDIO | GEAI_COMP_UI,
        "movement,combat,ai_boss",
        "games/neon_crypt/systems/inventory.cpp",
        &nc_tick_inventory,
        nullptr,
        nullptr
    },
    {
        "particles",
        "agent-particles",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_HEALTH | GEAI_COMP_PARTICLES,
        GEAI_COMP_PARTICLES,
        "movement,combat,ai_boss,inventory",
        "games/neon_crypt/systems/particles.cpp",
        &nc_tick_particles,
        nullptr,
        "boss_hit"
    },
    {
        "lighting",
        "agent-lighting",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_LIGHT | GEAI_COMP_PARTICLES | GEAI_COMP_CAMERA,
        GEAI_COMP_LIGHT | GEAI_COMP_CAMERA,
        "movement,particles",
        "games/neon_crypt/systems/lighting.cpp,games/neon_crypt/shaders/neon_crypt.hlsl",
        &nc_tick_lighting,
        nullptr,
        nullptr
    },
    {
        "hud",
        "agent-hud",
        GEAI_PHASE_UI,
        GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY | GEAI_COMP_AI | GEAI_COMP_UI | GEAI_COMP_CAMERA,
        GEAI_COMP_UI,
        "combat,inventory,ai_boss,movement",
        "games/neon_crypt/systems/hud.cpp",
        &nc_tick_hud,
        nullptr,
        "boss_hit"
    }
};

// ----------------------------------------------------------------------------
// FNV-1a 64-bit State Hash
// ----------------------------------------------------------------------------

static uint64_t fnv1a_64(const void* data, size_t size) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0u; i < size; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

// ----------------------------------------------------------------------------
// Exported Module Callbacks
// ----------------------------------------------------------------------------

static const GeaiSystemManifest* mod_get_manifest(uint32_t index) {
    if (index >= kSystemCount) return nullptr;
    return &kSystemManifests[index];
}

static int mod_on_init(GeaiHostContext* ctx) {
    NeonCryptState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "neon_crypt: persistent_state buffer too small in on_init");
        return -1;
    }
    init_fresh_state(s);
    log_line(ctx, "neon_crypt: initialized ABI v5.6 action-roguelike state");
    return 0;
}

static int mod_on_hot_reload(GeaiHostContext* ctx) {
    NeonCryptState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "neon_crypt: persistent_state buffer too small in on_hot_reload");
        return -1;
    }
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
        log_line(ctx, "neon_crypt: cold-initialized state during hot reload");
        return 0;
    }
    ++s->reload_count;
    log_line(ctx, "neon_crypt: hot reload preserved persistent state");
    return 0;
}

static int mod_on_tick(GeaiHostContext* ctx) {
    if (!ensure_state(ctx)) return -1;

    // Fallback sequential dispatch matching manifest DAG order:
    // ai_boss -> movement -> combat -> inventory -> particles -> lighting -> hud
    for (uint32_t i = 0u; i < kSystemCount; ++i) {
        if (kSystemManifests[i].tick_fn) {
            const int rc = kSystemManifests[i].tick_fn(ctx);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static void mod_on_shutdown(GeaiHostContext* ctx) {
    log_line(ctx, "neon_crypt: shutdown");
}

static uint64_t mod_state_hash(const GeaiHostContext* ctx) {
    const NeonCryptState* s = get_const_state(ctx);
    if (!s) return 0ULL;
    return fnv1a_64(s, sizeof(NeonCryptState));
}

static const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "neon_crypt",
    kSystemCount,
    &mod_get_manifest,
    &mod_on_init,
    &mod_on_tick,
    &mod_on_hot_reload,
    &mod_on_shutdown,
    &mod_state_hash
};

} // namespace neon_crypt

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &neon_crypt::kExports;
}
