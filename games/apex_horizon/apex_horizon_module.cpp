// ============================================================================
// Apex Horizon 3D — Hot-Reloadable 3D Showcase C++20 Module (ABI v5.6)
// ============================================================================
// Rules:
// - Pure C++20, zero third-party dependencies, zero mutable global state.
// - Zero heap allocations during on_tick; entire POD state lives in
//   ctx->persistent_state and survives on_hot_reload.
// - Deterministic fixed-step simulation with FNV-1a 64-bit state_hash.
// - Zero warnings under MSVC /W4 /WX /permissive- /fp:precise.
// ============================================================================

#include "apex_horizon_state.hpp"

#ifndef GEAI_APEX_HORIZON_SEPARATE_TUS
#include "systems/vehicle_sim.cpp"
#include "systems/world_render.cpp"
#endif

namespace apex_horizon {

// ----------------------------------------------------------------------------
// Conflict-Free System Manifests (1:1 with games/apex_horizon/manifests/*.json)
// ----------------------------------------------------------------------------

constexpr uint32_t kSystemCount = 2u;

static const GeaiSystemManifest kSystemManifests[kSystemCount] = {
    {
        "vehicle_sim",
        "agent-vehicle-sim",
        GEAI_PHASE_SIMULATION,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_COLLIDER | GEAI_COMP_PARTICLES,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_PARTICLES | GEAI_COMP_AUDIO,
        nullptr,
        "games/apex_horizon/systems/vehicle_sim.cpp",
        &ah_tick_vehicle_sim,
        nullptr,
        nullptr
    },
    {
        "world_render",
        "agent-world-render",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_PARTICLES | GEAI_COMP_LIGHT | GEAI_COMP_CAMERA | GEAI_COMP_UI,
        GEAI_COMP_CAMERA | GEAI_COMP_LIGHT | GEAI_COMP_UI,
        "vehicle_sim",
        "games/apex_horizon/systems/world_render.cpp",
        &ah_tick_world_render,
        nullptr,
        nullptr
    }
};

// ----------------------------------------------------------------------------
// FNV-1a 64-bit State Hash
// ----------------------------------------------------------------------------

static uint64_t fnv1a_64(const void* data, size_t size) noexcept {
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
    ApexHorizonState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "apex_horizon: persistent_state buffer too small in on_init");
        return -1;
    }
    init_fresh_state(s);
    log_line(ctx, "apex_horizon: initialized ABI v5.6 3D terrain showcase state");
    return 0;
}

static int mod_on_hot_reload(GeaiHostContext* ctx) {
    ApexHorizonState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "apex_horizon: persistent_state buffer too small in on_hot_reload");
        return -1;
    }
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
        log_line(ctx, "apex_horizon: cold-initialized state during hot reload");
        return 0;
    }
    ++s->reload_count;
    log_line(ctx, "apex_horizon: hot reload preserved persistent 3D state");
    return 0;
}

static int mod_on_tick(GeaiHostContext* ctx) {
    if (!ensure_state(ctx)) return -1;

    // Sequential dispatch matching manifest DAG order:
    // vehicle_sim -> world_render
    for (uint32_t i = 0u; i < kSystemCount; ++i) {
        if (kSystemManifests[i].tick_fn) {
            const int rc = kSystemManifests[i].tick_fn(ctx);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static void mod_on_shutdown(GeaiHostContext* ctx) {
    log_line(ctx, "apex_horizon: shutdown");
}

static uint64_t mod_state_hash(const GeaiHostContext* ctx) {
    const ApexHorizonState* s = get_const_state(ctx);
    if (!s) return 0ULL;
    ApexHorizonState normalized = *s;
    normalized.terrain_mesh_id = 0u;
    return fnv1a_64(&normalized, sizeof(ApexHorizonState));
}

static const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "apex_horizon",
    kSystemCount,
    &mod_get_manifest,
    &mod_on_init,
    &mod_on_tick,
    &mod_on_hot_reload,
    &mod_on_shutdown,
    &mod_state_hash
};

} // namespace apex_horizon

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &apex_horizon::kExports;
}
