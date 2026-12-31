// ============================================================================
// Cyber Arena 3D — Hot-Reloadable 3D Action Arena C++20 Module (ABI v5.6)
// ============================================================================
// Rules:
// - Pure C++20, zero third-party dependencies, zero mutable global state.
// - Zero heap allocations during on_tick; entire POD state lives in
//   ctx->persistent_state and survives on_hot_reload.
// - Deterministic fixed-step simulation with FNV-1a 64-bit state_hash.
// - Zero warnings under MSVC /W4 /WX /permissive- /fp:precise.
// ============================================================================

#include "cyber_arena_state.hpp"

// Compile all 3 real system files into cyber_arena.dll directly when built as
// a single target by CMakeLists.txt. Define GEAI_CYBER_ARENA_SEPARATE_TUS when
// compiling systems/*.cpp as separate translation units instead.
#ifndef GEAI_CYBER_ARENA_SEPARATE_TUS
#include "systems/player_3d.cpp"
#include "systems/enemies_3d.cpp"
#include "systems/render_3d.cpp"
#endif

namespace cyber_arena {

// ----------------------------------------------------------------------------
// Conflict-Free System Manifests (1:1 with games/cyber_arena/manifests/*.json)
// ----------------------------------------------------------------------------

constexpr uint32_t kSystemCount = 3u;

static const GeaiSystemManifest kSystemManifests[kSystemCount] = {
    {
        "player_3d",
        "agent-player-3d",
        GEAI_PHASE_SIMULATION,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_COLLIDER | GEAI_COMP_HEALTH | GEAI_COMP_AI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_AUDIO | GEAI_COMP_LIGHT | GEAI_COMP_PARTICLES | GEAI_COMP_HEALTH | GEAI_COMP_AI | GEAI_COMP_CAMERA,
        nullptr,
        "games/cyber_arena/systems/player_3d.cpp",
        &ca_tick_player_3d,
        nullptr,
        nullptr
    },
    {
        "enemies_3d",
        "agent-enemies-3d",
        GEAI_PHASE_POST_PHYSICS,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_COLLIDER | GEAI_COMP_HEALTH | GEAI_COMP_AI | GEAI_COMP_PARTICLES,
        GEAI_COMP_AI | GEAI_COMP_HEALTH | GEAI_COMP_PARTICLES | GEAI_COMP_AUDIO | GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_CAMERA | GEAI_COMP_LIGHT,
        "player_3d",
        "games/cyber_arena/systems/enemies_3d.cpp",
        &ca_tick_enemies_3d,
        nullptr,
        nullptr
    },
    {
        "render_3d",
        "agent-render-3d",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_HEALTH | GEAI_COMP_AI | GEAI_COMP_PARTICLES | GEAI_COMP_LIGHT | GEAI_COMP_CAMERA | GEAI_COMP_UI,
        GEAI_COMP_CAMERA | GEAI_COMP_LIGHT | GEAI_COMP_UI,
        "player_3d,enemies_3d",
        "games/cyber_arena/systems/render_3d.cpp",
        &ca_tick_render_3d,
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
    CyberArenaState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "cyber_arena: persistent_state buffer too small in on_init");
        return -1;
    }
    init_fresh_state(s);
    log_line(ctx, "cyber_arena: initialized ABI v5.6 3D action arena state");
    return 0;
}

static int mod_on_hot_reload(GeaiHostContext* ctx) {
    CyberArenaState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "cyber_arena: persistent_state buffer too small in on_hot_reload");
        return -1;
    }
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
        log_line(ctx, "cyber_arena: cold-initialized state during hot reload");
        return 0;
    }
    ++s->reload_count;
    log_line(ctx, "cyber_arena: hot reload preserved persistent 3D state");
    return 0;
}

static int mod_on_tick(GeaiHostContext* ctx) {
    if (!ensure_state(ctx)) return -1;

    // Sequential dispatch matching manifest DAG order:
    // player_3d -> enemies_3d -> render_3d
    for (uint32_t i = 0u; i < kSystemCount; ++i) {
        if (kSystemManifests[i].tick_fn) {
            const int rc = kSystemManifests[i].tick_fn(ctx);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static void mod_on_shutdown(GeaiHostContext* ctx) {
    log_line(ctx, "cyber_arena: shutdown");
}

static uint64_t mod_state_hash(const GeaiHostContext* ctx) {
    const CyberArenaState* s = get_const_state(ctx);
    if (!s) return 0ULL;
    return fnv1a_64(s, sizeof(CyberArenaState));
}

static const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "cyber_arena",
    kSystemCount,
    &mod_get_manifest,
    &mod_on_init,
    &mod_on_tick,
    &mod_on_hot_reload,
    &mod_on_shutdown,
    &mod_state_hash
};

} // namespace cyber_arena

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &cyber_arena::kExports;
}
