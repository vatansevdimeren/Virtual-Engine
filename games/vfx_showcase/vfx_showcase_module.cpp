// ============================================================================
// PyroForge VFX Showcase — Hot-Reloadable 3D Module (ABI v5.6)
// ============================================================================
// Demonstrates BEFORE (raw geometry, VFX OFF) vs AFTER (Particle Lab VFX ON).
// ============================================================================

#include "vfx_showcase_state.hpp"

#ifndef GEAI_VFX_SHOWCASE_SEPARATE_TUS
#include "systems/sim_3d.cpp"
#include "systems/render_3d.cpp"
#endif

namespace vfx_showcase {

constexpr uint32_t kSystemCount = 2u;

static const GeaiSystemManifest kSystemManifests[kSystemCount] = {
    {
        "sim_3d",
        "agent-vfx-sim",
        GEAI_PHASE_SIMULATION,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_PARTICLES | GEAI_COMP_AUDIO,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_PARTICLES | GEAI_COMP_AUDIO | GEAI_COMP_LIGHT,
        nullptr,
        "games/vfx_showcase/systems/sim_3d.cpp",
        &vs_tick_sim_3d,
        nullptr,
        nullptr
    },
    {
        "render_3d",
        "agent-vfx-render",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_PARTICLES | GEAI_COMP_LIGHT | GEAI_COMP_CAMERA | GEAI_COMP_UI,
        GEAI_COMP_CAMERA | GEAI_COMP_LIGHT | GEAI_COMP_UI,
        "sim_3d",
        "games/vfx_showcase/systems/render_3d.cpp",
        &vs_tick_render_3d,
        nullptr,
        nullptr
    }
};

static uint64_t fnv1a_64(const void* data, size_t size) noexcept {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0u; i < size; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

static const GeaiSystemManifest* mod_get_manifest(uint32_t index) {
    if (index >= kSystemCount) return nullptr;
    return &kSystemManifests[index];
}

static int mod_on_init(GeaiHostContext* ctx) {
    VfxShowcaseState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "vfx_showcase: persistent_state buffer too small in on_init");
        return -1;
    }
    init_fresh_state(s);
    log_line(ctx, "vfx_showcase: initialized PyroForge BEFORE/AFTER VFX showcase (ABI v5.6)");
    return 0;
}

static int mod_on_hot_reload(GeaiHostContext* ctx) {
    VfxShowcaseState* s = get_state(ctx);
    if (!s) {
        log_line(ctx, "vfx_showcase: persistent_state buffer too small in on_hot_reload");
        return -1;
    }
    if (s->magic != kStateMagic || s->version != kStateVersion) {
        init_fresh_state(s);
        return 0;
    }
    ++s->reload_count;
    log_line(ctx, "vfx_showcase: hot reload preserved persistent showcase state");
    return 0;
}

static int mod_on_tick(GeaiHostContext* ctx) {
    if (!ensure_state(ctx)) return -1;
    for (uint32_t i = 0u; i < kSystemCount; ++i) {
        if (kSystemManifests[i].tick_fn) {
            const int rc = kSystemManifests[i].tick_fn(ctx);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static void mod_on_shutdown(GeaiHostContext* ctx) {
    VfxShowcaseState* s = get_state(ctx);
    if (s) {
        destroy_all_emitters(ctx, s);
    }
    log_line(ctx, "vfx_showcase: shutdown");
}

static uint64_t mod_state_hash(const GeaiHostContext* ctx) {
    const VfxShowcaseState* s = get_const_state(ctx);
    if (!s) return 0ULL;
    return fnv1a_64(s, sizeof(VfxShowcaseState));
}

static const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "vfx_showcase",
    kSystemCount,
    &mod_get_manifest,
    &mod_on_init,
    &mod_on_tick,
    &mod_on_hot_reload,
    &mod_on_shutdown,
    &mod_state_hash
};

} // namespace vfx_showcase

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &vfx_showcase::kExports;
}
