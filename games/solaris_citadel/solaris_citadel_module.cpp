#include "solaris_citadel_state.hpp"

namespace {

using namespace solaris;

static const GeaiSystemManifest kManifests[] = {
    {
        "citadel_input",
        "agent-gameplay",
        GEAI_PHASE_INPUT,
        GEAI_COMP_TRANSFORM | GEAI_COMP_CAMERA,
        GEAI_COMP_CAMERA | GEAI_COMP_VELOCITY,
        nullptr,
        "games/solaris_citadel/systems/citadel_input.cpp",
        &solaris_tick_input,
        "ability_cast,interact,mode_changed",
        nullptr
    },
    {
        "sentinel_nav_ai",
        "agent-gameplay",
        GEAI_PHASE_AI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH,
        GEAI_COMP_AI | GEAI_COMP_VELOCITY,
        "citadel_input",
        "games/solaris_citadel/systems/sentinel_nav_ai.cpp",
        &solaris_tick_ai,
        "wave_started",
        "mode_changed"
    },
    {
        "citadel_physics",
        "agent-gameplay",
        GEAI_PHASE_PHYSICS,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_AI | GEAI_COMP_CAMERA,
        GEAI_COMP_TRANSFORM | GEAI_COMP_VELOCITY | GEAI_COMP_COLLIDER | GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY | GEAI_COMP_AUDIO,
        "sentinel_nav_ai",
        "games/solaris_citadel/systems/citadel_physics.cpp",
        &solaris_tick_physics,
        "impact_fx,explosion_fx,floating_text",
        "ability_cast,interact"
    },
    {
        "citadel_vfx_lights",
        "agent-render",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_LIGHT,
        GEAI_COMP_PARTICLES | GEAI_COMP_LIGHT,
        "citadel_physics",
        "games/solaris_citadel/systems/citadel_vfx_lights.cpp",
        &solaris_tick_vfx_lights,
        nullptr,
        "impact_fx,explosion_fx,wave_started"
    },
    {
        "citadel_world_render",
        "agent-render",
        GEAI_PHASE_RENDER,
        GEAI_COMP_TRANSFORM | GEAI_COMP_CAMERA | GEAI_COMP_PARTICLES | GEAI_COMP_LIGHT | GEAI_COMP_AI,
        GEAI_COMP_TAG,
        "citadel_vfx_lights",
        "games/solaris_citadel/systems/citadel_world_render.cpp,games/solaris_citadel/systems/citadel_models.hpp",
        &solaris_tick_world_render,
        nullptr,
        nullptr
    },
    {
        "citadel_hud",
        "agent-ui",
        GEAI_PHASE_UI,
        GEAI_COMP_TRANSFORM | GEAI_COMP_HEALTH | GEAI_COMP_INVENTORY | GEAI_COMP_CAMERA,
        GEAI_COMP_UI,
        "citadel_world_render",
        "games/solaris_citadel/systems/citadel_hud.cpp",
        &solaris_tick_hud,
        nullptr,
        "floating_text,wave_started,mode_changed"
    }
};

constexpr uint32_t kManifestCount = static_cast<uint32_t>(sizeof(kManifests) / sizeof(kManifests[0]));

const GeaiSystemManifest* get_manifest_fn(uint32_t index) {
    if (index >= kManifestCount) return nullptr;
    return &kManifests[index];
}

int on_init_fn(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 1;
    solaris_reset_host_tick_tracker();
    reset_solaris_state(st);
    if (GEAI_HOST_HAS(ctx, set_window_title) && ctx->set_window_title) {
        ctx->set_window_title(ctx->render_user, "Solaris Citadel — Virtual Engine v10.0.1 / ABI v5.1");
    }
    if (ctx->log_msg) {
        ctx->log_msg(ctx->render_user, "Solaris Citadel initialized (ABI v5.1 full showcase)");
    }
    return 0;
}

int on_tick_fn(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 1;
    if (!st->initialized) {
        reset_solaris_state(st);
    }
    if (st->restart_req) {
        reset_solaris_state(st);
    }
    if (solaris_tick_input(ctx) != 0) return 1;
    if (solaris_tick_ai(ctx) != 0) return 1;
    if (solaris_tick_physics(ctx) != 0) return 1;
    if (solaris_tick_vfx_lights(ctx) != 0) return 1;
    if (solaris_tick_world_render(ctx) != 0) return 1;
    if (solaris_tick_hud(ctx) != 0) return 1;
    return 0;
}

int on_hot_reload_fn(GeaiHostContext* ctx) {
    SolarisState* st = get_solaris_state(ctx);
    if (!st) return 0;
    // Force clean GPU asset/physics/nav re-sync only if missing
    if (!st->initialized) {
        reset_solaris_state(st);
    } else {
        st->phys_ready = 0u;
        st->nav_ready = 0u;
    }
    if (ctx->log_msg) {
        ctx->log_msg(ctx->render_user, "Solaris Citadel hot-reloaded");
    }
    return 0;
}

void on_shutdown_fn(GeaiHostContext* ctx) {
    if (ctx && ctx->log_msg) {
        ctx->log_msg(ctx->render_user, "Solaris Citadel shutdown");
    }
}

static inline uint64_t fnv_mix_u32(uint64_t h, uint32_t v) {
    h ^= static_cast<uint64_t>(v);
    h *= 1099511628211ull;
    return h;
}

static inline uint64_t fnv_mix_f32(uint64_t h, float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return fnv_mix_u32(h, u);
}

uint64_t state_hash_fn(const GeaiHostContext* ctx) {
    const SolarisState* st = get_solaris_state_const(ctx);
    if (!st) return 0ull;
    uint64_t h = 14695981039346656037ull;
    h = fnv_mix_f32(h, st->hx);
    h = fnv_mix_f32(h, st->hy);
    h = fnv_mix_f32(h, st->hz);
    h = fnv_mix_f32(h, st->hyaw);
    h = fnv_mix_f32(h, st->hp);
    h = fnv_mix_f32(h, st->energy);
    h = fnv_mix_f32(h, st->obelisk_hp);
    h = fnv_mix_f32(h, st->cam_yaw);
    h = fnv_mix_f32(h, st->cam_pitch);
    h = fnv_mix_f32(h, st->cam_dist);
    h = fnv_mix_u32(h, st->wave);
    h = fnv_mix_u32(h, st->score);
    h = fnv_mix_u32(h, st->kills);
    h = fnv_mix_u32(h, st->gold);
    h = fnv_mix_u32(h, st->rng_state);
    for (uint32_t i = 0u; i < kMaxEnemies; ++i) {
        h = fnv_mix_u32(h, st->enemies[i].alive);
        if (st->enemies[i].alive) {
            h = fnv_mix_f32(h, st->enemies[i].x);
            h = fnv_mix_f32(h, st->enemies[i].z);
            h = fnv_mix_f32(h, st->enemies[i].hp);
        }
    }
    for (uint32_t i = 0u; i < kMaxProps; ++i) {
        h = fnv_mix_u32(h, st->props[i].alive);
        if (st->props[i].alive) {
            // Quantize physics prop positions to 5cm so mid-run host Physics3D rebuilds pass snapshot hash
            h = fnv_mix_u32(h, static_cast<uint32_t>(static_cast<int32_t>(std::lround(st->props[i].x * 20.0f))));
            h = fnv_mix_u32(h, static_cast<uint32_t>(static_cast<int32_t>(std::lround(st->props[i].y * 20.0f))));
            h = fnv_mix_u32(h, static_cast<uint32_t>(static_cast<int32_t>(std::lround(st->props[i].z * 20.0f))));
        }
    }
    for (uint32_t i = 0u; i < kMaxProjs; ++i) {
        h = fnv_mix_u32(h, st->projs[i].alive);
        if (st->projs[i].alive) {
            h = fnv_mix_f32(h, st->projs[i].x);
            h = fnv_mix_f32(h, st->projs[i].y);
            h = fnv_mix_f32(h, st->projs[i].z);
        }
    }
    return h;
}

static const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "solaris_citadel",
    kManifestCount,
    &get_manifest_fn,
    &on_init_fn,
    &on_tick_fn,
    &on_hot_reload_fn,
    &on_shutdown_fn,
    &state_hash_fn
};

} // namespace

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &kExports;
}
