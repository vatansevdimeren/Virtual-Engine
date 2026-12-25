// ============================================================================
// test_mod_a.cpp — Separate C++20 Hot-Reloadable Test DLL A (ABI v4)
// ============================================================================
// System "mod_a_sim": GEAI_PHASE_SIMULATION, writes GEAI_COMP_TRANSFORM,
// publishes "hit" (type_id = 1) events via ctx->publish_event.
// ============================================================================

#include "geai/module_api.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kModAMagic = 0x4D4F4441u;
constexpr uint32_t kHitEventTypeId = 1u;

struct ModAState {
    uint32_t magic;
    uint32_t tick_count;
    uint32_t reload_count;
    uint32_t events_sent;
    float pos_x;
    float vel_x;
};

ModAState* get_state(GeaiHostContext* ctx) noexcept {
    if (ctx == nullptr || ctx->persistent_state == nullptr ||
        ctx->persistent_capacity < sizeof(ModAState)) {
        return nullptr;
    }
    return static_cast<ModAState*>(ctx->persistent_state);
}

const ModAState* get_state_const(const GeaiHostContext* ctx) noexcept {
    if (ctx == nullptr || ctx->persistent_state == nullptr ||
        ctx->persistent_capacity < sizeof(ModAState)) {
        return nullptr;
    }
    return static_cast<const ModAState*>(ctx->persistent_state);
}

uint64_t fnv1a_64(const void* data, size_t size) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

int mod_a_init(GeaiHostContext* ctx) {
    ModAState* s = get_state(ctx);
    if (s == nullptr) {
        return -1;
    }
    std::memset(s, 0, sizeof(ModAState));
    s->magic = kModAMagic;
    s->vel_x = 1.5f;
    return 0;
}

int mod_a_tick_sim(GeaiHostContext* ctx) {
    ModAState* s = get_state(ctx);
    if (s == nullptr || s->magic != kModAMagic) {
        return -1;
    }

    s->tick_count += 1u;
    s->pos_x += s->vel_x * ctx->dt;

    if (ctx->publish_event != nullptr) {
        GeaiEvent ev{};
        ev.type_id = kHitEventTypeId;
        ev.sender_id = 100u;
        ev.a = s->pos_x;
        ev.b = s->vel_x;
        ev.c = 0.0f;
        ev.d = 0.0f;
        ev.payload = static_cast<uint64_t>(s->tick_count);
        if (ctx->publish_event(ctx->event_user, &ev) == 0) {
            s->events_sent += 1u;
        }
    }

    return 0;
}

int mod_a_hot_reload(GeaiHostContext* ctx) {
    ModAState* s = get_state(ctx);
    if (s == nullptr) {
        return -1;
    }
    if (s->magic != kModAMagic) {
        return mod_a_init(ctx);
    }
    s->reload_count += 1u;
    return 0;
}

void mod_a_shutdown(GeaiHostContext* ctx) {
    (void)ctx;
}

uint64_t mod_a_state_hash(const GeaiHostContext* ctx) {
    const ModAState* s = get_state_const(ctx);
    if (s == nullptr) {
        return 0ULL;
    }
    return fnv1a_64(s, sizeof(ModAState));
}

const GeaiSystemManifest kManifests[1] = {
    {
        "mod_a_sim",
        "test-agent-a",
        GEAI_PHASE_SIMULATION,
        GEAI_COMP_NONE,
        GEAI_COMP_TRANSFORM,
        nullptr,
        "tests/test_mod_a.cpp",
        &mod_a_tick_sim,
        "hit",
        nullptr,
    },
};

const GeaiSystemManifest* mod_a_get_manifest(uint32_t index) {
    if (index >= 1u) {
        return nullptr;
    }
    return &kManifests[index];
}

const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "test_mod_a",
    1u,
    &mod_a_get_manifest,
    &mod_a_init,
    &mod_a_tick_sim,
    &mod_a_hot_reload,
    &mod_a_shutdown,
    &mod_a_state_hash,
};

}  // namespace

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &kExports;
}
