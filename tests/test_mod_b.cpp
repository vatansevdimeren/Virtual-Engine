// ============================================================================
// test_mod_b.cpp — Separate C++20 Hot-Reloadable Test DLL B (ABI v4)
// ============================================================================
// System "mod_b_post": GEAI_PHASE_POST_PHYSICS, reads GEAI_COMP_TRANSFORM,
// writes GEAI_COMP_HEALTH, polls "hit" (type_id = 1) events via
// ctx->poll_events and increments received_count in persistent_state.
// ============================================================================

#include "geai/module_api.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kModBMagic = 0x4D4F4442u;
constexpr uint32_t kHitEventTypeId = 1u;

struct ModBState {
    uint32_t magic;
    uint32_t tick_count;
    uint32_t received_count;
    uint32_t reload_count;
    uint64_t last_payload;
    float accumulated_a;
    float reserved_pad;
};

ModBState* get_state(GeaiHostContext* ctx) noexcept {
    if (ctx == nullptr || ctx->persistent_state == nullptr ||
        ctx->persistent_capacity < sizeof(ModBState)) {
        return nullptr;
    }
    return static_cast<ModBState*>(ctx->persistent_state);
}

const ModBState* get_state_const(const GeaiHostContext* ctx) noexcept {
    if (ctx == nullptr || ctx->persistent_state == nullptr ||
        ctx->persistent_capacity < sizeof(ModBState)) {
        return nullptr;
    }
    return static_cast<const ModBState*>(ctx->persistent_state);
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

int mod_b_init(GeaiHostContext* ctx) {
    ModBState* s = get_state(ctx);
    if (s == nullptr) {
        return -1;
    }
    std::memset(s, 0, sizeof(ModBState));
    s->magic = kModBMagic;
    return 0;
}

int mod_b_tick_post(GeaiHostContext* ctx) {
    ModBState* s = get_state(ctx);
    if (s == nullptr || s->magic != kModBMagic) {
        return -1;
    }

    s->tick_count += 1u;

    if (ctx->poll_events != nullptr) {
        const GeaiEvent* events = nullptr;
        const uint32_t count = ctx->poll_events(ctx->event_user, &events);
        if (events != nullptr) {
            for (uint32_t i = 0; i < count; ++i) {
                if (events[i].type_id == kHitEventTypeId) {
                    s->received_count += 1u;
                    s->last_payload = events[i].payload;
                    s->accumulated_a += events[i].a;
                }
            }
        }
    }

    return 0;
}

int mod_b_hot_reload(GeaiHostContext* ctx) {
    ModBState* s = get_state(ctx);
    if (s == nullptr) {
        return -1;
    }
    if (s->magic != kModBMagic) {
        return mod_b_init(ctx);
    }
    s->reload_count += 1u;
    return 0;
}

void mod_b_shutdown(GeaiHostContext* ctx) {
    (void)ctx;
}

uint64_t mod_b_state_hash(const GeaiHostContext* ctx) {
    const ModBState* s = get_state_const(ctx);
    if (s == nullptr) {
        return 0ULL;
    }
    return fnv1a_64(s, sizeof(ModBState));
}

const GeaiSystemManifest kManifests[1] = {
    {
        "mod_b_post",
        "test-agent-b",
        GEAI_PHASE_POST_PHYSICS,
        GEAI_COMP_TRANSFORM,
        GEAI_COMP_HEALTH,
        nullptr,
        "tests/test_mod_b.cpp",
        &mod_b_tick_post,
        nullptr,
        "hit",
    },
};

const GeaiSystemManifest* mod_b_get_manifest(uint32_t index) {
    if (index >= 1u) {
        return nullptr;
    }
    return &kManifests[index];
}

const GeaiModuleExports kExports = {
    GEAI_MODULE_API_VERSION,
    "test_mod_b",
    1u,
    &mod_b_get_manifest,
    &mod_b_init,
    &mod_b_tick_post,
    &mod_b_hot_reload,
    &mod_b_shutdown,
    &mod_b_state_hash,
};

}  // namespace

extern "C" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {
    return &kExports;
}
