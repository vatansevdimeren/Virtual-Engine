#include "c_api_error.hpp"

#include "geai/ecs.hpp"
#include "geai/memory.hpp"
#include "geai/observer.hpp"
#include "geai/physics.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace geai::ipc {

namespace {

// Plain memory: works in every thread without allocating or running constructors.
thread_local char g_last_error[256];

// Copies as much as fits, without cutting a UTF-8 sequence in half. Returns the end of the text.
usize append_error(usize at, std::string_view text) noexcept {
    usize n = std::min(text.size(), sizeof(g_last_error) - 1u - at);
    while (n > 0u && n < text.size() && (static_cast<unsigned char>(text[n]) & 0xC0u) == 0x80u) {
        --n;
    }
    if (n > 0u) {
        std::memcpy(g_last_error + at, text.data(), n);
    }
    return at + n;
}

}  // namespace

GeaiResult fail(GeaiResult result, std::string_view message, std::string_view detail) noexcept {
    usize end = append_error(0u, message);
    if (!detail.empty()) {
        end = append_error(append_error(end, ": "), detail);
    }
    g_last_error[end] = '\0';
    return result;
}

// The only exceptions the engine can raise are allocation failures.
GeaiResult fail_from_exception() noexcept {
    try {
        throw;
    } catch (const std::bad_alloc&) {
        return fail(GEAI_ERR_OUT_OF_MEMORY, "out of memory", {});
    } catch (const std::length_error&) {
        return fail(GEAI_ERR_OUT_OF_MEMORY, "out of memory", "too large");
    } catch (const std::exception& e) {
        return fail(GEAI_ERR_OUT_OF_MEMORY, "unexpected exception", e.what());
    } catch (...) {
        return fail(GEAI_ERR_OUT_OF_MEMORY, "unexpected exception", {});
    }
}

GeaiResult buffer_too_small() noexcept {
    return fail(GEAI_ERR_BUFFER_TOO_SMALL, "the buffer is too small", {});
}

// The usual way to return a text: see "Memory" in engine_api.h.
GeaiResult write_text(std::string_view text, char* out_buffer, size_t buffer_size, size_t* out_written) noexcept {
    const bool fits = out_buffer != nullptr && buffer_size > text.size();
    if (fits) {
        if (!text.empty()) {
            std::memcpy(out_buffer, text.data(), text.size());
        }
        out_buffer[text.size()] = '\0';
    }
    if (out_written != nullptr) {
        *out_written = fits ? text.size() : text.size() + 1u;
    }
    return fits ? GEAI_OK : buffer_too_small();
}

}  // namespace geai::ipc

namespace {

using geai::ipc::fail;

struct SnapshotSlot {
    geai::ecs::WorldSnapshot world{};
    geai::observer::AnomalyDetector anomaly_detector{};
    std::vector<geai::physics::CollisionEvent> collisions;
    geai::u32 dropped_collisions = 0;
};

template <typename Fn>
GeaiResult guarded(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (...) {
        return geai::ipc::fail_from_exception();
    }
}

GeaiResult invalid_arg(std::string_view message) noexcept {
    return fail(GEAI_ERR_INVALID_ARG, message, {});
}

GeaiResult null_world() noexcept {
    return invalid_arg("world is NULL");
}

GeaiResult dead_entity() noexcept {
    return fail(GEAI_ERR_NOT_FOUND, "no entity with this id is alive", {});
}

GeaiResult invalid_slot() noexcept {
    return fail(GEAI_ERR_INVALID_SLOT, "the snapshot slot does not exist or is empty", {});
}

bool are_bounds_valid(const geai::ecs::WorldConfig& cfg) noexcept {
    return std::isfinite(cfg.bounds_min_x) && std::isfinite(cfg.bounds_min_y) &&
           std::isfinite(cfg.bounds_max_x) && std::isfinite(cfg.bounds_max_y) &&
           cfg.bounds_min_x <= cfg.bounds_max_x && cfg.bounds_min_y <= cfg.bounds_max_y;
}

}  // namespace

struct GeaiWorld {
    geai::ecs::World world{};
    geai::memory::FrameStackAllocator frame_alloc{};
    geai::physics::PhysicsConfig physics_config{};
    std::vector<geai::physics::CollisionEvent> collision_storage;
    geai::physics::CollisionEventBuffer collisions{};
    geai::observer::AnomalyDetector anomaly_detector{};
    geai::observer::AnomalyConfig anomaly_config{};
    geai::observer::ObserverConfig observer_config{};
    SnapshotSlot snapshots[GEAI_MAX_SNAPSHOT_SLOTS]{};
};

namespace {

// Calls fn(dense index) for a living entity and two finite numbers.
template <typename Fn>
GeaiResult edit_entity(GeaiWorld* world, uint64_t entity_id, float x, float y, Fn&& fn) noexcept {
    if (world == nullptr) {
        return null_world();
    }
    if (!std::isfinite(x) || !std::isfinite(y)) {
        return invalid_arg("x and y must be finite");
    }
    geai::u32 dense = 0u;
    if (!world->world.try_get_dense_index(geai::EntityId{entity_id}, dense)) {
        return dead_entity();
    }
    return fn(dense);
}

GeaiResult add_velocity(GeaiWorld* world, geai::u32 dense, float x, float y) noexcept {
    auto& vel = world->world.velocities();
    const float new_x = vel.vel_x[dense] + x;
    const float new_y = vel.vel_y[dense] + y;
    if (!std::isfinite(new_x) || !std::isfinite(new_y)) {
        return invalid_arg("the new velocity would not be finite");
    }
    vel.vel_x[dense] = new_x;
    vel.vel_y[dense] = new_y;
    return GEAI_OK;
}

template <typename T>
bool is_list_valid(const T* out, uint32_t capacity, const uint32_t* out_total) noexcept {
    return out_total != nullptr && (out != nullptr || capacity == 0u);
}

constexpr std::string_view kInvalidList = "out_total is NULL, or the list is NULL and capacity is not 0";

bool step_single_world(GeaiWorld* world, uint32_t substeps, float dt) {
    bool complete = true;
    for (uint32_t i = 0; i < substeps; ++i) {
        const auto stats = geai::physics::step_physics(world->world,
                                                       world->frame_alloc,
                                                       dt,
                                                       world->collisions,
                                                       world->physics_config);
        complete = complete && stats.is_complete();
        world->world.advance_tick(1ULL);
        (void)world->anomaly_detector.update(world->world, world->anomaly_config);
    }
    return complete;
}

struct WorldBatchContext {
    GeaiWorld* const* worlds = nullptr;
    uint32_t count = 0u;
    float dt = 0.0f;
    uint32_t substeps = 0u;
    std::atomic<uint32_t> next_index{0u};
    std::atomic<bool> all_complete{true};
    std::atomic<bool> any_exception{false};
};

void world_batch_worker(WorldBatchContext* ctx) noexcept {
    for (;;) {
        const uint32_t i = ctx->next_index.fetch_add(1u, std::memory_order_relaxed);
        if (i >= ctx->count) {
            break;
        }
        try {
            if (!step_single_world(ctx->worlds[i], ctx->substeps, ctx->dt)) {
                ctx->all_complete.store(false, std::memory_order_relaxed);
            }
        } catch (...) {
            ctx->any_exception.store(true, std::memory_order_relaxed);
        }
    }
}

#if defined(_WIN32)
VOID CALLBACK world_batch_tp_callback(PTP_CALLBACK_INSTANCE, PVOID context, PTP_WORK) noexcept {
    world_batch_worker(static_cast<WorldBatchContext*>(context));
}
#endif

}  // namespace

extern "C" {

uint32_t geai_api_version(void) {
    return GEAI_API_VERSION;
}

const char* geai_last_error(void) {
    return geai::ipc::g_last_error;
}

GeaiWorld* geai_world_create(const GeaiWorldConfig* config) {
    geai::ecs::WorldConfig ecs_cfg{};
    ecs_cfg.max_entities = 4096u;
    ecs_cfg.rng_seed = 42ULL;
    ecs_cfg.bounds_min_x = -100.0f;
    ecs_cfg.bounds_min_y = -100.0f;
    ecs_cfg.bounds_max_x = 100.0f;
    ecs_cfg.bounds_max_y = 100.0f;
    if (config != nullptr) {
        if (config->max_entities > 0u) {
            ecs_cfg.max_entities = config->max_entities;
        }
        ecs_cfg.rng_seed = config->rng_seed;
        const bool has_bounds = config->bounds_min_x != 0.0f || config->bounds_min_y != 0.0f ||
                                config->bounds_max_x != 0.0f || config->bounds_max_y != 0.0f;
        if (has_bounds) {
            ecs_cfg.bounds_min_x = config->bounds_min_x;
            ecs_cfg.bounds_min_y = config->bounds_min_y;
            ecs_cfg.bounds_max_x = config->bounds_max_x;
            ecs_cfg.bounds_max_y = config->bounds_max_y;
        }
    }
    if (!are_bounds_valid(ecs_cfg)) {
        (void)invalid_arg("the bounds must be finite, with min <= max");
        return nullptr;
    }
    if (ecs_cfg.max_entities > geai::ecs::kMaxEntityCapacity) {
        (void)invalid_arg("max_entities is too large");
        return nullptr;
    }

    try {
        auto handle = std::make_unique<GeaiWorld>();
        if (!handle->world.init(ecs_cfg)) {
            throw std::bad_alloc();
        }

        // Scale the grid, pair budget and scratch stack with the world (scratch >= 4 MiB).
        // With a fixed bucket count, large worlds would degrade to near-quadratic pair tests.
        auto& physics_cfg = handle->physics_config;
        if (physics_cfg.grid_bucket_count < ecs_cfg.max_entities) {
            physics_cfg.grid_bucket_count = ecs_cfg.max_entities;
        }
        if (physics_cfg.max_candidate_pairs < 2u * ecs_cfg.max_entities) {
            physics_cfg.max_candidate_pairs = 2u * ecs_cfg.max_entities;
        }
        constexpr geai::usize kMinScratchBytes = 4u * 1024u * 1024u;
        const geai::usize wanted =
            geai::physics::recommended_scratch_bytes(ecs_cfg.max_entities, physics_cfg);
        if (!handle->frame_alloc.init(wanted > kMinScratchBytes ? wanted : kMinScratchBytes,
                                      geai::memory::MEM_PHYSICS)) {
            throw std::bad_alloc();
        }

        handle->anomaly_detector.reserve(ecs_cfg.max_entities, handle->anomaly_config.max_records);

        constexpr geai::u32 kMaxCollisionEvents = 4096u;
        handle->collision_storage.resize(kMaxCollisionEvents);
        handle->collisions.bind(handle->collision_storage.data(), kMaxCollisionEvents);
        return handle.release();
    } catch (...) {
        (void)geai::ipc::fail_from_exception();
        return nullptr;
    }
}

void geai_world_destroy(GeaiWorld* world) {
    delete world;
}

uint64_t geai_spawn_entity(GeaiWorld* world, const GeaiEntityDesc* desc) {
    if (world == nullptr || desc == nullptr) {
        (void)invalid_arg("world or desc is NULL");
        return 0ULL;
    }
    if (std::isinf(desc->pos_x) || std::isinf(desc->pos_y) ||
        !std::isfinite(desc->vel_x) || !std::isfinite(desc->vel_y) ||
        !std::isfinite(desc->half_w) || !std::isfinite(desc->half_h) ||
        desc->half_w < 0.0f || desc->half_h < 0.0f) {
        (void)invalid_arg("entity velocity and half extents must be finite (half_w/half_h >= 0), and position must not be infinite");
        return 0ULL;
    }

    geai::ecs::EntityDesc ecs_desc{};
    ecs_desc.pos_x = desc->pos_x;
    ecs_desc.pos_y = desc->pos_y;
    ecs_desc.vel_x = desc->vel_x;
    ecs_desc.vel_y = desc->vel_y;
    ecs_desc.half_w = desc->half_w;
    ecs_desc.half_h = desc->half_h;
    ecs_desc.tag = desc->tag;
    ecs_desc.is_static = desc->is_static;
    ecs_desc.inv_mass = (desc->is_static != 0u) ? 0.0f : 1.0f;
    ecs_desc.restitution = 0.5f;
    ecs_desc.collider_active = 1u;

    const geai::EntityId id = world->world.spawn_entity(ecs_desc);
    if (!id.is_valid()) {
        (void)fail(GEAI_ERR_CAPACITY, "the world is full", {});
        return 0ULL;
    }
    return id.raw;
}

GeaiResult geai_destroy_entity(GeaiWorld* world, uint64_t entity_id) {
    if (world == nullptr) {
        return null_world();
    }
    const bool ok = world->world.destroy_entity(geai::EntityId{entity_id});
    return ok ? GEAI_OK : invalid_arg("no entity with this id is alive");
}

GeaiResult geai_get_entity(const GeaiWorld* world, uint64_t entity_id, GeaiEntityState* out_state) {
    if (world == nullptr || out_state == nullptr) {
        return invalid_arg("world or out_state is NULL");
    }
    geai::u32 i = 0u;
    if (!world->world.try_get_dense_index(geai::EntityId{entity_id}, i)) {
        return dead_entity();
    }
    const auto& tr = world->world.transforms();
    const auto& vel = world->world.velocities();
    const auto& col = world->world.colliders();
    GeaiEntityState state{};
    state.id = entity_id;
    state.pos_x = tr.pos_x[i];
    state.pos_y = tr.pos_y[i];
    state.vel_x = vel.vel_x[i];
    state.vel_y = vel.vel_y[i];
    state.half_w = col.half_w[i];
    state.half_h = col.half_h[i];
    state.inv_mass = col.inv_mass[i];
    state.restitution = col.restitution[i];
    state.tag = world->world.tags().tag[i];
    state.flags = (col.is_static[i] != 0u ? static_cast<uint32_t>(GEAI_ENTITY_STATIC) : 0u) |
                  (col.active[i] != 0u ? static_cast<uint32_t>(GEAI_ENTITY_ACTIVE) : 0u);
    *out_state = state;
    return GEAI_OK;
}

GeaiResult geai_set_entity_position(GeaiWorld* world, uint64_t entity_id, float x, float y) {
    return edit_entity(world, entity_id, x, y, [&](geai::u32 dense) noexcept {
        world->world.transforms().pos_x[dense] = x;
        world->world.transforms().pos_y[dense] = y;
        return GEAI_OK;
    });
}

GeaiResult geai_set_entity_velocity(GeaiWorld* world, uint64_t entity_id, float x, float y) {
    return edit_entity(world, entity_id, x, y, [&](geai::u32 dense) noexcept {
        world->world.velocities().vel_x[dense] = x;
        world->world.velocities().vel_y[dense] = y;
        return GEAI_OK;
    });
}

GeaiResult geai_add_entity_velocity(GeaiWorld* world, uint64_t entity_id, float x, float y) {
    return edit_entity(world, entity_id, x, y,
                       [&](geai::u32 dense) noexcept { return add_velocity(world, dense, x, y); });
}

GeaiResult geai_add_entity_impulse(GeaiWorld* world, uint64_t entity_id, float x, float y) {
    return edit_entity(world, entity_id, x, y, [&](geai::u32 dense) noexcept {
        const float inv_mass = world->world.colliders().inv_mass[dense];
        return add_velocity(world, dense, x * inv_mass, y * inv_mass);
    });
}

GeaiResult geai_set_entity_active(GeaiWorld* world, uint64_t entity_id, uint8_t active) {
    return edit_entity(world, entity_id, 0.0f, 0.0f, [&](geai::u32 dense) noexcept {
        world->world.colliders().active[dense] = active != 0u ? 1u : 0u;
        return GEAI_OK;
    });
}

GeaiResult geai_list_entities(const GeaiWorld* world,
                              uint32_t tag,
                              uint32_t offset,
                              uint64_t* out_ids,
                              uint32_t capacity,
                              uint32_t* out_total) {
    if (world == nullptr) {
        return null_world();
    }
    if (!is_list_valid(out_ids, capacity, out_total)) {
        return invalid_arg(kInvalidList);
    }
    const geai::u32 count = world->world.entity_count();
    const geai::u32* tags = world->world.tags().tag;
    const geai::EntityId* ids = world->world.dense_entities();
    uint32_t found = 0u;
    for (geai::u32 i = 0; i < count; ++i) {
        if (tag != GEAI_ALL_TAGS && tags[i] != tag) {
            continue;
        }
        if (found >= offset && found - offset < capacity) {
            out_ids[found - offset] = ids[i].raw;
        }
        ++found;
    }
    *out_total = found;
    return GEAI_OK;
}

GeaiResult geai_raycast(const GeaiWorld* world,
                        float origin_x,
                        float origin_y,
                        float dir_x,
                        float dir_y,
                        float max_distance,
                        uint32_t tag_mask,
                        uint64_t ignore_entity,
                        GeaiRayHit* out_hit) {
    if (world == nullptr || out_hit == nullptr) {
        return invalid_arg("world or out_hit is NULL");
    }
    if (!std::isfinite(origin_x) || !std::isfinite(origin_y) || !std::isfinite(dir_x) || !std::isfinite(dir_y) ||
        (dir_x == 0.0f && dir_y == 0.0f)) {
        return invalid_arg("origin and direction must be finite, and the direction not zero");
    }
    if (std::isnan(max_distance) || max_distance < 0.0f) {
        return invalid_arg("max_distance must be 0 or more");
    }
    const geai::EntityId ignore{ignore_entity};
    if (ignore_entity != 0ULL && !world->world.is_alive(ignore)) {
        return dead_entity();
    }
    const geai::physics::RaycastHit hit = geai::physics::raycast(
        world->world, {origin_x, origin_y}, {dir_x, dir_y}, max_distance, tag_mask, ignore);
    *out_hit = GeaiRayHit{};
    if (hit.hit) {
        out_hit->entity = hit.entity.raw;
        out_hit->point_x = hit.point.x;
        out_hit->point_y = hit.point.y;
        out_hit->normal_x = hit.normal.x;
        out_hit->normal_y = hit.normal.y;
        out_hit->distance = hit.distance;
    }
    return GEAI_OK;
}

GeaiResult geai_query_box(const GeaiWorld* world,
                          float min_x,
                          float min_y,
                          float max_x,
                          float max_y,
                          uint32_t tag_mask,
                          uint64_t ignore_entity,
                          uint64_t* out_ids,
                          uint32_t capacity,
                          uint32_t* out_total) {
    if (world == nullptr) {
        return null_world();
    }
    if (!std::isfinite(min_x) || !std::isfinite(min_y) || !std::isfinite(max_x) || !std::isfinite(max_y) ||
        !(min_x <= max_x) || !(min_y <= max_y)) {
        return invalid_arg("the box needs finite bounds with min <= max");
    }
    if (!is_list_valid(out_ids, capacity, out_total)) {
        return invalid_arg(kInvalidList);
    }
    const geai::EntityId ignore{ignore_entity};
    if (ignore_entity != 0ULL && !world->world.is_alive(ignore)) {
        return dead_entity();
    }
    const geai::AABB box{{min_x, min_y}, {max_x, max_y}};

    // An EntityId is exactly its 64-bit value.
    static_assert(sizeof(geai::EntityId) == sizeof(uint64_t) && std::is_standard_layout_v<geai::EntityId>);
    (void)geai::physics::query_aabb_overlap(
        world->world, box, reinterpret_cast<geai::EntityId*>(out_ids), capacity, tag_mask, ignore);

    // The query only tells how many it wrote.
    const auto& tr = world->world.transforms();
    const auto& col = world->world.colliders();
    const geai::u32* tags = world->world.tags().tag;
    const geai::u32 count = world->world.entity_count();
    uint32_t found = 0u;
    for (geai::u32 i = 0; i < count; ++i) {
        const bool wanted = tag_mask == GEAI_ALL_TAGS || (tags[i] < 32u && (tag_mask & GEAI_TAG_BIT(tags[i])) != 0u);
        const geai::AABB other = geai::AABB::from_center_half_extents({tr.pos_x[i], tr.pos_y[i]},
                                                                      {col.half_w[i], col.half_h[i]});
        found += wanted && col.active[i] != 0u && box.overlaps(other) && world->world.dense_entities()[i] != ignore
                     ? 1u
                     : 0u;
    }
    *out_total = found;
    return GEAI_OK;
}

GeaiResult geai_step(GeaiWorld* world, uint32_t num_steps, float dt) {
    if (world == nullptr) {
        return null_world();
    }
    if (!(dt > 0.0f) || !std::isfinite(dt)) {
        return invalid_arg("dt must be finite and greater than 0");
    }

    return guarded([&]() -> GeaiResult {
        const bool complete = step_single_world(world, num_steps, dt);
        return complete ? GEAI_OK
                        : fail(GEAI_ERR_CAPACITY, "the scene is too dense: some collisions were not resolved", {});
    });
}

GeaiResult geai_world_step_batch(GeaiWorld* const* worlds,
                                 uint32_t count,
                                 float dt,
                                 uint32_t substeps) {
    if (count == 0u) {
        return GEAI_OK;
    }
    if (worlds == nullptr) {
        return invalid_arg("worlds is NULL");
    }
    if (!(dt > 0.0f) || !std::isfinite(dt)) {
        return invalid_arg("dt must be finite and greater than 0");
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (worlds[i] == nullptr) {
            return invalid_arg("worlds contains a NULL element");
        }
    }
    if (substeps == 0u) {
        return GEAI_OK;
    }

    return guarded([&]() -> GeaiResult {
        WorldBatchContext ctx{};
        ctx.worlds = worlds;
        ctx.count = count;
        ctx.dt = dt;
        ctx.substeps = substeps;

#if defined(_WIN32)
        if (count >= 4u) {
            PTP_WORK work = CreateThreadpoolWork(&world_batch_tp_callback, &ctx, nullptr);
            if (work != nullptr) {
                SYSTEM_INFO si{};
                GetSystemInfo(&si);
                const uint32_t hw = si.dwNumberOfProcessors > 1u ? static_cast<uint32_t>(si.dwNumberOfProcessors) : 1u;
                const uint32_t workers = std::min(count, hw);
                for (uint32_t w = 1u; w < workers; ++w) {
                    SubmitThreadpoolWork(work);
                }
                world_batch_worker(&ctx);
                WaitForThreadpoolWorkCallbacks(work, FALSE);
                CloseThreadpoolWork(work);
            } else {
                world_batch_worker(&ctx);
            }
        } else {
            world_batch_worker(&ctx);
        }
#else
        world_batch_worker(&ctx);
#endif

        if (ctx.any_exception.load(std::memory_order_relaxed)) {
            return fail(GEAI_ERR_OUT_OF_MEMORY, "batch step failed with exception", {});
        }
        return ctx.all_complete.load(std::memory_order_relaxed)
                   ? GEAI_OK
                   : fail(GEAI_ERR_CAPACITY, "the scene is too dense: some collisions were not resolved", {});
    });
}

GeaiResult geai_list_collisions(const GeaiWorld* world,
                                uint32_t offset,
                                GeaiCollision* out_collisions,
                                uint32_t capacity,
                                uint32_t* out_total) {
    if (world == nullptr) {
        return null_world();
    }
    if (!is_list_valid(out_collisions, capacity, out_total)) {
        return invalid_arg(kInvalidList);
    }
    const uint32_t total = world->collisions.count;
    const uint32_t n = std::min(total - std::min(offset, total), capacity);
    for (uint32_t i = 0; i < n; ++i) {
        const geai::physics::CollisionEvent& ev = world->collisions.events[offset + i];
        out_collisions[i] = GeaiCollision{ev.entity_a.raw,    ev.entity_b.raw,    ev.normal.x,    ev.normal.y,
                                          ev.contact_point.x, ev.contact_point.y, ev.penetration, ev.impulse,
                                          ev.tick};
    }
    *out_total = total;
    return GEAI_OK;
}

GeaiResult geai_snapshot_save(GeaiWorld* world, uint32_t slot) {
    if (world == nullptr) {
        return null_world();
    }
    if (slot >= GEAI_MAX_SNAPSHOT_SLOTS) {
        return invalid_slot();
    }
    return guarded([&]() -> GeaiResult {
        // Copy everything that can fail first so a failed save leaves the slot as it was.
        auto detector = world->anomaly_detector;
        std::vector<geai::physics::CollisionEvent> events(world->collisions.begin(),
                                                          world->collisions.end());
        SnapshotSlot& dst = world->snapshots[slot];
        if (!world->world.save_snapshot(dst.world)) {
            throw std::bad_alloc();
        }
        dst.anomaly_detector = std::move(detector);
        dst.collisions = std::move(events);
        dst.dropped_collisions = world->collisions.dropped;
        return GEAI_OK;
    });
}

GeaiResult geai_snapshot_restore(GeaiWorld* world, uint32_t slot) {
    if (world == nullptr) {
        return null_world();
    }
    if (slot >= GEAI_MAX_SNAPSHOT_SLOTS || !world->snapshots[slot].world.is_valid()) {
        return invalid_slot();
    }
    return guarded([&]() -> GeaiResult {
        const SnapshotSlot& src = world->snapshots[slot];
        if (!world->world.restore_snapshot(src.world)) {
            return invalid_slot();
        }
        // Copied, not moved: the live detector keeps the memory reserved at creation, so this does
        // not allocate and geai_step() stays free of heap use.
        world->anomaly_detector = src.anomaly_detector;
        world->collisions.clear();
        for (const auto& ev : src.collisions) {
            (void)world->collisions.push(ev);
        }
        world->collisions.dropped = src.dropped_collisions;
        return GEAI_OK;
    });
}

uint64_t geai_state_hash(const GeaiWorld* world) {
    if (world == nullptr) {
        return 0ULL;
    }
    return world->world.compute_state_hash();
}

uint64_t geai_world_tick(const GeaiWorld* world) {
    if (world == nullptr) {
        return 0ULL;
    }
    return world->world.tick();
}

uint32_t geai_world_entity_count(const GeaiWorld* world) {
    if (world == nullptr) {
        return 0u;
    }
    return world->world.entity_count();
}

GeaiResult geai_observe_json(const GeaiWorld* world,
                             char* out_buffer,
                             size_t buffer_size,
                             size_t* out_written) {
    if (world == nullptr) {
        return null_world();
    }
    if (out_buffer == nullptr && buffer_size > 0u) {
        return invalid_arg("out_buffer is NULL, but buffer_size is not 0");
    }

    return guarded([&]() -> GeaiResult {
        // Entities may have been spawned or destroyed since the last step, so check the current
        // state and take only the history-based "stuck" records from the detector.
        geai::observer::AnomalyReport report = geai::observer::AnomalyDetector::analyze_stateless(
            world->world, world->anomaly_config);
        const auto& last = world->anomaly_detector.last_report();
        report.stuck_count = last.stuck_count;
        for (const auto& rec : last.records) {
            if (rec.type != geai::observer::ANOMALY_STUCK) {
                continue;
            }
            if (world->world.is_alive(rec.entity)) {
                report.records.push_back(rec);
            } else {
                --report.stuck_count;
            }
        }

        const bool ok = geai::observer::SemanticObserver::export_json_to_buffer(
            world->world,
            out_buffer,
            buffer_size,
            out_written,
            &world->collisions,
            &report,
            world->observer_config);
        return ok ? GEAI_OK : geai::ipc::buffer_too_small();
    });
}

GeaiResult geai_render_ppm(const GeaiWorld* world,
                           const GeaiRenderConfig* config,
                           const char* file_path) {
    if (world == nullptr || file_path == nullptr || file_path[0] == '\0') {
        return invalid_arg("world is NULL, or file_path is NULL or empty");
    }

    geai::observer::RenderConfig rcfg{};
    if (config != nullptr) {
        rcfg.width = (config->width > 0u) ? config->width : 320u;
        rcfg.height = (config->height > 0u) ? config->height : 240u;
        rcfg.viewport = geai::AABB{
            {config->view_min_x, config->view_min_y},
            {config->view_max_x, config->view_max_y},
        };
        rcfg.draw_velocities = (config->draw_velocities != 0u);
        rcfg.draw_collisions = (config->draw_collisions != 0u);
        rcfg.draw_grid = (config->draw_grid != 0u);
    } else {
        rcfg.width = 640u;
        rcfg.height = 480u;
        rcfg.viewport = world->world.bounds();
        rcfg.draw_velocities = true;
        rcfg.draw_collisions = true;
        rcfg.draw_grid = true;
    }

    return guarded([&]() -> GeaiResult {
        geai::observer::SoftwareRenderer renderer;
        if (!renderer.render(world->world, rcfg, &world->collisions)) {
            return invalid_arg("the picture is too large or the view is empty or not finite");
        }
        return renderer.write_ppm(file_path) ? GEAI_OK
                                             : fail(GEAI_ERR_IO_FAILED, "could not write the file", file_path);
    });
}

}  // extern "C"
