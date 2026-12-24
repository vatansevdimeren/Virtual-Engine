#include "geai/ecs.hpp"
#include "heap_check.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

#define GEAI_CHECK(cond)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

void test_spawn_destroy_and_stale_handles() {
    using namespace geai;
    using namespace geai::ecs;

    World world;
    WorldConfig cfg{};
    cfg.max_entities = 128;
    cfg.rng_seed = 42;
    GEAI_CHECK(world.init(cfg));
    GEAI_CHECK(world.is_initialized());
    GEAI_CHECK(world.entity_count() == 0);

    // Spawn 3 entities
    EntityDesc d0{};
    d0.pos_x = 1.0f;
    d0.pos_y = 2.0f;
    d0.tag = TAG_PLAYER;

    EntityDesc d1{};
    d1.pos_x = 10.0f;
    d1.pos_y = 20.0f;
    d1.tag = TAG_ENEMY;

    EntityDesc d2{};
    d2.pos_x = 100.0f;
    d2.pos_y = 200.0f;
    d2.tag = TAG_WALL;
    d2.is_static = 1;

    const EntityId e0 = world.spawn_entity(d0);
    const EntityId e1 = world.spawn_entity(d1);
    const EntityId e2 = world.spawn_entity(d2);

    GEAI_CHECK(e0.is_valid());
    GEAI_CHECK(e1.is_valid());
    GEAI_CHECK(e2.is_valid());
    GEAI_CHECK(world.entity_count() == 3);
    GEAI_CHECK(world.is_alive(e0));
    GEAI_CHECK(world.is_alive(e1));
    GEAI_CHECK(world.is_alive(e2));

    // Destroy middle entity e1 -> e2 should swap-and-pop into dense index 1
    GEAI_CHECK(world.destroy_entity(e1));
    GEAI_CHECK(world.entity_count() == 2);
    GEAI_CHECK(!world.is_alive(e1));
    GEAI_CHECK(!world.destroy_entity(e1));  // Double-destroy must fail safely

    u32 idx0 = 0, idx2 = 0, idx_stale = 0;
    GEAI_CHECK(world.try_get_dense_index(e0, idx0));
    GEAI_CHECK(world.try_get_dense_index(e2, idx2));
    GEAI_CHECK(!world.try_get_dense_index(e1, idx_stale));
    GEAI_CHECK(idx0 == 0);
    GEAI_CHECK(idx2 == 1);

    // Verify swapped e2 component data remained intact
    GEAI_CHECK(world.transforms().pos_x[idx2] == 100.0f);
    GEAI_CHECK(world.transforms().pos_y[idx2] == 200.0f);
    GEAI_CHECK(world.tags().tag[idx2] == TAG_WALL);
    GEAI_CHECK(world.colliders().is_static[idx2] == 1u);
    GEAI_CHECK(world.colliders().inv_mass[idx2] == 0.0f);

    // Spawn a new entity: should recycle e1's slot with incremented generation
    EntityDesc d3{};
    d3.pos_x = 55.0f;
    d3.pos_y = 66.0f;
    d3.tag = TAG_GOAL;
    const EntityId e3 = world.spawn_entity(d3);

    GEAI_CHECK(e3.is_valid());
    GEAI_CHECK(e3.index() == e1.index());
    GEAI_CHECK(e3.generation() == e1.generation() + 1u);
    GEAI_CHECK(world.is_alive(e3));
    GEAI_CHECK(!world.is_alive(e1));        // Old handle MUST still be rejected!
    GEAI_CHECK(!world.destroy_entity(e1));  // Stale handle MUST NOT destroy e3!
    GEAI_CHECK(world.is_alive(e3));

    // Invalid handle checks
    GEAI_CHECK(!world.is_alive(EntityId::invalid()));
    GEAI_CHECK(!world.destroy_entity(EntityId::invalid()));

    world.shutdown();
}

void test_large_soa_alignment_and_contiguity() {
    using namespace geai;
    using namespace geai::ecs;

    constexpr u32 kEntityCount = 12000u;

    World world;
    WorldConfig cfg{};
    cfg.max_entities = kEntityCount;
    cfg.rng_seed = 1337;
    GEAI_CHECK(world.init(cfg));

    // Verify 64-byte alignment of all SoA arrays and header
    GEAI_CHECK(is_aligned(world.header(), kCacheLineSize));
    GEAI_CHECK(is_aligned(world.dense_entities(), kCacheLineSize));
    GEAI_CHECK(is_aligned(world.transforms().pos_x, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.transforms().pos_y, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.velocities().vel_x, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.velocities().vel_y, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.colliders().half_w, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.colliders().half_h, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.colliders().inv_mass, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.colliders().restitution, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.colliders().is_static, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.colliders().active, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.tags().tag, kCacheLineSize));
    GEAI_CHECK(is_aligned(world.tags().flags, kCacheLineSize));

    // Verify ALL pointers live inside the single contiguous LinearArena
    const byte* arena_begin = world.arena().base_ptr();
    const byte* arena_end = arena_begin + world.arena().used_bytes();
    auto in_arena = [&](const void* ptr) -> bool {
        const auto* p = static_cast<const byte*>(ptr);
        return p >= arena_begin && p < arena_end;
    };

    GEAI_CHECK(in_arena(world.header()));
    GEAI_CHECK(in_arena(world.dense_entities()));
    GEAI_CHECK(in_arena(world.transforms().pos_x));
    GEAI_CHECK(in_arena(world.transforms().pos_y));
    GEAI_CHECK(in_arena(world.velocities().vel_x));
    GEAI_CHECK(in_arena(world.velocities().vel_y));
    GEAI_CHECK(in_arena(world.colliders().half_w));
    GEAI_CHECK(in_arena(world.colliders().half_h));
    GEAI_CHECK(in_arena(world.colliders().inv_mass));
    GEAI_CHECK(in_arena(world.colliders().restitution));
    GEAI_CHECK(in_arena(world.colliders().is_static));
    GEAI_CHECK(in_arena(world.colliders().active));
    GEAI_CHECK(in_arena(world.tags().tag));
    GEAI_CHECK(in_arena(world.tags().flags));

    // Spawn 12,000 entities
    std::vector<EntityId> ids;
    ids.reserve(kEntityCount);
    for (u32 i = 0; i < kEntityCount; ++i) {
        EntityDesc desc{};
        desc.pos_x = static_cast<f32>(i) * 0.25f;
        desc.pos_y = static_cast<f32>(i) * -0.5f;
        desc.vel_x = 1.0f;
        desc.vel_y = -1.0f;
        desc.tag = (i % 6u) + 1u;
        const EntityId id = world.spawn_entity(desc);
        GEAI_CHECK(id.is_valid());
        ids.push_back(id);
    }

    GEAI_CHECK(world.entity_count() == kEntityCount);
    // Capacity full -> next spawn must fail
    GEAI_CHECK(!world.spawn_entity().is_valid());

    // Destroy every even entity (6,000 entities) and verify dense packing
    for (u32 i = 0; i < kEntityCount; i += 2u) {
        GEAI_CHECK(world.destroy_entity(ids[i]));
    }
    GEAI_CHECK(world.entity_count() == kEntityCount / 2u);

    for (u32 i = 0; i < kEntityCount; ++i) {
        if ((i & 1u) == 0u) {
            GEAI_CHECK(!world.is_alive(ids[i]));
        } else {
            GEAI_CHECK(world.is_alive(ids[i]));
        }
    }

    world.shutdown();
}

void run_deterministic_sim_steps(geai::ecs::World& world, geai::u32 num_ticks) {
    using namespace geai;
    using namespace geai::ecs;

    constexpr f32 dt = 1.0f / 60.0f;

    for (u32 t = 0; t < num_ticks; ++t) {
        // Deterministic integration over dense SoA arrays
        const u32 count = world.entity_count();
        f32* px = world.transforms().pos_x;
        f32* py = world.transforms().pos_y;
        f32* vx = world.velocities().vel_x;
        f32* vy = world.velocities().vel_y;
        const u8* is_static = world.colliders().is_static;

        for (u32 i = 0; i < count; ++i) {
            if (!is_static[i]) {
                px[i] += vx[i] * dt;
                py[i] += vy[i] * dt;
                // Deterministic bounce inside [-500, 500]
                if (px[i] > 500.0f || px[i] < -500.0f) {
                    vx[i] = -vx[i];
                }
                if (py[i] > 500.0f || py[i] < -500.0f) {
                    vy[i] = -vy[i];
                }
            }
        }

        // Periodically mutate world using World's deterministic PCG32 RNG
        if ((t % 10u) == 0u && world.entity_count() > 20u) {
            const u32 victim_dense = world.rng().bounded_u32(world.entity_count());
            const EntityId victim = world.entity_at(victim_dense);
            (void)world.destroy_entity(victim);

            EntityDesc desc{};
            desc.pos_x = world.rng().range_f32(-100.0f, 100.0f);
            desc.pos_y = world.rng().range_f32(-100.0f, 100.0f);
            desc.vel_x = world.rng().range_f32(-25.0f, 25.0f);
            desc.vel_y = world.rng().range_f32(-25.0f, 25.0f);
            desc.tag = (world.rng().bounded_u32(6u)) + 1u;
            (void)world.spawn_entity(desc);
        }

        world.advance_tick();
    }
}

void test_time_travel_bit_exact_determinism() {
    using namespace geai;
    using namespace geai::ecs;

    World world;
    WorldConfig cfg{};
    cfg.max_entities = 2048;
    cfg.rng_seed = 0xCAFEBABE12345678ULL;
    GEAI_CHECK(world.init(cfg));

    // Populate initial scene at Tick 0
    for (u32 i = 0; i < 500; ++i) {
        EntityDesc desc{};
        desc.pos_x = world.rng().range_f32(-200.0f, 200.0f);
        desc.pos_y = world.rng().range_f32(-200.0f, 200.0f);
        desc.vel_x = world.rng().range_f32(-30.0f, 30.0f);
        desc.vel_y = world.rng().range_f32(-30.0f, 30.0f);
        desc.half_w = 1.0f;
        desc.half_h = 1.0f;
        desc.is_static = (i % 25u == 0u) ? 1u : 0u;
        desc.tag = (i % 6u) + 1u;
        GEAI_CHECK(world.spawn_entity(desc).is_valid());
    }

    GEAI_CHECK(world.tick() == 0ULL);
    const u64 hash_tick0 = world.compute_state_hash();
    const u64 arena_hash_tick0 = world.compute_arena_hash();

    // Save Tick 0 snapshot
    WorldSnapshot snap_tick0;
    GEAI_CHECK(world.save_snapshot(snap_tick0));
    GEAI_CHECK(snap_tick0.is_valid());
    GEAI_CHECK(snap_tick0.tick() == 0ULL);
    GEAI_CHECK(snap_tick0.size_bytes() == world.arena().used_bytes());

    // Run 1: step 500 ticks
    run_deterministic_sim_steps(world, 500u);
    GEAI_CHECK(world.tick() == 500ULL);
    const u64 hash1 = world.compute_state_hash();
    const u64 arena_hash1 = world.compute_arena_hash();
    GEAI_CHECK(hash1 != hash_tick0);

    // Restore Tick 0 snapshot
    GEAI_CHECK(world.restore_snapshot(snap_tick0));
    GEAI_CHECK(world.tick() == 0ULL);
    GEAI_CHECK(world.compute_state_hash() == hash_tick0);
    GEAI_CHECK(world.compute_arena_hash() == arena_hash_tick0);

    // Run 2: repeat identical 500 ticks
    run_deterministic_sim_steps(world, 500u);
    GEAI_CHECK(world.tick() == 500ULL);
    const u64 hash2 = world.compute_state_hash();
    const u64 arena_hash2 = world.compute_arena_hash();

    // Bit-exact determinism check!
    GEAI_CHECK(hash1 == hash2);
    GEAI_CHECK(arena_hash1 == arena_hash2);

    snap_tick0.release();
    world.shutdown();
}

void test_hash_covers_slot_allocator() {
    using namespace geai;
    using namespace geai::ecs;

    // Same live entities, but the free lists are in a different order: future ids will differ.
    World a;
    World b;
    WorldConfig cfg{};
    cfg.max_entities = 8;
    GEAI_CHECK(a.init(cfg) && b.init(cfg));
    EntityId ids[3]{};
    for (EntityId& id : ids) {
        id = a.spawn_entity();
        GEAI_CHECK(b.spawn_entity() == id);
    }
    GEAI_CHECK(a.compute_state_hash() == b.compute_state_hash());
    GEAI_CHECK(a.destroy_entity(ids[2]) && a.destroy_entity(ids[1]));
    GEAI_CHECK(b.destroy_entity(ids[1]) && b.destroy_entity(ids[2]));
    GEAI_CHECK(a.compute_state_hash() != b.compute_state_hash());
}

void test_generation_exhaustion_and_snapshot_validation() {
    using namespace geai;
    using namespace geai::ecs;

    World world;
    WorldConfig cfg{};
    cfg.max_entities = 2;
    GEAI_CHECK(world.init(cfg));
    const EntityId first = world.spawn_entity();
    GEAI_CHECK(world.destroy_entity(first));

    // Patch a snapshot so that slot 0 is at its last generation (the array follows the header).
    WorldSnapshot snap;
    GEAI_CHECK(world.save_snapshot(snap));
    std::vector<byte> bytes(snap.data(), snap.data() + snap.size_bytes());
    const u32 last_generation = EntityId::kMaxGeneration;
    std::memcpy(bytes.data() + align_up(sizeof(WorldHeader), kCacheLineSize), &last_generation, sizeof(u32));
    WorldSnapshot patched;
    GEAI_CHECK(patched.copy_from(bytes.data(), bytes.size(), 0, cfg.max_entities));
    GEAI_CHECK(world.restore_snapshot(patched));

    const EntityId last = world.spawn_entity();
    GEAI_CHECK(last.index() == 0u && last.generation() == EntityId::kMaxGeneration);
    GEAI_CHECK(world.destroy_entity(last));
    // Slot 0 is retired: only slot 1 is left and no old handle comes back to life.
    GEAI_CHECK(world.spawn_entity().index() == 1u);
    GEAI_CHECK(!world.spawn_entity().is_valid());
    GEAI_CHECK(!world.is_alive(first) && !world.is_alive(last));

    // A header whose counters would index past the arrays is refused.
    WorldHeader bad{};
    std::memcpy(&bad, bytes.data(), sizeof(bad));
    bad.entity_count = 1000000u;
    std::memcpy(bytes.data(), &bad, sizeof(bad));
    GEAI_CHECK(patched.copy_from(bytes.data(), bytes.size(), 0, cfg.max_entities));
    const u64 hash_before = world.compute_state_hash();
    GEAI_CHECK(!world.restore_snapshot(patched));
    GEAI_CHECK(world.compute_state_hash() == hash_before);

    // Growing a snapshot buffer keeps the saved state.
    GEAI_CHECK(snap.reserve(snap.capacity_bytes() * 4u));
    GEAI_CHECK(snap.is_valid() && world.restore_snapshot(snap));
}

void test_clear_and_rng_range() {
    using namespace geai;
    using namespace geai::ecs;

    World world;
    WorldConfig cfg{};
    cfg.max_entities = 16;
    cfg.rng_seed = 42;
    GEAI_CHECK(world.init(cfg));
    const u64 fresh = world.compute_arena_hash();
    (void)world.spawn_entity();
    (void)world.rng().next_u32();
    world.clear();
    GEAI_CHECK(world.compute_arena_hash() == fresh);

    cfg.max_entities = std::numeric_limits<u32>::max();
    GEAI_CHECK(!world.init(cfg));

    PCG32 rng(7);
    const i32 lo = std::numeric_limits<i32>::min();
    const i32 hi = std::numeric_limits<i32>::max();
    GEAI_CHECK(rng.range_i32(lo, hi) != rng.range_i32(lo, hi));
}

void test_zero_leaks() {
    using namespace geai;
    using namespace geai::memory;

    const usize before = MemoryTracker::instance().active_allocations();
    {
        geai::ecs::World world;
        geai::ecs::WorldConfig cfg{};
        cfg.max_entities = 256;
        GEAI_CHECK(world.init(cfg));

        geai::ecs::WorldSnapshot snap;
        GEAI_CHECK(world.save_snapshot(snap));
        // Second save reuses existing snapshot buffer (no extra allocation)
        GEAI_CHECK(world.save_snapshot(snap));
    }
    const usize after = MemoryTracker::instance().active_allocations();
    GEAI_CHECK(after == before);
}

}  // namespace

int main() {
    test_spawn_destroy_and_stale_handles();
    test_large_soa_alignment_and_contiguity();
    test_time_travel_bit_exact_determinism();
    test_hash_covers_slot_allocator();
    test_generation_exhaustion_and_snapshot_validation();
    test_clear_and_rng_range();
    test_zero_leaks();

    if (g_failures == 0) {
        std::printf("[PASS] test_ecs: all checks passed.\n");
        return EXIT_SUCCESS;
    }

    std::fprintf(stderr, "[FAIL] test_ecs: %d check(s) failed.\n", g_failures);
    return EXIT_FAILURE;
}
