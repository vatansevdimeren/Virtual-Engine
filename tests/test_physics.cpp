#include "geai/ecs.hpp"
#include "geai/memory.hpp"
#include "geai/physics.hpp"
#include "heap_check.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace geai;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] test_physics.cpp:%d: %s\n", line, expr);
        ++g_failures;
    }
}

#define GEAI_CHECK(expr) check((expr), #expr, __LINE__)

bool approx(f32 a, f32 b, f32 eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

// 1. Dynamic-vs-dynamic head-on elastic collision resolution & event ordering
void test_dynamic_collision_resolution() {
    ecs::World world;
    ecs::WorldConfig wcfg{};
    wcfg.max_entities = 64u;
    GEAI_CHECK(world.init(wcfg));

    memory::FrameStackAllocator frame_alloc;
    GEAI_CHECK(frame_alloc.init(1024ULL * 1024ULL, memory::MEM_PHYSICS));

    ecs::EntityDesc a{};
    a.pos_x = -1.0f;
    a.pos_y = 0.0f;
    a.vel_x = 10.0f;
    a.vel_y = 0.0f;
    a.half_w = 0.5f;
    a.half_h = 0.5f;
    a.inv_mass = 1.0f;
    a.restitution = 1.0f;
    a.tag = ecs::TAG_PLAYER;

    ecs::EntityDesc b{};
    b.pos_x = 1.0f;
    b.pos_y = 0.0f;
    b.vel_x = -10.0f;
    b.vel_y = 0.0f;
    b.half_w = 0.5f;
    b.half_h = 0.5f;
    b.inv_mass = 1.0f;
    b.restitution = 1.0f;
    b.tag = ecs::TAG_ENEMY;

    const EntityId id_a = world.spawn_entity(a);
    const EntityId id_b = world.spawn_entity(b);
    GEAI_CHECK(id_a.is_valid() && id_b.is_valid());

    physics::CollisionEvent events_storage[64]{};
    physics::CollisionEventBuffer ev_buf{};
    ev_buf.bind(events_storage, 64u);

    const f32 dt = 1.0f / 60.0f;
    bool collided = false;
    for (u32 step = 0u; step < 20u; ++step) {
        const auto stats = physics::step_physics(world, frame_alloc, dt, ev_buf);
        world.advance_tick(1u);
        // FrameStackAllocator must be restored cleanly after step_physics
        GEAI_CHECK(frame_alloc.used_bytes() == 0u);
        if (ev_buf.count > 0u) {
            collided = true;
            GEAI_CHECK(stats.resolved_collisions == 1u);
            GEAI_CHECK(ev_buf.count == 1u);
            GEAI_CHECK(ev_buf.events[0].entity_a < ev_buf.events[0].entity_b);
            GEAI_CHECK(ev_buf.events[0].entity_a == id_a);
            GEAI_CHECK(ev_buf.events[0].entity_b == id_b);
            GEAI_CHECK(approx(ev_buf.events[0].normal.x, 1.0f));
            GEAI_CHECK(approx(ev_buf.events[0].normal.y, 0.0f));
            GEAI_CHECK(ev_buf.events[0].impulse > 0.0f);
            break;
        }
    }
    GEAI_CHECK(collided);

    u32 da = 0u, db = 0u;
    GEAI_CHECK(world.try_get_dense_index(id_a, da));
    GEAI_CHECK(world.try_get_dense_index(id_b, db));

    // Equal-mass elastic head-on collision: velocities swap signs
    GEAI_CHECK(approx(world.velocities().vel_x[da], -10.0f, 1e-3f));
    GEAI_CHECK(approx(world.velocities().vel_x[db], 10.0f, 1e-3f));
    // Positions must be separated (no remaining overlap)
    GEAI_CHECK(world.transforms().pos_x[db] - world.transforms().pos_x[da] >= 1.0f - 1e-4f);

    frame_alloc.shutdown();
    world.shutdown();
}

// 2. Static wall blocking (dynamic body cannot penetrate static wall, wall stays fixed)
void test_static_wall_blocking() {
    ecs::World world;
    ecs::WorldConfig wcfg{};
    wcfg.max_entities = 64u;
    GEAI_CHECK(world.init(wcfg));

    memory::FrameStackAllocator frame_alloc;
    GEAI_CHECK(frame_alloc.init(1024ULL * 1024ULL, memory::MEM_PHYSICS));

    ecs::EntityDesc wall{};
    wall.pos_x = 5.0f;
    wall.pos_y = 0.0f;
    wall.half_w = 0.5f;
    wall.half_h = 10.0f;
    wall.is_static = 1u;
    wall.restitution = 0.0f;
    wall.tag = ecs::TAG_WALL;

    ecs::EntityDesc player{};
    player.pos_x = 0.0f;
    player.pos_y = 0.0f;
    player.vel_x = 12.0f;
    player.vel_y = 0.0f;
    player.half_w = 0.5f;
    player.half_h = 0.5f;
    player.inv_mass = 1.0f;
    player.restitution = 0.0f;
    player.tag = ecs::TAG_PLAYER;

    const EntityId wall_id = world.spawn_entity(wall);
    const EntityId player_id = world.spawn_entity(player);

    physics::CollisionEvent events_storage[32]{};
    physics::CollisionEventBuffer ev_buf{};
    ev_buf.bind(events_storage, 32u);

    const f32 dt = 1.0f / 60.0f;
    u32 total_hits = 0u;
    for (u32 step = 0u; step < 60u; ++step) {
        physics::step_physics(world, frame_alloc, dt, ev_buf);
        world.advance_tick(1u);
        total_hits += ev_buf.count;
    }

    GEAI_CHECK(total_hits >= 1u);

    u32 dw = 0u, dp = 0u;
    GEAI_CHECK(world.try_get_dense_index(wall_id, dw));
    GEAI_CHECK(world.try_get_dense_index(player_id, dp));

    // Wall must not have moved at all
    GEAI_CHECK(approx(world.transforms().pos_x[dw], 5.0f, 1e-6f));
    GEAI_CHECK(approx(world.transforms().pos_y[dw], 0.0f, 1e-6f));

    // Player right edge (pos_x + 0.5) must be <= wall left edge (5.0 - 0.5 = 4.5)
    GEAI_CHECK(world.transforms().pos_x[dp] <= 4.0f + 1e-4f);
    // Inelastic collision stops player's x velocity
    GEAI_CHECK(approx(world.velocities().vel_x[dp], 0.0f, 1e-4f));

    frame_alloc.shutdown();
    world.shutdown();
}

// 3. Raycast accuracy, tag filtering, ignore_entity, and AABB overlap query determinism
void test_raycast_and_overlap_queries() {
    ecs::World world;
    ecs::WorldConfig wcfg{};
    wcfg.max_entities = 64u;
    GEAI_CHECK(world.init(wcfg));

    ecs::EntityDesc e1{};
    e1.pos_x = 5.0f;
    e1.pos_y = 0.0f;
    e1.half_w = 1.0f;
    e1.half_h = 1.0f;
    e1.tag = ecs::TAG_ENEMY;
    const EntityId id1 = world.spawn_entity(e1);

    ecs::EntityDesc e2{};
    e2.pos_x = 10.0f;
    e2.pos_y = 0.0f;
    e2.half_w = 1.0f;
    e2.half_h = 1.0f;
    e2.tag = ecs::TAG_WALL;
    const EntityId id2 = world.spawn_entity(e2);

    // Overlapping box at same x as e1 to test deterministic tie-breaking by EntityId
    ecs::EntityDesc e3{};
    e3.pos_x = 5.0f;
    e3.pos_y = 0.5f;
    e3.half_w = 1.0f;
    e3.half_h = 1.0f;
    e3.tag = ecs::TAG_ENEMY;
    const EntityId id3 = world.spawn_entity(e3);

    // Ray from origin along +X hits at x = 4.0 (distance = 4.0). Both id1 and id3 tie at t=4.0;
    // deterministic tie-breaker must return the smaller EntityId (id1).
    const auto hit1 = physics::raycast(world, {0.0f, 0.0f}, {1.0f, 0.0f}, 20.0f);
    GEAI_CHECK(hit1.hit);
    GEAI_CHECK(hit1.entity == id1);
    GEAI_CHECK(approx(hit1.distance, 4.0f, 1e-4f));
    GEAI_CHECK(approx(hit1.point.x, 4.0f, 1e-4f));
    GEAI_CHECK(approx(hit1.point.y, 0.0f, 1e-4f));
    GEAI_CHECK(approx(hit1.normal.x, -1.0f, 1e-4f));
    GEAI_CHECK(approx(hit1.normal.y, 0.0f, 1e-4f));

    // Tag mask filtering: only TAG_WALL -> should skip id1 & id3 and hit id2 at x = 9.0
    const u32 wall_mask = 1u << ecs::TAG_WALL;
    const auto hit_wall = physics::raycast(world, {0.0f, 0.0f}, {1.0f, 0.0f}, 20.0f, wall_mask);
    GEAI_CHECK(hit_wall.hit);
    GEAI_CHECK(hit_wall.entity == id2);
    GEAI_CHECK(approx(hit_wall.distance, 9.0f, 1e-4f));

    // Ignore id1 -> should hit id3 at distance 4.0
    const auto hit_ignore = physics::raycast(world, {0.0f, 0.0f}, {1.0f, 0.0f}, 20.0f, 0xFFFFFFFFu, id1);
    GEAI_CHECK(hit_ignore.hit);
    GEAI_CHECK(hit_ignore.entity == id3);
    GEAI_CHECK(approx(hit_ignore.distance, 4.0f, 1e-4f));

    // Short ray misses everything
    const auto miss = physics::raycast(world, {0.0f, 0.0f}, {1.0f, 0.0f}, 3.5f);
    GEAI_CHECK(!miss.hit);

    // Ray starting inside id1 hits at distance 0
    const auto inside = physics::raycast(world, {5.0f, 0.0f}, {0.0f, 1.0f}, 10.0f, 0xFFFFFFFFu, id3);
    GEAI_CHECK(inside.hit);
    GEAI_CHECK(inside.entity == id1);
    GEAI_CHECK(approx(inside.distance, 0.0f, 1e-5f));

    // AABB overlap query must return EntityIds in ascending deterministic order
    EntityId found[8]{};
    const AABB query{{3.5f, -2.0f}, {11.5f, 2.0f}};
    const u32 n = physics::query_aabb_overlap(world, query, found, 8u);
    GEAI_CHECK(n == 3u);
    GEAI_CHECK(found[0] == id1);
    GEAI_CHECK(found[1] == id2);
    GEAI_CHECK(found[2] == id3);

    // Bounded max_out=2 returns the 2 smallest EntityIds
    EntityId bounded[2]{};
    const u32 nb = physics::query_aabb_overlap(world, query, bounded, 2u);
    GEAI_CHECK(nb == 2u);
    GEAI_CHECK(bounded[0] == id1);
    GEAI_CHECK(bounded[1] == id2);

    world.shutdown();
}

// 4. SIMD vs scalar bit-exact equivalence
void test_simd_vs_scalar_equivalence() {
    ecs::World w_simd;
    ecs::World w_scalar;
    ecs::WorldConfig wcfg{};
    wcfg.max_entities = 512u;
    GEAI_CHECK(w_simd.init(wcfg));
    GEAI_CHECK(w_scalar.init(wcfg));

    PCG32 rng(987654321ULL);
    for (u32 i = 0u; i < 253u; ++i) {
        ecs::EntityDesc d{};
        d.pos_x = rng.range_f32(-50.0f, 50.0f);
        d.pos_y = rng.range_f32(-50.0f, 50.0f);
        d.vel_x = rng.range_f32(-10.0f, 10.0f);
        d.vel_y = rng.range_f32(-10.0f, 10.0f);
        d.is_static = (i % 7u == 0u) ? 1u : 0u;
        w_simd.spawn_entity(d);
        w_scalar.spawn_entity(d);
    }

    const f32 dt = 1.0f / 60.0f;
    for (u32 step = 0u; step < 50u; ++step) {
        physics::integrate_positions(w_simd, dt, true);
        physics::integrate_positions(w_scalar, dt, false);
    }

    GEAI_CHECK(w_simd.compute_state_hash() == w_scalar.compute_state_hash());

    w_simd.shutdown();
    w_scalar.shutdown();
}

// 5. Multi-entity determinism (identical state hash across repeated runs & snapshot restore)
void test_multi_entity_determinism() {
    ecs::World world;
    ecs::WorldConfig wcfg{};
    wcfg.max_entities = 1024u;
    wcfg.rng_seed = 424242ULL;
    GEAI_CHECK(world.init(wcfg));

    memory::FrameStackAllocator frame_alloc;
    GEAI_CHECK(frame_alloc.init(4ULL * 1024ULL * 1024ULL, memory::MEM_PHYSICS));

    // Arena walls
    const ecs::EntityDesc walls[] = {
        {0.0f, -20.0f, 0.0f, 0.0f, 20.0f, 0.5f, 0.0f, 0.5f, ecs::TAG_WALL, 0u, 1u, 1u, 0u},
        {0.0f, 20.0f, 0.0f, 0.0f, 20.0f, 0.5f, 0.0f, 0.5f, ecs::TAG_WALL, 0u, 1u, 1u, 0u},
        {-20.0f, 0.0f, 0.0f, 0.0f, 0.5f, 20.0f, 0.0f, 0.5f, ecs::TAG_WALL, 0u, 1u, 1u, 0u},
        {20.0f, 0.0f, 0.0f, 0.0f, 0.5f, 20.0f, 0.0f, 0.5f, ecs::TAG_WALL, 0u, 1u, 1u, 0u},
    };
    for (const auto& w : walls) {
        GEAI_CHECK(world.spawn_entity(w).is_valid());
    }

    // Spawn 120 dynamic bodies with deterministic PCG32 positions/velocities
    for (u32 i = 0u; i < 120u; ++i) {
        ecs::EntityDesc d{};
        d.pos_x = world.rng().range_f32(-17.0f, 17.0f);
        d.pos_y = world.rng().range_f32(-17.0f, 17.0f);
        d.vel_x = world.rng().range_f32(-8.0f, 8.0f);
        d.vel_y = world.rng().range_f32(-8.0f, 8.0f);
        d.half_w = 0.6f;
        d.half_h = 0.6f;
        d.inv_mass = 1.0f;
        d.restitution = 0.6f;
        d.tag = ecs::TAG_ENEMY;
        GEAI_CHECK(world.spawn_entity(d).is_valid());
    }

    ecs::WorldSnapshot snap;
    GEAI_CHECK(world.save_snapshot(snap));
    const u64 hash_tick0 = world.compute_state_hash();

    physics::CollisionEvent ev_storage[2048]{};
    physics::CollisionEventBuffer ev_buf{};
    ev_buf.bind(ev_storage, 2048u);

    const f32 dt = 1.0f / 60.0f;
    u64 ev_hash_run1 = kFnv1aOffsetBasis64;
    u32 total_collisions_run1 = 0u;

    for (u32 step = 0u; step < 200u; ++step) {
        physics::step_physics(world, frame_alloc, dt, ev_buf);
        world.advance_tick(1u);
        total_collisions_run1 += ev_buf.count;
        for (u32 k = 0u; k < ev_buf.count; ++k) {
            ev_hash_run1 = fnv1a_64_value(ev_hash_run1, ev_buf.events[k]);
        }
    }
    const u64 hash_run1 = world.compute_state_hash();
    GEAI_CHECK(total_collisions_run1 > 0u);

    // Restore to tick 0 and re-run identical 200 ticks
    GEAI_CHECK(world.restore_snapshot(snap));
    GEAI_CHECK(world.compute_state_hash() == hash_tick0);

    u64 ev_hash_run2 = kFnv1aOffsetBasis64;
    u32 total_collisions_run2 = 0u;
    for (u32 step = 0u; step < 200u; ++step) {
        physics::step_physics(world, frame_alloc, dt, ev_buf);
        world.advance_tick(1u);
        total_collisions_run2 += ev_buf.count;
        for (u32 k = 0u; k < ev_buf.count; ++k) {
            ev_hash_run2 = fnv1a_64_value(ev_hash_run2, ev_buf.events[k]);
        }
    }
    const u64 hash_run2 = world.compute_state_hash();

    GEAI_CHECK(hash_run1 == hash_run2);
    GEAI_CHECK(total_collisions_run1 == total_collisions_run2);
    GEAI_CHECK(ev_hash_run1 == ev_hash_run2);

    snap.release();
    frame_alloc.shutdown();
    world.shutdown();
}

// 6. Performance check: 1,000 dynamic bodies stepped 100 ticks with zero heap allocations in hot loop
void test_performance_1000_bodies() {
    ecs::World world;
    ecs::WorldConfig wcfg{};
    wcfg.max_entities = 2048u;
    wcfg.rng_seed = 77777ULL;
    GEAI_CHECK(world.init(wcfg));

    memory::FrameStackAllocator frame_alloc;
    GEAI_CHECK(frame_alloc.init(8ULL * 1024ULL * 1024ULL, memory::MEM_PHYSICS));

    for (u32 i = 0u; i < 1000u; ++i) {
        ecs::EntityDesc d{};
        d.pos_x = world.rng().range_f32(-100.0f, 100.0f);
        d.pos_y = world.rng().range_f32(-100.0f, 100.0f);
        d.vel_x = world.rng().range_f32(-5.0f, 5.0f);
        d.vel_y = world.rng().range_f32(-5.0f, 5.0f);
        d.half_w = 0.5f;
        d.half_h = 0.5f;
        d.inv_mass = 1.0f;
        d.restitution = 0.3f;
        d.tag = ecs::TAG_ENEMY;
        GEAI_CHECK(world.spawn_entity(d).is_valid());
    }

    physics::CollisionEvent ev_storage[4096]{};
    physics::CollisionEventBuffer ev_buf{};
    ev_buf.bind(ev_storage, 4096u);

    const auto& tracker = memory::MemoryTracker::instance();
    const usize allocs_before = tracker.get_total_stats().total_allocations;

    const auto t0 = std::chrono::steady_clock::now();
    constexpr u32 kSteps = 100u;
    for (u32 s = 0u; s < kSteps; ++s) {
        physics::step_physics(world, frame_alloc, 1.0f / 60.0f, ev_buf);
        world.advance_tick(1u);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const usize allocs_after = tracker.get_total_stats().total_allocations;
    GEAI_CHECK(allocs_after == allocs_before);
    GEAI_CHECK(frame_alloc.used_bytes() == 0u);
    // Sanity bound: 100 steps of 1,000 bodies should complete well under 2 seconds even in Debug
    GEAI_CHECK(ms < 2000.0);

    std::printf("[INFO] test_physics perf: 1000 bodies x %u steps in %.2f ms (%.3f ms/step, avx2=%s, peak_scratch=%zu B)\n",
                kSteps, ms, ms / static_cast<double>(kSteps),
                physics::is_avx2_compiled() ? "yes" : "no",
                frame_alloc.peak_bytes());

    frame_alloc.shutdown();
    world.shutdown();
}

// 7. Non-finite and extreme values must not produce false hits or spread to healthy bodies
void test_non_finite_and_extreme_values() {
    constexpr f32 kNan = std::numeric_limits<f32>::quiet_NaN();
    constexpr f32 kInf = std::numeric_limits<f32>::infinity();

    ecs::World world;
    ecs::WorldConfig wcfg{};
    wcfg.max_entities = 64u;
    GEAI_CHECK(world.init(wcfg));

    ecs::EntityDesc broken{};
    broken.pos_x = kNan;
    GEAI_CHECK(world.spawn_entity(broken).is_valid());
    ecs::EntityDesc target{};
    target.pos_x = 5.0f;
    const EntityId target_id = world.spawn_entity(target);

    GEAI_CHECK(physics::raycast(world, {0.0f, 0.0f}, {1.0f, 0.0f}, 100.0f).entity == target_id);
    GEAI_CHECK(physics::raycast(world, {0.0f, 0.0f}, {1e-20f, 0.0f}, 100.0f).entity == target_id);
    GEAI_CHECK(physics::raycast(world, {0.0f, 0.0f}, {1e30f, 0.0f}, 100.0f).entity == target_id);
    GEAI_CHECK(physics::raycast(world, {0.0f, 0.0f}, {1.0f, 0.0f}, kInf).entity == target_id);
    GEAI_CHECK(!physics::raycast(world, {0.0f, 0.0f}, {kNan, 0.0f}, 100.0f).hit);
    GEAI_CHECK(!physics::raycast(world, {kNan, 0.0f}, {1.0f, 0.0f}, 100.0f).hit);
    GEAI_CHECK(!physics::raycast(world, {0.0f, 0.0f}, {1.0f, 0.0f}, kNan).hit);
    GEAI_CHECK(!physics::raycast(world, {0.0f, 0.0f}, {0.0f, 0.0f}, 100.0f).hit);

    // Neighbours with unusable masses, a moving "static" wall, and bodies far outside the i32 grid
    const f32 bad_masses[] = {kNan, kInf, -0.999f};
    std::vector<EntityId> healthy;
    for (u32 i = 0u; i < 3u; ++i) {
        ecs::EntityDesc d{};
        d.pos_y = 20.0f * static_cast<f32>(i + 1u);
        healthy.push_back(world.spawn_entity(d));
        d.pos_x = 0.8f;
        d.inv_mass = bad_masses[i];
        GEAI_CHECK(world.spawn_entity(d).is_valid());
    }
    ecs::EntityDesc resting{};
    resting.pos_y = -20.0f;
    const EntityId resting_id = world.spawn_entity(resting);
    ecs::EntityDesc wall = resting;
    wall.pos_x = 0.8f;
    wall.vel_x = -50.0f;
    wall.is_static = 1u;
    GEAI_CHECK(world.spawn_entity(wall).is_valid());
    ecs::EntityDesc far_body{};
    far_body.pos_x = 1e30f;
    far_body.pos_y = -1e30f;
    GEAI_CHECK(world.spawn_entity(far_body).is_valid());

    memory::FrameStackAllocator frame_alloc;
    GEAI_CHECK(frame_alloc.init(4ULL * 1024ULL * 1024ULL, memory::MEM_PHYSICS));
    physics::CollisionEvent storage[64]{};
    physics::CollisionEventBuffer events{};
    events.bind(storage, 64u);

    const u64 hash_before = world.compute_state_hash();
    (void)physics::step_physics(world, frame_alloc, kNan, events);
    (void)physics::step_physics(world, frame_alloc, kInf, events);
    GEAI_CHECK(world.compute_state_hash() == hash_before);

    GEAI_CHECK(physics::step_physics(world, frame_alloc, 1.0f / 60.0f, events).is_complete());
    GEAI_CHECK(events.count == 4u);
    u32 idx = 0u;
    for (const EntityId id : healthy) {
        GEAI_CHECK(world.try_get_dense_index(id, idx));
        GEAI_CHECK(std::fabs(world.transforms().pos_x[idx]) < 1.0f);
        GEAI_CHECK(std::fabs(world.velocities().vel_x[idx]) < 1.0f);
    }
    GEAI_CHECK(world.try_get_dense_index(resting_id, idx));
    GEAI_CHECK(world.velocities().vel_x[idx] == 0.0f);
}

// 8. The broad-phase finds exactly the overlapping pairs that a brute-force check finds
void test_broad_phase_matches_brute_force() {
    memory::FrameStackAllocator frame_alloc;
    GEAI_CHECK(frame_alloc.init(16ULL * 1024ULL * 1024ULL, memory::MEM_PHYSICS));
    std::vector<physics::CollisionEvent> storage(65536);
    PCG32 rng(2024ULL);

    for (u32 scene = 0u; scene < 20u; ++scene) {
        ecs::World world;
        ecs::WorldConfig wcfg{};
        wcfg.max_entities = 256u;
        GEAI_CHECK(world.init(wcfg));
        for (u32 i = 0u; i < 200u; ++i) {
            ecs::EntityDesc d{};
            d.pos_x = rng.range_f32(-60.0f, 60.0f);
            d.pos_y = rng.range_f32(-60.0f, 60.0f);
            const bool large = (i % 25u) == 0u;
            d.half_w = large ? rng.range_f32(20.0f, 60.0f) : rng.range_f32(0.1f, 5.0f);
            d.half_h = large ? rng.range_f32(20.0f, 60.0f) : rng.range_f32(0.1f, 5.0f);
            d.is_static = (i % 6u) == 0u ? 1u : 0u;
            GEAI_CHECK(world.spawn_entity(d).is_valid());
        }

        const auto& t = world.transforms();
        const auto& c = world.colliders();
        u32 expected = 0u;
        for (u32 a = 0u; a < world.entity_count(); ++a) {
            for (u32 b = a + 1u; b < world.entity_count(); ++b) {
                const bool overlap = std::fabs(t.pos_x[b] - t.pos_x[a]) < c.half_w[a] + c.half_w[b] &&
                                     std::fabs(t.pos_y[b] - t.pos_y[a]) < c.half_h[a] + c.half_h[b];
                expected += (overlap && (c.is_static[a] == 0u || c.is_static[b] == 0u)) ? 1u : 0u;
            }
        }

        physics::CollisionEventBuffer events{};
        events.bind(storage.data(), static_cast<u32>(storage.size()));
        physics::PhysicsConfig config{};
        config.grid_bucket_count = (scene % 2u) == 0u ? 4096u : 16u;  // 16 forces hash collisions
        const auto stats = physics::step_physics(world, frame_alloc, 0.0f, events, config);
        GEAI_CHECK(stats.is_complete());
        GEAI_CHECK(stats.candidate_pairs == expected);
    }
}

// 9. Running out of memory is reported, and extra solver passes report every collision once
void test_capacity_reporting_and_solver_passes() {
    ecs::World world;
    ecs::WorldConfig wcfg{};
    wcfg.max_entities = 64u;
    GEAI_CHECK(world.init(wcfg));
    for (u32 i = 0u; i < 20u; ++i) {
        ecs::EntityDesc d{};
        d.pos_x = 0.3f * static_cast<f32>(i);
        GEAI_CHECK(world.spawn_entity(d).is_valid());
    }
    ecs::WorldSnapshot snap;
    GEAI_CHECK(world.save_snapshot(snap));

    physics::CollisionEvent storage[512]{};
    physics::CollisionEventBuffer events{};
    events.bind(storage, 512u);

    memory::FrameStackAllocator tiny;
    GEAI_CHECK(tiny.init(4096u, memory::MEM_PHYSICS));
    const auto starved = physics::step_physics(world, tiny, 0.0f, events);
    GEAI_CHECK(starved.scratch_exhausted && !starved.is_complete());

    physics::PhysicsConfig config{};
    memory::FrameStackAllocator frame_alloc;
    GEAI_CHECK(frame_alloc.init(physics::recommended_scratch_bytes(64u, config), memory::MEM_PHYSICS));
    config.max_candidate_pairs = 5u;
    const auto capped = physics::step_physics(world, frame_alloc, 0.0f, events, config);
    GEAI_CHECK(capped.candidate_pairs == 5u && capped.dropped_pairs > 0u && !capped.is_complete());

    GEAI_CHECK(world.restore_snapshot(snap));
    config.max_candidate_pairs = 1024u;
    config.solver_iterations = 8u;
    const auto stats = physics::step_physics(world, frame_alloc, 0.0f, events, config);
    GEAI_CHECK(stats.is_complete());
    GEAI_CHECK(events.count == stats.resolved_collisions && events.count > 0u);
    GEAI_CHECK(frame_alloc.used_bytes() == 0u);
    for (u32 i = 1u; i < events.count; ++i) {
        const auto& prev = events.events[i - 1u];
        const auto& cur = events.events[i];
        GEAI_CHECK(prev.entity_a < cur.entity_a ||
                   (prev.entity_a == cur.entity_a && prev.entity_b < cur.entity_b));
    }
}

// Every pair is found once, also where several cells of a body share a bucket of the hash table, and a
// buffer with exactly enough room is enough.
void test_crowded_places() {
    constexpr u32 kCount = 40u;
    constexpr u32 kPairs = kCount * (kCount - 1u) / 2u;
    for (const Vec2 at : {Vec2{0.0f, 0.0f}, Vec2{20.0f, 432.0f}, Vec2{-333.0f, 71.0f}, Vec2{1000.0f, -1000.0f}}) {
        for (const f32 half : {1.0f, 3.0f, 40.0f}) {
            ecs::World world;
            ecs::WorldConfig wcfg{};
            wcfg.max_entities = kCount;
            GEAI_CHECK(world.init(wcfg));
            for (u32 i = 0u; i < kCount; ++i) {
                ecs::EntityDesc d{};
                d.pos_x = at.x + 0.01f * static_cast<f32>(i);
                d.pos_y = at.y;
                d.half_w = half;
                d.half_h = half;
                GEAI_CHECK(world.spawn_entity(d).is_valid());
            }
            physics::PhysicsConfig config{};
            config.max_candidate_pairs = kPairs;
            memory::FrameStackAllocator frame_alloc;
            GEAI_CHECK(frame_alloc.init(physics::recommended_scratch_bytes(kCount, config), memory::MEM_PHYSICS));
            physics::CollisionEventBuffer events{};
            const auto stats = physics::step_physics(world, frame_alloc, 0.0f, events, config);
            GEAI_CHECK(stats.candidate_pairs == kPairs && stats.is_complete());
        }
    }
}

}  // namespace

int main() {
    test_dynamic_collision_resolution();
    test_static_wall_blocking();
    test_raycast_and_overlap_queries();
    test_simd_vs_scalar_equivalence();
    test_multi_entity_determinism();
    test_performance_1000_bodies();
    test_non_finite_and_extreme_values();
    test_broad_phase_matches_brute_force();
    test_capacity_reporting_and_solver_passes();
    test_crowded_places();

    const auto& tracker = memory::MemoryTracker::instance();
    GEAI_CHECK(tracker.active_allocations() == 0u);
    GEAI_CHECK(tracker.current_bytes() == 0u);

    if (g_failures == 0) {
        std::printf("[PASS] test_physics: all checks passed.\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_physics: %d check(s) failed.\n", g_failures);
    return 1;
}
