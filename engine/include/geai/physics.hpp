#pragma once

#include "geai/ecs.hpp"
#include "geai/memory.hpp"
#include "geai/types.hpp"

#include <type_traits>

namespace geai::physics {

// ============================================================================
// Physics Configuration & Diagnostics
// ============================================================================

struct PhysicsConfig {
    f32 cell_size = 4.0f;                    // Uniform spatial hash grid cell size (> 0)
    u32 grid_bucket_count = 4096u;           // Hash table bucket count (rounded up to power of 2)
    u32 max_cells_per_entity = 64u;          // Entities spanning more cells use large-body list
    u32 max_candidate_pairs = 65536u;        // Upper bound on broad-phase candidate pairs (excess is
                                             // reported in PhysicsStepStats::dropped_pairs)
    u32 solver_iterations = 1u;              // Narrow-phase solver passes (>= 1)
    f32 position_correction_percent = 1.0f;  // Positional separation factor in [0, 1]
    f32 penetration_slop = 0.0f;             // Penetration tolerance before positional push
    bool enable_simd = true;                 // Uses AVX2 when compiled with __AVX2__, else scalar
};

struct CollisionEvent {
    EntityId entity_a = EntityId::invalid();  // Always entity_a < entity_b
    EntityId entity_b = EntityId::invalid();
    Vec2 normal{};                            // Unit normal pointing from entity_a to entity_b
    Vec2 contact_point{};                     // Midpoint of AABB overlap region
    f32 penetration = 0.0f;                   // Penetration depth along normal
    f32 impulse = 0.0f;                       // Normal impulse summed over solver passes (>= 0)
    u64 tick = 0;                             // World tick at collision time
};

static_assert(std::is_trivially_copyable_v<CollisionEvent>,
              "CollisionEvent must be trivially copyable");

struct CollisionEventBuffer {
    CollisionEvent* events = nullptr;
    u32 count = 0;
    u32 capacity = 0;
    u32 dropped = 0;

    void bind(CollisionEvent* storage, u32 cap) noexcept {
        events = storage;
        count = 0;
        capacity = cap;
        dropped = 0;
    }

    void clear() noexcept {
        count = 0;
        dropped = 0;
    }

    bool push(const CollisionEvent& ev) noexcept {
        if (events != nullptr && count < capacity) {
            events[count++] = ev;
            return true;
        }
        ++dropped;
        return false;
    }

    bool empty() const noexcept { return count == 0; }
    const CollisionEvent* begin() const noexcept { return events; }
    const CollisionEvent* end() const noexcept { return events ? (events + count) : nullptr; }
};

struct PhysicsStepStats {
    u32 active_bodies = 0;
    u32 grid_entries = 0;
    u32 large_bodies = 0;
    u32 candidate_pairs = 0;
    u32 resolved_collisions = 0;
    u32 dropped_pairs = 0;           // Overlapping pairs skipped because the pair buffer was full
    usize scratch_bytes_used = 0;
    bool simd_avx2_used = false;
    bool scratch_exhausted = false;  // frame_alloc too small: bodies moved, collisions NOT resolved

    // False if any overlapping pair may have been left unresolved for lack of memory.
    bool is_complete() const noexcept { return !scratch_exhausted && dropped_pairs == 0u; }
};

// ============================================================================
// Spatial Query Results
// ============================================================================

struct RaycastHit {
    EntityId entity = EntityId::invalid();
    Vec2 point{};
    Vec2 normal{};
    f32 distance = 0.0f;
    u32 dense_index = ecs::kInvalidIndex;
    bool hit = false;
};

static_assert(std::is_trivially_copyable_v<RaycastHit>, "RaycastHit must be trivially copyable");

// ============================================================================
// Deterministic 2D Physics & Spatial Queries API
// ============================================================================

// Returns true if this translation unit was compiled with AVX2 intrinsics enabled.
bool is_avx2_compiled() noexcept;

// SIMD-friendly (AVX2 when __AVX2__ is defined and allow_simd == true, scalar fallback otherwise)
// position integration over SoA arrays: pos += vel * dt for dynamic bodies (is_static == 0).
// Bit-exact identical between AVX2 and scalar under /fp:precise / -fno-fast-math.
void integrate_positions(ecs::World& world, f32 dt, bool allow_simd = true) noexcept;

// Suggested FrameStackAllocator capacity for step_physics() with up to max_entities bodies.
// Assumes bodies cover about 8 grid cells on average; denser scenes may need more, which
// step_physics() reports through PhysicsStepStats::is_complete().
usize recommended_scratch_bytes(u32 max_entities, const PhysicsConfig& config = {}) noexcept;

// Fixed-timestep deterministic 2D physics step:
// - Zero heap allocations (uses frame_alloc with ScopedFrameMark for all scratch buffers).
// - Clears out_events at entry.
// - Integrates dynamic body positions (pos += vel * dt).
// - Builds deterministic spatial hash grid broad-phase in frame_alloc.
// - Sorts & deduplicates candidate pairs by canonical (EntityId a, EntityId b) order.
// - Resolves AABB collisions with positional separation & restitution impulse
//   (restitution = max(e_a, e_b); static bodies have infinite mass and count as motionless;
//   an inv_mass that is negative or not finite is treated as 0).
// - Does nothing if dt is not finite.
// - Emits CollisionEvents in deterministic ascending (entity_a, entity_b) order.
// - Does NOT call world.advance_tick(); callers advance the simulation tick.
PhysicsStepStats step_physics(ecs::World& world,
                              memory::FrameStackAllocator& frame_alloc,
                              f32 dt,
                              CollisionEventBuffer& out_events,
                              const PhysicsConfig& config = {}) noexcept;

// Deterministic raycast against all active colliders matching tag_mask.
// - direction is normalized internally; returns hit=false if origin or direction is not finite,
//   direction is zero, or max_distance is negative or NaN.
// - Entities whose AABB is not finite in position or is inverted are never hit.
// - tag_mask == 0xFFFFFFFFu matches all tags; otherwise bit (1u << tag) must be set.
// - Ties at exact equal distance are broken deterministically by smallest EntityId.
RaycastHit raycast(const ecs::World& world,
                   Vec2 origin,
                   Vec2 direction,
                   f32 max_distance,
                   u32 tag_mask = 0xFFFFFFFFu,
                   EntityId ignore_entity = EntityId::invalid()) noexcept;

// Deterministic, zero-heap-allocation AABB overlap query.
// - Writes up to max_out overlapping active entities into out_entities sorted by ascending EntityId.
// - If more than max_out entities overlap, keeps the max_out smallest EntityIds in ascending order.
// - Returns the number of EntityIds written to out_entities.
u32 query_aabb_overlap(const ecs::World& world,
                       AABB query_box,
                       EntityId* out_entities,
                       u32 max_out,
                       u32 tag_mask = 0xFFFFFFFFu,
                       EntityId ignore_entity = EntityId::invalid()) noexcept;

}  // namespace geai::physics
