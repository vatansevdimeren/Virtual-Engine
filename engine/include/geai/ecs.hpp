#pragma once

#include "geai/memory.hpp"
#include "geai/types.hpp"

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // padding from alignas is intended; keep it quiet for including projects
#endif

namespace geai::ecs {

// ============================================================================
// Constants & Entity Tags
// ============================================================================

inline constexpr u32 kWorldMagic = 0x47454149u;  // "GEAI"
inline constexpr u32 kWorldVersion = 1u;
inline constexpr u32 kInvalidIndex = 0xFFFFFFFFu;
inline constexpr u32 kMaxEntityCapacity = 1u << 28u;  // Upper bound for WorldConfig::max_entities
inline constexpr u32 kSimdLanePad = 16u;  // Pad SoA arrays to multiple of 16 elements (64B for f32)

enum EntityTag : u32 {
    TAG_NONE = 0,
    TAG_PLAYER = 1,
    TAG_ENEMY = 2,
    TAG_WALL = 3,
    TAG_PROJECTILE = 4,
    TAG_HAZARD = 5,
    TAG_GOAL = 6,
};

// ============================================================================
// World Configuration & Entity Spawn Descriptor
// ============================================================================

struct WorldConfig {
    u32 max_entities = 65536u;
    u64 rng_seed = 0x123456789ABCDEF0ULL;
    u64 rng_seq = 0xDA3E39CB94B95BDBULL;
    f32 bounds_min_x = -1000.0f;
    f32 bounds_min_y = -1000.0f;
    f32 bounds_max_x = 1000.0f;
    f32 bounds_max_y = 1000.0f;
};

struct EntityDesc {
    f32 pos_x = 0.0f;
    f32 pos_y = 0.0f;
    f32 vel_x = 0.0f;
    f32 vel_y = 0.0f;
    f32 half_w = 0.5f;
    f32 half_h = 0.5f;
    f32 inv_mass = 1.0f;
    f32 restitution = 0.2f;
    u32 tag = TAG_NONE;
    u32 flags = 0u;
    u8 is_static = 0u;
    u8 collider_active = 1u;
    u8 entity_flags = 0u;
};

// ============================================================================
// Contiguous Arena Header (Lives at Offset 0 of World's LinearArena)
// ============================================================================

struct GEAI_ALIGN_CACHE WorldHeader {
    u32 magic = kWorldMagic;
    u32 version = kWorldVersion;
    u64 tick = 0;
    PCG32 rng{};
    u32 max_entities = 0;
    u32 padded_capacity = 0;
    u32 entity_count = 0;
    u32 allocated_slots = 0;
    u32 free_list_count = 0;
    u32 reserved0 = 0;
    f32 bounds_min_x = -1000.0f;
    f32 bounds_min_y = -1000.0f;
    f32 bounds_max_x = 1000.0f;
    f32 bounds_max_y = 1000.0f;
    u64 flags = 0;
};

static_assert(std::is_trivially_copyable_v<WorldHeader>, "WorldHeader must be trivially copyable");
static_assert(alignof(WorldHeader) == GEAI_CACHE_LINE, "WorldHeader must be 64-byte aligned");

// ============================================================================
// 64-Byte Aligned SoA Component Views (All Backing Arrays Live in World Arena)
// ============================================================================

struct GEAI_ALIGN_CACHE TransformSoA {
    f32* pos_x = nullptr;
    f32* pos_y = nullptr;
    u32 count = 0;
    u32 capacity = 0;
};

struct GEAI_ALIGN_CACHE VelocitySoA {
    f32* vel_x = nullptr;
    f32* vel_y = nullptr;
    u32 count = 0;
    u32 capacity = 0;
};

struct GEAI_ALIGN_CACHE ColliderSoA {
    f32* half_w = nullptr;
    f32* half_h = nullptr;
    f32* inv_mass = nullptr;
    f32* restitution = nullptr;
    u8* is_static = nullptr;
    u8* active = nullptr;
    u32 count = 0;
    u32 capacity = 0;
};

struct GEAI_ALIGN_CACHE TagSoA {
    u32* tag = nullptr;
    u32* flags = nullptr;
    u32 count = 0;
    u32 capacity = 0;
};

static_assert(alignof(TransformSoA) == GEAI_CACHE_LINE, "TransformSoA must be 64-byte aligned");
static_assert(alignof(VelocitySoA) == GEAI_CACHE_LINE, "VelocitySoA must be 64-byte aligned");
static_assert(alignof(ColliderSoA) == GEAI_CACHE_LINE, "ColliderSoA must be 64-byte aligned");
static_assert(alignof(TagSoA) == GEAI_CACHE_LINE, "TagSoA must be 64-byte aligned");

// ============================================================================
// WorldSnapshot (Single-memcpy Time-Travel Snapshot Buffer)
// ============================================================================

class WorldSnapshot {
public:
    WorldSnapshot() noexcept = default;
    ~WorldSnapshot() noexcept;

    WorldSnapshot(const WorldSnapshot&) = delete;
    WorldSnapshot& operator=(const WorldSnapshot&) = delete;

    WorldSnapshot(WorldSnapshot&& other) noexcept;
    WorldSnapshot& operator=(WorldSnapshot&& other) noexcept;

    // Ensures internal OS-backed buffer can hold at least `bytes`.
    // Existing contents are kept; on failure the snapshot is left unchanged.
    bool reserve(usize bytes) noexcept;

    // Copies [src, src + bytes) into snapshot buffer (reuses capacity if sufficient).
    bool copy_from(const byte* src, usize bytes, u64 tick, u32 max_entities) noexcept;

    // Releases backing virtual memory back to OS.
    void release() noexcept;

    const byte* data() const noexcept { return buffer_; }
    usize size_bytes() const noexcept { return size_bytes_; }
    usize capacity_bytes() const noexcept { return capacity_bytes_; }
    u64 tick() const noexcept { return tick_; }
    u32 max_entities() const noexcept { return max_entities_; }
    bool is_valid() const noexcept { return buffer_ != nullptr && size_bytes_ > 0; }

private:
    byte* buffer_ = nullptr;
    usize capacity_bytes_ = 0;
    usize size_bytes_ = 0;
    u64 tick_ = 0;
    u32 max_entities_ = 0;
};

// ============================================================================
// World (Deterministic SoA ECS Contained Entirely in a Single LinearArena)
// ============================================================================

class World {
public:
    World() noexcept = default;
    ~World() noexcept;

    World(const World&) = delete;
    World& operator=(const World&) = delete;

    World(World&& other) noexcept;
    World& operator=(World&& other) noexcept;

    // Initializes the contiguous LinearArena and lays out header, registry, and SoA arrays.
    // Fails if max_entities is 0 or greater than kMaxEntityCapacity, or if memory runs out.
    bool init(const WorldConfig& config = {}) noexcept;

    // Releases the LinearArena and resets all views.
    void shutdown() noexcept;

    // Resets all entities, tick counter, and RNG without reallocating. Without arguments the RNG is
    // re-seeded with the seed/seq passed to init(), giving the same state as a fresh world.
    // Slot generations restart as well, so EntityIds from before clear() must be discarded: they
    // may match new entities. The same holds for ids created after a snapshot that is restored.
    void clear() noexcept;
    void clear(u64 new_rng_seed, u64 new_rng_seq = 0xDA3E39CB94B95BDBULL) noexcept;

    bool is_initialized() const noexcept { return header_ != nullptr && arena_.is_initialized(); }

    // O(1) entity lifecycle with generational IDs and dense swap-and-pop packing.
    // A slot is retired once its 24-bit generation is used up, so stale ids never become valid
    // again; each retired slot lowers the number of entities the world can hold by one.
    EntityId spawn_entity(const EntityDesc& desc = {}) noexcept;
    bool destroy_entity(EntityId id) noexcept;
    bool is_alive(EntityId id) const noexcept;

    // O(1) sparse-to-dense index lookup. Returns false if id is invalid or stale.
    bool try_get_dense_index(EntityId id, u32& out_dense_idx) const noexcept;

    // Direct SoA & entity array accessors for SIMD systems and observers.
    TransformSoA& transforms() noexcept { return transforms_; }
    const TransformSoA& transforms() const noexcept { return transforms_; }

    VelocitySoA& velocities() noexcept { return velocities_; }
    const VelocitySoA& velocities() const noexcept { return velocities_; }

    ColliderSoA& colliders() noexcept { return colliders_; }
    const ColliderSoA& colliders() const noexcept { return colliders_; }

    TagSoA& tags() noexcept { return tags_; }
    const TagSoA& tags() const noexcept { return tags_; }

    const EntityId* dense_entities() const noexcept { return dense_entities_; }
    EntityId entity_at(u32 dense_idx) const noexcept;

    // World metadata, tick clock, RNG, and bounds (all stored inside arena header).
    u32 entity_count() const noexcept { return header_ ? header_->entity_count : 0u; }
    u32 max_entities() const noexcept { return header_ ? header_->max_entities : 0u; }
    u32 padded_capacity() const noexcept { return header_ ? header_->padded_capacity : 0u; }

    u64 tick() const noexcept { return header_ ? header_->tick : 0ULL; }
    void set_tick(u64 new_tick) noexcept;
    void advance_tick(u64 delta = 1ULL) noexcept;

    PCG32& rng() noexcept { return header_->rng; }
    const PCG32& rng() const noexcept { return header_->rng; }

    AABB bounds() const noexcept;
    void set_bounds(AABB b) noexcept;

    WorldHeader* header() noexcept { return header_; }
    const WorldHeader* header() const noexcept { return header_; }

    const memory::LinearArena& arena() const noexcept { return arena_; }

    // Time-Travel Snapshot: single contiguous memcpy of [base_ptr, base_ptr + used_bytes).
    bool save_snapshot(WorldSnapshot& dst) const noexcept;
    bool restore_snapshot(const WorldSnapshot& src) noexcept;

    // Deterministic 64-bit hash over everything that affects the future of the world: header,
    // slot allocator (generations + free list), and active dense SoA slices.
    u64 compute_state_hash() const noexcept;

    // Deterministic 64-bit hash over the entire used LinearArena bytes.
    u64 compute_arena_hash() const noexcept;

private:
    void sync_soa_counts() noexcept;
    void reset_pointers() noexcept;

    memory::LinearArena arena_{};

    // Cached pointers into arena_.base_ptr() (zero pointers stored inside the arena itself).
    WorldHeader* header_ = nullptr;
    u32* slot_generation_ = nullptr;
    u32* sparse_to_dense_ = nullptr;
    u32* free_slots_ = nullptr;
    EntityId* dense_entities_ = nullptr;

    TransformSoA transforms_{};
    VelocitySoA velocities_{};
    ColliderSoA colliders_{};
    TagSoA tags_{};

    u64 initial_rng_seed_ = 0;
    u64 initial_rng_seq_ = 0;
};

}  // namespace geai::ecs

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
