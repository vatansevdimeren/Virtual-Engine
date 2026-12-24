#include "geai/ecs.hpp"

#include <cstring>

namespace geai::ecs {

namespace {

usize compute_world_arena_bytes(u32 max_entities, u32 padded_cap) noexcept {
    usize total = 0;
    auto add = [&](usize bytes) noexcept {
        total = align_up(total, kCacheLineSize);
        total += bytes;
    };

    // WorldHeader
    add(sizeof(WorldHeader));

    // Entity registry arrays
    add(sizeof(u32) * static_cast<usize>(max_entities));      // slot_generation_
    add(sizeof(u32) * static_cast<usize>(max_entities));      // sparse_to_dense_
    add(sizeof(u32) * static_cast<usize>(max_entities));      // free_slots_
    add(sizeof(EntityId) * static_cast<usize>(padded_cap));   // dense_entities_

    // TransformSoA
    add(sizeof(f32) * static_cast<usize>(padded_cap));        // pos_x
    add(sizeof(f32) * static_cast<usize>(padded_cap));        // pos_y

    // VelocitySoA
    add(sizeof(f32) * static_cast<usize>(padded_cap));        // vel_x
    add(sizeof(f32) * static_cast<usize>(padded_cap));        // vel_y

    // ColliderSoA
    add(sizeof(f32) * static_cast<usize>(padded_cap));        // half_w
    add(sizeof(f32) * static_cast<usize>(padded_cap));        // half_h
    add(sizeof(f32) * static_cast<usize>(padded_cap));        // inv_mass
    add(sizeof(f32) * static_cast<usize>(padded_cap));        // restitution
    add(sizeof(u8) * static_cast<usize>(padded_cap));         // is_static
    add(sizeof(u8) * static_cast<usize>(padded_cap));         // active

    // TagSoA
    add(sizeof(u32) * static_cast<usize>(padded_cap));        // tag
    add(sizeof(u32) * static_cast<usize>(padded_cap));        // flags

    total = align_up(total, kCacheLineSize);
    return total;
}

}  // namespace

// ============================================================================
// WorldSnapshot Implementation
// ============================================================================

WorldSnapshot::~WorldSnapshot() noexcept {
    release();
}

WorldSnapshot::WorldSnapshot(WorldSnapshot&& other) noexcept
    : buffer_(other.buffer_),
      capacity_bytes_(other.capacity_bytes_),
      size_bytes_(other.size_bytes_),
      tick_(other.tick_),
      max_entities_(other.max_entities_) {
    other.buffer_ = nullptr;
    other.capacity_bytes_ = 0;
    other.size_bytes_ = 0;
    other.tick_ = 0;
    other.max_entities_ = 0;
}

WorldSnapshot& WorldSnapshot::operator=(WorldSnapshot&& other) noexcept {
    if (this != &other) {
        release();
        buffer_ = other.buffer_;
        capacity_bytes_ = other.capacity_bytes_;
        size_bytes_ = other.size_bytes_;
        tick_ = other.tick_;
        max_entities_ = other.max_entities_;

        other.buffer_ = nullptr;
        other.capacity_bytes_ = 0;
        other.size_bytes_ = 0;
        other.tick_ = 0;
        other.max_entities_ = 0;
    }
    return *this;
}

bool WorldSnapshot::reserve(usize bytes) noexcept {
    if (bytes == 0) {
        return false;
    }
    if (capacity_bytes_ >= bytes && buffer_ != nullptr) {
        return true;
    }

    const usize page = platform::page_size();
    if (bytes > std::numeric_limits<usize>::max() - (page - 1)) {
        return false;
    }
    const usize alloc_bytes = align_up(bytes, page);
    void* mem = platform::virtual_reserve(alloc_bytes);
    if (!mem) {
        return false;
    }
    if (!platform::virtual_commit(mem, alloc_bytes)) {
        (void)platform::virtual_release(mem, alloc_bytes);
        return false;
    }

    // Only let go of the old buffer once the new one is ready.
    if (buffer_ != nullptr) {
        std::memcpy(mem, buffer_, size_bytes_);
        memory::MemoryTracker::instance().record_free(memory::MEM_ECS, capacity_bytes_);
        (void)platform::virtual_release(buffer_, capacity_bytes_);
    }

    buffer_ = static_cast<byte*>(mem);
    capacity_bytes_ = alloc_bytes;
    memory::MemoryTracker::instance().record_alloc(memory::MEM_ECS, alloc_bytes);
    return true;
}

bool WorldSnapshot::copy_from(const byte* src, usize bytes, u64 tick, u32 max_entities) noexcept {
    if (!src || bytes == 0) {
        return false;
    }
    if (!reserve(bytes)) {
        return false;
    }

    std::memcpy(buffer_, src, bytes);
    size_bytes_ = bytes;
    tick_ = tick;
    max_entities_ = max_entities;
    return true;
}

void WorldSnapshot::release() noexcept {
    if (buffer_) {
        memory::MemoryTracker::instance().record_free(memory::MEM_ECS, capacity_bytes_);
        (void)platform::virtual_release(buffer_, capacity_bytes_);
        buffer_ = nullptr;
    }
    capacity_bytes_ = 0;
    size_bytes_ = 0;
    tick_ = 0;
    max_entities_ = 0;
}

// ============================================================================
// World Implementation
// ============================================================================

World::~World() noexcept {
    shutdown();
}

World::World(World&& other) noexcept
    : arena_(std::move(other.arena_)),
      header_(other.header_),
      slot_generation_(other.slot_generation_),
      sparse_to_dense_(other.sparse_to_dense_),
      free_slots_(other.free_slots_),
      dense_entities_(other.dense_entities_),
      transforms_(other.transforms_),
      velocities_(other.velocities_),
      colliders_(other.colliders_),
      tags_(other.tags_),
      initial_rng_seed_(other.initial_rng_seed_),
      initial_rng_seq_(other.initial_rng_seq_) {
    other.reset_pointers();
}

World& World::operator=(World&& other) noexcept {
    if (this != &other) {
        shutdown();
        arena_ = std::move(other.arena_);
        header_ = other.header_;
        slot_generation_ = other.slot_generation_;
        sparse_to_dense_ = other.sparse_to_dense_;
        free_slots_ = other.free_slots_;
        dense_entities_ = other.dense_entities_;
        transforms_ = other.transforms_;
        velocities_ = other.velocities_;
        colliders_ = other.colliders_;
        tags_ = other.tags_;
        initial_rng_seed_ = other.initial_rng_seed_;
        initial_rng_seq_ = other.initial_rng_seq_;
        other.reset_pointers();
    }
    return *this;
}

void World::reset_pointers() noexcept {
    header_ = nullptr;
    slot_generation_ = nullptr;
    sparse_to_dense_ = nullptr;
    free_slots_ = nullptr;
    dense_entities_ = nullptr;
    transforms_ = {};
    velocities_ = {};
    colliders_ = {};
    tags_ = {};
}

void World::sync_soa_counts() noexcept {
    const u32 n = header_ ? header_->entity_count : 0u;
    transforms_.count = n;
    velocities_.count = n;
    colliders_.count = n;
    tags_.count = n;
}

bool World::init(const WorldConfig& config) noexcept {
    shutdown();

    if (config.max_entities == 0u || config.max_entities > kMaxEntityCapacity) {
        return false;
    }

    const u32 max_ent = config.max_entities;
    const u32 padded_cap = static_cast<u32>(align_up(static_cast<usize>(max_ent), kSimdLanePad));
    const usize required_bytes = compute_world_arena_bytes(max_ent, padded_cap);
    const usize page = platform::page_size();
    const usize reserve_bytes = align_up(required_bytes + page, page);

    if (!arena_.init(reserve_bytes, required_bytes, memory::MEM_ECS)) {
        return false;
    }

    // Allocate header at offset 0 of the contiguous arena
    header_ = arena_.emplace<WorldHeader>();
    if (!header_) {
        shutdown();
        return false;
    }

    header_->magic = kWorldMagic;
    header_->version = kWorldVersion;
    header_->tick = 0ULL;
    initial_rng_seed_ = config.rng_seed;
    initial_rng_seq_ = config.rng_seq;
    header_->rng.seed(config.rng_seed, config.rng_seq);
    header_->max_entities = max_ent;
    header_->padded_capacity = padded_cap;
    header_->entity_count = 0u;
    header_->allocated_slots = 0u;
    header_->free_list_count = 0u;
    header_->reserved0 = 0u;
    header_->bounds_min_x = config.bounds_min_x;
    header_->bounds_min_y = config.bounds_min_y;
    header_->bounds_max_x = config.bounds_max_x;
    header_->bounds_max_y = config.bounds_max_y;
    header_->flags = 0ULL;

    // Entity registry arrays (all 64-byte aligned inside arena_)
    slot_generation_ = arena_.alloc_array<u32>(max_ent, kCacheLineSize);
    sparse_to_dense_ = arena_.alloc_array<u32>(max_ent, kCacheLineSize);
    free_slots_ = arena_.alloc_array<u32>(max_ent, kCacheLineSize);
    dense_entities_ = arena_.alloc_array<EntityId>(padded_cap, kCacheLineSize);

    // TransformSoA
    transforms_.pos_x = arena_.alloc_array<f32>(padded_cap, kCacheLineSize);
    transforms_.pos_y = arena_.alloc_array<f32>(padded_cap, kCacheLineSize);
    transforms_.count = 0u;
    transforms_.capacity = padded_cap;

    // VelocitySoA
    velocities_.vel_x = arena_.alloc_array<f32>(padded_cap, kCacheLineSize);
    velocities_.vel_y = arena_.alloc_array<f32>(padded_cap, kCacheLineSize);
    velocities_.count = 0u;
    velocities_.capacity = padded_cap;

    // ColliderSoA
    colliders_.half_w = arena_.alloc_array<f32>(padded_cap, kCacheLineSize);
    colliders_.half_h = arena_.alloc_array<f32>(padded_cap, kCacheLineSize);
    colliders_.inv_mass = arena_.alloc_array<f32>(padded_cap, kCacheLineSize);
    colliders_.restitution = arena_.alloc_array<f32>(padded_cap, kCacheLineSize);
    colliders_.is_static = arena_.alloc_array<u8>(padded_cap, kCacheLineSize);
    colliders_.active = arena_.alloc_array<u8>(padded_cap, kCacheLineSize);
    colliders_.count = 0u;
    colliders_.capacity = padded_cap;

    // TagSoA
    tags_.tag = arena_.alloc_array<u32>(padded_cap, kCacheLineSize);
    tags_.flags = arena_.alloc_array<u32>(padded_cap, kCacheLineSize);
    tags_.count = 0u;
    tags_.capacity = padded_cap;

    const bool all_ok = slot_generation_ && sparse_to_dense_ && free_slots_ && dense_entities_ &&
                        transforms_.pos_x && transforms_.pos_y &&
                        velocities_.vel_x && velocities_.vel_y &&
                        colliders_.half_w && colliders_.half_h &&
                        colliders_.inv_mass && colliders_.restitution &&
                        colliders_.is_static && colliders_.active &&
                        tags_.tag && tags_.flags;

    if (!all_ok) {
        shutdown();
        return false;
    }

    // Initialize sparse_to_dense_ to kInvalidIndex for clarity & determinism
    std::memset(sparse_to_dense_, 0xFF, sizeof(u32) * static_cast<usize>(max_ent));
    return true;
}

void World::shutdown() noexcept {
    reset_pointers();
    arena_.shutdown();
}

void World::clear() noexcept {
    clear(initial_rng_seed_, initial_rng_seq_);
}

void World::clear(u64 new_rng_seed, u64 new_rng_seq) noexcept {
    if (!is_initialized()) {
        return;
    }

    const u32 max_ent = header_->max_entities;
    const u32 padded_cap = header_->padded_capacity;
    const f32 min_x = header_->bounds_min_x;
    const f32 min_y = header_->bounds_min_y;
    const f32 max_x = header_->bounds_max_x;
    const f32 max_y = header_->bounds_max_y;

    // Zero entire used arena deterministically, then restore immutable metadata.
    std::memset(arena_.base_ptr(), 0, arena_.used_bytes());

    header_->magic = kWorldMagic;
    header_->version = kWorldVersion;
    header_->tick = 0ULL;
    header_->rng.seed(new_rng_seed, new_rng_seq);
    header_->max_entities = max_ent;
    header_->padded_capacity = padded_cap;
    header_->entity_count = 0u;
    header_->allocated_slots = 0u;
    header_->free_list_count = 0u;
    header_->reserved0 = 0u;
    header_->bounds_min_x = min_x;
    header_->bounds_min_y = min_y;
    header_->bounds_max_x = max_x;
    header_->bounds_max_y = max_y;
    header_->flags = 0ULL;

    std::memset(sparse_to_dense_, 0xFF, sizeof(u32) * static_cast<usize>(max_ent));
    sync_soa_counts();
}

EntityId World::spawn_entity(const EntityDesc& desc) noexcept {
    if (!is_initialized()) {
        return EntityId::invalid();
    }
    if (header_->entity_count >= header_->max_entities) {
        return EntityId::invalid();
    }

    u32 slot = 0u;
    if (header_->free_list_count > 0u) {
        header_->free_list_count -= 1u;
        slot = free_slots_[header_->free_list_count];
        free_slots_[header_->free_list_count] = 0u;
    } else {
        if (header_->allocated_slots >= header_->max_entities) {
            return EntityId::invalid();  // Every remaining slot has been retired.
        }
        slot = header_->allocated_slots;
        header_->allocated_slots += 1u;
        slot_generation_[slot] = 1u;
    }

    const u32 dense = header_->entity_count;
    header_->entity_count += 1u;

    const EntityId id = EntityId::make(slot, slot_generation_[slot], desc.entity_flags);
    sparse_to_dense_[slot] = dense;
    dense_entities_[dense] = id;

    transforms_.pos_x[dense] = desc.pos_x;
    transforms_.pos_y[dense] = desc.pos_y;

    velocities_.vel_x[dense] = desc.vel_x;
    velocities_.vel_y[dense] = desc.vel_y;

    colliders_.half_w[dense] = desc.half_w;
    colliders_.half_h[dense] = desc.half_h;
    colliders_.is_static[dense] = desc.is_static ? 1u : 0u;
    colliders_.inv_mass[dense] = desc.is_static ? 0.0f : desc.inv_mass;
    colliders_.restitution[dense] = desc.restitution;
    colliders_.active[dense] = desc.collider_active ? 1u : 0u;

    tags_.tag[dense] = desc.tag;
    tags_.flags[dense] = desc.flags;

    sync_soa_counts();
    return id;
}

bool World::destroy_entity(EntityId id) noexcept {
    if (!is_alive(id)) {
        return false;
    }

    const u32 slot = id.index();
    const u32 dense = sparse_to_dense_[slot];
    const u32 last = header_->entity_count - 1u;

    if (dense != last) {
        const EntityId moved_id = dense_entities_[last];
        dense_entities_[dense] = moved_id;

        transforms_.pos_x[dense] = transforms_.pos_x[last];
        transforms_.pos_y[dense] = transforms_.pos_y[last];

        velocities_.vel_x[dense] = velocities_.vel_x[last];
        velocities_.vel_y[dense] = velocities_.vel_y[last];

        colliders_.half_w[dense] = colliders_.half_w[last];
        colliders_.half_h[dense] = colliders_.half_h[last];
        colliders_.inv_mass[dense] = colliders_.inv_mass[last];
        colliders_.restitution[dense] = colliders_.restitution[last];
        colliders_.is_static[dense] = colliders_.is_static[last];
        colliders_.active[dense] = colliders_.active[last];

        tags_.tag[dense] = tags_.tag[last];
        tags_.flags[dense] = tags_.flags[last];

        sparse_to_dense_[moved_id.index()] = dense;
    }

    // Clear vacated tail slot for deterministic memory cleanliness
    dense_entities_[last] = EntityId::invalid();
    transforms_.pos_x[last] = 0.0f;
    transforms_.pos_y[last] = 0.0f;
    velocities_.vel_x[last] = 0.0f;
    velocities_.vel_y[last] = 0.0f;
    colliders_.half_w[last] = 0.0f;
    colliders_.half_h[last] = 0.0f;
    colliders_.inv_mass[last] = 0.0f;
    colliders_.restitution[last] = 0.0f;
    colliders_.is_static[last] = 0u;
    colliders_.active[last] = 0u;
    tags_.tag[last] = TAG_NONE;
    tags_.flags[last] = 0u;

    header_->entity_count -= 1u;
    sparse_to_dense_[slot] = kInvalidIndex;

    if (slot_generation_[slot] >= EntityId::kMaxGeneration) {
        // Wrapping around would revive old handles. Generation 0 never matches a valid id.
        slot_generation_[slot] = 0u;
    } else {
        slot_generation_[slot] += 1u;
        free_slots_[header_->free_list_count] = slot;
        header_->free_list_count += 1u;
    }

    sync_soa_counts();
    return true;
}

bool World::is_alive(EntityId id) const noexcept {
    if (!is_initialized() || !id.is_valid()) {
        return false;
    }
    const u32 slot = id.index();
    if (slot >= header_->allocated_slots) {
        return false;
    }
    if (slot_generation_[slot] != id.generation()) {
        return false;
    }
    const u32 dense = sparse_to_dense_[slot];
    if (dense >= header_->entity_count) {
        return false;
    }
    return dense_entities_[dense] == id;
}

bool World::try_get_dense_index(EntityId id, u32& out_dense_idx) const noexcept {
    if (!is_alive(id)) {
        return false;
    }
    out_dense_idx = sparse_to_dense_[id.index()];
    return true;
}

EntityId World::entity_at(u32 dense_idx) const noexcept {
    if (!is_initialized() || dense_idx >= header_->entity_count) {
        return EntityId::invalid();
    }
    return dense_entities_[dense_idx];
}

void World::set_tick(u64 new_tick) noexcept {
    if (header_) {
        header_->tick = new_tick;
    }
}

void World::advance_tick(u64 delta) noexcept {
    if (header_) {
        header_->tick += delta;
    }
}

AABB World::bounds() const noexcept {
    if (!header_) {
        return {};
    }
    return AABB{
        Vec2{header_->bounds_min_x, header_->bounds_min_y},
        Vec2{header_->bounds_max_x, header_->bounds_max_y},
    };
}

void World::set_bounds(AABB b) noexcept {
    if (!header_) {
        return;
    }
    header_->bounds_min_x = b.min.x;
    header_->bounds_min_y = b.min.y;
    header_->bounds_max_x = b.max.x;
    header_->bounds_max_y = b.max.y;
}

bool World::save_snapshot(WorldSnapshot& dst) const noexcept {
    if (!is_initialized()) {
        return false;
    }
    return dst.copy_from(arena_.base_ptr(), arena_.used_bytes(), header_->tick, header_->max_entities);
}

bool World::restore_snapshot(const WorldSnapshot& src) noexcept {
    if (!is_initialized() || !src.is_valid()) {
        return false;
    }
    if (src.size_bytes() != arena_.used_bytes()) {
        return false;
    }
    if (src.size_bytes() < sizeof(WorldHeader)) {
        return false;
    }

    // Validate snapshot header before overwriting live world
    WorldHeader snap_header{};
    std::memcpy(&snap_header, src.data(), sizeof(WorldHeader));
    if (snap_header.magic != kWorldMagic ||
        snap_header.version != kWorldVersion ||
        snap_header.max_entities != header_->max_entities ||
        snap_header.padded_capacity != header_->padded_capacity) {
        return false;
    }
    // These counters index the arrays, so an impossible value would cause out-of-bounds access.
    if (snap_header.allocated_slots > snap_header.max_entities ||
        snap_header.entity_count > snap_header.allocated_slots ||
        snap_header.free_list_count > snap_header.allocated_slots - snap_header.entity_count) {
        return false;
    }

    if (!arena_.set_used_bytes(src.size_bytes())) {
        return false;
    }

    std::memcpy(arena_.base_ptr(), src.data(), src.size_bytes());
    sync_soa_counts();
    return true;
}

u64 World::compute_state_hash() const noexcept {
    if (!is_initialized()) {
        return 0ULL;
    }

    u64 h = kFnv1aOffsetBasis64;
    h = fnv1a_64_value(h, header_->tick);
    h = fnv1a_64_value(h, header_->rng);
    h = fnv1a_64_value(h, header_->entity_count);
    h = fnv1a_64_value(h, header_->bounds_min_x);
    h = fnv1a_64_value(h, header_->bounds_min_y);
    h = fnv1a_64_value(h, header_->bounds_max_x);
    h = fnv1a_64_value(h, header_->bounds_max_y);
    h = fnv1a_64_value(h, header_->flags);

    // The slot allocator decides which ids future spawns get, and ids order collision resolution.
    h = fnv1a_64_value(h, header_->allocated_slots);
    h = fnv1a_64_value(h, header_->free_list_count);
    h = fnv1a_64_update(h, slot_generation_, sizeof(u32) * static_cast<usize>(header_->allocated_slots));
    h = fnv1a_64_update(h, free_slots_, sizeof(u32) * static_cast<usize>(header_->free_list_count));

    const usize n = static_cast<usize>(header_->entity_count);
    if (n > 0) {
        h = fnv1a_64_update(h, dense_entities_, n * sizeof(EntityId));
        h = fnv1a_64_update(h, transforms_.pos_x, n * sizeof(f32));
        h = fnv1a_64_update(h, transforms_.pos_y, n * sizeof(f32));
        h = fnv1a_64_update(h, velocities_.vel_x, n * sizeof(f32));
        h = fnv1a_64_update(h, velocities_.vel_y, n * sizeof(f32));
        h = fnv1a_64_update(h, colliders_.half_w, n * sizeof(f32));
        h = fnv1a_64_update(h, colliders_.half_h, n * sizeof(f32));
        h = fnv1a_64_update(h, colliders_.inv_mass, n * sizeof(f32));
        h = fnv1a_64_update(h, colliders_.restitution, n * sizeof(f32));
        h = fnv1a_64_update(h, colliders_.is_static, n * sizeof(u8));
        h = fnv1a_64_update(h, colliders_.active, n * sizeof(u8));
        h = fnv1a_64_update(h, tags_.tag, n * sizeof(u32));
        h = fnv1a_64_update(h, tags_.flags, n * sizeof(u32));
    }

    return splitmix64(h);
}

u64 World::compute_arena_hash() const noexcept {
    if (!is_initialized()) {
        return 0ULL;
    }
    return splitmix64(fnv1a_64(arena_.base_ptr(), arena_.used_bytes()));
}

}  // namespace geai::ecs
