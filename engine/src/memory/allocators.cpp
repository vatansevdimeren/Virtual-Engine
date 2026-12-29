#include "geai/memory.hpp"

#include <cassert>
#include <cstring>

namespace geai::memory {

// ============================================================================
// MemoryTracker Implementation
// ============================================================================

namespace {

usize clamp_tag_index(MemoryTag tag) noexcept {
    const usize idx = static_cast<usize>(tag);
    return idx < static_cast<usize>(MEM_COUNT) ? idx : static_cast<usize>(MEM_GENERAL);
}

void atomic_sub_clamped(std::atomic<usize>& target, usize amount) noexcept {
    usize current = target.load(std::memory_order_relaxed);
    for (;;) {
        const usize next = (current >= amount) ? (current - amount) : 0;
        if (target.compare_exchange_weak(
                current, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
            break;
        }
    }
}

}  // namespace

MemoryTracker& MemoryTracker::instance() noexcept {
    static MemoryTracker tracker;
    return tracker;
}

void MemoryTracker::update_peak(std::atomic<usize>& peak, usize candidate) noexcept {
    usize prev = peak.load(std::memory_order_relaxed);
    while (candidate > prev) {
        if (peak.compare_exchange_weak(
                prev, candidate, std::memory_order_relaxed, std::memory_order_relaxed)) {
            break;
        }
    }
}

void MemoryTracker::record_alloc(MemoryTag tag, usize bytes) noexcept {
    const usize idx = clamp_tag_index(tag);
    auto& entry = tags_[idx];

    const usize new_tag_bytes = entry.current_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    update_peak(entry.peak_bytes, new_tag_bytes);
    entry.total_allocations.fetch_add(1, std::memory_order_relaxed);
    entry.active_allocations.fetch_add(1, std::memory_order_relaxed);

    const usize new_total_bytes = total_.current_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    update_peak(total_.peak_bytes, new_total_bytes);
    total_.total_allocations.fetch_add(1, std::memory_order_relaxed);
    total_.active_allocations.fetch_add(1, std::memory_order_relaxed);
}

void MemoryTracker::record_free(MemoryTag tag, usize bytes) noexcept {
    const usize idx = clamp_tag_index(tag);
    auto& entry = tags_[idx];

    atomic_sub_clamped(entry.current_bytes, bytes);
    entry.total_frees.fetch_add(1, std::memory_order_relaxed);
    atomic_sub_clamped(entry.active_allocations, 1);

    atomic_sub_clamped(total_.current_bytes, bytes);
    total_.total_frees.fetch_add(1, std::memory_order_relaxed);
    atomic_sub_clamped(total_.active_allocations, 1);
}

void MemoryTracker::record_grow(MemoryTag tag, usize additional_bytes) noexcept {
    if (additional_bytes == 0) {
        return;
    }
    const usize idx = clamp_tag_index(tag);
    auto& entry = tags_[idx];

    const usize new_tag_bytes =
        entry.current_bytes.fetch_add(additional_bytes, std::memory_order_relaxed) + additional_bytes;
    update_peak(entry.peak_bytes, new_tag_bytes);

    const usize new_total_bytes =
        total_.current_bytes.fetch_add(additional_bytes, std::memory_order_relaxed) + additional_bytes;
    update_peak(total_.peak_bytes, new_total_bytes);
}

void MemoryTracker::record_shrink(MemoryTag tag, usize released_bytes) noexcept {
    if (released_bytes == 0) {
        return;
    }
    const usize idx = clamp_tag_index(tag);
    atomic_sub_clamped(tags_[idx].current_bytes, released_bytes);
    atomic_sub_clamped(total_.current_bytes, released_bytes);
}

MemoryTagStats MemoryTracker::get_stats(MemoryTag tag) const noexcept {
    const auto& entry = tags_[clamp_tag_index(tag)];
    return {
        entry.current_bytes.load(std::memory_order_relaxed),
        entry.peak_bytes.load(std::memory_order_relaxed),
        entry.total_allocations.load(std::memory_order_relaxed),
        entry.total_frees.load(std::memory_order_relaxed),
        entry.active_allocations.load(std::memory_order_relaxed),
    };
}

MemoryTagStats MemoryTracker::get_total_stats() const noexcept {
    return {
        total_.current_bytes.load(std::memory_order_relaxed),
        total_.peak_bytes.load(std::memory_order_relaxed),
        total_.total_allocations.load(std::memory_order_relaxed),
        total_.total_frees.load(std::memory_order_relaxed),
        total_.active_allocations.load(std::memory_order_relaxed),
    };
}

usize MemoryTracker::current_bytes() const noexcept {
    return total_.current_bytes.load(std::memory_order_relaxed);
}

usize MemoryTracker::peak_bytes() const noexcept {
    return total_.peak_bytes.load(std::memory_order_relaxed);
}

usize MemoryTracker::active_allocations() const noexcept {
    return total_.active_allocations.load(std::memory_order_relaxed);
}

std::string MemoryTracker::export_memory_stats_json() const {
    static constexpr const char* kTagKeys[MEM_COUNT] = {
        "ecs",
        "physics",
        "render",
        "ipc",
        "general",
    };

    const MemoryTagStats total = get_total_stats();
    std::string out;
    out.reserve(512);
    out += "{\"total_current_bytes\":";
    out += std::to_string(total.current_bytes);
    out += ",\"total_peak_bytes\":";
    out += std::to_string(total.peak_bytes);
    out += ",\"active_allocations\":";
    out += std::to_string(total.active_allocations);
    out += ",\"tags\":{";

    for (usize i = 0; i < static_cast<usize>(MEM_COUNT); ++i) {
        if (i > 0) {
            out += ',';
        }
        const MemoryTagStats s = get_stats(static_cast<MemoryTag>(i));
        out += '"';
        out += kTagKeys[i];
        out += "\":{\"current_bytes\":";
        out += std::to_string(s.current_bytes);
        out += ",\"peak_bytes\":";
        out += std::to_string(s.peak_bytes);
        out += ",\"total_allocations\":";
        out += std::to_string(s.total_allocations);
        out += ",\"total_frees\":";
        out += std::to_string(s.total_frees);
        out += ",\"active_allocations\":";
        out += std::to_string(s.active_allocations);
        out += '}';
    }

    out += "}}";
    return out;
}

void MemoryTracker::reset() noexcept {
    for (usize i = 0; i < static_cast<usize>(MEM_COUNT); ++i) {
        tags_[i].current_bytes.store(0, std::memory_order_relaxed);
        tags_[i].peak_bytes.store(0, std::memory_order_relaxed);
        tags_[i].total_allocations.store(0, std::memory_order_relaxed);
        tags_[i].total_frees.store(0, std::memory_order_relaxed);
        tags_[i].active_allocations.store(0, std::memory_order_relaxed);
    }
    total_.current_bytes.store(0, std::memory_order_relaxed);
    total_.peak_bytes.store(0, std::memory_order_relaxed);
    total_.total_allocations.store(0, std::memory_order_relaxed);
    total_.total_frees.store(0, std::memory_order_relaxed);
    total_.active_allocations.store(0, std::memory_order_relaxed);
}

const char* MemoryTracker::tag_name(MemoryTag tag) noexcept {
    switch (tag) {
        case MEM_ECS:
            return "MEM_ECS";
        case MEM_PHYSICS:
            return "MEM_PHYSICS";
        case MEM_RENDER:
            return "MEM_RENDER";
        case MEM_IPC:
            return "MEM_IPC";
        case MEM_GENERAL:
            return "MEM_GENERAL";
        case MEM_COUNT:
        default:
            return "MEM_UNKNOWN";
    }
}

namespace {

constexpr usize kMaxUsize = std::numeric_limits<usize>::max();

// align_up() that reports wrap-around instead of silently returning a tiny value.
bool checked_align_up(usize value, usize alignment, usize& out) noexcept {
    if (value > kMaxUsize - (alignment - 1)) {
        return false;
    }
    out = align_up(value, alignment);
    return true;
}

}  // namespace

// ============================================================================
// LinearArena Implementation
// ============================================================================

LinearArena::~LinearArena() noexcept {
    shutdown();
}

LinearArena::LinearArena(LinearArena&& other) noexcept
    : base_(other.base_),
      reserved_bytes_(other.reserved_bytes_),
      committed_bytes_(other.committed_bytes_),
      initial_commit_bytes_(other.initial_commit_bytes_),
      commit_granularity_(other.commit_granularity_),
      used_bytes_(other.used_bytes_),
      peak_used_bytes_(other.peak_used_bytes_),
      allocation_count_(other.allocation_count_),
      tag_(other.tag_) {
    other.base_ = nullptr;
    other.reserved_bytes_ = 0;
    other.committed_bytes_ = 0;
    other.initial_commit_bytes_ = 0;
    other.used_bytes_ = 0;
    other.peak_used_bytes_ = 0;
    other.allocation_count_ = 0;
}

LinearArena& LinearArena::operator=(LinearArena&& other) noexcept {
    if (this != &other) {
        shutdown();
        base_ = other.base_;
        reserved_bytes_ = other.reserved_bytes_;
        committed_bytes_ = other.committed_bytes_;
        initial_commit_bytes_ = other.initial_commit_bytes_;
        commit_granularity_ = other.commit_granularity_;
        used_bytes_ = other.used_bytes_;
        peak_used_bytes_ = other.peak_used_bytes_;
        allocation_count_ = other.allocation_count_;
        tag_ = other.tag_;

        other.base_ = nullptr;
        other.reserved_bytes_ = 0;
        other.committed_bytes_ = 0;
        other.initial_commit_bytes_ = 0;
        other.used_bytes_ = 0;
        other.peak_used_bytes_ = 0;
        other.allocation_count_ = 0;
    }
    return *this;
}

bool LinearArena::init(usize reserve_bytes,
                       usize initial_commit_bytes,
                       MemoryTag tag,
                       usize commit_granularity) noexcept {
    shutdown();

    if (reserve_bytes == 0) {
        return false;
    }

    const usize page = platform::page_size();
    usize aligned_reserve = 0;
    if (!checked_align_up(reserve_bytes, page, aligned_reserve)) {
        return false;
    }
    // Growing by more than the whole reservation is pointless, and clamping keeps align_up() safe.
    const usize wanted_granularity = commit_granularity > 0 ? commit_granularity : kDefaultCommitGranularity;
    usize aligned_granularity = aligned_reserve;
    if (wanted_granularity < aligned_reserve && !checked_align_up(wanted_granularity, page, aligned_granularity)) {
        return false;
    }

    usize aligned_initial = 0;
    if (initial_commit_bytes > 0 && !checked_align_up(initial_commit_bytes, page, aligned_initial)) {
        return false;
    }
    if (aligned_initial > aligned_reserve) {
        aligned_initial = aligned_reserve;
    }

    void* mem = platform::virtual_reserve(aligned_reserve);
    if (!mem) {
        return false;
    }

    if (aligned_initial > 0) {
        if (!platform::virtual_commit(mem, aligned_initial)) {
            platform::virtual_release(mem, aligned_reserve);
            return false;
        }
    }

    base_ = static_cast<byte*>(mem);
    reserved_bytes_ = aligned_reserve;
    committed_bytes_ = aligned_initial;
    initial_commit_bytes_ = aligned_initial;
    commit_granularity_ = aligned_granularity;
    used_bytes_ = 0;
    peak_used_bytes_ = 0;
    allocation_count_ = 0;
    tag_ = tag;

    MemoryTracker::instance().record_alloc(tag_, committed_bytes_);
    return true;
}

void LinearArena::shutdown() noexcept {
    if (base_ != nullptr) {
        MemoryTracker::instance().record_free(tag_, committed_bytes_);
        platform::virtual_release(base_, reserved_bytes_);
        base_ = nullptr;
        reserved_bytes_ = 0;
        committed_bytes_ = 0;
        initial_commit_bytes_ = 0;
        used_bytes_ = 0;
        peak_used_bytes_ = 0;
        allocation_count_ = 0;
    }
}

bool LinearArena::ensure_committed(usize bytes) noexcept {
    if (base_ == nullptr || bytes > reserved_bytes_) {
        return false;
    }
    if (bytes <= committed_bytes_) {
        return true;
    }

    // Round up to whole granules; the granularity is a multiple of the page size but not
    // necessarily a power of two, so align_up() does not apply.
    const usize needed = bytes - committed_bytes_;
    const usize available = reserved_bytes_ - committed_bytes_;
    const usize granules = needed / commit_granularity_ + (needed % commit_granularity_ != 0 ? 1u : 0u);
    const usize grow = granules > available / commit_granularity_ ? available : granules * commit_granularity_;

    if (!platform::virtual_commit(base_ + committed_bytes_, grow)) {
        return false;
    }

    committed_bytes_ += grow;
    MemoryTracker::instance().record_grow(tag_, grow);
    return true;
}

void* LinearArena::alloc(usize size, usize alignment) noexcept {
    if (base_ == nullptr || size == 0 || !is_power_of_two(alignment)) {
        return nullptr;
    }

    const uptr base_addr = reinterpret_cast<uptr>(base_);
    const uptr current_addr = base_addr + used_bytes_;
    const uptr aligned_addr = align_up(current_addr, alignment);
    const usize aligned_offset = static_cast<usize>(aligned_addr - base_addr);

    if (aligned_offset > reserved_bytes_ || size > reserved_bytes_ - aligned_offset) {
        return nullptr;
    }

    const usize new_used = aligned_offset + size;
    if (!ensure_committed(new_used)) {
        return nullptr;
    }

    used_bytes_ = new_used;
    if (used_bytes_ > peak_used_bytes_) {
        peak_used_bytes_ = used_bytes_;
    }
    ++allocation_count_;
    return base_ + aligned_offset;
}

bool LinearArena::set_used_bytes(usize new_used_bytes) noexcept {
    if (base_ == nullptr || new_used_bytes > reserved_bytes_) {
        return false;
    }
    if (!ensure_committed(new_used_bytes)) {
        return false;
    }
    used_bytes_ = new_used_bytes;
    if (used_bytes_ > peak_used_bytes_) {
        peak_used_bytes_ = used_bytes_;
    }
    return true;
}

void LinearArena::reset(bool decommit_excess) noexcept {
    used_bytes_ = 0;
    allocation_count_ = 0;
    if (decommit_excess && base_ != nullptr && committed_bytes_ > initial_commit_bytes_) {
        const usize excess = committed_bytes_ - initial_commit_bytes_;
        if (platform::virtual_decommit(base_ + initial_commit_bytes_, excess)) {
            committed_bytes_ = initial_commit_bytes_;
            MemoryTracker::instance().record_shrink(tag_, excess);
        }
    }
}

// ============================================================================
// FrameStackAllocator Implementation
// ============================================================================

FrameStackAllocator::~FrameStackAllocator() noexcept {
    shutdown();
}

FrameStackAllocator::FrameStackAllocator(FrameStackAllocator&& other) noexcept
    : base_(other.base_),
      capacity_bytes_(other.capacity_bytes_),
      used_bytes_(other.used_bytes_),
      peak_bytes_(other.peak_bytes_),
      tag_(other.tag_),
      owns_memory_(other.owns_memory_) {
    other.base_ = nullptr;
    other.capacity_bytes_ = 0;
    other.used_bytes_ = 0;
    other.peak_bytes_ = 0;
    other.owns_memory_ = false;
}

FrameStackAllocator& FrameStackAllocator::operator=(FrameStackAllocator&& other) noexcept {
    if (this != &other) {
        shutdown();
        base_ = other.base_;
        capacity_bytes_ = other.capacity_bytes_;
        used_bytes_ = other.used_bytes_;
        peak_bytes_ = other.peak_bytes_;
        tag_ = other.tag_;
        owns_memory_ = other.owns_memory_;

        other.base_ = nullptr;
        other.capacity_bytes_ = 0;
        other.used_bytes_ = 0;
        other.peak_bytes_ = 0;
        other.owns_memory_ = false;
    }
    return *this;
}

bool FrameStackAllocator::init(usize capacity_bytes, MemoryTag tag) noexcept {
    shutdown();
    if (capacity_bytes == 0) {
        return false;
    }

    const usize aligned_cap = align_up(capacity_bytes, platform::page_size());
    void* mem = platform::virtual_reserve(aligned_cap);
    if (!mem) {
        return false;
    }
    if (!platform::virtual_commit(mem, aligned_cap)) {
        platform::virtual_release(mem, aligned_cap);
        return false;
    }

    base_ = static_cast<byte*>(mem);
    capacity_bytes_ = aligned_cap;
    used_bytes_ = 0;
    peak_bytes_ = 0;
    tag_ = tag;
    owns_memory_ = true;

    MemoryTracker::instance().record_alloc(tag_, capacity_bytes_);
    return true;
}

bool FrameStackAllocator::init_external(void* buffer, usize capacity_bytes) noexcept {
    shutdown();
    if (buffer == nullptr || capacity_bytes == 0) {
        return false;
    }

    base_ = static_cast<byte*>(buffer);
    capacity_bytes_ = capacity_bytes;
    used_bytes_ = 0;
    peak_bytes_ = 0;
    tag_ = MEM_GENERAL;
    owns_memory_ = false;
    return true;
}

void FrameStackAllocator::shutdown() noexcept {
    if (base_ != nullptr) {
        if (owns_memory_) {
            MemoryTracker::instance().record_free(tag_, capacity_bytes_);
            platform::virtual_release(base_, capacity_bytes_);
        }
        base_ = nullptr;
        capacity_bytes_ = 0;
        used_bytes_ = 0;
        peak_bytes_ = 0;
        owns_memory_ = false;
    }
}

void* FrameStackAllocator::alloc(usize size, usize alignment) noexcept {
    if (base_ == nullptr || size == 0 || !is_power_of_two(alignment)) {
        return nullptr;
    }

    const uptr base_addr = reinterpret_cast<uptr>(base_);
    const uptr current_addr = base_addr + used_bytes_;
    const uptr aligned_addr = align_up(current_addr, alignment);
    const usize aligned_offset = static_cast<usize>(aligned_addr - base_addr);

    if (aligned_offset > capacity_bytes_ || size > capacity_bytes_ - aligned_offset) {
        return nullptr;
    }

    used_bytes_ = aligned_offset + size;
    if (used_bytes_ > peak_bytes_) {
        peak_bytes_ = used_bytes_;
    }
    return base_ + aligned_offset;
}

void FrameStackAllocator::pop_marker(Marker marker) noexcept {
    if (marker <= used_bytes_) {
        used_bytes_ = marker;
    }
}

// ============================================================================
// PoolAllocator Implementation
// ============================================================================

PoolAllocator::~PoolAllocator() noexcept {
    shutdown();
}

PoolAllocator::PoolAllocator(PoolAllocator&& other) noexcept
    : base_(other.base_),
      slots_base_(other.slots_base_),
      free_head_(other.free_head_),
      total_bytes_(other.total_bytes_),
      block_size_(other.block_size_),
      block_stride_(other.block_stride_),
      block_alignment_(other.block_alignment_),
      capacity_blocks_(other.capacity_blocks_),
      initialized_blocks_(other.initialized_blocks_),
      used_blocks_(other.used_blocks_),
      tag_(other.tag_),
      owns_memory_(other.owns_memory_) {
    other.base_ = nullptr;
    other.slots_base_ = nullptr;
    other.free_head_ = nullptr;
    other.total_bytes_ = 0;
    other.block_size_ = 0;
    other.block_stride_ = 0;
    other.capacity_blocks_ = 0;
    other.initialized_blocks_ = 0;
    other.used_blocks_ = 0;
    other.owns_memory_ = false;
}

PoolAllocator& PoolAllocator::operator=(PoolAllocator&& other) noexcept {
    if (this != &other) {
        shutdown();
        base_ = other.base_;
        slots_base_ = other.slots_base_;
        free_head_ = other.free_head_;
        total_bytes_ = other.total_bytes_;
        block_size_ = other.block_size_;
        block_stride_ = other.block_stride_;
        block_alignment_ = other.block_alignment_;
        capacity_blocks_ = other.capacity_blocks_;
        initialized_blocks_ = other.initialized_blocks_;
        used_blocks_ = other.used_blocks_;
        tag_ = other.tag_;
        owns_memory_ = other.owns_memory_;

        other.base_ = nullptr;
        other.slots_base_ = nullptr;
        other.free_head_ = nullptr;
        other.total_bytes_ = 0;
        other.block_size_ = 0;
        other.block_stride_ = 0;
        other.capacity_blocks_ = 0;
        other.initialized_blocks_ = 0;
        other.used_blocks_ = 0;
        other.owns_memory_ = false;
    }
    return *this;
}

bool PoolAllocator::init(usize block_size,
                         usize block_count,
                         usize alignment,
                         MemoryTag tag) noexcept {
    shutdown();

    if (block_size == 0 || block_count == 0 || !is_power_of_two(alignment)) {
        return false;
    }

    const usize eff_align = alignment < alignof(FreeNode) ? alignof(FreeNode) : alignment;
    const usize min_size = block_size < sizeof(FreeNode) ? sizeof(FreeNode) : block_size;
    usize stride = 0;
    if (!checked_align_up(min_size, eff_align, stride) || block_count > kMaxUsize / stride) {
        return false;
    }

    // The OS only guarantees page alignment, so reserve slack for stricter requests.
    const usize raw_bytes = stride * block_count;
    const usize slack = eff_align > platform::page_size() ? eff_align : 0;
    usize aligned_bytes = 0;
    if (raw_bytes > kMaxUsize - slack ||
        !checked_align_up(raw_bytes + slack, platform::page_size(), aligned_bytes)) {
        return false;
    }

    void* mem = platform::virtual_reserve(aligned_bytes);
    if (!mem) {
        return false;
    }
    if (!platform::virtual_commit(mem, aligned_bytes)) {
        platform::virtual_release(mem, aligned_bytes);
        return false;
    }

    const uptr base_addr = reinterpret_cast<uptr>(mem);
    const uptr aligned_addr = align_up(base_addr, eff_align);
    const usize prefix = static_cast<usize>(aligned_addr - base_addr);
    if (prefix > aligned_bytes || (aligned_bytes - prefix) < raw_bytes) {
        platform::virtual_release(mem, aligned_bytes);
        return false;
    }

    base_ = static_cast<byte*>(mem);
    slots_base_ = reinterpret_cast<byte*>(aligned_addr);
    free_head_ = nullptr;
    total_bytes_ = aligned_bytes;
    block_size_ = block_size;
    block_stride_ = stride;
    block_alignment_ = eff_align;
    capacity_blocks_ = block_count;
    initialized_blocks_ = 0;
    used_blocks_ = 0;
    tag_ = tag;
    owns_memory_ = true;

    MemoryTracker::instance().record_alloc(tag_, total_bytes_);
    return true;
}

bool PoolAllocator::init_external(void* buffer,
                                  usize buffer_bytes,
                                  usize block_size,
                                  usize alignment) noexcept {
    shutdown();

    if (buffer == nullptr || buffer_bytes == 0 || block_size == 0 || !is_power_of_two(alignment)) {
        return false;
    }

    const usize eff_align = alignment < alignof(FreeNode) ? alignof(FreeNode) : alignment;
    const usize min_size = block_size < sizeof(FreeNode) ? sizeof(FreeNode) : block_size;
    usize stride = 0;
    if (!checked_align_up(min_size, eff_align, stride)) {
        return false;
    }

    const uptr base_addr = reinterpret_cast<uptr>(buffer);
    const uptr aligned_addr = align_up(base_addr, eff_align);
    const usize prefix = static_cast<usize>(aligned_addr - base_addr);
    if (prefix >= buffer_bytes) {
        return false;
    }

    const usize usable_bytes = buffer_bytes - prefix;
    const usize count = usable_bytes / stride;
    if (count == 0) {
        return false;
    }

    base_ = static_cast<byte*>(buffer);
    slots_base_ = reinterpret_cast<byte*>(aligned_addr);
    free_head_ = nullptr;
    total_bytes_ = buffer_bytes;
    block_size_ = block_size;
    block_stride_ = stride;
    block_alignment_ = eff_align;
    capacity_blocks_ = count;
    initialized_blocks_ = 0;
    used_blocks_ = 0;
    tag_ = MEM_GENERAL;
    owns_memory_ = false;
    return true;
}

void PoolAllocator::shutdown() noexcept {
    if (base_ != nullptr) {
        if (owns_memory_) {
            MemoryTracker::instance().record_free(tag_, total_bytes_);
            platform::virtual_release(base_, total_bytes_);
        }
        base_ = nullptr;
        slots_base_ = nullptr;
        free_head_ = nullptr;
        total_bytes_ = 0;
        block_size_ = 0;
        block_stride_ = 0;
        capacity_blocks_ = 0;
        initialized_blocks_ = 0;
        used_blocks_ = 0;
        owns_memory_ = false;
    }
}

namespace {

u64 free_tag_for(const void* block) noexcept {
    return splitmix64(static_cast<u64>(reinterpret_cast<uptr>(block)));
}

}  // namespace

bool PoolAllocator::has_free_tag(const void* block) const noexcept {
    if (block_stride_ < sizeof(FreeNode) + sizeof(u64)) {
        return false;
    }
    u64 tag = 0;
    std::memcpy(&tag, static_cast<const byte*>(block) + sizeof(FreeNode), sizeof(tag));
    return tag == free_tag_for(block);
}

void PoolAllocator::write_free_tag(void* block, bool is_free) const noexcept {
    if (block_stride_ < sizeof(FreeNode) + sizeof(u64)) {
        return;
    }
    const u64 tag = is_free ? free_tag_for(block) : 0ULL;
    std::memcpy(static_cast<byte*>(block) + sizeof(FreeNode), &tag, sizeof(tag));
}

void* PoolAllocator::alloc() noexcept {
    if (slots_base_ == nullptr) {
        return nullptr;
    }

    if (free_head_ != nullptr) {
        FreeNode* node = free_head_;
        free_head_ = node->next;
        ++used_blocks_;
        write_free_tag(node, false);
        return node;
    }

    if (initialized_blocks_ < capacity_blocks_) {
        byte* slot = slots_base_ + (initialized_blocks_ * block_stride_);
        ++initialized_blocks_;
        ++used_blocks_;
        write_free_tag(slot, false);  // The slot may hold a stale tag after reset().
        return slot;
    }

    return nullptr;
}

bool PoolAllocator::free(void* ptr) noexcept {
    if (ptr == nullptr || slots_base_ == nullptr) {
        return false;
    }
    if (!owns(ptr)) {
        return false;
    }

    const usize slot = static_cast<usize>(static_cast<byte*>(ptr) - slots_base_) / block_stride_;
    if (used_blocks_ == 0 || slot >= initialized_blocks_ || has_free_tag(ptr)) {
        return false;
    }

    auto* node = static_cast<FreeNode*>(ptr);
    node->next = free_head_;
    free_head_ = node;
    write_free_tag(ptr, true);
    --used_blocks_;
    return true;
}

void PoolAllocator::reset() noexcept {
    free_head_ = nullptr;
    initialized_blocks_ = 0;
    used_blocks_ = 0;
}

bool PoolAllocator::owns(const void* ptr) const noexcept {
    if (slots_base_ == nullptr || ptr == nullptr) {
        return false;
    }
    const uptr addr = reinterpret_cast<uptr>(ptr);
    const uptr start = reinterpret_cast<uptr>(slots_base_);
    const uptr end = start + (capacity_blocks_ * block_stride_);
    if (addr < start || addr >= end) {
        return false;
    }
    return ((addr - start) % block_stride_) == 0;
}

}  // namespace geai::memory
