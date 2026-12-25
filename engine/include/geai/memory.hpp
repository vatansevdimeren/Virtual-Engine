#pragma once

#include "geai/types.hpp"

#include <atomic>
#include <new>
#include <string>
#include <utility>

namespace geai::platform {

// ============================================================================
// OS Virtual Memory Primitives (Windows VirtualAlloc / POSIX mmap)
// ============================================================================

// Returns the OS virtual memory page size in bytes (typically 4096).
usize page_size() noexcept;

// Reserves a contiguous virtual address range (uncommitted).
// Returns nullptr on failure or if size == 0.
void* virtual_reserve(usize size) noexcept;

// Commits physical backing for [ptr, ptr + size) within a reserved range.
bool virtual_commit(void* ptr, usize size) noexcept;

// Decommits physical pages in [ptr, ptr + size), keeping the address range reserved.
bool virtual_decommit(void* ptr, usize size) noexcept;

// Releases an entire reserved virtual address range back to the OS.
// On Windows, size is ignored by VirtualFree(MEM_RELEASE); on POSIX, size must match reserve size.
bool virtual_release(void* ptr, usize size) noexcept;

}  // namespace geai::platform

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // padding from alignas is intended; keep it quiet for including projects
#endif

namespace geai::memory {

// ============================================================================
// Memory Tagging & Global Tracker
// ============================================================================

enum MemoryTag : u8 {
    MEM_ECS = 0,
    MEM_PHYSICS = 1,
    MEM_RENDER = 2,
    MEM_IPC = 3,
    MEM_GENERAL = 4,
    MEM_COUNT = 5,
};

struct MemoryTagStats {
    usize current_bytes = 0;
    usize peak_bytes = 0;
    usize total_allocations = 0;
    usize total_frees = 0;
    usize active_allocations = 0;
};

class MemoryTracker {
public:
    static MemoryTracker& instance() noexcept;

    void record_alloc(MemoryTag tag, usize bytes) noexcept;
    void record_free(MemoryTag tag, usize bytes) noexcept;
    void record_grow(MemoryTag tag, usize additional_bytes) noexcept;
    void record_shrink(MemoryTag tag, usize released_bytes) noexcept;

    MemoryTagStats get_stats(MemoryTag tag) const noexcept;
    MemoryTagStats get_total_stats() const noexcept;

    usize current_bytes() const noexcept;
    usize peak_bytes() const noexcept;
    usize active_allocations() const noexcept;

    std::string export_memory_stats_json() const;

    void reset() noexcept;

    static const char* tag_name(MemoryTag tag) noexcept;

private:
    struct GEAI_ALIGN_CACHE AtomicTagCounters {
        std::atomic<usize> current_bytes{0};
        std::atomic<usize> peak_bytes{0};
        std::atomic<usize> total_allocations{0};
        std::atomic<usize> total_frees{0};
        std::atomic<usize> active_allocations{0};
        u8 padding[kCacheLineSize - (5 * sizeof(std::atomic<usize>)) % kCacheLineSize]{};
    };

    static void update_peak(std::atomic<usize>& peak, usize candidate) noexcept;

    AtomicTagCounters tags_[MEM_COUNT]{};
    AtomicTagCounters total_{};
};

// ============================================================================
// LinearArena (VirtualAlloc reserve + on-demand commit, O(1) alloc & reset)
// Designed for contiguous World State and single-memcpy Time-Travel Snapshots.
// ============================================================================

class LinearArena {
public:
    static constexpr usize kDefaultCommitGranularity = 64ULL * 1024ULL;  // 64 KiB

    LinearArena() noexcept = default;
    ~LinearArena() noexcept;

    LinearArena(const LinearArena&) = delete;
    LinearArena& operator=(const LinearArena&) = delete;

    LinearArena(LinearArena&& other) noexcept;
    LinearArena& operator=(LinearArena&& other) noexcept;

    // Reserves virtual address space and commits initial_commit_bytes (rounded up to page size).
    bool init(usize reserve_bytes,
              usize initial_commit_bytes = 0,
              MemoryTag tag = MEM_GENERAL,
              usize commit_granularity = kDefaultCommitGranularity) noexcept;

    // Releases virtual memory back to the OS.
    void shutdown() noexcept;

    // O(1) aligned bump allocation. Alignment must be a power of two.
    // Returns nullptr if out of reserved capacity or invalid alignment.
    void* alloc(usize size, usize alignment = kCacheLineSize) noexcept;

    // Allocates an aligned array of count elements of type T (uninitialized / zeroed by OS on first touch).
    template <typename T>
    T* alloc_array(usize count, usize alignment = kCacheLineSize) noexcept {
        if (count == 0 || count > static_cast<usize>(-1) / sizeof(T)) {
            return nullptr;
        }
        const usize eff_align = alignment < alignof(T) ? alignof(T) : alignment;
        return static_cast<T*>(alloc(sizeof(T) * count, eff_align));
    }

    // Allocates and constructs a single object of type T in-place.
    template <typename T, typename... Args>
    T* emplace(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
        const usize eff_align = alignof(T) < kCacheLineSize ? kCacheLineSize : alignof(T);
        void* mem = alloc(sizeof(T), eff_align);
        if (!mem) {
            return nullptr;
        }
        return ::new (mem) T(std::forward<Args>(args)...);
    }

    // Ensures at least `bytes` from base_ptr() are committed.
    bool ensure_committed(usize bytes) noexcept;

    // Sets used_bytes directly (used after memcpy snapshot restore).
    // Automatically commits pages if needed. Returns false if new_used_bytes > reserved_bytes_.
    bool set_used_bytes(usize new_used_bytes) noexcept;

    // O(1) reset of bump offset. Optionally decommits pages beyond initial_commit_bytes_.
    void reset(bool decommit_excess = false) noexcept;

    // Raw contiguous memory accessors for memcpy snapshots & hashing.
    byte* base_ptr() noexcept { return base_; }
    const byte* base_ptr() const noexcept { return base_; }

    usize used_bytes() const noexcept { return used_bytes_; }
    usize peak_used_bytes() const noexcept { return peak_used_bytes_; }
    usize allocation_count() const noexcept { return allocation_count_; }
    usize committed_bytes() const noexcept { return committed_bytes_; }
    usize reserved_bytes() const noexcept { return reserved_bytes_; }
    usize remaining_bytes() const noexcept { return reserved_bytes_ - used_bytes_; }
    MemoryTag tag() const noexcept { return tag_; }
    bool is_initialized() const noexcept { return base_ != nullptr; }

private:
    byte* base_ = nullptr;
    usize reserved_bytes_ = 0;
    usize committed_bytes_ = 0;
    usize initial_commit_bytes_ = 0;
    usize commit_granularity_ = kDefaultCommitGranularity;
    usize used_bytes_ = 0;
    usize peak_used_bytes_ = 0;
    usize allocation_count_ = 0;
    MemoryTag tag_ = MEM_GENERAL;
};

// ============================================================================
// FrameStackAllocator (Marker push/pop, O(1) frame reset, zero heap in hot path)
// ============================================================================

class FrameStackAllocator {
public:
    using Marker = usize;

    FrameStackAllocator() noexcept = default;
    ~FrameStackAllocator() noexcept;

    FrameStackAllocator(const FrameStackAllocator&) = delete;
    FrameStackAllocator& operator=(const FrameStackAllocator&) = delete;

    FrameStackAllocator(FrameStackAllocator&& other) noexcept;
    FrameStackAllocator& operator=(FrameStackAllocator&& other) noexcept;

    // Allocates and commits a contiguous virtual memory buffer of capacity_bytes.
    bool init(usize capacity_bytes, MemoryTag tag = MEM_PHYSICS) noexcept;

    // Wraps a caller-owned external buffer (non-owning; shutdown will not free it).
    bool init_external(void* buffer, usize capacity_bytes) noexcept;

    void shutdown() noexcept;

    // O(1) aligned allocation. Alignment must be a power of two.
    void* alloc(usize size, usize alignment = kCacheLineSize) noexcept;

    template <typename T>
    T* alloc_array(usize count, usize alignment = kCacheLineSize) noexcept {
        if (count == 0 || count > static_cast<usize>(-1) / sizeof(T)) {
            return nullptr;
        }
        const usize eff_align = alignment < alignof(T) ? alignof(T) : alignment;
        return static_cast<T*>(alloc(sizeof(T) * count, eff_align));
    }

    // Marker push/pop for nested temporary scopes.
    Marker push_marker() const noexcept { return used_bytes_; }
    Marker mark() const noexcept { return used_bytes_; }
    void pop_marker(Marker marker) noexcept;

    // O(1) frame reset.
    void reset() noexcept { used_bytes_ = 0; }

    byte* base_ptr() noexcept { return base_; }
    const byte* base_ptr() const noexcept { return base_; }

    usize used_bytes() const noexcept { return used_bytes_; }
    usize capacity_bytes() const noexcept { return capacity_bytes_; }
    usize remaining_bytes() const noexcept { return capacity_bytes_ - used_bytes_; }
    usize peak_bytes() const noexcept { return peak_bytes_; }
    MemoryTag tag() const noexcept { return tag_; }
    bool is_initialized() const noexcept { return base_ != nullptr; }

private:
    byte* base_ = nullptr;
    usize capacity_bytes_ = 0;
    usize used_bytes_ = 0;
    usize peak_bytes_ = 0;
    MemoryTag tag_ = MEM_PHYSICS;
    bool owns_memory_ = false;
};

// RAII scope guard for FrameStackAllocator markers.
class ScopedFrameMark {
public:
    explicit ScopedFrameMark(FrameStackAllocator& allocator) noexcept
        : allocator_(allocator), marker_(allocator.push_marker()) {}

    ~ScopedFrameMark() noexcept { allocator_.pop_marker(marker_); }

    ScopedFrameMark(const ScopedFrameMark&) = delete;
    ScopedFrameMark& operator=(const ScopedFrameMark&) = delete;

private:
    FrameStackAllocator& allocator_;
    FrameStackAllocator::Marker marker_;
};

// ============================================================================
// PoolAllocator (Fixed-size intrusive free-list, O(1) alloc/free/reset)
// ============================================================================

class PoolAllocator {
public:
    PoolAllocator() noexcept = default;
    ~PoolAllocator() noexcept;

    PoolAllocator(const PoolAllocator&) = delete;
    PoolAllocator& operator=(const PoolAllocator&) = delete;

    PoolAllocator(PoolAllocator&& other) noexcept;
    PoolAllocator& operator=(PoolAllocator&& other) noexcept;

    // Allocates an OS-backed pool for block_count blocks of at least block_size bytes,
    // each aligned to `alignment` (power of two, >= alignof(void*)).
    bool init(usize block_size,
              usize block_count,
              usize alignment = kCacheLineSize,
              MemoryTag tag = MEM_GENERAL) noexcept;

    // Wraps a caller-owned buffer into fixed-size aligned blocks (non-owning).
    bool init_external(void* buffer,
                       usize buffer_bytes,
                       usize block_size,
                       usize alignment = kCacheLineSize) noexcept;

    void shutdown() noexcept;

    // O(1) allocation from intrusive free-list (or uninitialized watermark).
    void* alloc() noexcept;

    // O(1) return to intrusive free-list. Ignores nullptr.
    // Returns false, leaving the pool untouched, if ptr is not a block handed out by this pool
    // or was already freed (double frees are detected when block_stride() >= 16).
    bool free(void* ptr) noexcept;

    // O(1) reset of all blocks in the pool.
    void reset() noexcept;

    // Returns true if ptr points to a valid block slot within this pool.
    bool owns(const void* ptr) const noexcept;

    usize block_size() const noexcept { return block_size_; }
    usize block_stride() const noexcept { return block_stride_; }
    usize block_alignment() const noexcept { return block_alignment_; }
    usize capacity_blocks() const noexcept { return capacity_blocks_; }
    usize used_blocks() const noexcept { return used_blocks_; }
    usize free_blocks() const noexcept { return capacity_blocks_ - used_blocks_; }
    usize total_bytes() const noexcept { return total_bytes_; }
    MemoryTag tag() const noexcept { return tag_; }
    bool is_initialized() const noexcept { return base_ != nullptr; }

private:
    struct FreeNode {
        FreeNode* next;
    };

    // Free blocks carry an address-derived tag right after the FreeNode (stride permitting).
    bool has_free_tag(const void* block) const noexcept;
    void write_free_tag(void* block, bool is_free) const noexcept;

    byte* base_ = nullptr;
    byte* slots_base_ = nullptr;
    FreeNode* free_head_ = nullptr;
    usize total_bytes_ = 0;
    usize block_size_ = 0;
    usize block_stride_ = 0;
    usize block_alignment_ = kCacheLineSize;
    usize capacity_blocks_ = 0;
    usize initialized_blocks_ = 0;
    usize used_blocks_ = 0;
    MemoryTag tag_ = MEM_GENERAL;
    bool owns_memory_ = false;
};

}  // namespace geai::memory

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
