#include "geai/memory.hpp"
#include "heap_check.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using namespace geai;
using namespace geai::memory;

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] test_memory.cpp:%d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_virtual_memory_primitives() {
    const usize page = platform::page_size();
    CHECK(page >= 4096);
    CHECK(is_power_of_two(page));

    const usize reserve_sz = page * 16;
    void* mem = platform::virtual_reserve(reserve_sz);
    CHECK(mem != nullptr);
    CHECK(is_aligned(mem, page));

    CHECK(platform::virtual_commit(mem, page * 4));
    auto* bytes = static_cast<byte*>(mem);
    for (usize i = 0; i < page * 4; ++i) {
        bytes[i] = static_cast<byte>(i & 0xFFu);
    }
    CHECK(bytes[0] == 0);
    CHECK(bytes[page * 4 - 1] == static_cast<byte>((page * 4 - 1) & 0xFFu));

    CHECK(platform::virtual_decommit(bytes + page * 2, page * 2));
    // Re-commit decommitted range
    CHECK(platform::virtual_commit(bytes + page * 2, page * 2));
    bytes[page * 2] = 0xABu;
    CHECK(bytes[page * 2] == 0xABu);

    CHECK(platform::virtual_release(mem, reserve_sz));
    CHECK(platform::virtual_reserve(0) == nullptr);
}

void test_linear_arena_alignment_and_snapshot() {
    MemoryTracker::instance().reset();

    LinearArena arena_a;
    CHECK(arena_a.init(16ULL * 1024ULL * 1024ULL, 4096ULL, MEM_ECS));
    CHECK(arena_a.is_initialized());
    CHECK(arena_a.reserved_bytes() >= 16ULL * 1024ULL * 1024ULL);
    CHECK(arena_a.committed_bytes() >= 4096ULL);

    // Alignment checks (alignas(64) and various sizes)
    void* p1 = arena_a.alloc(13, kCacheLineSize);
    void* p2 = arena_a.alloc(37, kCacheLineSize);
    void* p3 = arena_a.alloc(256, 128);
    CHECK(p1 != nullptr && is_aligned(p1, kCacheLineSize));
    CHECK(p2 != nullptr && is_aligned(p2, kCacheLineSize));
    CHECK(p3 != nullptr && is_aligned(p3, 128));

    // Allocate across commit boundary (> 64 KiB) to verify on-demand VirtualAlloc commit
    constexpr usize kFloatCount = 32768;  // 128 KiB
    f32* arr = arena_a.alloc_array<f32>(kFloatCount, kCacheLineSize);
    CHECK(arr != nullptr);
    CHECK(is_aligned(arr, kCacheLineSize));
    for (usize i = 0; i < kFloatCount; ++i) {
        arr[i] = static_cast<f32>(i) * 0.25f;
    }

    const usize snap_bytes = arena_a.used_bytes();
    CHECK(snap_bytes > 128ULL * 1024ULL);
    CHECK(arena_a.committed_bytes() >= snap_bytes);

    const u64 hash_before = fnv1a_64(arena_a.base_ptr(), snap_bytes);

    // Snapshot via single memcpy into a second LinearArena
    LinearArena snapshot_arena;
    CHECK(snapshot_arena.init(16ULL * 1024ULL * 1024ULL, 4096ULL, MEM_ECS));
    CHECK(snapshot_arena.set_used_bytes(snap_bytes));
    std::memcpy(snapshot_arena.base_ptr(), arena_a.base_ptr(), snap_bytes);

    // Mutate arena_a
    for (usize i = 0; i < kFloatCount; ++i) {
        arr[i] = -999.0f;
    }
    const u64 hash_mutated = fnv1a_64(arena_a.base_ptr(), snap_bytes);
    CHECK(hash_mutated != hash_before);

    // Restore arena_a from snapshot_arena
    std::memcpy(arena_a.base_ptr(), snapshot_arena.base_ptr(), snap_bytes);
    CHECK(arena_a.set_used_bytes(snap_bytes));
    const u64 hash_restored = fnv1a_64(arena_a.base_ptr(), snap_bytes);
    CHECK(hash_restored == hash_before);
    CHECK(arr[12345] == 12345.0f * 0.25f);

    // Reset with decommit_excess
    arena_a.reset(true);
    CHECK(arena_a.used_bytes() == 0);
    CHECK(arena_a.committed_bytes() == align_up(4096ULL, platform::page_size()));

    arena_a.shutdown();
    snapshot_arena.shutdown();

    const MemoryTagStats ecs_stats = MemoryTracker::instance().get_stats(MEM_ECS);
    CHECK(ecs_stats.current_bytes == 0);
    CHECK(ecs_stats.active_allocations == 0);
    CHECK(ecs_stats.peak_bytes >= snap_bytes * 2);
}

void test_frame_stack_allocator() {
    MemoryTracker::instance().reset();

    FrameStackAllocator frame;
    CHECK(frame.init(1024ULL * 1024ULL, MEM_PHYSICS));
    CHECK(frame.is_initialized());
    CHECK(frame.used_bytes() == 0);

    void* a = frame.alloc(17, kCacheLineSize);
    CHECK(a != nullptr && is_aligned(a, kCacheLineSize));
    const usize after_a = frame.used_bytes();

    {
        ScopedFrameMark scope(frame);
        void* b = frame.alloc(512, kCacheLineSize);
        void* c = frame.alloc(1024, 128);
        CHECK(b != nullptr && is_aligned(b, kCacheLineSize));
        CHECK(c != nullptr && is_aligned(c, 128));
        CHECK(frame.used_bytes() > after_a);
    }

    CHECK(frame.used_bytes() == after_a);

    const auto mark = frame.push_marker();
    u64* temp = frame.alloc_array<u64>(1000, kCacheLineSize);
    CHECK(temp != nullptr && is_aligned(temp, kCacheLineSize));
    temp[999] = 0xDEADBEEFCAFEBABEULL;
    frame.pop_marker(mark);
    CHECK(frame.used_bytes() == after_a);

    frame.reset();
    CHECK(frame.used_bytes() == 0);
    CHECK(frame.peak_bytes() > after_a);

    frame.shutdown();
    const MemoryTagStats phys_stats = MemoryTracker::instance().get_stats(MEM_PHYSICS);
    CHECK(phys_stats.current_bytes == 0);
    CHECK(phys_stats.active_allocations == 0);
}

void test_pool_allocator_stress_1m() {
    MemoryTracker::instance().reset();

    struct alignas(64) TestBlock {
        u64 id;
        u64 payload[7];
    };
    static_assert(sizeof(TestBlock) == 64);
    static_assert(alignof(TestBlock) == 64);

    constexpr usize kPoolCapacity = 4096;
    PoolAllocator pool;
    CHECK(pool.init(sizeof(TestBlock), kPoolCapacity, alignof(TestBlock), MEM_RENDER));
    CHECK(pool.is_initialized());
    CHECK(pool.capacity_blocks() == kPoolCapacity);
    CHECK(pool.block_stride() == 64);

    // Exhaust pool and verify alignment
    void* slots[kPoolCapacity]{};
    for (usize i = 0; i < kPoolCapacity; ++i) {
        slots[i] = pool.alloc();
        CHECK(slots[i] != nullptr);
        CHECK(is_aligned(slots[i], kCacheLineSize));
        CHECK(pool.owns(slots[i]));
        static_cast<TestBlock*>(slots[i])->id = i;
    }
    CHECK(pool.used_blocks() == kPoolCapacity);
    CHECK(pool.alloc() == nullptr);  // Exhausted

    for (usize i = 0; i < kPoolCapacity; ++i) {
        CHECK(static_cast<TestBlock*>(slots[i])->id == i);
        pool.free(slots[i]);
        slots[i] = nullptr;
    }
    CHECK(pool.used_blocks() == 0);

    // 1,000,000 alloc/free stress test using deterministic PCG32
    constexpr usize kStressOps = 1000000;
    constexpr usize kWindow = 1024;
    void* active[kWindow]{};
    PCG32 rng(0x123456789ABCDEF0ULL, 1ULL);

    for (usize op = 0; op < kStressOps; ++op) {
        const usize slot_idx = rng.bounded_u32(static_cast<u32>(kWindow));
        if (active[slot_idx] == nullptr) {
            void* p = pool.alloc();
            if (p == nullptr || !is_aligned(p, kCacheLineSize)) {
                CHECK(false);
                break;
            }
            static_cast<TestBlock*>(p)->id = op;
            active[slot_idx] = p;
        } else {
            pool.free(active[slot_idx]);
            active[slot_idx] = nullptr;
        }
    }

    // Free all remaining active blocks
    for (usize i = 0; i < kWindow; ++i) {
        if (active[i] != nullptr) {
            pool.free(active[i]);
            active[i] = nullptr;
        }
    }
    CHECK(pool.used_blocks() == 0);
    CHECK(pool.free_blocks() == kPoolCapacity);

    pool.shutdown();

    const MemoryTagStats render_stats = MemoryTracker::instance().get_stats(MEM_RENDER);
    CHECK(render_stats.current_bytes == 0);
    CHECK(render_stats.active_allocations == 0);
}

void test_allocator_misuse_is_rejected() {
    constexpr usize kMax = static_cast<usize>(-1);

    PoolAllocator pool;
    CHECK(pool.init(64, 4));
    void* a = pool.alloc();
    CHECK(pool.free(a));
    CHECK(!pool.free(a));  // Double free
    CHECK(pool.used_blocks() == 0);
    void* x = pool.alloc();
    void* y = pool.alloc();
    CHECK(x != nullptr && y != nullptr && x != y);
    CHECK(!pool.free(static_cast<byte*>(x) + 3 * pool.block_stride()));  // Never handed out
    CHECK(pool.free(y) && pool.free(x));

    // reset() leaves old tags in the blocks; they must not make later frees look like repeats.
    pool.reset();
    void* z = pool.alloc();
    CHECK(pool.free(z));

    CHECK(!pool.init(kMax, 1));
    CHECK(!pool.init(64, kMax));
    CHECK(pool.init(1024 * 1024, 2, 1024 * 1024));  // Alignment far above the page size
    void* big = pool.alloc();
    CHECK(big != nullptr && is_aligned(big, 1024 * 1024));

    LinearArena arena;
    CHECK(arena.init(1024 * 1024, 0, MEM_GENERAL, kMax));
    CHECK(arena.alloc_array<u64>(kMax / 8 + 2) == nullptr);  // sizeof(T) * count would wrap
    byte* p = arena.alloc_array<byte>(100000);
    CHECK(p != nullptr && arena.committed_bytes() >= 100000);
    if (p != nullptr) {
        std::memset(p, 0x5A, 100000);
    }
    CHECK(arena.init(1024 * 1024, 0, MEM_GENERAL, 3 * platform::page_size()));  // Not a power of two
    p = arena.alloc_array<byte>(100000);
    CHECK(p != nullptr && arena.committed_bytes() >= 100000);
    if (p != nullptr) {
        std::memset(p, 0x5A, 100000);
    }
}

void test_memory_tracker_categories_and_zero_leak() {
    MemoryTracker::instance().reset();

    {
        LinearArena ecs_arena;
        FrameStackAllocator phys_frame;
        PoolAllocator render_pool;
        LinearArena ipc_arena;

        CHECK(ecs_arena.init(1024ULL * 1024ULL, 4096ULL, MEM_ECS));
        CHECK(phys_frame.init(64ULL * 1024ULL, MEM_PHYSICS));
        CHECK(render_pool.init(64, 256, 64, MEM_RENDER));
        CHECK(ipc_arena.init(256ULL * 1024ULL, 8192ULL, MEM_IPC));

        CHECK(MemoryTracker::instance().active_allocations() == 4);
        CHECK(MemoryTracker::instance().get_stats(MEM_ECS).active_allocations == 1);
        CHECK(MemoryTracker::instance().get_stats(MEM_PHYSICS).active_allocations == 1);
        CHECK(MemoryTracker::instance().get_stats(MEM_RENDER).active_allocations == 1);
        CHECK(MemoryTracker::instance().get_stats(MEM_IPC).active_allocations == 1);
        CHECK(MemoryTracker::instance().current_bytes() > 0);
        CHECK(MemoryTracker::instance().peak_bytes() >= MemoryTracker::instance().current_bytes());
    }

    // All destructors ran -> zero leaks across every category
    CHECK(MemoryTracker::instance().active_allocations() == 0);
    CHECK(MemoryTracker::instance().current_bytes() == 0);
    CHECK(MemoryTracker::instance().get_total_stats().total_allocations == 4);
    CHECK(MemoryTracker::instance().get_total_stats().total_frees == 4);
}

}  // namespace

int main() {
    test_virtual_memory_primitives();
    test_linear_arena_alignment_and_snapshot();
    test_frame_stack_allocator();
    test_pool_allocator_stress_1m();
    test_allocator_misuse_is_rejected();
    test_memory_tracker_categories_and_zero_leak();

    if (g_failures == 0) {
        std::printf("[PASS] test_memory: all checks passed (0 leaks, 1M stress ok)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_memory: %d failure(s)\n", g_failures);
    return 1;
}
