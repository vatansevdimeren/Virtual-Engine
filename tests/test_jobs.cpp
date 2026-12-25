#include "heap_check.hpp"
#include "test_support.hpp"

#include "geai/jobs.hpp"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

// ============================================================================
// Hot-Path Allocation Tracker (Test 4)
// ============================================================================

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<geai::u64> g_alloc_count{0u};

}  // namespace

void* operator new(std::size_t size) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    if (size == 0u) {
        size = 1u;
    }
    void* ptr = std::malloc(size);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

// ============================================================================
// Test Helpers
// ============================================================================

namespace {

using namespace geai;
using namespace geai::jobs;

constexpr u64 compute_item_value(u32 index) noexcept {
    u64 x = splitmix64(static_cast<u64>(index) + 0x123456789ABCDEF0ULL);
    x = hash_combine64(x, static_cast<u64>(index) * 2654435761ULL);
    return x;
}

struct ParallelForCtx {
    u64* out = nullptr;
};

void parallel_for_job(void* user_data, u32 start_index, u32 end_index) noexcept {
    auto* ctx = static_cast<ParallelForCtx*>(user_data);
    for (u32 i = start_index; i < end_index; ++i) {
        ctx->out[i] = compute_item_value(i);
    }
}

struct NestedLeafCtx {
    std::atomic<u32>* sum = nullptr;
    u32 value = 0u;
};

void nested_leaf_job(void* user_data, u32, u32) noexcept {
    auto* ctx = static_cast<NestedLeafCtx*>(user_data);
    ctx->sum->fetch_add(ctx->value, std::memory_order_relaxed);
}

struct NestedMidCtx {
    JobSystem* jobs = nullptr;
    std::atomic<u32>* sum = nullptr;
    u32 base = 0u;
    u32 child_count = 0u;
};

void nested_mid_job(void* user_data, u32, u32) noexcept {
    auto* ctx = static_cast<NestedMidCtx*>(user_data);
    JobCounter child_counter{};
    // Fixed stack array avoids any heap allocation inside nested jobs.
    NestedLeafCtx leaves[16]{};
    const u32 count = (ctx->child_count <= 16u) ? ctx->child_count : 16u;
    for (u32 i = 0u; i < count; ++i) {
        leaves[i].sum = ctx->sum;
        leaves[i].value = ctx->base + i + 1u;
        (void)ctx->jobs->dispatch(&nested_leaf_job, &leaves[i], &child_counter);
    }
    ctx->jobs->wait(child_counter);
}

struct NestedRootCtx {
    JobSystem* jobs = nullptr;
    std::atomic<u32>* sum = nullptr;
    u32 mid_count = 0u;
    u32 leaf_count = 0u;
};

void nested_root_job(void* user_data, u32, u32) noexcept {
    auto* ctx = static_cast<NestedRootCtx*>(user_data);
    JobCounter mid_counter{};
    NestedMidCtx mids[8]{};
    const u32 count = (ctx->mid_count <= 8u) ? ctx->mid_count : 8u;
    for (u32 i = 0u; i < count; ++i) {
        mids[i].jobs = ctx->jobs;
        mids[i].sum = ctx->sum;
        mids[i].base = i * ctx->leaf_count;
        mids[i].child_count = ctx->leaf_count;
        (void)ctx->jobs->dispatch(&nested_mid_job, &mids[i], &mid_counter);
    }
    ctx->jobs->wait(mid_counter);
}

struct CounterJobCtx {
    std::atomic<u64>* count = nullptr;
};

void counter_job(void* user_data, u32, u32) noexcept {
    auto* ctx = static_cast<CounterJobCtx*>(user_data);
    ctx->count->fetch_add(1u, std::memory_order_relaxed);
}

// ============================================================================
// Tests
// ============================================================================

void test_parallel_for_determinism() {
    constexpr u32 kItemCount = 100000u;
    std::vector<u64> reference(kItemCount, 0u);
    std::vector<u64> actual(kItemCount, 0u);

    for (u32 i = 0u; i < kItemCount; ++i) {
        reference[i] = compute_item_value(i);
    }

    JobSystem jobs;
    CHECK(!jobs.is_initialized());
    CHECK(jobs.worker_count() == 0u);
    CHECK(jobs.init(4u));
    CHECK(jobs.is_initialized());
    CHECK(jobs.worker_count() == 4u);
    CHECK(!jobs.init(4u));  // double init rejected

    ParallelForCtx ctx{actual.data()};
    JobCounter counter{};
    CHECK(jobs.parallel_for(kItemCount, 256u, &parallel_for_job, &ctx, &counter));
    jobs.wait(counter);
    CHECK(counter.is_complete());

    bool all_equal = true;
    for (u32 i = 0u; i < kItemCount; ++i) {
        if (actual[i] != reference[i]) {
            all_equal = false;
            break;
        }
    }
    CHECK(all_equal);

    // Zero-item parallel_for is a valid no-op.
    JobCounter empty_counter{};
    CHECK(jobs.parallel_for(0u, 64u, &parallel_for_job, &ctx, &empty_counter));
    CHECK(empty_counter.is_complete());

    // Automatic batch size (0) also matches reference bit-for-bit.
    std::fill(actual.begin(), actual.end(), 0u);
    JobCounter auto_counter{};
    CHECK(jobs.parallel_for(kItemCount, 0u, &parallel_for_job, &ctx, &auto_counter));
    jobs.wait(auto_counter);
    all_equal = true;
    for (u32 i = 0u; i < kItemCount; ++i) {
        if (actual[i] != reference[i]) {
            all_equal = false;
            break;
        }
    }
    CHECK(all_equal);

    jobs.shutdown();
    CHECK(!jobs.is_initialized());
    jobs.shutdown();  // idempotent
}

void test_nested_wait_no_deadlock(u32 workers) {
    JobSystem jobs;
    CHECK(jobs.init(workers));

    constexpr u32 kMidCount = 8u;
    constexpr u32 kLeafCount = 16u;
    constexpr u32 kTotalLeaves = kMidCount * kLeafCount;
    const u32 expected_sum = (kTotalLeaves * (kTotalLeaves + 1u)) / 2u;

    std::atomic<u32> sum{0u};
    NestedRootCtx root_ctx{&jobs, &sum, kMidCount, kLeafCount};
    JobCounter root_counter{};

    CHECK(jobs.dispatch(&nested_root_job, &root_ctx, &root_counter));
    jobs.wait(root_counter);
    CHECK(root_counter.is_complete());
    CHECK(sum.load(std::memory_order_acquire) == expected_sum);

    const JobStats st = jobs.stats();
    const u64 expected_jobs = 1u + kMidCount + kTotalLeaves;
    CHECK(st.worker_count == workers);
    CHECK(st.jobs_submitted == expected_jobs);
    CHECK(st.jobs_executed == expected_jobs);

    jobs.shutdown();
}

void test_dispatch_stress() {
    constexpr u32 kDispatchCount = 100000u;

    JobSystem jobs;
    CHECK(jobs.init(4u));

    std::atomic<u64> executed{0u};
    CounterJobCtx ctx{&executed};
    JobCounter counter{};

    for (u32 i = 0u; i < kDispatchCount; ++i) {
        CHECK(jobs.dispatch(&counter_job, &ctx, &counter));
    }
    jobs.wait(counter);
    CHECK(counter.is_complete());
    CHECK(executed.load(std::memory_order_acquire) == kDispatchCount);

    const JobStats st = jobs.stats();
    CHECK(st.worker_count == 4u);
    CHECK(st.jobs_submitted == kDispatchCount);
    CHECK(st.jobs_executed == kDispatchCount);

    jobs.shutdown();
}

void test_zero_heap_in_hot_path() {
    constexpr u32 kItemCount = 10000u;
    std::vector<u64> buffer(kItemCount, 0u);

    JobSystem jobs;
    CHECK(jobs.init(4u));

    ParallelForCtx pf_ctx{buffer.data()};
    std::atomic<u64> executed{0u};
    CounterJobCtx c_ctx{&executed};

    // Warm up counters outside tracking window.
    JobCounter counter{};
    CHECK(jobs.dispatch(&counter_job, &c_ctx, &counter));
    jobs.wait(counter);

    g_alloc_count.store(0u, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_seq_cst);

    for (u32 i = 0u; i < 1000u; ++i) {
        CHECK(jobs.dispatch(&counter_job, &c_ctx, &counter));
    }
    CHECK(jobs.parallel_for(kItemCount, 128u, &parallel_for_job, &pf_ctx, &counter));
    jobs.wait(counter);

    g_track_allocs.store(false, std::memory_order_seq_cst);
    const u64 allocs = g_alloc_count.load(std::memory_order_acquire);

    CHECK(allocs == 0u);
    CHECK(executed.load(std::memory_order_acquire) == 1001u);
    CHECK(buffer[kItemCount - 1u] == compute_item_value(kItemCount - 1u));

    jobs.shutdown();
}

}  // namespace

int main() {
    test_parallel_for_determinism();
    test_nested_wait_no_deadlock(1u);
    test_nested_wait_no_deadlock(4u);
    test_dispatch_stress();
    test_zero_heap_in_hot_path();
    return ::test::finish("test_jobs");
}
