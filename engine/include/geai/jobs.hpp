#pragma once

#include "geai/types.hpp"

#include <atomic>

namespace geai::jobs {

// ============================================================================
// Job Function & Synchronization Counter
// ============================================================================

using JobFn = void (*)(void* user_data, u32 start_index, u32 end_index) noexcept;

inline constexpr u32 kMaxWorkers = 32u;
inline constexpr u32 kQueueCapacity = 4096u;  // must be a power of two

static_assert(is_power_of_two(kQueueCapacity), "kQueueCapacity must be a power of two");

struct GEAI_ALIGN_CACHE JobCounter {
    std::atomic<u32> pending{0u};
    u8 padding_[kCacheLineSize - sizeof(std::atomic<u32>)]{};

    bool is_complete() const noexcept {
        return pending.load(std::memory_order_acquire) == 0u;
    }
};

static_assert(alignof(JobCounter) == kCacheLineSize, "JobCounter must be cache-line aligned");
static_assert(sizeof(JobCounter) == kCacheLineSize, "JobCounter must be exactly one cache line");

// ============================================================================
// Runtime Statistics
// ============================================================================

struct JobStats {
    u32 worker_count = 0u;
    u64 jobs_submitted = 0u;
    u64 jobs_executed = 0u;
    u64 steals_performed = 0u;
};

// ============================================================================
// Work-Stealing / Lock-Free Ring Job System
// ============================================================================

class JobSystem {
public:
    JobSystem() noexcept = default;
    ~JobSystem() noexcept;

    JobSystem(const JobSystem&) = delete;
    JobSystem& operator=(const JobSystem&) = delete;
    JobSystem(JobSystem&&) = delete;
    JobSystem& operator=(JobSystem&&) = delete;

    // Initializes the worker pool.
    // worker_count == 0 selects max(1, hardware_concurrency - 1), clamped to kMaxWorkers.
    bool init(u32 worker_count = 0u);

    // Wakes and joins all worker threads and releases internal resources.
    // Safe to call multiple times or when not initialized.
    void shutdown() noexcept;

    // Submits a single job [0, 1) to run fn(user_data, 0, 1).
    // Zero heap allocations in the hot path.
    bool dispatch(JobFn fn, void* user_data, JobCounter* counter = nullptr) noexcept;

    // Splits [0, item_count) into deterministic non-overlapping [start, end) chunks
    // of at most batch_size items (0 chooses an automatic chunk size).
    // Zero heap allocations in the hot path.
    bool parallel_for(u32 item_count, u32 batch_size, JobFn fn, void* user_data,
                      JobCounter* counter = nullptr) noexcept;

    // Cooperatively waits until counter.is_complete() is true.
    // The calling thread executes queued jobs while waiting, preventing deadlocks
    // under nested waits or single-worker configurations.
    void wait(const JobCounter& counter) noexcept;

    JobStats stats() const noexcept;
    u32 worker_count() const noexcept;
    bool is_initialized() const noexcept;

private:
    struct Impl;
    std::atomic<Impl*> impl_{nullptr};
};

}  // namespace geai::jobs
