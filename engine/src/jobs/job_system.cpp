#include "geai/jobs.hpp"

#include <condition_variable>
#include <mutex>
#include <new>
#include <thread>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace geai::jobs {

namespace {

inline void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#endif
}

template <typename T>
struct GEAI_ALIGN_CACHE CacheAlignedAtomic {
    std::atomic<T> value{};
    u8 padding_[kCacheLineSize - sizeof(std::atomic<T>)]{};
};

static_assert(alignof(CacheAlignedAtomic<usize>) == kCacheLineSize, "Must be cache-line aligned");
static_assert(sizeof(CacheAlignedAtomic<usize>) == kCacheLineSize, "Must be one cache line");

struct JobItem {
    JobFn fn = nullptr;
    void* user_data = nullptr;
    JobCounter* counter = nullptr;
    u32 start_index = 0u;
    u32 end_index = 0u;
};

struct GEAI_ALIGN_CACHE Slot {
    std::atomic<usize> sequence{0u};
    JobItem item{};
    u8 padding_[kCacheLineSize - sizeof(std::atomic<usize>) - sizeof(JobItem)]{};
};

static_assert(alignof(Slot) == kCacheLineSize, "Slot must be cache-line aligned");
static_assert(sizeof(Slot) == kCacheLineSize, "Slot must be exactly one cache line");

// Lock-free bounded MPMC ring queue (Vyukov sequence-number algorithm).
// Safe for concurrent multi-producer submits (main thread + nested workers)
// and concurrent multi-consumer stealing with zero heap allocations.
struct GEAI_ALIGN_CACHE WorkerQueue {
    static constexpr usize kCapacity = kQueueCapacity;
    static constexpr usize kMask = kCapacity - 1u;

    CacheAlignedAtomic<usize> enqueue_pos{};
    CacheAlignedAtomic<usize> dequeue_pos{};
    Slot slots[kCapacity]{};

    void init() noexcept {
        enqueue_pos.value.store(0u, std::memory_order_relaxed);
        dequeue_pos.value.store(0u, std::memory_order_relaxed);
        for (usize i = 0u; i < kCapacity; ++i) {
            slots[i].sequence.store(i, std::memory_order_relaxed);
            slots[i].item = JobItem{};
        }
    }

    bool try_push(const JobItem& item) noexcept {
        usize pos = enqueue_pos.value.load(std::memory_order_relaxed);
        for (;;) {
            Slot& slot = slots[pos & kMask];
            const usize seq = slot.sequence.load(std::memory_order_acquire);
            const isize diff = static_cast<isize>(seq) - static_cast<isize>(pos);
            if (diff == 0) {
                if (enqueue_pos.value.compare_exchange_weak(
                        pos, pos + 1u, std::memory_order_relaxed)) {
                    slot.item = item;
                    slot.sequence.store(pos + 1u, std::memory_order_release);
                    return true;
                }
            } else if (diff < 0) {
                return false;  // queue is full
            } else {
                pos = enqueue_pos.value.load(std::memory_order_relaxed);
            }
        }
    }

    bool try_pop(JobItem& out) noexcept {
        usize pos = dequeue_pos.value.load(std::memory_order_relaxed);
        for (;;) {
            Slot& slot = slots[pos & kMask];
            const usize seq = slot.sequence.load(std::memory_order_acquire);
            const isize diff = static_cast<isize>(seq) - static_cast<isize>(pos + 1u);
            if (diff == 0) {
                if (dequeue_pos.value.compare_exchange_weak(
                        pos, pos + 1u, std::memory_order_relaxed)) {
                    out = slot.item;
                    slot.sequence.store(pos + kCapacity, std::memory_order_release);
                    return true;
                }
            } else if (diff < 0) {
                return false;  // queue is empty
            } else {
                pos = dequeue_pos.value.load(std::memory_order_relaxed);
            }
        }
    }
};

struct WorkerTls {
    const void* owner = nullptr;
    u32 worker_index = 0u;
};

thread_local WorkerTls g_worker_tls{};

inline void execute_item(const JobItem& item) noexcept {
    item.fn(item.user_data, item.start_index, item.end_index);
    if (item.counter != nullptr) {
        item.counter->pending.fetch_sub(1u, std::memory_order_release);
    }
}

u32 resolve_worker_count(u32 requested) noexcept {
    if (requested == 0u) {
        const u32 hw = static_cast<u32>(std::thread::hardware_concurrency());
        requested = (hw > 1u) ? (hw - 1u) : 1u;
    }
    if (requested > kMaxWorkers) {
        requested = kMaxWorkers;
    }
    return requested;
}

}  // namespace

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // structure was padded due to alignment specifier
#endif

struct JobSystem::Impl {
    u32 worker_count = 0u;
    WorkerQueue* queues = nullptr;
    std::thread* threads = nullptr;

    CacheAlignedAtomic<u32> next_queue{};
    CacheAlignedAtomic<u64> jobs_submitted{};
    CacheAlignedAtomic<u64> jobs_executed{};
    CacheAlignedAtomic<u64> steals_performed{};

    CacheAlignedAtomic<u64> pending_jobs{};
    CacheAlignedAtomic<u32> sleeping_workers{};
    CacheAlignedAtomic<bool> stop_requested{};

    std::mutex wake_mutex{};
    std::condition_variable wake_cv{};

    bool try_pop_any(u32 preferred_index, JobItem& out, bool& stole) noexcept {
        if (queues[preferred_index].try_pop(out)) {
            pending_jobs.value.fetch_sub(1u, std::memory_order_release);
            stole = false;
            return true;
        }
        for (u32 offset = 1u; offset < worker_count; ++offset) {
            const u32 victim = (preferred_index + offset) % worker_count;
            if (queues[victim].try_pop(out)) {
                pending_jobs.value.fetch_sub(1u, std::memory_order_release);
                stole = true;
                return true;
            }
        }
        return false;
    }

    void wake_one() noexcept {
        if (sleeping_workers.value.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lock(wake_mutex);
            wake_cv.notify_one();
        }
    }

    void wake_all() noexcept {
        if (sleeping_workers.value.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lock(wake_mutex);
            wake_cv.notify_all();
        }
    }

    void enqueue_item(const JobItem& item, bool notify) noexcept {
        if (item.counter != nullptr) {
            item.counter->pending.fetch_add(1u, std::memory_order_acq_rel);
        }

        const u32 start_q = next_queue.value.fetch_add(1u, std::memory_order_relaxed) % worker_count;

        // Publish pending count before try_push so consumers never underflow
        // and idle workers never miss an item due to a push/check race.
        pending_jobs.value.fetch_add(1u, std::memory_order_seq_cst);

        bool pushed = false;
        for (u32 offset = 0u; offset < worker_count; ++offset) {
            const u32 q = (start_q + offset) % worker_count;
            if (queues[q].try_push(item)) {
                pushed = true;
                break;
            }
        }

        if (pushed) {
            jobs_submitted.value.fetch_add(1u, std::memory_order_relaxed);
            if (notify) {
                wake_one();
            }
            return;
        }

        // All queues are temporarily full: roll back pending_jobs and execute inline
        // so hot-path submission never allocates, drops jobs, or deadlocks.
        pending_jobs.value.fetch_sub(1u, std::memory_order_release);
        jobs_submitted.value.fetch_add(1u, std::memory_order_relaxed);
        execute_item(item);
        jobs_executed.value.fetch_add(1u, std::memory_order_relaxed);
    }

    void worker_loop(u32 worker_index) noexcept {
        const WorkerTls prev_tls = g_worker_tls;
        g_worker_tls.owner = this;
        g_worker_tls.worker_index = worker_index;

        JobItem item{};
        u32 idle_spins = 0u;

        for (;;) {
            bool stole = false;
            if (try_pop_any(worker_index, item, stole)) {
                idle_spins = 0u;
                if (stole) {
                    steals_performed.value.fetch_add(1u, std::memory_order_relaxed);
                }
                execute_item(item);
                jobs_executed.value.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }

            if (stop_requested.value.load(std::memory_order_acquire)) {
                break;
            }

            if (idle_spins < 32u) {
                ++idle_spins;
                cpu_pause();
                continue;
            }

            sleeping_workers.value.fetch_add(1u, std::memory_order_seq_cst);
            if (try_pop_any(worker_index, item, stole)) {
                sleeping_workers.value.fetch_sub(1u, std::memory_order_relaxed);
                idle_spins = 0u;
                if (stole) {
                    steals_performed.value.fetch_add(1u, std::memory_order_relaxed);
                }
                execute_item(item);
                jobs_executed.value.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }

            {
                std::unique_lock<std::mutex> lock(wake_mutex);
                if (!stop_requested.value.load(std::memory_order_relaxed) &&
                    pending_jobs.value.load(std::memory_order_seq_cst) == 0u) {
                    wake_cv.wait(lock);
                }
            }
            sleeping_workers.value.fetch_sub(1u, std::memory_order_relaxed);
            idle_spins = 0u;
        }

        g_worker_tls = prev_tls;
    }
};

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

// ============================================================================
// JobSystem Public API
// ============================================================================

JobSystem::~JobSystem() noexcept {
    shutdown();
}

bool JobSystem::init(u32 worker_count) {
    if (impl_ != nullptr) {
        return false;
    }

    const u32 count = resolve_worker_count(worker_count);

    Impl* impl = new (std::nothrow) Impl();
    if (impl == nullptr) {
        return false;
    }

    impl->worker_count = count;
    impl->queues = new (std::nothrow) WorkerQueue[count];
    if (impl->queues == nullptr) {
        delete impl;
        return false;
    }
    for (u32 i = 0u; i < count; ++i) {
        impl->queues[i].init();
    }

    impl->threads = new (std::nothrow) std::thread[count];
    if (impl->threads == nullptr) {
        delete[] impl->queues;
        delete impl;
        return false;
    }

    impl->next_queue.value.store(0u, std::memory_order_relaxed);
    impl->jobs_submitted.value.store(0u, std::memory_order_relaxed);
    impl->jobs_executed.value.store(0u, std::memory_order_relaxed);
    impl->steals_performed.value.store(0u, std::memory_order_relaxed);
    impl->pending_jobs.value.store(0u, std::memory_order_relaxed);
    impl->sleeping_workers.value.store(0u, std::memory_order_relaxed);
    impl->stop_requested.value.store(false, std::memory_order_relaxed);

    impl_ = impl;

    for (u32 i = 0u; i < count; ++i) {
        impl->threads[i] = std::thread([impl, i]() noexcept { impl->worker_loop(i); });
    }

    return true;
}

void JobSystem::shutdown() noexcept {
    if (impl_ == nullptr) {
        return;
    }

    Impl* impl = impl_;
    impl_ = nullptr;

    {
        std::lock_guard<std::mutex> lock(impl->wake_mutex);
        impl->stop_requested.value.store(true, std::memory_order_release);
    }
    impl->wake_cv.notify_all();

    for (u32 i = 0u; i < impl->worker_count; ++i) {
        if (impl->threads[i].joinable()) {
            impl->threads[i].join();
        }
    }

    delete[] impl->threads;
    delete[] impl->queues;
    delete impl;
}

bool JobSystem::dispatch(JobFn fn, void* user_data, JobCounter* counter) noexcept {
    if (impl_ == nullptr || fn == nullptr) {
        return false;
    }

    JobItem item{};
    item.fn = fn;
    item.user_data = user_data;
    item.counter = counter;
    item.start_index = 0u;
    item.end_index = 1u;

    impl_->enqueue_item(item, true);
    return true;
}

bool JobSystem::parallel_for(u32 item_count, u32 batch_size, JobFn fn, void* user_data,
                             JobCounter* counter) noexcept {
    if (impl_ == nullptr || fn == nullptr) {
        return false;
    }
    if (item_count == 0u) {
        return true;
    }

    if (batch_size == 0u) {
        const u32 target_chunks = impl_->worker_count * 4u;
        batch_size = (item_count + target_chunks - 1u) / target_chunks;
        if (batch_size == 0u) {
            batch_size = 1u;
        }
    }

    u32 chunk_count = 0u;
    for (u32 start = 0u; start < item_count; start += batch_size) {
        const u32 remaining = item_count - start;
        const u32 end = (remaining < batch_size) ? (start + remaining) : (start + batch_size);

        JobItem item{};
        item.fn = fn;
        item.user_data = user_data;
        item.counter = counter;
        item.start_index = start;
        item.end_index = end;

        impl_->enqueue_item(item, false);
        ++chunk_count;
    }

    if (chunk_count == 1u) {
        impl_->wake_one();
    } else if (chunk_count > 1u) {
        impl_->wake_all();
    }

    return true;
}

void JobSystem::wait(const JobCounter& counter) noexcept {
    if (impl_ == nullptr) {
        return;
    }

    const u32 preferred = (g_worker_tls.owner == impl_)
                              ? g_worker_tls.worker_index
                              : (impl_->next_queue.value.load(std::memory_order_relaxed) % impl_->worker_count);

    JobItem item{};
    u32 empty_spins = 0u;
    while (!counter.is_complete()) {
        bool stole = false;
        if (impl_->try_pop_any(preferred, item, stole)) {
            empty_spins = 0u;
            if (stole) {
                impl_->steals_performed.value.fetch_add(1u, std::memory_order_relaxed);
            }
            execute_item(item);
            impl_->jobs_executed.value.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }

        if (empty_spins < 16u) {
            ++empty_spins;
            cpu_pause();
        } else {
            empty_spins = 0u;
            std::this_thread::yield();
        }
    }
}

JobStats JobSystem::stats() const noexcept {
    JobStats out{};
    if (impl_ == nullptr) {
        return out;
    }
    out.worker_count = impl_->worker_count;
    out.jobs_submitted = impl_->jobs_submitted.value.load(std::memory_order_relaxed);
    out.jobs_executed = impl_->jobs_executed.value.load(std::memory_order_relaxed);
    out.steals_performed = impl_->steals_performed.value.load(std::memory_order_relaxed);
    return out;
}

u32 JobSystem::worker_count() const noexcept {
    return (impl_ != nullptr) ? impl_->worker_count : 0u;
}

bool JobSystem::is_initialized() const noexcept {
    return impl_ != nullptr;
}

}  // namespace geai::jobs
