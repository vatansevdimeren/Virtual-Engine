#pragma once

#include "geai/types.hpp"

#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geai::res {

struct ResourceHandle {
    u32 id = 0u;
    u32 generation = 0u;

    explicit operator bool() const noexcept { return id != 0u; }
    bool operator==(const ResourceHandle&) const noexcept = default;
};

template <typename T>
class ResourceCache {
public:
    using LoaderFn = std::function<bool(std::string_view key,
                                        T& out_value,
                                        usize& out_bytes,
                                        std::string& out_error)>;

    static constexpr usize kDefaultMaxBytes = 64u * 1024u * 1024u;
    static constexpr usize kDefaultMaxEntries = 1024u;

    explicit ResourceCache(usize max_bytes = kDefaultMaxBytes,
                           usize max_entries = kDefaultMaxEntries) noexcept
        : max_bytes_(max_bytes), max_entries_(max_entries) {}

    ResourceCache(const ResourceCache&) = delete;
    ResourceCache& operator=(const ResourceCache&) = delete;
    ResourceCache(ResourceCache&&) noexcept = default;
    ResourceCache& operator=(ResourceCache&&) noexcept = default;
    ~ResourceCache() = default;

    [[nodiscard]] usize max_bytes() const noexcept { return max_bytes_; }
    [[nodiscard]] usize max_entries() const noexcept { return max_entries_; }
    [[nodiscard]] usize bytes_used() const noexcept { return bytes_used_; }
    [[nodiscard]] usize entry_count() const noexcept { return entry_count_; }
    [[nodiscard]] u64 live_refs() const noexcept { return live_refs_; }
    [[nodiscard]] u64 hits() const noexcept { return hits_; }
    [[nodiscard]] u64 misses() const noexcept { return misses_; }
    [[nodiscard]] u64 evictions() const noexcept { return evictions_; }
    [[nodiscard]] u64 reloads() const noexcept { return reloads_; }
    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

    ResourceHandle load(std::string_view key, LoaderFn loader, u64 mtime_ns = 0u) {
        if (const auto it = key_to_slot_.find(key); it != key_to_slot_.end()) {
            Entry& entry = slots_[it->second];
            if (entry.occupied) {
                ++entry.ref_count;
                ++live_refs_;
                entry.last_access = ++access_clock_;
                ++hits_;
                return ResourceHandle{it->second + 1u, entry.generation};
            }
            key_to_slot_.erase(it);
        }

        ++misses_;
        if (!loader) {
            last_error_ = "resource loader is null";
            return ResourceHandle{};
        }

        T value{};
        usize bytes = 0u;
        std::string error;
        if (!loader(key, value, bytes, error)) {
            last_error_ = error.empty() ? "resource loader returned false" : std::move(error);
            return ResourceHandle{};
        }

        last_error_.clear();
        evict_for_budget(bytes);

        const u32 slot_idx = acquire_slot();
        Entry& entry = slots_[slot_idx];
        entry.key.assign(key.data(), key.size());
        entry.value = std::move(value);
        entry.bytes = bytes;
        entry.mtime_ns = mtime_ns;
        entry.last_access = ++access_clock_;
        entry.ref_count = 1u;
        entry.occupied = true;
        if (entry.generation == 0u) {
            entry.generation = 1u;
        }

        key_to_slot_[entry.key] = slot_idx;
        ++entry_count_;
        ++live_refs_;
        add_bytes_saturated(bytes);

        return ResourceHandle{slot_idx + 1u, entry.generation};
    }

    T* get(ResourceHandle h) noexcept {
        Entry* entry = resolve(h);
        if (entry == nullptr) {
            return nullptr;
        }
        entry->last_access = ++access_clock_;
        return &entry->value;
    }

    const T* get(ResourceHandle h) const noexcept {
        const Entry* entry = resolve_const(h);
        if (entry == nullptr) {
            return nullptr;
        }
        return &entry->value;
    }

    void add_ref(ResourceHandle h) noexcept {
        Entry* entry = resolve(h);
        if (entry == nullptr) {
            return;
        }
        ++entry->ref_count;
        ++live_refs_;
        entry->last_access = ++access_clock_;
    }

    void release(ResourceHandle h) noexcept {
        Entry* entry = resolve(h);
        if (entry == nullptr || entry->ref_count == 0u) {
            return;
        }
        --entry->ref_count;
        if (live_refs_ > 0u) {
            --live_refs_;
        }
        entry->last_access = ++access_clock_;
    }

    bool reload_if_modified(std::string_view key, u64 new_mtime_ns, LoaderFn loader) {
        const auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) {
            return false;
        }
        const u32 slot_idx = it->second;
        const u32 expected_gen = slots_[slot_idx].generation;
        if (!slots_[slot_idx].occupied || new_mtime_ns <= slots_[slot_idx].mtime_ns) {
            return false;
        }
        if (!loader) {
            last_error_ = "resource loader is null";
            return false;
        }

        T new_value{};
        usize new_bytes = 0u;
        std::string error;
        if (!loader(key, new_value, new_bytes, error)) {
            last_error_ = error.empty() ? "resource reload returned false" : std::move(error);
            return false;
        }

        if (slot_idx >= slots_.size()) {
            last_error_ = "resource slot invalidated during reload";
            return false;
        }
        Entry& entry = slots_[slot_idx];
        if (!entry.occupied || entry.generation != expected_gen) {
            last_error_ = "resource slot invalidated during reload";
            return false;
        }

        last_error_.clear();
        if (bytes_used_ >= entry.bytes) {
            bytes_used_ -= entry.bytes;
        } else {
            bytes_used_ = 0u;
        }
        add_bytes_saturated(new_bytes);

        entry.value = std::move(new_value);
        entry.bytes = new_bytes;
        entry.mtime_ns = new_mtime_ns;
        entry.last_access = ++access_clock_;
        ++reloads_;
        return true;
    }

    u32 evict_unused() {
        u32 evicted = 0u;
        for (u32 i = 0u; i < static_cast<u32>(slots_.size()); ++i) {
            if (slots_[i].occupied && slots_[i].ref_count == 0u) {
                evict_slot(i);
                ++evicted;
            }
        }
        return evicted;
    }

    [[nodiscard]] std::string stats_json() const {
        char buf[256];
        const int n = std::snprintf(
            buf,
            sizeof(buf),
            "{\"entries\":%llu,\"live_refs\":%llu,\"bytes_used\":%llu,"
            "\"hits\":%llu,\"misses\":%llu,\"evictions\":%llu,\"reloads\":%llu}",
            static_cast<unsigned long long>(entry_count_),
            static_cast<unsigned long long>(live_refs_),
            static_cast<unsigned long long>(bytes_used_),
            static_cast<unsigned long long>(hits_),
            static_cast<unsigned long long>(misses_),
            static_cast<unsigned long long>(evictions_),
            static_cast<unsigned long long>(reloads_));
        if (n <= 0) {
            return "{}";
        }
        return std::string(buf, static_cast<usize>(n));
    }

private:
    struct StringHash {
        using is_transparent = void;

        [[nodiscard]] usize operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
        [[nodiscard]] usize operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    struct Entry {
        std::string key;
        T value{};
        usize bytes = 0u;
        u64 mtime_ns = 0u;
        u64 last_access = 0u;
        u32 generation = 1u;
        u32 ref_count = 0u;
        bool occupied = false;
    };

    Entry* resolve(ResourceHandle h) noexcept {
        if (h.id == 0u) {
            return nullptr;
        }
        const usize idx = static_cast<usize>(h.id - 1u);
        if (idx >= slots_.size()) {
            return nullptr;
        }
        Entry& entry = slots_[idx];
        if (!entry.occupied || entry.generation != h.generation) {
            return nullptr;
        }
        return &entry;
    }

    const Entry* resolve_const(ResourceHandle h) const noexcept {
        if (h.id == 0u) {
            return nullptr;
        }
        const usize idx = static_cast<usize>(h.id - 1u);
        if (idx >= slots_.size()) {
            return nullptr;
        }
        const Entry& entry = slots_[idx];
        if (!entry.occupied || entry.generation != h.generation) {
            return nullptr;
        }
        return &entry;
    }

    u32 acquire_slot() {
        if (!free_slots_.empty()) {
            const u32 idx = free_slots_.back();
            free_slots_.pop_back();
            return idx;
        }
        const u32 idx = static_cast<u32>(slots_.size());
        slots_.emplace_back();
        return idx;
    }

    void evict_slot(u32 idx) {
        Entry& entry = slots_[idx];
        if (!entry.occupied) {
            return;
        }
        if (bytes_used_ >= entry.bytes) {
            bytes_used_ -= entry.bytes;
        } else {
            bytes_used_ = 0u;
        }
        if (entry_count_ > 0u) {
            --entry_count_;
        }
        key_to_slot_.erase(entry.key);
        entry.key.clear();
        entry.value = T{};
        entry.bytes = 0u;
        entry.mtime_ns = 0u;
        entry.last_access = 0u;
        entry.ref_count = 0u;
        entry.occupied = false;
        ++entry.generation;
        if (entry.generation == 0u) {
            entry.generation = 1u;
        }
        free_slots_.push_back(idx);
        ++evictions_;
    }

    bool evict_one_lru_unused() {
        u32 best_idx = 0u;
        u64 best_access = 0u;
        bool found = false;

        for (u32 i = 0u; i < static_cast<u32>(slots_.size()); ++i) {
            const Entry& entry = slots_[i];
            if (!entry.occupied || entry.ref_count != 0u) {
                continue;
            }
            if (!found || entry.last_access < best_access) {
                found = true;
                best_idx = i;
                best_access = entry.last_access;
            }
        }

        if (!found) {
            return false;
        }
        evict_slot(best_idx);
        return true;
    }

    void add_bytes_saturated(usize delta) noexcept {
        constexpr usize kMax = std::numeric_limits<usize>::max();
        if (delta > kMax - bytes_used_) {
            bytes_used_ = kMax;
        } else {
            bytes_used_ += delta;
        }
    }

    void evict_for_budget(usize incoming_bytes) {
        while ((entry_count_ >= max_entries_) ||
               (incoming_bytes > max_bytes_) ||
               (bytes_used_ > max_bytes_ - incoming_bytes)) {
            if (!evict_one_lru_unused()) {
                break;
            }
        }
    }

    usize max_bytes_ = kDefaultMaxBytes;
    usize max_entries_ = kDefaultMaxEntries;
    usize bytes_used_ = 0u;
    usize entry_count_ = 0u;
    u64 live_refs_ = 0u;
    u64 hits_ = 0u;
    u64 misses_ = 0u;
    u64 evictions_ = 0u;
    u64 reloads_ = 0u;
    u64 access_clock_ = 0u;

    std::vector<Entry> slots_;
    std::vector<u32> free_slots_;
    std::unordered_map<std::string, u32, StringHash, std::equal_to<>> key_to_slot_;
    std::string last_error_;
};

}  // namespace geai::res
