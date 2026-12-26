#include "test_support.hpp"

#include "geai/resource_cache.hpp"

#include <limits>
#include <string>
#include <string_view>

namespace {

struct MockAsset {
    std::string label;
    int version = 0;
};

using MockCache = geai::res::ResourceCache<MockAsset>;
using geai::res::ResourceHandle;

MockCache::LoaderFn make_loader(int version, geai::usize byte_size) {
    return [version, byte_size](std::string_view key,
                                MockAsset& out_value,
                                geai::usize& out_bytes,
                                std::string& /*out_error*/) -> bool {
        out_value.label = std::string(key);
        out_value.version = version;
        out_bytes = byte_size;
        return true;
    };
}

MockCache::LoaderFn make_failing_loader(std::string_view reason) {
    return [reason](std::string_view /*key*/,
                    MockAsset& /*out_value*/,
                    geai::usize& /*out_bytes*/,
                    std::string& out_error) -> bool {
        out_error = std::string(reason);
        return false;
    };
}

void test_load_hit_miss_and_errors() {
    MockCache cache(4096u, 16u);

    const ResourceHandle empty{};
    CHECK(!empty);
    CHECK(cache.get(empty) == nullptr);

    // Null loader fails cleanly without mutating cache.
    const ResourceHandle bad_null = cache.load("tex/null.png", nullptr, 10u);
    CHECK(!bad_null);
    CHECK(cache.misses() == 1u);
    CHECK(cache.entry_count() == 0u);
    CHECK(!cache.last_error().empty());

    // Failing loader reports error and does not insert entry.
    const ResourceHandle bad_fail = cache.load("tex/bad.png", make_failing_loader("corrupt"), 10u);
    CHECK(!bad_fail);
    CHECK(cache.misses() == 2u);
    CHECK(cache.entry_count() == 0u);
    CHECK(cache.last_error() == "corrupt");

    // First valid load is a miss and creates an entry with refcount 1.
    int calls = 0;
    auto counting_loader = [&calls](std::string_view key,
                                    MockAsset& out_value,
                                    geai::usize& out_bytes,
                                    std::string& /*out_error*/) -> bool {
        ++calls;
        out_value = MockAsset{std::string(key), 1};
        out_bytes = 256u;
        return true;
    };

    const ResourceHandle h1 = cache.load("tex/hero.png", counting_loader, 100u);
    CHECK(static_cast<bool>(h1));
    CHECK(calls == 1);
    CHECK(cache.misses() == 3u);
    CHECK(cache.hits() == 0u);
    CHECK(cache.entry_count() == 1u);
    CHECK(cache.live_refs() == 1u);
    CHECK(cache.bytes_used() == 256u);

    // Second load of the same key is a hit and increments refcount.
    const ResourceHandle h2 = cache.load("tex/hero.png", counting_loader, 100u);
    CHECK(h1 == h2);
    CHECK(calls == 1);
    CHECK(cache.hits() == 1u);
    CHECK(cache.live_refs() == 2u);

    // Const get returns the same pointer value.
    const MockCache& const_cache = cache;
    const MockAsset* cptr = const_cache.get(h1);
    CHECK(cptr != nullptr);
    if (cptr != nullptr) {
        CHECK(cptr->label == "tex/hero.png");
        CHECK(cptr->version == 1);
    }

    cache.add_ref(h1);
    CHECK(cache.live_refs() == 3u);
    cache.release(h1);
    cache.release(h2);
    cache.release(h1);
    CHECK(cache.live_refs() == 0u);
    // Extra release must not underflow.
    cache.release(h1);
    CHECK(cache.live_refs() == 0u);
}

void test_generation_invalidation_on_eviction() {
    MockCache cache(4096u, 8u);

    const ResourceHandle stale = cache.load("mesh/old.obj", make_loader(1, 128u), 10u);
    CHECK(static_cast<bool>(stale));
    CHECK(cache.get(stale) != nullptr);

    // Live entry cannot be evicted.
    CHECK(cache.evict_unused() == 0u);
    CHECK(cache.get(stale) != nullptr);

    // Release and evict.
    cache.release(stale);
    CHECK(cache.evict_unused() == 1u);
    CHECK(cache.entry_count() == 0u);
    CHECK(cache.bytes_used() == 0u);
    CHECK(cache.evictions() == 1u);
    CHECK(cache.get(stale) == nullptr);

    // Re-loading reuses slot with bumped generation; stale handle stays invalid.
    const ResourceHandle fresh = cache.load("mesh/new.obj", make_loader(2, 64u), 20u);
    CHECK(static_cast<bool>(fresh));
    CHECK(fresh.id == stale.id);
    CHECK(fresh.generation != stale.generation);
    CHECK(cache.get(stale) == nullptr);
    CHECK(cache.get(fresh) != nullptr);
    CHECK(cache.get(fresh)->label == "mesh/new.obj");
}

void test_lru_budget_eviction_protects_live_refs() {
    // Byte budget holds at most 300 bytes.
    MockCache cache(300u, 16u);

    const ResourceHandle h_live = cache.load("a", make_loader(1, 100u), 1u);
    const ResourceHandle h_b = cache.load("b", make_loader(1, 100u), 2u);
    const ResourceHandle h_c = cache.load("c", make_loader(1, 100u), 3u);

    // Keep "a" live, release "b" and "c".
    cache.release(h_b);
    cache.release(h_c);

    // Touch "b" so "c" becomes the LRU unreferenced entry.
    CHECK(cache.get(h_b) != nullptr);

    // Loading "d" (100 bytes) requires freeing 100 bytes -> must evict "c", keeping "a" (live) and "b" (MRU).
    const ResourceHandle h_d = cache.load("d", make_loader(1, 100u), 4u);
    CHECK(static_cast<bool>(h_d));
    CHECK(cache.get(h_live) != nullptr);
    CHECK(cache.get(h_b) != nullptr);
    CHECK(cache.get(h_c) == nullptr);
    CHECK(cache.get(h_d) != nullptr);
    CHECK(cache.evictions() == 1u);
    CHECK(cache.bytes_used() == 300u);

    // Loading "e" (200 bytes) evicts "b" (100 bytes) and cannot evict "a" or "d" (both live).
    const ResourceHandle h_e = cache.load("e", make_loader(1, 200u), 5u);
    CHECK(static_cast<bool>(h_e));
    CHECK(cache.get(h_live) != nullptr);
    CHECK(cache.get(h_d) != nullptr);
    CHECK(cache.get(h_b) == nullptr);
    CHECK(cache.get(h_e) != nullptr);
    CHECK(cache.evictions() == 2u);
}

void test_lru_entry_cap_eviction() {
    MockCache cache(1024u * 1024u, 2u);

    const ResourceHandle h1 = cache.load("one", make_loader(1, 16u), 1u);
    const ResourceHandle h2 = cache.load("two", make_loader(1, 16u), 2u);
    cache.release(h1);
    cache.release(h2);

    // Touch "one" so "two" is LRU.
    CHECK(cache.get(h1) != nullptr);

    const ResourceHandle h3 = cache.load("three", make_loader(1, 16u), 3u);
    CHECK(static_cast<bool>(h3));
    CHECK(cache.get(h1) != nullptr);
    CHECK(cache.get(h2) == nullptr);
    CHECK(cache.get(h3) != nullptr);
    CHECK(cache.entry_count() == 2u);
    CHECK(cache.evictions() == 1u);
}

void test_hot_reload_keeps_handles_valid() {
    MockCache cache(4096u, 8u);

    const ResourceHandle h = cache.load("shader/bloom.hlsl", make_loader(1, 100u), 500u);
    CHECK(static_cast<bool>(h));
    CHECK(cache.bytes_used() == 100u);

    // Missing key returns false.
    CHECK(!cache.reload_if_modified("shader/missing.hlsl", 999u, make_loader(2, 100u)));

    // Equal or older mtime is ignored.
    CHECK(!cache.reload_if_modified("shader/bloom.hlsl", 500u, make_loader(2, 200u)));
    CHECK(!cache.reload_if_modified("shader/bloom.hlsl", 400u, make_loader(2, 200u)));
    CHECK(cache.reloads() == 0u);
    CHECK(cache.get(h)->version == 1);

    // Failed reload preserves existing value and mtime.
    CHECK(!cache.reload_if_modified("shader/bloom.hlsl", 600u, make_failing_loader("compile error")));
    CHECK(cache.last_error() == "compile error");
    CHECK(cache.reloads() == 0u);
    CHECK(cache.bytes_used() == 100u);
    CHECK(cache.get(h)->version == 1);

    // Successful reload swaps in-place, updates byte count, and keeps handle valid.
    CHECK(cache.reload_if_modified("shader/bloom.hlsl", 600u, make_loader(2, 250u)));
    CHECK(cache.reloads() == 1u);
    CHECK(cache.bytes_used() == 250u);
    MockAsset* ptr = cache.get(h);
    CHECK(ptr != nullptr);
    if (ptr != nullptr) {
        CHECK(ptr->label == "shader/bloom.hlsl");
        CHECK(ptr->version == 2);
    }
    CHECK(cache.live_refs() == 1u);
}

void test_stats_json() {
    MockCache cache(4096u, 8u);

    const ResourceHandle h1 = cache.load("k1", make_loader(1, 100u), 1u);
    const ResourceHandle h1_dup = cache.load("k1", make_loader(1, 100u), 1u);
    CHECK(h1 == h1_dup);
    const ResourceHandle h2 = cache.load("k2", make_loader(1, 50u), 2u);
    cache.release(h2);
    CHECK(cache.evict_unused() == 1u);
    CHECK(cache.reload_if_modified("k1", 5u, make_loader(2, 120u)));

    const std::string json = cache.stats_json();
    CHECK(json == "{\"entries\":1,\"live_refs\":2,\"bytes_used\":120,"
                  "\"hits\":1,\"misses\":2,\"evictions\":1,\"reloads\":1}");
}

void test_reentrant_reload_and_budget_overflow() {
    // 1. Reentrant reload that forces slots_ vector reallocation must not dangle.
    {
        MockCache cache(1024u * 1024u, 256u);
        const ResourceHandle h = cache.load("shader/main.hlsl", make_loader(1, 100u), 10u);
        CHECK(static_cast<bool>(h));

        auto reentrant_loader = [&cache](std::string_view key,
                                         MockAsset& out_value,
                                         geai::usize& out_bytes,
                                         std::string& /*out_error*/) -> bool {
            // Load many sibling resources to trigger slots_ reallocation.
            for (int i = 0; i < 64; ++i) {
                const std::string dep = "dep/" + std::to_string(i);
                (void)cache.load(dep, make_loader(1, 16u), 1u);
            }
            out_value = MockAsset{std::string(key), 99};
            out_bytes = 250u;
            return true;
        };

        CHECK(cache.reload_if_modified("shader/main.hlsl", 20u, reentrant_loader));
        const MockAsset* ptr = cache.get(h);
        CHECK(ptr != nullptr);
        if (ptr != nullptr) {
            CHECK(ptr->version == 99);
        }
        CHECK(cache.reloads() == 1u);
    }

    // 2. Reentrant reload where the target slot is evicted during loader must fail cleanly.
    {
        MockCache cache(1024u * 1024u, 64u);
        const ResourceHandle h = cache.load("shader/ephemeral.hlsl", make_loader(1, 100u), 10u);
        CHECK(static_cast<bool>(h));
        cache.release(h);

        auto evicting_loader = [&cache](std::string_view key,
                                        MockAsset& out_value,
                                        geai::usize& out_bytes,
                                        std::string& /*out_error*/) -> bool {
            (void)cache.evict_unused();
            out_value = MockAsset{std::string(key), 2};
            out_bytes = 128u;
            return true;
        };

        CHECK(!cache.reload_if_modified("shader/ephemeral.hlsl", 20u, evicting_loader));
        CHECK(cache.reloads() == 0u);
    }

    // 3. Huge incoming_bytes must not overflow bytes_used_ + incoming_bytes in evict_for_budget
    //    and bytes_used_ addition must saturate cleanly at numeric_limits<usize>::max().
    {
        constexpr geai::usize kMaxUsize = std::numeric_limits<geai::usize>::max();
        MockCache cache(1000u, 16u);
        const ResourceHandle h_unused = cache.load("unused", make_loader(1, 200u), 1u);
        cache.release(h_unused);

        const ResourceHandle h_huge = cache.load("huge", make_loader(1, kMaxUsize - 50u), 2u);
        CHECK(static_cast<bool>(h_huge));
        // Unused entry must have been evicted because incoming_bytes > max_bytes_.
        CHECK(cache.get(h_unused) == nullptr);
        CHECK(cache.evictions() == 1u);
        CHECK(cache.bytes_used() == kMaxUsize - 50u);

        // Another load saturates bytes_used_ instead of wrapping around to a small number.
        const ResourceHandle h_extra = cache.load("extra", make_loader(1, 1000u), 3u);
        CHECK(static_cast<bool>(h_extra));
        CHECK(cache.bytes_used() == kMaxUsize);
    }
}

}  // namespace

int main() {
    test_load_hit_miss_and_errors();
    test_generation_invalidation_on_eviction();
    test_lru_budget_eviction_protects_live_refs();
    test_lru_entry_cap_eviction();
    test_hot_reload_keeps_handles_valid();
    test_stats_json();
    test_reentrant_reload_and_budget_overflow();
    return ::test::finish("test_resource_cache");
}
