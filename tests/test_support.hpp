#pragma once

#include "heap_check.hpp"

#include "geai/memory.hpp"

#include <cstdio>

// Shared by the tests: counts failed checks and verifies that all engine memory was returned.
namespace test {

inline int g_failures = 0;

inline void check(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
        ++g_failures;
    }
}

inline int finish(const char* name) {
    const geai::usize left = geai::memory::MemoryTracker::instance().current_bytes();
    if (left != 0u) {
        std::fprintf(stderr, "[FAIL] %llu bytes of engine memory leaked\n", static_cast<unsigned long long>(left));
        ++g_failures;
    }
    if (g_failures == 0) {
        std::printf("[OK] %s\n", name);
        return 0;
    }
    std::printf("[FAILED] %s: %d checks\n", name, g_failures);
    return 1;
}

}  // namespace test

#define CHECK(expr) ::test::check((expr), #expr, __FILE__, __LINE__)
