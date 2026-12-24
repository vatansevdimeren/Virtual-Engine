#include "geai/memory.hpp"

#if GEAI_PLATFORM_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace geai::platform {

usize page_size() noexcept {
    static const usize cached_page_size = []() noexcept -> usize {
#if GEAI_PLATFORM_WINDOWS
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return info.dwPageSize > 0 ? static_cast<usize>(info.dwPageSize) : 4096ULL;
#else
        const long sz = sysconf(_SC_PAGESIZE);
        return sz > 0 ? static_cast<usize>(sz) : 4096ULL;
#endif
    }();
    return cached_page_size;
}

void* virtual_reserve(usize size) noexcept {
    if (size == 0) {
        return nullptr;
    }
    const usize aligned_size = align_up(size, page_size());
#if GEAI_PLATFORM_WINDOWS
    return VirtualAlloc(nullptr, aligned_size, MEM_RESERVE, PAGE_NOACCESS);
#else
    void* ptr = mmap(nullptr, aligned_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (ptr == MAP_FAILED) ? nullptr : ptr;
#endif
}

bool virtual_commit(void* ptr, usize size) noexcept {
    if (ptr == nullptr || size == 0) {
        return false;
    }
#if GEAI_PLATFORM_WINDOWS
    return VirtualAlloc(ptr, size, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
    return mprotect(ptr, size, PROT_READ | PROT_WRITE) == 0;
#endif
}

bool virtual_decommit(void* ptr, usize size) noexcept {
    if (ptr == nullptr || size == 0) {
        return false;
    }
#if GEAI_PLATFORM_WINDOWS
    return VirtualFree(ptr, size, MEM_DECOMMIT) != 0;
#else
    // If the pages cannot be dropped (e.g. mlock'ed), leave them accessible: callers treat false
    // as "nothing changed".
    if (madvise(ptr, size, MADV_DONTNEED) != 0) {
        return false;
    }
    return mprotect(ptr, size, PROT_NONE) == 0;
#endif
}

bool virtual_release(void* ptr, usize size) noexcept {
    if (ptr == nullptr) {
        return false;
    }
#if GEAI_PLATFORM_WINDOWS
    (void)size;
    return VirtualFree(ptr, 0, MEM_RELEASE) != 0;
#else
    if (size == 0) {
        return false;
    }
    const usize aligned_size = align_up(size, page_size());
    return munmap(ptr, aligned_size) == 0;
#endif
}

}  // namespace geai::platform
