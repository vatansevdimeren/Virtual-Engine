#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

// ============================================================================
// Platform & Compiler Macros
// ============================================================================

#ifndef GEAI_CACHE_LINE
#define GEAI_CACHE_LINE 64
#endif

#define GEAI_ALIGN(n) alignas(n)
#define GEAI_ALIGN_CACHE alignas(GEAI_CACHE_LINE)

#if defined(_MSC_VER)
#define GEAI_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define GEAI_FORCE_INLINE inline __attribute__((always_inline))
#else
#define GEAI_FORCE_INLINE inline
#endif

#if defined(_WIN32) || defined(_WIN64)
#define GEAI_PLATFORM_WINDOWS 1
#else
#define GEAI_PLATFORM_WINDOWS 0
#endif

namespace geai {

// ============================================================================
// Fixed-Width Primitive Types
// ============================================================================

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

using f32 = float;
using f64 = double;

using usize = std::size_t;
using isize = std::ptrdiff_t;
using uptr = std::uintptr_t;
using byte = std::uint8_t;

inline constexpr usize kCacheLineSize = GEAI_CACHE_LINE;

// ============================================================================
// Alignment & Bit Utilities
// ============================================================================

constexpr bool is_power_of_two(usize value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

constexpr usize align_up(usize value, usize alignment) noexcept {
    return (value + (alignment - 1)) & ~(alignment - 1);
}

constexpr usize align_down(usize value, usize alignment) noexcept {
    return value & ~(alignment - 1);
}

inline bool is_aligned(const void* ptr, usize alignment) noexcept {
    return (reinterpret_cast<uptr>(ptr) & (alignment - 1)) == 0;
}

// floor(value) as i32, saturating at +/- 2^28 (NaN maps to 0). A plain float-to-int cast is
// undefined for out-of-range values and differs between CPUs; the limit also leaves headroom
// so callers can offset the result without integer overflow.
inline constexpr i32 kFloorSaturationLimit = 1 << 28;

inline i32 floor_to_i32_saturated(f32 value) noexcept {
    constexpr f32 kLimit = static_cast<f32>(kFloorSaturationLimit);
    if (std::isnan(value)) {
        return 0;
    }
    if (value <= -kLimit) {
        return -kFloorSaturationLimit;
    }
    if (value >= kLimit) {
        return kFloorSaturationLimit;
    }
    return static_cast<i32>(std::floor(value));
}

// ============================================================================
// Math Types (Deterministic 2D Primitives)
// ============================================================================

struct Vec2 {
    f32 x = 0.0f;
    f32 y = 0.0f;

    constexpr Vec2() noexcept = default;
    constexpr Vec2(f32 x_, f32 y_) noexcept : x(x_), y(y_) {}

    constexpr Vec2 operator+(Vec2 rhs) const noexcept { return {x + rhs.x, y + rhs.y}; }
    constexpr Vec2 operator-(Vec2 rhs) const noexcept { return {x - rhs.x, y - rhs.y}; }
    constexpr Vec2 operator-() const noexcept { return {-x, -y}; }
    constexpr Vec2 operator*(f32 s) const noexcept { return {x * s, y * s}; }
    constexpr Vec2 operator/(f32 s) const noexcept { return {x / s, y / s}; }

    constexpr Vec2& operator+=(Vec2 rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        return *this;
    }
    constexpr Vec2& operator-=(Vec2 rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        return *this;
    }
    constexpr Vec2& operator*=(f32 s) noexcept {
        x *= s;
        y *= s;
        return *this;
    }
    constexpr Vec2& operator/=(f32 s) noexcept {
        x /= s;
        y /= s;
        return *this;
    }

    constexpr bool operator==(Vec2 rhs) const noexcept { return x == rhs.x && y == rhs.y; }
    constexpr bool operator!=(Vec2 rhs) const noexcept { return !(*this == rhs); }

    constexpr f32 dot(Vec2 rhs) const noexcept { return x * rhs.x + y * rhs.y; }
    constexpr f32 length_sq() const noexcept { return x * x + y * y; }
    f32 length() const noexcept { return std::sqrt(length_sq()); }

    Vec2 normalized() const noexcept {
        const f32 len_sq = length_sq();
        if (len_sq <= 1e-12f) {
            return {0.0f, 0.0f};
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        return {x * inv_len, y * inv_len};
    }

    static constexpr Vec2 min(Vec2 a, Vec2 b) noexcept {
        return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y};
    }

    static constexpr Vec2 max(Vec2 a, Vec2 b) noexcept {
        return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y};
    }
};

constexpr Vec2 operator*(f32 s, Vec2 v) noexcept {
    return {v.x * s, v.y * s};
}

static_assert(std::is_trivially_copyable_v<Vec2>, "Vec2 must be trivially copyable");
static_assert(sizeof(Vec2) == 8, "Vec2 must be 8 bytes");

struct AABB {
    Vec2 min{};
    Vec2 max{};

    constexpr AABB() noexcept = default;
    constexpr AABB(Vec2 min_, Vec2 max_) noexcept : min(min_), max(max_) {}

    static constexpr AABB from_center_half_extents(Vec2 center, Vec2 half_extents) noexcept {
        return {
            {center.x - half_extents.x, center.y - half_extents.y},
            {center.x + half_extents.x, center.y + half_extents.y},
        };
    }

    constexpr Vec2 center() const noexcept {
        return {(min.x + max.x) * 0.5f, (min.y + max.y) * 0.5f};
    }

    constexpr Vec2 half_extents() const noexcept {
        return {(max.x - min.x) * 0.5f, (max.y - min.y) * 0.5f};
    }

    constexpr Vec2 size() const noexcept {
        return {max.x - min.x, max.y - min.y};
    }

    constexpr bool overlaps(const AABB& other) const noexcept {
        return (min.x <= other.max.x && max.x >= other.min.x) &&
               (min.y <= other.max.y && max.y >= other.min.y);
    }

    constexpr bool contains(Vec2 p) const noexcept {
        return p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y;
    }

    constexpr void expand(Vec2 p) noexcept {
        min = Vec2::min(min, p);
        max = Vec2::max(max, p);
    }
};

static_assert(std::is_trivially_copyable_v<AABB>, "AABB must be trivially copyable");
static_assert(sizeof(AABB) == 16, "AABB must be 16 bytes");

// ============================================================================
// Generational Entity ID (64-bit: 32-bit index | 24-bit generation | 8-bit flags)
// ============================================================================

struct EntityId {
    static constexpr u32 kIndexBits = 32;
    static constexpr u32 kGenerationBits = 24;
    static constexpr u32 kFlagsBits = 8;

    static constexpr u64 kIndexMask = 0x00000000FFFFFFFFULL;
    static constexpr u64 kGenerationMask = 0x0000000000FFFFFFULL;
    static constexpr u64 kFlagsMask = 0x00000000000000FFULL;

    static constexpr u32 kGenerationShift = 32;
    static constexpr u32 kFlagsShift = 56;

    static constexpr u32 kMaxGeneration = 0x00FFFFFFu;

    u64 raw = 0;

    constexpr EntityId() noexcept = default;
    constexpr explicit EntityId(u64 raw_) noexcept : raw(raw_) {}

    static constexpr EntityId invalid() noexcept { return EntityId{0}; }

    static constexpr EntityId make(u32 index, u32 generation, u8 flags = 0) noexcept {
        const u64 idx = static_cast<u64>(index) & kIndexMask;
        const u64 gen = (static_cast<u64>(generation) & kGenerationMask) << kGenerationShift;
        const u64 flg = (static_cast<u64>(flags) & kFlagsMask) << kFlagsShift;
        return EntityId{idx | gen | flg};
    }

    constexpr u32 index() const noexcept {
        return static_cast<u32>(raw & kIndexMask);
    }

    constexpr u32 generation() const noexcept {
        return static_cast<u32>((raw >> kGenerationShift) & kGenerationMask);
    }

    constexpr u8 flags() const noexcept {
        return static_cast<u8>((raw >> kFlagsShift) & kFlagsMask);
    }

    constexpr EntityId with_flags(u8 new_flags) const noexcept {
        return make(index(), generation(), new_flags);
    }

    constexpr bool is_valid() const noexcept {
        return raw != 0 && generation() != 0;
    }

    constexpr explicit operator bool() const noexcept { return is_valid(); }

    constexpr bool operator==(EntityId rhs) const noexcept { return raw == rhs.raw; }
    constexpr bool operator!=(EntityId rhs) const noexcept { return raw != rhs.raw; }
    constexpr bool operator<(EntityId rhs) const noexcept { return raw < rhs.raw; }
};

static_assert(std::is_trivially_copyable_v<EntityId>, "EntityId must be trivially copyable");
static_assert(sizeof(EntityId) == sizeof(u64), "EntityId must be 64 bits");

// ============================================================================
// Deterministic PCG32 PRNG (Trivially Copyable for Snapshot Support)
// ============================================================================

struct PCG32 {
    u64 state = 0x853c49e6748fea9bULL;
    u64 inc = 0xda3e39cb94b95bdbULL;

    constexpr PCG32() noexcept = default;
    constexpr explicit PCG32(u64 initstate, u64 initseq = 0xda3e39cb94b95bdbULL) noexcept {
        seed(initstate, initseq);
    }

    constexpr void seed(u64 initstate, u64 initseq = 0xda3e39cb94b95bdbULL) noexcept {
        state = 0U;
        inc = (initseq << 1U) | 1U;
        (void)next_u32();
        state += initstate;
        (void)next_u32();
    }

    constexpr u32 next_u32() noexcept {
        const u64 oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        const u32 xorshifted = static_cast<u32>(((oldstate >> 18U) ^ oldstate) >> 27U);
        const u32 rot = static_cast<u32>(oldstate >> 59U);
        return (xorshifted >> rot) | (xorshifted << ((0U - rot) & 31U));
    }

    constexpr u64 next_u64() noexcept {
        const u64 hi = static_cast<u64>(next_u32());
        const u64 lo = static_cast<u64>(next_u32());
        return (hi << 32U) | lo;
    }

    // Uniform float in [0.0f, 1.0f) using top 24 bits of precision.
    constexpr f32 next_f32() noexcept {
        return static_cast<f32>(next_u32() >> 8U) * (1.0f / 16777216.0f);
    }

    constexpr f32 range_f32(f32 min_val, f32 max_val) noexcept {
        return min_val + (max_val - min_val) * next_f32();
    }

    constexpr u32 bounded_u32(u32 bound) noexcept {
        if (bound == 0) {
            return 0;
        }
        const u32 threshold = (0U - bound) % bound;
        for (;;) {
            const u32 r = next_u32();
            if (r >= threshold) {
                return r % bound;
            }
        }
    }

    constexpr i32 range_i32(i32 min_val, i32 max_val) noexcept {
        if (max_val <= min_val) {
            return min_val;
        }
        const u32 span = static_cast<u32>(static_cast<i64>(max_val) - static_cast<i64>(min_val) + 1);
        // The full i32 range has 2^32 values, which wraps span to 0: every u32 is then in range.
        const u32 offset = (span == 0U) ? next_u32() : bounded_u32(span);
        return static_cast<i32>(static_cast<i64>(min_val) + static_cast<i64>(offset));
    }

    constexpr bool operator==(const PCG32& rhs) const noexcept {
        return state == rhs.state && inc == rhs.inc;
    }
    constexpr bool operator!=(const PCG32& rhs) const noexcept { return !(*this == rhs); }
};

static_assert(std::is_trivially_copyable_v<PCG32>, "PCG32 must be trivially copyable");
static_assert(sizeof(PCG32) == 16, "PCG32 must be 16 bytes");

// ============================================================================
// Deterministic 64-bit Hashing (FNV-1a & SplitMix64)
// ============================================================================

inline constexpr u64 kFnv1aOffsetBasis64 = 14695981039346656037ULL;
inline constexpr u64 kFnv1aPrime64 = 1099511628211ULL;

inline u64 fnv1a_64_update(u64 hash, const void* data, usize size) noexcept {
    const auto* bytes = static_cast<const byte*>(data);
    for (usize i = 0; i < size; ++i) {
        hash ^= static_cast<u64>(bytes[i]);
        hash *= kFnv1aPrime64;
    }
    return hash;
}

inline u64 fnv1a_64(const void* data, usize size, u64 seed = kFnv1aOffsetBasis64) noexcept {
    return fnv1a_64_update(seed, data, size);
}

template <typename T>
inline u64 fnv1a_64_value(u64 hash, const T& value) noexcept {
    static_assert(std::is_trivially_copyable_v<T>, "fnv1a_64_value requires trivially copyable T");
    return fnv1a_64_update(hash, &value, sizeof(T));
}

constexpr u64 splitmix64(u64 x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

constexpr u64 hash_combine64(u64 seed, u64 value) noexcept {
    return splitmix64(seed ^ (splitmix64(value) + 0x9e3779b97f4a7c15ULL + (seed << 6U) + (seed >> 2U)));
}

}  // namespace geai
