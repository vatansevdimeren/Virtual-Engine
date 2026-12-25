#pragma once

#include "geai/types.hpp"

#include <type_traits>

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // structure was padded due to alignment specifier
#endif

namespace geai::particles {

// ============================================================================
// Particle Emitter Descriptor
// ============================================================================

struct EmitterDesc {
    f32 px = 0.0f, py = 0.0f, pz = 0.0f;
    f32 vx_min = 0.0f, vy_min = 0.0f, vz_min = 0.0f;
    f32 vx_max = 0.0f, vy_max = 0.0f, vz_max = 0.0f;
    f32 ax = 0.0f, ay = 0.0f, az = 0.0f;
    f32 life_min = 0.5f, life_max = 1.0f;
    f32 size_start = 0.25f, size_end = 0.0f;
    f32 r0 = 1.0f, g0 = 1.0f, b0 = 1.0f, a0 = 1.0f;
    f32 r1 = 1.0f, g1 = 1.0f, b1 = 1.0f, a1 = 0.0f;
    u32 count = 1u;
    u32 texture_id = 0u;
    u8 additive = 0u;
};

static_assert(std::is_trivially_copyable_v<EmitterDesc>, "EmitterDesc must be trivially copyable");

// ============================================================================
// Static SoA Particle Pool (64-byte aligned, trivially copyable, zero heap)
// Safe to embed directly inside ABI v4 DLL persistent_state arenas.
// ============================================================================

template <u32 MaxParticles>
class StaticParticlePool {
    static_assert(MaxParticles > 0u, "MaxParticles must be greater than zero");

public:
    static constexpr u32 kMaxParticles = MaxParticles;

    // 64-byte aligned Structure-of-Arrays for cache-friendly & SIMD-friendly stepping/rendering.
    GEAI_ALIGN_CACHE f32 px[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 py[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 pz[MaxParticles]{};

    GEAI_ALIGN_CACHE f32 vx[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 vy[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 vz[MaxParticles]{};

    GEAI_ALIGN_CACHE f32 ax[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 ay[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 az[MaxParticles]{};

    GEAI_ALIGN_CACHE f32 age[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 max_life[MaxParticles]{};

    GEAI_ALIGN_CACHE f32 size_start[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 size_end[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 size[MaxParticles]{};

    GEAI_ALIGN_CACHE f32 r0[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 g0[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 b0[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 a0[MaxParticles]{};

    GEAI_ALIGN_CACHE f32 r1[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 g1[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 b1[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 a1[MaxParticles]{};

    GEAI_ALIGN_CACHE f32 r[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 g[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 b[MaxParticles]{};
    GEAI_ALIGN_CACHE f32 a[MaxParticles]{};

    GEAI_ALIGN_CACHE u32 texture_id[MaxParticles]{};
    GEAI_ALIGN_CACHE u8 additive[MaxParticles]{};

    void clear() noexcept { active_count_ = 0u; }

    u32 emit(const EmitterDesc& desc, PCG32& rng) noexcept {
        u32 emitted = 0u;
        const f32 lo_life = desc.life_min > 1e-4f ? desc.life_min : 1e-4f;
        const f32 hi_life = desc.life_max >= lo_life ? desc.life_max : lo_life;

        while (emitted < desc.count && active_count_ < MaxParticles) {
            const u32 i = active_count_++;
            px[i] = desc.px;
            py[i] = desc.py;
            pz[i] = desc.pz;

            vx[i] = rng.range_f32(desc.vx_min, desc.vx_max);
            vy[i] = rng.range_f32(desc.vy_min, desc.vy_max);
            vz[i] = rng.range_f32(desc.vz_min, desc.vz_max);

            ax[i] = desc.ax;
            ay[i] = desc.ay;
            az[i] = desc.az;

            age[i] = 0.0f;
            max_life[i] = rng.range_f32(lo_life, hi_life);

            size_start[i] = desc.size_start;
            size_end[i] = desc.size_end;
            size[i] = desc.size_start;

            r0[i] = desc.r0;
            g0[i] = desc.g0;
            b0[i] = desc.b0;
            a0[i] = desc.a0;

            r1[i] = desc.r1;
            g1[i] = desc.g1;
            b1[i] = desc.b1;
            a1[i] = desc.a1;

            r[i] = desc.r0;
            g[i] = desc.g0;
            b[i] = desc.b0;
            a[i] = desc.a0;

            texture_id[i] = desc.texture_id;
            additive[i] = desc.additive;

            ++emitted;
        }
        return emitted;
    }

    void step(f32 dt, f32 drag = 0.0f) noexcept {
        if (dt <= 0.0f || active_count_ == 0u) {
            return;
        }
        f32 damp = 1.0f - drag * dt;
        if (damp < 0.0f) {
            damp = 0.0f;
        } else if (damp > 1.0f) {
            damp = 1.0f;
        }

        u32 i = 0u;
        while (i < active_count_) {
            const f32 next_age = age[i] + dt;
            if (next_age >= max_life[i]) {
                const u32 last = --active_count_;
                if (i != last) {
                    copy_slot(i, last);
                }
                continue;
            }

            age[i] = next_age;

            vx[i] = (vx[i] + ax[i] * dt) * damp;
            vy[i] = (vy[i] + ay[i] * dt) * damp;
            vz[i] = (vz[i] + az[i] * dt) * damp;

            px[i] += vx[i] * dt;
            py[i] += vy[i] * dt;
            pz[i] += vz[i] * dt;

            f32 t = next_age / max_life[i];
            if (t < 0.0f) {
                t = 0.0f;
            } else if (t > 1.0f) {
                t = 1.0f;
            }

            size[i] = size_start[i] + (size_end[i] - size_start[i]) * t;
            r[i] = r0[i] + (r1[i] - r0[i]) * t;
            g[i] = g0[i] + (g1[i] - g0[i]) * t;
            b[i] = b0[i] + (b1[i] - b0[i]) * t;
            a[i] = a0[i] + (a1[i] - a0[i]) * t;

            ++i;
        }
    }

    u32 count() const noexcept { return active_count_; }

    static constexpr u32 capacity() noexcept { return MaxParticles; }

    u64 state_hash() const noexcept {
        u64 h = kFnv1aOffsetBasis64;
        h = fnv1a_64_value(h, active_count_);
        for (u32 i = 0u; i < active_count_; ++i) {
            h = hash_f32(h, px[i]);
            h = hash_f32(h, py[i]);
            h = hash_f32(h, pz[i]);
            h = hash_f32(h, vx[i]);
            h = hash_f32(h, vy[i]);
            h = hash_f32(h, vz[i]);
            h = hash_f32(h, ax[i]);
            h = hash_f32(h, ay[i]);
            h = hash_f32(h, az[i]);
            h = hash_f32(h, age[i]);
            h = hash_f32(h, max_life[i]);
            h = hash_f32(h, size[i]);
            h = hash_f32(h, r[i]);
            h = hash_f32(h, g[i]);
            h = hash_f32(h, b[i]);
            h = hash_f32(h, a[i]);
            h = fnv1a_64_value(h, texture_id[i]);
            h = fnv1a_64_value(h, additive[i]);
        }
        return h;
    }

private:
    static u64 hash_f32(u64 h, f32 v) noexcept {
        const f32 canon = (v == 0.0f) ? 0.0f : v;
        return fnv1a_64_value(h, canon);
    }

    void copy_slot(u32 dst, u32 src) noexcept {
        px[dst] = px[src];
        py[dst] = py[src];
        pz[dst] = pz[src];
        vx[dst] = vx[src];
        vy[dst] = vy[src];
        vz[dst] = vz[src];
        ax[dst] = ax[src];
        ay[dst] = ay[src];
        az[dst] = az[src];
        age[dst] = age[src];
        max_life[dst] = max_life[src];
        size_start[dst] = size_start[src];
        size_end[dst] = size_end[src];
        size[dst] = size[src];
        r0[dst] = r0[src];
        g0[dst] = g0[src];
        b0[dst] = b0[src];
        a0[dst] = a0[src];
        r1[dst] = r1[src];
        g1[dst] = g1[src];
        b1[dst] = b1[src];
        a1[dst] = a1[src];
        r[dst] = r[src];
        g[dst] = g[src];
        b[dst] = b[src];
        a[dst] = a[src];
        texture_id[dst] = texture_id[src];
        additive[dst] = additive[src];
    }

    u32 active_count_ = 0u;
};

static_assert(std::is_trivially_copyable_v<StaticParticlePool<64>>,
              "StaticParticlePool must be trivially copyable for DLL persistent_state");

}  // namespace geai::particles

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
