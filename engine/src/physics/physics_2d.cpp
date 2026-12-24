#include "geai/physics.hpp"

#include <cmath>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace geai::physics {

namespace {

struct CandidatePair {
    EntityId id_a;
    EntityId id_b;
    u32 dense_a;
    u32 dense_b;
};

GEAI_FORCE_INLINE bool pair_less(const CandidatePair& a, const CandidatePair& b) noexcept {
    if (a.id_a.raw != b.id_a.raw) {
        return a.id_a.raw < b.id_a.raw;
    }
    return a.id_b.raw < b.id_b.raw;
}

GEAI_FORCE_INLINE bool pair_equal(const CandidatePair& a, const CandidatePair& b) noexcept {
    return a.id_a.raw == b.id_a.raw && a.id_b.raw == b.id_b.raw;
}

// Deterministic, zero-heap-allocation iterative in-place heapsort.
void sort_candidate_pairs(CandidatePair* data, u32 count) noexcept {
    if (count < 2u) {
        return;
    }

    auto sift_down = [data](u32 root, u32 end) noexcept {
        for (;;) {
            const u32 left = root * 2u + 1u;
            if (left >= end) {
                break;
            }
            u32 largest = root;
            if (pair_less(data[largest], data[left])) {
                largest = left;
            }
            const u32 right = left + 1u;
            if (right < end && pair_less(data[largest], data[right])) {
                largest = right;
            }
            if (largest == root) {
                break;
            }
            const CandidatePair tmp = data[root];
            data[root] = data[largest];
            data[largest] = tmp;
            root = largest;
        }
    };

    for (u32 i = count / 2u; i > 0u; --i) {
        sift_down(i - 1u, count);
    }

    for (u32 end = count; end > 1u; --end) {
        const CandidatePair tmp = data[0];
        data[0] = data[end - 1u];
        data[end - 1u] = tmp;
        sift_down(0u, end - 1u);
    }
}

u32 deduplicate_candidate_pairs(CandidatePair* data, u32 count) noexcept {
    if (count < 2u) {
        return count;
    }
    u32 write = 1u;
    for (u32 read = 1u; read < count; ++read) {
        if (!pair_equal(data[read], data[write - 1u])) {
            data[write++] = data[read];
        }
    }
    return write;
}

GEAI_FORCE_INLINE u32 next_power_of_two_u32(u32 v) noexcept {
    if (v <= 1u) {
        return 1u;
    }
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

constexpr u32 kMaxBucketCount = 1u << 24u;

u32 effective_bucket_count(const PhysicsConfig& config) noexcept {
    const u32 wanted = config.grid_bucket_count > 16u ? config.grid_bucket_count : 16u;
    return next_power_of_two_u32(wanted < kMaxBucketCount ? wanted : kMaxBucketCount);
}

struct CellRange {
    i32 min_cx;
    i32 max_cx;
    i32 min_cy;
    i32 max_cy;

    // True if the body covers more than max_cells cells and belongs on the large-body list.
    bool is_large(u32 max_cells) const noexcept {
        const i64 span_x = static_cast<i64>(max_cx) - static_cast<i64>(min_cx) + 1;
        const i64 span_y = static_cast<i64>(max_cy) - static_cast<i64>(min_cy) + 1;
        const i64 limit = static_cast<i64>(max_cells);
        return span_x <= 0 || span_y <= 0 || span_x > limit || span_y > limit ||
               (span_x * span_y) > limit;
    }
};

GEAI_FORCE_INLINE CellRange cell_range(f32 x, f32 y, f32 hw, f32 hh, f32 inv_cell_size) noexcept {
    return {
        floor_to_i32_saturated((x - hw) * inv_cell_size),
        floor_to_i32_saturated((x + hw) * inv_cell_size),
        floor_to_i32_saturated((y - hh) * inv_cell_size),
        floor_to_i32_saturated((y + hh) * inv_cell_size),
    };
}

GEAI_FORCE_INLINE u32 hash_grid_cell(i32 cx, i32 cy) noexcept {
    // Deterministic 2D integer spatial hash (large coprime multipliers + avalanche).
    const u32 ux = static_cast<u32>(cx) * 73856093u;
    const u32 uy = static_cast<u32>(cy) * 19349663u;
    u32 h = ux ^ uy;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

GEAI_FORCE_INLINE bool aabb_overlaps_soa(const f32* pos_x,
                                         const f32* pos_y,
                                         const f32* half_w,
                                         const f32* half_h,
                                         u32 a,
                                         u32 b) noexcept {
    const f32 dx = std::fabs(pos_x[b] - pos_x[a]);
    const f32 dy = std::fabs(pos_y[b] - pos_y[a]);
    return (dx < (half_w[a] + half_w[b])) && (dy < (half_h[a] + half_h[b]));
}

GEAI_FORCE_INLINE f32 effective_inv_mass(f32 inv_mass, u8 is_static) noexcept {
    const bool usable = is_static == 0u && inv_mass > 0.0f && std::isfinite(inv_mass);
    return usable ? inv_mass : 0.0f;
}

// Extra solver passes need one CollisionEvent per pair to accumulate results in.
GEAI_FORCE_INLINE usize scratch_bytes_per_pair(const PhysicsConfig& config) noexcept {
    return sizeof(CandidatePair) + (config.solver_iterations > 1u ? sizeof(CollisionEvent) : 0u);
}

GEAI_FORCE_INLINE bool tag_matches(u32 entity_tag, u32 tag_mask) noexcept {
    if (tag_mask == 0xFFFFFFFFu) {
        return true;
    }
    if (entity_tag >= 32u) {
        return false;
    }
    return (tag_mask & (1u << entity_tag)) != 0u;
}

GEAI_FORCE_INLINE void try_push_candidate_pair(CandidatePair* pairs,
                                               u32& pair_count,
                                               u32 pair_capacity,
                                               u32& dropped_pairs,
                                               const EntityId* dense_entities,
                                               u32 u,
                                               u32 v) noexcept {
    if (pair_count >= pair_capacity) {
        ++dropped_pairs;
        return;
    }
    const EntityId id_u = dense_entities[u];
    const EntityId id_v = dense_entities[v];
    if (id_u < id_v) {
        pairs[pair_count++] = CandidatePair{id_u, id_v, u, v};
    } else {
        pairs[pair_count++] = CandidatePair{id_v, id_u, v, u};
    }
}

}  // namespace

bool is_avx2_compiled() noexcept {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
}

void integrate_positions(ecs::World& world, f32 dt, bool allow_simd) noexcept {
    if (!world.is_initialized() || dt == 0.0f || !std::isfinite(dt)) {
        return;
    }

    const u32 count = world.entity_count();
    if (count == 0u) {
        return;
    }

    auto& transforms = world.transforms();
    const auto& velocities = world.velocities();
    const auto& colliders = world.colliders();

    f32* pos_x = transforms.pos_x;
    f32* pos_y = transforms.pos_y;
    const f32* vel_x = velocities.vel_x;
    const f32* vel_y = velocities.vel_y;
    const u8* is_static = colliders.is_static;

    u32 i = 0u;

#if defined(__AVX2__)
    if (allow_simd && is_aligned(pos_x, 32u) && is_aligned(pos_y, 32u) &&
        is_aligned(vel_x, 32u) && is_aligned(vel_y, 32u)) {
        const __m256 vdt = _mm256_set1_ps(dt);
        const __m256i vzero = _mm256_setzero_si256();

        for (; i + 8u <= count; i += 8u) {
            const __m128i stat8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(is_static + i));
            const __m256i stat32 = _mm256_cvtepu8_epi32(stat8);
            const __m256 dyn_mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(stat32, vzero));

            const __m256 px = _mm256_load_ps(pos_x + i);
            const __m256 vx = _mm256_load_ps(vel_x + i);
            const __m256 new_px = _mm256_add_ps(px, _mm256_mul_ps(vx, vdt));
            _mm256_store_ps(pos_x + i, _mm256_blendv_ps(px, new_px, dyn_mask));

            const __m256 py = _mm256_load_ps(pos_y + i);
            const __m256 vy = _mm256_load_ps(vel_y + i);
            const __m256 new_py = _mm256_add_ps(py, _mm256_mul_ps(vy, vdt));
            _mm256_store_ps(pos_y + i, _mm256_blendv_ps(py, new_py, dyn_mask));
        }
    }
#else
    (void)allow_simd;
#endif

    for (; i < count; ++i) {
        if (is_static[i] == 0u) {
            pos_x[i] += vel_x[i] * dt;
            pos_y[i] += vel_y[i] * dt;
        }
    }
}

usize recommended_scratch_bytes(u32 max_entities, const PhysicsConfig& config) noexcept {
    constexpr usize kAverageCellsPerEntity = 8u;
    const usize n = static_cast<usize>(max_entities);
    const usize buckets = static_cast<usize>(effective_bucket_count(config));
    const usize alignment_slack = 12u * kCacheLineSize;
    return sizeof(u32) * (3u * buckets + 1u) +                   // bucket counts, offsets, cursors
           sizeof(u32) * n * (4u + kAverageCellsPerEntity) +     // lists of bodies, lowest cells, grid entries
           scratch_bytes_per_pair(config) * static_cast<usize>(config.max_candidate_pairs) +
           alignment_slack;
}

PhysicsStepStats step_physics(ecs::World& world,
                              memory::FrameStackAllocator& frame_alloc,
                              f32 dt,
                              CollisionEventBuffer& out_events,
                              const PhysicsConfig& config) noexcept {
    PhysicsStepStats stats{};
    out_events.clear();

    if (!world.is_initialized() || !frame_alloc.is_initialized() || !std::isfinite(dt)) {
        return stats;
    }

    const u32 count = world.entity_count();
    if (count == 0u) {
        return stats;
    }

    const usize mark_before = frame_alloc.used_bytes();
    memory::ScopedFrameMark frame_guard(frame_alloc);

    // 1. SIMD-friendly position integration
    stats.simd_avx2_used = is_avx2_compiled() && config.enable_simd;
    integrate_positions(world, dt, config.enable_simd);

    auto& transforms = world.transforms();
    auto& velocities = world.velocities();
    const auto& colliders = world.colliders();
    const EntityId* dense_entities = world.dense_entities();

    f32* pos_x = transforms.pos_x;
    f32* pos_y = transforms.pos_y;
    f32* vel_x = velocities.vel_x;
    f32* vel_y = velocities.vel_y;
    const f32* half_w = colliders.half_w;
    const f32* half_h = colliders.half_h;
    const f32* inv_mass = colliders.inv_mass;
    const f32* restitution = colliders.restitution;
    const u8* is_static = colliders.is_static;
    const u8* active = colliders.active;

    // 2. Deterministic Spatial Hash Grid Broad-Phase (entirely in FrameStackAllocator)
    const f32 cell_size = config.cell_size > 1e-4f ? config.cell_size : 4.0f;
    const f32 inv_cell_size = 1.0f / cell_size;
    const u32 bucket_count = effective_bucket_count(config);
    const u32 bucket_mask = bucket_count - 1u;
    const u32 max_cells = config.max_cells_per_entity > 0u ? config.max_cells_per_entity : 64u;

    u32* bucket_counts = frame_alloc.alloc_array<u32>(bucket_count);
    u32* bucket_offsets = frame_alloc.alloc_array<u32>(bucket_count + 1u);
    u32* bucket_cursors = frame_alloc.alloc_array<u32>(bucket_count);
    u32* large_entities = frame_alloc.alloc_array<u32>(count);
    u32* moving = frame_alloc.alloc_array<u32>(count);     // Active bodies that are not static
    i32* lowest_cx = frame_alloc.alloc_array<i32>(count);  // Lowest cell of every body in the grid
    i32* lowest_cy = frame_alloc.alloc_array<i32>(count);

    if (!bucket_counts || !bucket_offsets || !bucket_cursors || !large_entities || !moving || !lowest_cx || !lowest_cy) {
        stats.scratch_exhausted = true;
        stats.scratch_bytes_used = frame_alloc.used_bytes() - mark_before;
        return stats;
    }

    std::memset(bucket_counts, 0, sizeof(u32) * bucket_count);

    u32 active_count = 0u;
    u32 large_count = 0u;
    u32 moving_count = 0u;
    u64 grid_entry_total = 0u;

    // Pass 1: count grid cell entries per bucket and classify large entities.
    for (u32 i = 0u; i < count; ++i) {
        if (active[i] == 0u) {
            continue;
        }
        ++active_count;
        if (is_static[i] == 0u) {
            moving[moving_count++] = i;
        }

        const CellRange r = cell_range(pos_x[i], pos_y[i], half_w[i], half_h[i], inv_cell_size);
        lowest_cx[i] = r.min_cx;
        lowest_cy[i] = r.min_cy;
        if (r.is_large(max_cells)) {
            large_entities[large_count++] = i;
            continue;
        }

        for (i32 cy = r.min_cy; cy <= r.max_cy; ++cy) {
            for (i32 cx = r.min_cx; cx <= r.max_cx; ++cx) {
                const u32 b = hash_grid_cell(cx, cy) & bucket_mask;
                ++bucket_counts[b];
                ++grid_entry_total;
            }
        }
    }

    if (grid_entry_total > static_cast<u64>(std::numeric_limits<u32>::max())) {
        stats.scratch_exhausted = true;
        stats.scratch_bytes_used = frame_alloc.used_bytes() - mark_before;
        return stats;
    }
    const u32 total_grid_entries = static_cast<u32>(grid_entry_total);

    stats.active_bodies = active_count;
    stats.large_bodies = large_count;
    stats.grid_entries = total_grid_entries;

    if (active_count < 2u) {
        stats.scratch_bytes_used = frame_alloc.used_bytes() - mark_before;
        return stats;
    }

    // Prefix sum for bucket offsets.
    u32 running = 0u;
    for (u32 b = 0u; b < bucket_count; ++b) {
        bucket_offsets[b] = running;
        bucket_cursors[b] = running;
        running += bucket_counts[b];
    }
    bucket_offsets[bucket_count] = running;

    u32* grid_entries = nullptr;
    if (total_grid_entries > 0u) {
        grid_entries = frame_alloc.alloc_array<u32>(total_grid_entries);
        if (!grid_entries) {
            stats.scratch_exhausted = true;
            stats.scratch_bytes_used = frame_alloc.used_bytes() - mark_before;
            return stats;
        }

        // Pass 2: scatter dense entity indices into flat bucket array.
        for (u32 i = 0u; i < count; ++i) {
            if (active[i] == 0u) {
                continue;
            }
            const CellRange r = cell_range(pos_x[i], pos_y[i], half_w[i], half_h[i], inv_cell_size);
            if (r.is_large(max_cells)) {
                continue;
            }

            for (i32 cy = r.min_cy; cy <= r.max_cy; ++cy) {
                for (i32 cx = r.min_cx; cx <= r.max_cx; ++cx) {
                    // Two cells of one body can share a bucket. It must be in there only once, or its
                    // pairs would be found several times and fill the buffer.
                    const u32 b = hash_grid_cell(cx, cy) & bucket_mask;
                    if (bucket_cursors[b] == bucket_offsets[b] || grid_entries[bucket_cursors[b] - 1u] != i) {
                        grid_entries[bucket_cursors[b]++] = i;
                    }
                }
            }
        }
    }

    // Allocate candidate pair buffer from remaining FrameStackAllocator capacity.
    const usize avail_bytes = frame_alloc.remaining_bytes();
    const usize alignment_slack = 2u * kCacheLineSize;
    const usize usable_bytes = avail_bytes > alignment_slack ? (avail_bytes - alignment_slack) : 0u;
    const usize fitting_pairs = usable_bytes / scratch_bytes_per_pair(config);
    const u32 pair_capacity = fitting_pairs < static_cast<usize>(config.max_candidate_pairs)
                                  ? static_cast<u32>(fitting_pairs)
                                  : config.max_candidate_pairs;
    if (pair_capacity == 0u) {
        stats.scratch_exhausted = true;
        stats.scratch_bytes_used = frame_alloc.used_bytes() - mark_before;
        return stats;
    }

    CandidatePair* pairs = frame_alloc.alloc_array<CandidatePair>(pair_capacity);
    if (!pairs) {
        stats.scratch_exhausted = true;
        stats.scratch_bytes_used = frame_alloc.used_bytes() - mark_before;
        return stats;
    }

    u32 pair_count = 0u;

    // Large bodies first: if the buffer should overflow, the ground still holds everything.
    for (u32 li = 0u; li < large_count; ++li) {
        const u32 u = large_entities[li];
        const bool fixed = is_static[u] != 0u;  // Then only moving bodies matter
        const u32 others = fixed ? moving_count : count;
        for (u32 k = 0u; k < others && stats.dropped_pairs == 0u; ++k) {
            const u32 v = fixed ? moving[k] : k;
            if (v == u || active[v] == 0u || !aabb_overlaps_soa(pos_x, pos_y, half_w, half_h, u, v)) {
                continue;
            }
            if (v < u && (!fixed || is_static[v] == 0u) &&
                cell_range(pos_x[v], pos_y[v], half_w[v], half_h[v], inv_cell_size).is_large(max_cells)) {
                continue;  // Found from the side of v already
            }
            try_push_candidate_pair(
                pairs, pair_count, pair_capacity, stats.dropped_pairs, dense_entities, u, v);
        }
    }

    // Collect overlapping candidate pairs from hash buckets.
    if (grid_entries != nullptr) {
        for (u32 b = 0u; b < bucket_count && stats.dropped_pairs == 0u; ++b) {
            const u32 start = bucket_offsets[b];
            const u32 end = bucket_cursors[b];
            for (u32 p = start; p < end && stats.dropped_pairs == 0u; ++p) {
                const u32 u = grid_entries[p];
                for (u32 q = p + 1u; q < end; ++q) {
                    const u32 v = grid_entries[q];
                    if (u == v) {
                        continue;
                    }
                    if (is_static[u] != 0u && is_static[v] != 0u) {
                        continue;
                    }
                    if (!aabb_overlaps_soa(pos_x, pos_y, half_w, half_h, u, v)) {
                        continue;
                    }
                    // Bodies sharing several cells meet in several buckets. Emit the pair only from
                    // the bucket of their lowest shared cell so repeats do not fill the buffer.
                    const i32 shared_cx = lowest_cx[u] > lowest_cx[v] ? lowest_cx[u] : lowest_cx[v];
                    const i32 shared_cy = lowest_cy[u] > lowest_cy[v] ? lowest_cy[u] : lowest_cy[v];
                    if ((hash_grid_cell(shared_cx, shared_cy) & bucket_mask) != b) {
                        continue;
                    }
                    try_push_candidate_pair(
                        pairs, pair_count, pair_capacity, stats.dropped_pairs, dense_entities, u, v);
                }
            }
        }
    }


    // Sort deterministically by (entity_a, entity_b) and remove duplicates.
    sort_candidate_pairs(pairs, pair_count);
    pair_count = deduplicate_candidate_pairs(pairs, pair_count);
    stats.candidate_pairs = pair_count;

    // 3. Deterministic Narrow-Phase AABB Collision Detection & Resolution
    const u32 iterations = config.solver_iterations > 0u ? config.solver_iterations : 1u;
    // Comparison order makes NaN fall through to 0.
    const f32 corr_pct = config.position_correction_percent > 0.0f
                             ? (config.position_correction_percent < 1.0f
                                    ? config.position_correction_percent
                                    : 1.0f)
                             : 0.0f;
    const f32 slop = config.penetration_slop > 0.0f ? config.penetration_slop : 0.0f;
    const u64 current_tick = world.tick();

    // With several passes, a pair may first touch in a later pass and gather impulse in each, so
    // events are accumulated per pair (penetration > 0 marks a hit) and emitted at the end.
    CollisionEvent* pair_events = nullptr;
    if (iterations > 1u && pair_count > 0u) {
        pair_events = frame_alloc.alloc_array<CollisionEvent>(pair_count);
        if (!pair_events) {
            stats.scratch_exhausted = true;
            stats.scratch_bytes_used = frame_alloc.used_bytes() - mark_before;
            return stats;
        }
        for (u32 p = 0u; p < pair_count; ++p) {
            pair_events[p] = CollisionEvent{};
        }
    }

    for (u32 iter = 0u; iter < iterations; ++iter) {
        for (u32 p = 0u; p < pair_count; ++p) {
            const CandidatePair& cp = pairs[p];
            const u32 da = cp.dense_a;
            const u32 db = cp.dense_b;

            const f32 ax = pos_x[da];
            const f32 ay = pos_y[da];
            const f32 bx = pos_x[db];
            const f32 by = pos_y[db];

            const f32 dx = bx - ax;
            const f32 dy = by - ay;
            const f32 overlap_x = (half_w[da] + half_w[db]) - std::fabs(dx);
            const f32 overlap_y = (half_h[da] + half_h[db]) - std::fabs(dy);

            if (overlap_x <= 0.0f || overlap_y <= 0.0f) {
                continue;
            }

            f32 nx = 0.0f;
            f32 ny = 0.0f;
            f32 penetration = 0.0f;

            if (overlap_x < overlap_y) {
                nx = (dx < 0.0f) ? -1.0f : 1.0f;
                ny = 0.0f;
                penetration = overlap_x;
            } else {
                nx = 0.0f;
                ny = (dy < 0.0f) ? -1.0f : 1.0f;
                penetration = overlap_y;
            }

            const f32 inv_ma = effective_inv_mass(inv_mass[da], is_static[da]);
            const f32 inv_mb = effective_inv_mass(inv_mass[db], is_static[db]);
            const f32 inv_m_sum = inv_ma + inv_mb;
            if (inv_m_sum <= 0.0f) {
                continue;
            }

            // Compute deterministic contact midpoint before positional correction.
            const f32 min_ax = ax - half_w[da];
            const f32 max_ax = ax + half_w[da];
            const f32 min_ay = ay - half_h[da];
            const f32 max_ay = ay + half_h[da];
            const f32 min_bx = bx - half_w[db];
            const f32 max_bx = bx + half_w[db];
            const f32 min_by = by - half_h[db];
            const f32 max_by = by + half_h[db];

            const f32 ov_min_x = (min_ax > min_bx) ? min_ax : min_bx;
            const f32 ov_max_x = (max_ax < max_bx) ? max_ax : max_bx;
            const f32 ov_min_y = (min_ay > min_by) ? min_ay : min_by;
            const f32 ov_max_y = (max_ay < max_by) ? max_ay : max_by;
            const Vec2 contact_pt{(ov_min_x + ov_max_x) * 0.5f, (ov_min_y + ov_max_y) * 0.5f};

            // Positional separation.
            const f32 pen_eff = penetration - slop;
            if (pen_eff > 0.0f) {
                const f32 corr = (pen_eff / inv_m_sum) * corr_pct;
                pos_x[da] -= nx * (corr * inv_ma);
                pos_y[da] -= ny * (corr * inv_ma);
                pos_x[db] += nx * (corr * inv_mb);
                pos_y[db] += ny * (corr * inv_mb);
            }

            // Impulse resolution along collision normal.
            // Static bodies are never integrated, so any stored velocity must not count.
            const f32 vax = (is_static[da] != 0u) ? 0.0f : vel_x[da];
            const f32 vay = (is_static[da] != 0u) ? 0.0f : vel_y[da];
            const f32 vbx = (is_static[db] != 0u) ? 0.0f : vel_x[db];
            const f32 vby = (is_static[db] != 0u) ? 0.0f : vel_y[db];
            const f32 rvx = vbx - vax;
            const f32 rvy = vby - vay;
            const f32 vel_along_normal = rvx * nx + rvy * ny;
            f32 j = 0.0f;

            if (vel_along_normal < 0.0f) {
                const f32 ea = restitution[da] > 0.0f ? restitution[da] : 0.0f;
                const f32 eb = restitution[db] > 0.0f ? restitution[db] : 0.0f;
                const f32 e = (ea > eb) ? ea : eb;
                j = -(1.0f + e) * vel_along_normal / inv_m_sum;

                vel_x[da] -= nx * (j * inv_ma);
                vel_y[da] -= ny * (j * inv_ma);
                vel_x[db] += nx * (j * inv_mb);
                vel_y[db] += ny * (j * inv_mb);
            }

            if (pair_events != nullptr && pair_events[p].penetration > 0.0f) {
                pair_events[p].impulse += j;
            } else {
                CollisionEvent ev{};
                ev.entity_a = cp.id_a;
                ev.entity_b = cp.id_b;
                ev.normal = {nx, ny};
                ev.contact_point = contact_pt;
                ev.penetration = penetration;
                ev.impulse = j;
                ev.tick = current_tick;
                if (pair_events != nullptr) {
                    pair_events[p] = ev;
                } else {
                    (void)out_events.push(ev);
                }
                ++stats.resolved_collisions;
            }
        }
    }

    if (pair_events != nullptr) {
        for (u32 p = 0u; p < pair_count; ++p) {
            if (pair_events[p].penetration > 0.0f) {
                (void)out_events.push(pair_events[p]);
            }
        }
    }

    stats.scratch_bytes_used = frame_alloc.used_bytes() - mark_before;
    return stats;
}

RaycastHit raycast(const ecs::World& world,
                   Vec2 origin,
                   Vec2 direction,
                   f32 max_distance,
                   u32 tag_mask,
                   EntityId ignore_entity) noexcept {
    RaycastHit best{};
    if (!world.is_initialized() || !(max_distance >= 0.0f) ||
        !std::isfinite(origin.x) || !std::isfinite(origin.y) ||
        !std::isfinite(direction.x) || !std::isfinite(direction.y)) {
        return best;
    }

    Vec2 dir{};
    const f32 dir_len_sq = direction.length_sq();
    if (dir_len_sq > 1e-12f && std::isfinite(dir_len_sq)) {
        const f32 inv_len = 1.0f / std::sqrt(dir_len_sq);
        dir = {direction.x * inv_len, direction.y * inv_len};
    } else {
        // Squaring very large or tiny f32 components overflows or vanishes; f64 has the range.
        const f64 dir_x = static_cast<f64>(direction.x);
        const f64 dir_y = static_cast<f64>(direction.y);
        const f64 dir_len = std::sqrt(dir_x * dir_x + dir_y * dir_y);
        if (!(dir_len > 0.0)) {
            return best;
        }
        dir = {static_cast<f32>(dir_x / dir_len), static_cast<f32>(dir_y / dir_len)};
    }

    const u32 count = world.entity_count();
    const auto& transforms = world.transforms();
    const auto& colliders = world.colliders();
    const auto& tags = world.tags();
    const EntityId* dense_entities = world.dense_entities();

    for (u32 i = 0u; i < count; ++i) {
        if (colliders.active[i] == 0u) {
            continue;
        }
        const EntityId id = dense_entities[i];
        if (id == ignore_entity) {
            continue;
        }
        if (!tag_matches(tags.tag[i], tag_mask)) {
            continue;
        }

        const f32 min_x = transforms.pos_x[i] - colliders.half_w[i];
        const f32 max_x = transforms.pos_x[i] + colliders.half_w[i];
        const f32 min_y = transforms.pos_y[i] - colliders.half_h[i];
        const f32 max_y = transforms.pos_y[i] + colliders.half_h[i];
        // Written so that NaN bounds fail too; otherwise every slab test below would pass.
        if (!(min_x <= max_x) || !(min_y <= max_y)) {
            continue;
        }

        f32 tmin = 0.0f;
        f32 tmax = max_distance;
        f32 hit_nx = 0.0f;
        f32 hit_ny = 0.0f;

        // X slab
        if (std::fabs(dir.x) < 1e-8f) {
            if (origin.x < min_x || origin.x > max_x) {
                continue;
            }
        } else {
            const f32 inv_dx = 1.0f / dir.x;
            f32 t1 = (min_x - origin.x) * inv_dx;
            f32 t2 = (max_x - origin.x) * inv_dx;
            f32 nx_enter = -1.0f;
            if (t1 > t2) {
                const f32 tmp = t1;
                t1 = t2;
                t2 = tmp;
                nx_enter = 1.0f;
            }
            if (t1 > tmin) {
                tmin = t1;
                hit_nx = nx_enter;
                hit_ny = 0.0f;
            }
            if (t2 < tmax) {
                tmax = t2;
            }
            if (tmin > tmax) {
                continue;
            }
        }

        // Y slab
        if (std::fabs(dir.y) < 1e-8f) {
            if (origin.y < min_y || origin.y > max_y) {
                continue;
            }
        } else {
            const f32 inv_dy = 1.0f / dir.y;
            f32 t1 = (min_y - origin.y) * inv_dy;
            f32 t2 = (max_y - origin.y) * inv_dy;
            f32 ny_enter = -1.0f;
            if (t1 > t2) {
                const f32 tmp = t1;
                t1 = t2;
                t2 = tmp;
                ny_enter = 1.0f;
            }
            if (t1 > tmin) {
                tmin = t1;
                hit_nx = 0.0f;
                hit_ny = ny_enter;
            }
            if (t2 < tmax) {
                tmax = t2;
            }
            if (tmin > tmax) {
                continue;
            }
        }

        if (!std::isfinite(tmin) || tmin > max_distance) {
            continue;
        }

        if (hit_nx == 0.0f && hit_ny == 0.0f) {
            // Origin is inside the AABB.
            hit_nx = -dir.x;
            hit_ny = -dir.y;
        }

        if (!best.hit || tmin < best.distance ||
            (tmin == best.distance && id < best.entity)) {
            best.entity = id;
            best.distance = tmin;
            best.point = {origin.x + dir.x * tmin, origin.y + dir.y * tmin};
            best.normal = {hit_nx, hit_ny};
            best.dense_index = i;
            best.hit = true;
        }
    }

    return best;
}

u32 query_aabb_overlap(const ecs::World& world,
                       AABB query_box,
                       EntityId* out_entities,
                       u32 max_out,
                       u32 tag_mask,
                       EntityId ignore_entity) noexcept {
    if (!world.is_initialized() || !out_entities || max_out == 0u) {
        return 0u;
    }

    const u32 count = world.entity_count();
    const auto& transforms = world.transforms();
    const auto& colliders = world.colliders();
    const auto& tags = world.tags();
    const EntityId* dense_entities = world.dense_entities();

    u32 written = 0u;

    for (u32 i = 0u; i < count; ++i) {
        if (colliders.active[i] == 0u) {
            continue;
        }
        const EntityId id = dense_entities[i];
        if (id == ignore_entity) {
            continue;
        }
        if (!tag_matches(tags.tag[i], tag_mask)) {
            continue;
        }

        const AABB box = AABB::from_center_half_extents(
            {transforms.pos_x[i], transforms.pos_y[i]},
            {colliders.half_w[i], colliders.half_h[i]});
        if (!query_box.overlaps(box)) {
            continue;
        }

        // Maintain out_entities[0..written) sorted in ascending EntityId order,
        // keeping the smallest max_out EntityIds deterministically with zero heap allocations.
        if (written < max_out) {
            u32 pos = written;
            while (pos > 0u && id < out_entities[pos - 1u]) {
                out_entities[pos] = out_entities[pos - 1u];
                --pos;
            }
            out_entities[pos] = id;
            ++written;
        } else if (id < out_entities[max_out - 1u]) {
            u32 pos = max_out - 1u;
            while (pos > 0u && id < out_entities[pos - 1u]) {
                out_entities[pos] = out_entities[pos - 1u];
                --pos;
            }
            out_entities[pos] = id;
        }
    }

    return written;
}

}  // namespace geai::physics
