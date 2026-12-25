#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace geai::spline {

using Vec3 = gpu::Vec3;

namespace detail {

inline constexpr f32 kEpsilon = 1e-6f;
inline constexpr f32 kMinKnotDist = 1e-4f;

inline bool is_finite(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline constexpr Vec3 add(Vec3 a, Vec3 b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline constexpr Vec3 sub(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline constexpr Vec3 scale(Vec3 v, f32 s) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

inline constexpr f32 dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline constexpr f32 length_sq(Vec3 v) noexcept {
    return dot(v, v);
}

inline f32 length(Vec3 v) noexcept {
    return std::sqrt(length_sq(v));
}

inline f32 distance(Vec3 a, Vec3 b) noexcept {
    return length(sub(b, a));
}

inline constexpr Vec3 lerp(Vec3 a, Vec3 b, f32 t) noexcept {
    return {
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
    };
}

inline Vec3 normalize(Vec3 v) noexcept {
    const f32 len_sq = length_sq(v);
    if (len_sq <= kEpsilon * kEpsilon) {
        return {0.0f, 0.0f, 0.0f};
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    return scale(v, inv_len);
}

inline f32 clamp01(f32 t) noexcept {
    if (!std::isfinite(t)) {
        return 0.0f;
    }
    if (t <= 0.0f) {
        return 0.0f;
    }
    if (t >= 1.0f) {
        return 1.0f;
    }
    return t;
}

inline f32 knot_delta(Vec3 a, Vec3 b, f32 alpha) noexcept {
    if (alpha <= kEpsilon) {
        return 1.0f;
    }
    const f32 d = distance(a, b);
    const f32 safe_d = (d < kMinKnotDist) ? kMinKnotDist : d;
    return std::pow(safe_d, alpha);
}

inline Vec3 eval_catmull_rom_segment(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, f32 u, f32 alpha) noexcept {
    const f32 dt01 = knot_delta(p0, p1, alpha);
    const f32 dt12 = knot_delta(p1, p2, alpha);
    const f32 dt23 = knot_delta(p2, p3, alpha);

    const f32 t0 = 0.0f;
    const f32 t1 = t0 + dt01;
    const f32 t2 = t1 + dt12;
    const f32 t3 = t2 + dt23;

    const f32 tau = t1 + u * (t2 - t1);

    const Vec3 a1 = add(scale(p0, (t1 - tau) / dt01), scale(p1, (tau - t0) / dt01));
    const Vec3 a2 = add(scale(p1, (t2 - tau) / dt12), scale(p2, (tau - t1) / dt12));
    const Vec3 a3 = add(scale(p2, (t3 - tau) / dt23), scale(p3, (tau - t2) / dt23));

    const f32 dt02 = t2 - t0;
    const f32 dt13 = t3 - t1;
    const Vec3 b1 = add(scale(a1, (t2 - tau) / dt02), scale(a2, (tau - t0) / dt02));
    const Vec3 b2 = add(scale(a2, (t3 - tau) / dt13), scale(a3, (tau - t1) / dt13));

    return add(scale(b1, (t2 - tau) / dt12), scale(b2, (tau - t1) / dt12));
}

inline Vec3 eval_catmull_rom_derivative(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, f32 u, f32 alpha) noexcept {
    const f32 dt01 = knot_delta(p0, p1, alpha);
    const f32 dt12 = knot_delta(p1, p2, alpha);
    const f32 dt23 = knot_delta(p2, p3, alpha);

    const f32 t0 = 0.0f;
    const f32 t1 = t0 + dt01;
    const f32 t2 = t1 + dt12;
    const f32 t3 = t2 + dt23;

    const f32 tau = t1 + u * (t2 - t1);

    const Vec3 a1 = add(scale(p0, (t1 - tau) / dt01), scale(p1, (tau - t0) / dt01));
    const Vec3 a2 = add(scale(p1, (t2 - tau) / dt12), scale(p2, (tau - t1) / dt12));
    const Vec3 a3 = add(scale(p2, (t3 - tau) / dt23), scale(p3, (tau - t2) / dt23));

    const Vec3 da1 = scale(sub(p1, p0), 1.0f / dt01);
    const Vec3 da2 = scale(sub(p2, p1), 1.0f / dt12);
    const Vec3 da3 = scale(sub(p3, p2), 1.0f / dt23);

    const f32 dt02 = t2 - t0;
    const f32 dt13 = t3 - t1;

    const Vec3 b1 = add(scale(a1, (t2 - tau) / dt02), scale(a2, (tau - t0) / dt02));
    const Vec3 b2 = add(scale(a2, (t3 - tau) / dt13), scale(a3, (tau - t1) / dt13));

    const Vec3 db1 = add(
        scale(sub(a2, a1), 1.0f / dt02),
        scale(add(scale(da1, t2 - tau), scale(da2, tau - t0)), 1.0f / dt02));
    const Vec3 db2 = add(
        scale(sub(a3, a2), 1.0f / dt13),
        scale(add(scale(da2, t3 - tau), scale(da3, tau - t1)), 1.0f / dt13));

    return add(
        scale(sub(b2, b1), 1.0f / dt12),
        scale(add(scale(db1, t2 - tau), scale(db2, tau - t1)), 1.0f / dt12));
}

}  // namespace detail

// ============================================================================
// Cubic Bezier Helpers
// ============================================================================

inline Vec3 eval_cubic_bezier(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, f32 t) noexcept {
    if (!std::isfinite(t)) {
        t = 0.0f;
    }
    const f32 u = 1.0f - t;
    const f32 u2 = u * u;
    const f32 t2 = t * t;
    const f32 b0 = u2 * u;
    const f32 b1 = 3.0f * u2 * t;
    const f32 b2 = 3.0f * u * t2;
    const f32 b3 = t2 * t;

    return {
        b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
        b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
        b0 * p0.z + b1 * p1.z + b2 * p2.z + b3 * p3.z,
    };
}

inline Vec3 eval_cubic_bezier_tangent(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, f32 t) noexcept {
    if (!std::isfinite(t)) {
        t = 0.0f;
    }
    const f32 u = 1.0f - t;
    const Vec3 d0 = detail::scale(detail::sub(p1, p0), 3.0f * u * u);
    const Vec3 d1 = detail::scale(detail::sub(p2, p1), 6.0f * u * t);
    const Vec3 d2 = detail::scale(detail::sub(p3, p2), 3.0f * t * t);
    return detail::normalize(detail::add(detail::add(d0, d1), d2));
}

// ============================================================================
// Spline3D (Centripetal / Uniform Catmull-Rom + Arc-Length LUT)
// ============================================================================

class Spline3D {
public:
    struct LutSample {
        f32 t = 0.0f;
        f32 distance = 0.0f;
    };

    void add_point(Vec3 point) {
        if (!detail::is_finite(point)) {
            return;
        }
        points_.push_back(point);
    }

    void set_closed(bool closed) noexcept {
        closed_ = closed;
    }

    bool is_closed() const noexcept {
        return closed_;
    }

    // Parameterization exponent: 0.0f = uniform, 0.5f = centripetal (default), 1.0f = chordal.
    void set_alpha(f32 alpha) noexcept {
        alpha_ = detail::clamp01(alpha);
    }

    f32 alpha() const noexcept {
        return alpha_;
    }

    usize point_count() const noexcept {
        return points_.size();
    }

    const std::vector<Vec3>& points() const noexcept {
        return points_;
    }

    void clear() noexcept {
        points_.clear();
        lut_.clear();
        closed_ = false;
    }

    Vec3 evaluate(f32 t) const noexcept {
        const usize n = points_.size();
        if (n == 0u) {
            return {0.0f, 0.0f, 0.0f};
        }
        if (n == 1u) {
            return points_[0];
        }

        const f32 norm_t = normalize_param(t);
        if (n == 2u && !closed_) {
            return detail::lerp(points_[0], points_[1], norm_t);
        }

        Vec3 p0{};
        Vec3 p1{};
        Vec3 p2{};
        Vec3 p3{};
        f32 local_u = 0.0f;
        resolve_segment(norm_t, p0, p1, p2, p3, local_u);
        return detail::eval_catmull_rom_segment(p0, p1, p2, p3, local_u, alpha_);
    }

    Vec3 tangent(f32 t) const noexcept {
        const usize n = points_.size();
        if (n < 2u) {
            return {0.0f, 0.0f, 0.0f};
        }

        const f32 norm_t = normalize_param(t);
        if (n == 2u && !closed_) {
            return detail::normalize(detail::sub(points_[1], points_[0]));
        }

        Vec3 p0{};
        Vec3 p1{};
        Vec3 p2{};
        Vec3 p3{};
        f32 local_u = 0.0f;
        resolve_segment(norm_t, p0, p1, p2, p3, local_u);

        const Vec3 deriv = detail::eval_catmull_rom_derivative(p0, p1, p2, p3, local_u, alpha_);
        const Vec3 dir = detail::normalize(deriv);
        if (detail::length_sq(dir) > detail::kEpsilon * detail::kEpsilon) {
            return dir;
        }
        return detail::normalize(detail::sub(p2, p1));
    }

    void rebuild_lut(u32 samples_per_seg = 16u) {
        lut_.clear();
        const usize n = points_.size();
        if (n < 2u) {
            return;
        }

        const u32 safe_samples = (samples_per_seg == 0u) ? 1u : samples_per_seg;
        const usize seg_count = closed_ ? n : (n - 1u);
        const usize total_steps = seg_count * static_cast<usize>(safe_samples);

        lut_.reserve(total_steps + 1u);
        Vec3 prev = evaluate(0.0f);
        f32 accum_dist = 0.0f;
        lut_.push_back({0.0f, 0.0f});

        const f32 inv_steps = 1.0f / static_cast<f32>(total_steps);
        for (usize i = 1u; i <= total_steps; ++i) {
            const f32 t = (i == total_steps) ? 1.0f : (static_cast<f32>(i) * inv_steps);
            const Vec3 cur = evaluate(t);
            accum_dist += detail::distance(prev, cur);
            lut_.push_back({t, accum_dist});
            prev = cur;
        }
    }

    f32 total_length() const noexcept {
        return lut_.empty() ? 0.0f : lut_.back().distance;
    }

    f32 distance_to_t(f32 dist) const noexcept {
        if (!std::isfinite(dist) || lut_.size() < 2u) {
            return 0.0f;
        }

        const f32 total = lut_.back().distance;
        if (total <= detail::kEpsilon) {
            return 0.0f;
        }

        f32 target = dist;
        if (closed_) {
            target = std::fmod(target, total);
            if (target < 0.0f) {
                target += total;
            }
        } else {
            if (target <= 0.0f) {
                return 0.0f;
            }
            if (target >= total) {
                return 1.0f;
            }
        }

        // Binary search for the first LUT sample with distance >= target.
        usize lo = 0u;
        usize hi = lut_.size() - 1u;
        while (lo < hi) {
            const usize mid = lo + ((hi - lo) >> 1u);
            if (lut_[mid].distance < target) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }

        if (lo == 0u) {
            return lut_[0].t;
        }

        const LutSample& a = lut_[lo - 1u];
        const LutSample& b = lut_[lo];
        const f32 span = b.distance - a.distance;
        if (span <= detail::kEpsilon) {
            return b.t;
        }

        const f32 frac = (target - a.distance) / span;
        return a.t + (b.t - a.t) * frac;
    }

    Vec3 sample_at_distance(f32 dist) const noexcept {
        if (points_.empty()) {
            return {0.0f, 0.0f, 0.0f};
        }
        if (points_.size() == 1u || lut_.size() < 2u) {
            return points_[0];
        }
        return evaluate(distance_to_t(dist));
    }

    Vec3 tangent_at_distance(f32 dist) const noexcept {
        if (points_.size() < 2u || lut_.size() < 2u) {
            return {0.0f, 0.0f, 0.0f};
        }
        return tangent(distance_to_t(dist));
    }

private:
    f32 normalize_param(f32 t) const noexcept {
        if (!std::isfinite(t)) {
            return 0.0f;
        }
        if (!closed_) {
            return detail::clamp01(t);
        }
        if (t == 1.0f) {
            return 1.0f;
        }
        f32 wrapped = std::fmod(t, 1.0f);
        if (wrapped < 0.0f) {
            wrapped += 1.0f;
        }
        return wrapped;
    }

    void resolve_segment(f32 norm_t, Vec3& p0, Vec3& p1, Vec3& p2, Vec3& p3, f32& local_u) const noexcept {
        const usize n = points_.size();
        const usize seg_count = closed_ ? n : (n - 1u);
        const f32 scaled = norm_t * static_cast<f32>(seg_count);

        usize seg = 0u;
        if (norm_t >= 1.0f) {
            seg = seg_count - 1u;
            local_u = 1.0f;
        } else {
            const f32 floored = std::floor(scaled);
            seg = static_cast<usize>(floored);
            if (seg >= seg_count) {
                seg = seg_count - 1u;
                local_u = 1.0f;
            } else {
                local_u = scaled - floored;
            }
        }

        if (closed_) {
            const usize i0 = (seg + n - 1u) % n;
            const usize i1 = seg % n;
            const usize i2 = (seg + 1u) % n;
            const usize i3 = (seg + 2u) % n;
            p0 = points_[i0];
            p1 = points_[i1];
            p2 = points_[i2];
            p3 = points_[i3];
        } else {
            p1 = points_[seg];
            p2 = points_[seg + 1u];
            p0 = (seg == 0u)
                     ? detail::add(p1, detail::sub(p1, p2))
                     : points_[seg - 1u];
            p3 = (seg + 2u >= n)
                     ? detail::add(p2, detail::sub(p2, p1))
                     : points_[seg + 2u];
        }
    }

    std::vector<Vec3> points_;
    std::vector<LutSample> lut_;
    f32 alpha_ = 0.5f;
    bool closed_ = false;
};

}  // namespace geai::spline

namespace geai::trigger {

// ============================================================================
// Trigger Volume Types
// ============================================================================

enum class TriggerShape : u8 {
    Box = 0,
    Sphere = 1,
};

enum class TriggerEventType : u8 {
    Enter = 0,
    Stay = 1,
    Exit = 2,
};

struct TriggerVolume {
    u32 id = 0u;
    TriggerShape shape = TriggerShape::Box;
    gpu::Vec3 center{};
    gpu::Vec3 half_extents{};
    f32 radius = 0.0f;
    u32 mask = 0xFFFFFFFFu;
    bool enabled = true;
};

struct TriggerEvent {
    u32 trigger_id = 0u;
    u32 actor_id = 0u;
    TriggerEventType type = TriggerEventType::Enter;
};

// ============================================================================
// TriggerWorld (Deterministic Enter / Stay / Exit Volume Tracking)
// ============================================================================

class TriggerWorld {
public:
    void add_box(u32 id, gpu::Vec3 center, gpu::Vec3 half_extents, u32 mask = 0xFFFFFFFFu) {
        TriggerVolume vol{};
        vol.id = id;
        vol.shape = TriggerShape::Box;
        vol.center = center;
        vol.half_extents = {
            std::fabs(half_extents.x),
            std::fabs(half_extents.y),
            std::fabs(half_extents.z),
        };
        vol.radius = 0.0f;
        vol.mask = mask;
        vol.enabled = true;
        upsert_volume(vol);
    }

    void add_sphere(u32 id, gpu::Vec3 center, f32 radius, u32 mask = 0xFFFFFFFFu) {
        TriggerVolume vol{};
        vol.id = id;
        vol.shape = TriggerShape::Sphere;
        vol.center = center;
        vol.half_extents = {0.0f, 0.0f, 0.0f};
        vol.radius = (std::isfinite(radius) && radius > 0.0f) ? radius : 0.0f;
        vol.mask = mask;
        vol.enabled = true;
        upsert_volume(vol);
    }

    void set_enabled(u32 id, bool enabled) noexcept {
        for (TriggerVolume& vol : volumes_) {
            if (vol.id == id) {
                vol.enabled = enabled;
                return;
            }
        }
    }

    const TriggerVolume* find_volume(u32 id) const noexcept {
        for (const TriggerVolume& vol : volumes_) {
            if (vol.id == id) {
                return &vol;
            }
        }
        return nullptr;
    }

    usize volume_count() const noexcept {
        return volumes_.size();
    }

    void clear() noexcept {
        volumes_.clear();
        active_overlaps_.clear();
    }

    // Evaluates all volumes for `actor_id` at `pos` with `actor_mask` and appends
    // deterministic Enter / Stay / Exit events to `out_events`.
    void update_actor(u32 actor_id, gpu::Vec3 pos, u32 actor_mask, std::vector<TriggerEvent>& out_events) {
        const bool pos_valid = std::isfinite(pos.x) && std::isfinite(pos.y) && std::isfinite(pos.z);

        for (const TriggerVolume& vol : volumes_) {
            const OverlapKey key{actor_id, vol.id};
            const bool was_inside = has_overlap(key);
            const bool is_inside =
                pos_valid && vol.enabled && ((vol.mask & actor_mask) != 0u) && contains_point(vol, pos);

            if (!was_inside && is_inside) {
                insert_overlap(key);
                out_events.push_back({vol.id, actor_id, TriggerEventType::Enter});
            } else if (was_inside && is_inside) {
                out_events.push_back({vol.id, actor_id, TriggerEventType::Stay});
            } else if (was_inside && !is_inside) {
                remove_overlap(key);
                out_events.push_back({vol.id, actor_id, TriggerEventType::Exit});
            }
        }
    }

private:
    struct OverlapKey {
        u32 actor_id = 0u;
        u32 trigger_id = 0u;

        constexpr bool operator<(const OverlapKey& rhs) const noexcept {
            if (actor_id != rhs.actor_id) {
                return actor_id < rhs.actor_id;
            }
            return trigger_id < rhs.trigger_id;
        }

        constexpr bool operator==(const OverlapKey& rhs) const noexcept {
            return actor_id == rhs.actor_id && trigger_id == rhs.trigger_id;
        }
    };

    static bool contains_point(const TriggerVolume& vol, gpu::Vec3 pos) noexcept {
        if (vol.shape == TriggerShape::Box) {
            return std::fabs(pos.x - vol.center.x) <= vol.half_extents.x &&
                   std::fabs(pos.y - vol.center.y) <= vol.half_extents.y &&
                   std::fabs(pos.z - vol.center.z) <= vol.half_extents.z;
        }
        const f32 dx = pos.x - vol.center.x;
        const f32 dy = pos.y - vol.center.y;
        const f32 dz = pos.z - vol.center.z;
        return (dx * dx + dy * dy + dz * dz) <= (vol.radius * vol.radius);
    }

    void upsert_volume(const TriggerVolume& vol) {
        for (TriggerVolume& existing : volumes_) {
            if (existing.id == vol.id) {
                existing = vol;
                return;
            }
        }
        volumes_.push_back(vol);
    }

    bool has_overlap(OverlapKey key) const noexcept {
        return std::binary_search(active_overlaps_.begin(), active_overlaps_.end(), key);
    }

    void insert_overlap(OverlapKey key) {
        auto it = std::lower_bound(active_overlaps_.begin(), active_overlaps_.end(), key);
        if (it == active_overlaps_.end() || !(*it == key)) {
            active_overlaps_.insert(it, key);
        }
    }

    void remove_overlap(OverlapKey key) {
        auto it = std::lower_bound(active_overlaps_.begin(), active_overlaps_.end(), key);
        if (it != active_overlaps_.end() && (*it == key)) {
            active_overlaps_.erase(it);
        }
    }

    std::vector<TriggerVolume> volumes_;
    std::vector<OverlapKey> active_overlaps_;
};

}  // namespace geai::trigger
