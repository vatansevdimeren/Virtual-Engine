#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geai::ai_tac {

// ============================================================================
// Shared 3D Math (Deterministic, Zero Third-Party Dependencies)
// ============================================================================

struct Vec3 {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(f32 x_, f32 y_, f32 z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator+(Vec3 rhs) const noexcept { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
    constexpr Vec3 operator-(Vec3 rhs) const noexcept { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(f32 s) const noexcept { return {x * s, y * s, z * s}; }

    constexpr f32 dot(Vec3 rhs) const noexcept { return x * rhs.x + y * rhs.y + z * rhs.z; }
    constexpr f32 length_sq() const noexcept { return x * x + y * y + z * z; }
    f32 length() const noexcept { return std::sqrt(length_sq()); }

    Vec3 normalized() const noexcept {
        const f32 len_sq = length_sq();
        if (len_sq <= 1e-12f) {
            return {0.0f, 0.0f, 0.0f};
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        return {x * inv_len, y * inv_len, z * inv_len};
    }
};

inline constexpr f32 kPi = 3.14159265358979323846f;

// ============================================================================
// 1. GOAP (Goal-Oriented Action Planning)
// ============================================================================

struct WorldState {
    u64 bits = 0u;
    u64 mask = 0u;

    constexpr void set(u32 bit, bool val) noexcept {
        if (bit >= 64u) {
            return;
        }
        const u64 b = u64{1} << bit;
        mask |= b;
        if (val) {
            bits |= b;
        } else {
            bits &= ~b;
        }
    }

    constexpr bool get(u32 bit, bool fallback = false) const noexcept {
        if (bit >= 64u) {
            return fallback;
        }
        const u64 b = u64{1} << bit;
        if ((mask & b) == 0u) {
            return fallback;
        }
        return (bits & b) != 0u;
    }

    constexpr bool has(u32 bit) const noexcept {
        if (bit >= 64u) {
            return false;
        }
        return (mask & (u64{1} << bit)) != 0u;
    }

    constexpr bool satisfies(const WorldState& goal) const noexcept {
        return (bits & goal.mask) == (goal.bits & goal.mask);
    }

    constexpr WorldState apply(const WorldState& effects) const noexcept {
        WorldState next{};
        next.bits = (bits & ~effects.mask) | (effects.bits & effects.mask);
        next.mask = mask | effects.mask;
        return next;
    }

    constexpr bool operator==(const WorldState& rhs) const noexcept {
        return bits == rhs.bits && mask == rhs.mask;
    }
};

struct GoapAction {
    std::string name;
    f32 cost = 1.0f;
    WorldState precond{};
    WorldState effects{};
};

struct GoapPlan {
    bool found = false;
    f32 total_cost = 0.0f;
    std::vector<u32> action_indices;
};

// Deterministic forward A* planner over 64-bit WorldState facts.
// Finds the minimum-cost sequence of actions transforming `initial` into a
// state satisfying `goal`, bounded by `max_expansions`.
inline GoapPlan plan_goap(
    const WorldState& initial,
    const WorldState& goal,
    const std::vector<GoapAction>& actions,
    u32 max_expansions = 1024u) {
    GoapPlan result{};

    if (initial.satisfies(goal)) {
        result.found = true;
        result.total_cost = 0.0f;
        return result;
    }

    if (actions.empty() || max_expansions == 0u) {
        return result;
    }

    // Compute an admissible heuristic scaling factor from action costs/effects.
    f32 min_action_cost = std::numeric_limits<f32>::max();
    u32 max_effect_bits = 1u;
    bool has_zero_cost = false;
    for (const GoapAction& act : actions) {
        if (std::isnan(act.cost) || act.cost <= 0.0f) {
            has_zero_cost = true;
        } else if (act.cost < min_action_cost) {
            min_action_cost = act.cost;
        }
        const u32 eff_bits = static_cast<u32>(std::popcount(act.effects.mask));
        if (eff_bits > max_effect_bits) {
            max_effect_bits = eff_bits;
        }
    }
    const f32 h_scale = (has_zero_cost || min_action_cost == std::numeric_limits<f32>::max())
                            ? 0.0f
                            : (min_action_cost / static_cast<f32>(max_effect_bits));

    auto heuristic = [&](u64 state_bits) noexcept -> f32 {
        if (h_scale <= 0.0f) {
            return 0.0f;
        }
        const u64 mismatch = (state_bits ^ goal.bits) & goal.mask;
        return static_cast<f32>(std::popcount(mismatch)) * h_scale;
    };

    struct OpenEntry {
        f32 f_cost = 0.0f;
        f32 g_cost = 0.0f;
        u64 seq_id = 0u;
        u32 node_idx = 0u;
    };

    struct OpenCompare {
        bool operator()(const OpenEntry& a, const OpenEntry& b) const noexcept {
            if (a.f_cost != b.f_cost) {
                return a.f_cost > b.f_cost;
            }
            if (a.g_cost != b.g_cost) {
                return a.g_cost > b.g_cost;
            }
            return a.seq_id > b.seq_id;
        }
    };

    struct SearchNode {
        WorldState state{};
        f32 g_cost = 0.0f;
        u32 parent = std::numeric_limits<u32>::max();
        u32 action_idx = std::numeric_limits<u32>::max();
    };

    std::vector<SearchNode> nodes;
    nodes.reserve(64u);
    nodes.push_back(SearchNode{initial, 0.0f, std::numeric_limits<u32>::max(), std::numeric_limits<u32>::max()});

    std::unordered_map<u64, f32> best_g;
    best_g.reserve(64u);
    best_g[initial.bits] = 0.0f;

    std::priority_queue<OpenEntry, std::vector<OpenEntry>, OpenCompare> open;
    u64 next_seq = 0u;
    open.push(OpenEntry{heuristic(initial.bits), 0.0f, next_seq++, 0u});

    u32 expansions = 0u;
    while (!open.empty() && expansions < max_expansions) {
        const OpenEntry current = open.top();
        open.pop();

        const SearchNode cur_node = nodes[current.node_idx];

        const auto best_it = best_g.find(cur_node.state.bits);
        if (best_it != best_g.end() && current.g_cost > best_it->second) {
            continue;
        }

        if (cur_node.state.satisfies(goal)) {
            result.found = true;
            result.total_cost = cur_node.g_cost;
            u32 trace = current.node_idx;
            while (trace != std::numeric_limits<u32>::max() &&
                   nodes[trace].parent != std::numeric_limits<u32>::max()) {
                result.action_indices.push_back(nodes[trace].action_idx);
                trace = nodes[trace].parent;
            }
            std::reverse(result.action_indices.begin(), result.action_indices.end());
            return result;
        }

        ++expansions;

        for (u32 i = 0u; i < static_cast<u32>(actions.size()); ++i) {
            const GoapAction& act = actions[i];
            if (!cur_node.state.satisfies(act.precond)) {
                continue;
            }
            const WorldState next_state = cur_node.state.apply(act.effects);
            if (next_state.bits == cur_node.state.bits) {
                continue;
            }
            const f32 step_cost = (std::isnan(act.cost) || act.cost < 0.0f) ? 0.0f : act.cost;
            const f32 next_g = cur_node.g_cost + step_cost;

            const auto prev_it = best_g.find(next_state.bits);
            if (prev_it != best_g.end() && next_g >= prev_it->second) {
                continue;
            }
            best_g[next_state.bits] = next_g;

            const u32 child_idx = static_cast<u32>(nodes.size());
            nodes.push_back(SearchNode{next_state, next_g, current.node_idx, i});
            const f32 next_f = next_g + heuristic(next_state.bits);
            open.push(OpenEntry{next_f, next_g, next_seq++, child_idx});
        }
    }

    return result;
}

// ============================================================================
// 2. EQS (Environment Query System)
// ============================================================================

struct EqCandidate {
    Vec3 pos{};
    f32 score = 0.0f;
    bool valid = true;
};

inline std::vector<EqCandidate> generate_grid_candidates(Vec3 center, f32 half_extent, f32 step) {
    std::vector<EqCandidate> out;
    if (!std::isfinite(half_extent) || !std::isfinite(step) || half_extent < 0.0f || step <= 0.0f) {
        return out;
    }

    constexpr f64 kMaxRadiusSteps = 4096.0;
    const f64 raw_steps = std::floor(static_cast<f64>(half_extent) / static_cast<f64>(step) + 1e-5);
    if (!std::isfinite(raw_steps) || raw_steps > kMaxRadiusSteps) {
        return out;
    }
    const i32 radius_steps = static_cast<i32>(raw_steps);
    const usize side = static_cast<usize>(radius_steps * 2 + 1);
    out.reserve(side * side);

    for (i32 iz = -radius_steps; iz <= radius_steps; ++iz) {
        for (i32 ix = -radius_steps; ix <= radius_steps; ++ix) {
            EqCandidate c{};
            c.pos = {
                center.x + static_cast<f32>(ix) * step,
                center.y,
                center.z + static_cast<f32>(iz) * step,
            };
            c.score = 0.0f;
            c.valid = true;
            out.push_back(c);
        }
    }
    return out;
}

inline std::vector<EqCandidate> generate_ring_candidates(Vec3 center, f32 radius, u32 count) {
    std::vector<EqCandidate> out;
    if (count == 0u || radius < 0.0f || std::isnan(radius)) {
        return out;
    }
    out.reserve(count);

    const f32 angle_step = (2.0f * kPi) / static_cast<f32>(count);
    for (u32 i = 0u; i < count; ++i) {
        const f32 angle = angle_step * static_cast<f32>(i);
        EqCandidate c{};
        c.pos = {
            center.x + std::cos(angle) * radius,
            center.y,
            center.z + std::sin(angle) * radius,
        };
        c.score = 0.0f;
        c.valid = true;
        out.push_back(c);
    }
    return out;
}

// Scores each valid candidate by closeness to `ideal_dist` from `target`.
// Candidates farther than `max_filter_dist` (when >= 0) are marked invalid.
inline void score_distance(
    std::vector<EqCandidate>& candidates,
    Vec3 target,
    f32 ideal_dist,
    f32 weight = 1.0f,
    f32 max_filter_dist = -1.0f) {
    for (EqCandidate& c : candidates) {
        if (!c.valid) {
            continue;
        }
        const f32 dist = (c.pos - target).length();
        if (max_filter_dist >= 0.0f && dist > max_filter_dist) {
            c.valid = false;
            continue;
        }
        const f32 diff = std::fabs(dist - ideal_dist);
        c.score += weight * (1.0f / (1.0f + diff));
    }
}

// Scores each valid candidate by dot-product alignment of (candidate - origin)
// against `forward`. Candidates below `min_dot` are marked invalid.
inline void score_dot_alignment(
    std::vector<EqCandidate>& candidates,
    Vec3 origin,
    Vec3 forward,
    f32 weight = 1.0f,
    f32 min_dot = -2.0f) {
    const Vec3 fwd = forward.normalized();
    for (EqCandidate& c : candidates) {
        if (!c.valid) {
            continue;
        }
        const Vec3 dir = (c.pos - origin).normalized();
        const f32 d = dir.dot(fwd);
        if (d < min_dot) {
            c.valid = false;
            continue;
        }
        c.score += d * weight;
    }
}

template <typename Predicate>
inline void filter_custom(std::vector<EqCandidate>& candidates, Predicate&& predicate) {
    for (EqCandidate& c : candidates) {
        if (!c.valid) {
            continue;
        }
        if (!predicate(c)) {
            c.valid = false;
        }
    }
}

// Selects the highest-scoring valid candidate with deterministic tie-breaking
// (first valid candidate with the maximum score wins).
inline bool select_best_candidate(std::vector<EqCandidate>& candidates, EqCandidate& out_best) {
    bool found = false;
    usize best_idx = 0u;
    for (usize i = 0u; i < candidates.size(); ++i) {
        const EqCandidate& c = candidates[i];
        if (!c.valid) {
            continue;
        }
        if (!found || c.score > candidates[best_idx].score) {
            found = true;
            best_idx = i;
        }
    }
    if (!found) {
        return false;
    }
    out_best = candidates[best_idx];
    return true;
}

// ============================================================================
// 3. AI Perception (Sight Cone + Hearing Radius + Memory Decay)
// ============================================================================

struct Stimulus {
    u32 source_id = 0u;
    Vec3 pos{};
    f32 loudness = 0.0f;
    bool visual = true;
};

struct PerceivedTarget {
    u32 source_id = 0u;
    Vec3 last_known_pos{};
    f32 awareness = 0.0f;
    f32 time_since_seen = 0.0f;
    bool currently_visible = false;
};

class PerceptionSystem {
public:
    void update(
        Vec3 eye_pos,
        Vec3 forward,
        f32 fov_deg,
        f32 sight_range,
        f32 hearing_range,
        const std::vector<Stimulus>& stimuli,
        f32 dt,
        f32 memory_sec = 5.0f) {
        const f32 safe_dt = (dt > 0.0f && !std::isnan(dt)) ? dt : 0.0f;
        const f32 safe_mem = (memory_sec > 0.0f && !std::isnan(memory_sec)) ? memory_sec : 0.0f;
        const Vec3 fwd = forward.normalized();
        const f32 clamped_fov = std::clamp(fov_deg, 0.0f, 360.0f);
        const f32 cos_half_fov = std::cos(clamped_fov * 0.5f * (kPi / 180.0f));

        // 1. Decay existing memories and reset visibility for the new tick.
        for (PerceivedTarget& t : targets_) {
            t.currently_visible = false;
            t.time_since_seen += safe_dt;
            if (safe_mem > 0.0f) {
                t.awareness = std::max(0.0f, t.awareness - safe_dt / safe_mem);
            } else if (safe_dt > 0.0f) {
                t.awareness = 0.0f;
            }
        }

        // 2. Process incoming visual and auditory stimuli.
        for (const Stimulus& s : stimuli) {
            const Vec3 delta = s.pos - eye_pos;
            const f32 dist = delta.length();

            bool seen = false;
            if (s.visual && sight_range > 0.0f && dist <= sight_range) {
                if (dist <= 1e-6f) {
                    seen = true;
                } else {
                    const Vec3 dir = delta.normalized();
                    if (dir.dot(fwd) >= cos_half_fov) {
                        seen = true;
                    }
                }
            }

            bool heard = false;
            f32 heard_awareness = 0.0f;
            if (s.loudness > 0.0f && hearing_range > 0.0f) {
                const f32 effective_range = hearing_range * s.loudness;
                if (effective_range > 1e-6f && dist <= effective_range) {
                    heard = true;
                    heard_awareness = std::clamp(1.0f - (dist / effective_range) * 0.5f, 0.25f, 1.0f);
                }
            }

            if (!seen && !heard) {
                continue;
            }

            PerceivedTarget& target = find_or_add(s.source_id);
            target.last_known_pos = s.pos;
            if (seen) {
                target.currently_visible = true;
                target.time_since_seen = 0.0f;
                target.awareness = 1.0f;
            } else if (heard) {
                target.awareness = std::max(target.awareness, heard_awareness);
            }
        }

        // 3. Forget expired targets that are no longer sensed.
        std::erase_if(targets_, [](const PerceivedTarget& t) {
            return !t.currently_visible && t.awareness <= 0.0f;
        });

        // 4. Maintain deterministic order by source_id.
        std::sort(targets_.begin(), targets_.end(), [](const PerceivedTarget& a, const PerceivedTarget& b) {
            return a.source_id < b.source_id;
        });
    }

    const std::vector<PerceivedTarget>& targets() const noexcept {
        return targets_;
    }

    const PerceivedTarget* highest_threat() const noexcept {
        if (targets_.empty()) {
            return nullptr;
        }
        usize best_idx = 0u;
        for (usize i = 1u; i < targets_.size(); ++i) {
            const PerceivedTarget& cand = targets_[i];
            const PerceivedTarget& best = targets_[best_idx];
            if (cand.awareness > best.awareness) {
                best_idx = i;
            } else if (cand.awareness == best.awareness) {
                if (cand.currently_visible != best.currently_visible) {
                    if (cand.currently_visible) {
                        best_idx = i;
                    }
                } else if (cand.time_since_seen < best.time_since_seen) {
                    best_idx = i;
                } else if (cand.time_since_seen == best.time_since_seen && cand.source_id < best.source_id) {
                    best_idx = i;
                }
            }
        }
        return &targets_[best_idx];
    }

    void clear() noexcept {
        targets_.clear();
    }

private:
    PerceivedTarget& find_or_add(u32 source_id) {
        for (PerceivedTarget& t : targets_) {
            if (t.source_id == source_id) {
                return t;
            }
        }
        PerceivedTarget created{};
        created.source_id = source_id;
        targets_.push_back(created);
        return targets_.back();
    }

    std::vector<PerceivedTarget> targets_;
};

}  // namespace geai::ai_tac
