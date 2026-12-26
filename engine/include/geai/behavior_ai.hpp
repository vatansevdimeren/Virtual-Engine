#pragma once

#include "geai/types.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace geai::ai_behav {

// ============================================================================
// Deterministic 2D/3D Math Helpers
// ============================================================================

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr f32 kTwoPi = 6.28318530717958647692f;

inline constexpr f32 clamp_f32(f32 v, f32 lo, f32 hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline f32 sanitize_f32(f32 v, f32 fallback = 0.0f) noexcept {
    return std::isfinite(v) ? v : fallback;
}

struct Vec3f {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;

    constexpr Vec3f() noexcept = default;
    constexpr Vec3f(f32 x_, f32 y_, f32 z_ = 0.0f) noexcept : x(x_), y(y_), z(z_) {}
    constexpr explicit Vec3f(Vec2 v, f32 z_ = 0.0f) noexcept : x(v.x), y(v.y), z(z_) {}

    constexpr Vec2 xy() const noexcept { return {x, y}; }

    constexpr Vec3f operator+(Vec3f rhs) const noexcept { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
    constexpr Vec3f operator-(Vec3f rhs) const noexcept { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
    constexpr Vec3f operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3f operator*(f32 s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3f operator/(f32 s) const noexcept { return {x / s, y / s, z / s}; }

    constexpr Vec3f& operator+=(Vec3f rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }
    constexpr Vec3f& operator-=(Vec3f rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        z -= rhs.z;
        return *this;
    }
    constexpr Vec3f& operator*=(f32 s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    constexpr Vec3f& operator/=(f32 s) noexcept {
        x /= s;
        y /= s;
        z /= s;
        return *this;
    }

    constexpr bool operator==(Vec3f rhs) const noexcept {
        return x == rhs.x && y == rhs.y && z == rhs.z;
    }
    constexpr bool operator!=(Vec3f rhs) const noexcept { return !(*this == rhs); }

    constexpr f32 dot(Vec3f rhs) const noexcept {
        return x * rhs.x + y * rhs.y + z * rhs.z;
    }

    constexpr Vec3f cross(Vec3f rhs) const noexcept {
        return {
            y * rhs.z - z * rhs.y,
            z * rhs.x - x * rhs.z,
            x * rhs.y - y * rhs.x,
        };
    }

    constexpr f32 length_sq() const noexcept { return x * x + y * y + z * z; }

    f32 length() const noexcept {
        const f32 lsq = length_sq();
        return std::isfinite(lsq) ? std::sqrt(lsq) : 0.0f;
    }

    bool is_finite() const noexcept {
        return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
    }

    Vec3f normalized() const noexcept {
        if (!is_finite()) {
            return {};
        }
        const f32 lsq = length_sq();
        if (lsq <= 1e-12f || !std::isfinite(lsq)) {
            return {};
        }
        const f32 inv = 1.0f / std::sqrt(lsq);
        return {x * inv, y * inv, z * inv};
    }

    Vec3f clamped_length(f32 max_len) const noexcept {
        if (!is_finite() || !std::isfinite(max_len) || max_len <= 0.0f) {
            return {};
        }
        const f32 lsq = length_sq();
        if (!std::isfinite(lsq) || lsq <= 1e-12f) {
            return {};
        }
        if (lsq <= max_len * max_len) {
            return *this;
        }
        const f32 scale = max_len / std::sqrt(lsq);
        return {x * scale, y * scale, z * scale};
    }
};

constexpr Vec3f operator*(f32 s, Vec3f v) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

static_assert(std::is_trivially_copyable_v<Vec3f>, "Vec3f must be trivially copyable");
static_assert(sizeof(Vec3f) == 12, "Vec3f must be 12 bytes");

// ============================================================================
// Typed Fixed-Capacity Blackboard (Zero Heap Allocations, Trivially Copyable)
// ============================================================================

enum class BbValueType : u8 {
    None = 0,
    F32 = 1,
    I32 = 2,
    Bool = 3,
    Vec3 = 4,
};

constexpr u64 hash_bb_key(std::string_view key) noexcept {
    u64 hash = kFnv1aOffsetBasis64;
    for (const char ch : key) {
        hash ^= static_cast<u64>(static_cast<u8>(ch));
        hash *= kFnv1aPrime64;
    }
    return hash;
}

class Blackboard {
public:
    static constexpr usize kCapacity = 128;

    struct Entry {
        u64 key_hash = 0;
        Vec3f vec3_val{};
        f32 f32_val = 0.0f;
        i32 i32_val = 0;
        BbValueType type = BbValueType::None;
        bool bool_val = false;
        u8 pad[2] = {};
    };

    constexpr Blackboard() noexcept = default;

    // -- Setters (by string_view key) --

    bool set_f32(std::string_view key, f32 value) noexcept {
        return set_f32_hashed(hash_bb_key(key), value);
    }

    bool set_i32(std::string_view key, i32 value) noexcept {
        return set_i32_hashed(hash_bb_key(key), value);
    }

    bool set_bool(std::string_view key, bool value) noexcept {
        return set_bool_hashed(hash_bb_key(key), value);
    }

    bool set_vec3(std::string_view key, Vec3f value) noexcept {
        return set_vec3_hashed(hash_bb_key(key), value);
    }

    bool set_vec2(std::string_view key, Vec2 value) noexcept {
        return set_vec3_hashed(hash_bb_key(key), Vec3f{value.x, value.y, 0.0f});
    }

    // -- Setters (by pre-hashed u64 key) --

    bool set_f32_hashed(u64 key_hash, f32 value) noexcept {
        Entry* slot = find_or_insert(key_hash);
        if (!slot) {
            return false;
        }
        slot->type = BbValueType::F32;
        slot->f32_val = value;
        return true;
    }

    bool set_i32_hashed(u64 key_hash, i32 value) noexcept {
        Entry* slot = find_or_insert(key_hash);
        if (!slot) {
            return false;
        }
        slot->type = BbValueType::I32;
        slot->i32_val = value;
        return true;
    }

    bool set_bool_hashed(u64 key_hash, bool value) noexcept {
        Entry* slot = find_or_insert(key_hash);
        if (!slot) {
            return false;
        }
        slot->type = BbValueType::Bool;
        slot->bool_val = value;
        return true;
    }

    bool set_vec3_hashed(u64 key_hash, Vec3f value) noexcept {
        Entry* slot = find_or_insert(key_hash);
        if (!slot) {
            return false;
        }
        slot->type = BbValueType::Vec3;
        slot->vec3_val = value;
        return true;
    }

    // -- Getters (by string_view key) --

    f32 get_f32(std::string_view key, f32 default_val = 0.0f) const noexcept {
        return get_f32_hashed(hash_bb_key(key), default_val);
    }

    i32 get_i32(std::string_view key, i32 default_val = 0) const noexcept {
        return get_i32_hashed(hash_bb_key(key), default_val);
    }

    bool get_bool(std::string_view key, bool default_val = false) const noexcept {
        return get_bool_hashed(hash_bb_key(key), default_val);
    }

    Vec3f get_vec3(std::string_view key, Vec3f default_val = {}) const noexcept {
        return get_vec3_hashed(hash_bb_key(key), default_val);
    }

    Vec2 get_vec2(std::string_view key, Vec2 default_val = {}) const noexcept {
        const Vec3f v = get_vec3_hashed(hash_bb_key(key), Vec3f{default_val.x, default_val.y, 0.0f});
        return v.xy();
    }

    // -- Getters (by pre-hashed u64 key) --

    f32 get_f32_hashed(u64 key_hash, f32 default_val = 0.0f) const noexcept {
        const Entry* slot = find(key_hash);
        if (!slot || slot->type != BbValueType::F32) {
            return default_val;
        }
        return slot->f32_val;
    }

    // Reads numeric scalar as f32 (supports F32, I32, and Bool).
    f32 get_scalar_hashed(u64 key_hash, f32 default_val = 0.0f) const noexcept {
        const Entry* slot = find(key_hash);
        if (!slot) {
            return default_val;
        }
        switch (slot->type) {
            case BbValueType::F32: return slot->f32_val;
            case BbValueType::I32: return static_cast<f32>(slot->i32_val);
            case BbValueType::Bool: return slot->bool_val ? 1.0f : 0.0f;
            case BbValueType::Vec3:
            case BbValueType::None:
            default: return default_val;
        }
    }

    i32 get_i32_hashed(u64 key_hash, i32 default_val = 0) const noexcept {
        const Entry* slot = find(key_hash);
        if (!slot || slot->type != BbValueType::I32) {
            return default_val;
        }
        return slot->i32_val;
    }

    bool get_bool_hashed(u64 key_hash, bool default_val = false) const noexcept {
        const Entry* slot = find(key_hash);
        if (!slot || slot->type != BbValueType::Bool) {
            return default_val;
        }
        return slot->bool_val;
    }

    Vec3f get_vec3_hashed(u64 key_hash, Vec3f default_val = {}) const noexcept {
        const Entry* slot = find(key_hash);
        if (!slot || slot->type != BbValueType::Vec3) {
            return default_val;
        }
        return slot->vec3_val;
    }

    // -- Introspection & Management --

    bool has(std::string_view key) const noexcept {
        return find(hash_bb_key(key)) != nullptr;
    }

    bool has_hashed(u64 key_hash) const noexcept {
        return find(key_hash) != nullptr;
    }

    BbValueType type_of(std::string_view key) const noexcept {
        const Entry* slot = find(hash_bb_key(key));
        return slot ? slot->type : BbValueType::None;
    }

    bool erase(std::string_view key) noexcept {
        const u64 kh = hash_bb_key(key);
        for (usize i = 0; i < count_; ++i) {
            if (entries_[i].key_hash == kh) {
                entries_[i] = entries_[count_ - 1];
                entries_[count_ - 1] = Entry{};
                --count_;
                return true;
            }
        }
        return false;
    }

    void clear() noexcept {
        for (usize i = 0; i < count_; ++i) {
            entries_[i] = Entry{};
        }
        count_ = 0;
    }

    usize size() const noexcept { return count_; }
    static constexpr usize capacity() noexcept { return kCapacity; }

private:
    const Entry* find(u64 key_hash) const noexcept {
        for (usize i = 0; i < count_; ++i) {
            if (entries_[i].key_hash == key_hash) {
                return &entries_[i];
            }
        }
        return nullptr;
    }

    Entry* find_or_insert(u64 key_hash) noexcept {
        for (usize i = 0; i < count_; ++i) {
            if (entries_[i].key_hash == key_hash) {
                return &entries_[i];
            }
        }
        if (count_ >= kCapacity) {
            return nullptr;
        }
        Entry& slot = entries_[count_++];
        slot = Entry{};
        slot.key_hash = key_hash;
        return &slot;
    }

    std::array<Entry, kCapacity> entries_{};
    usize count_ = 0;
};

static_assert(std::is_trivially_copyable_v<Blackboard>, "Blackboard must be trivially copyable");

// ============================================================================
// Behavior Tree (Flat Index-Based Arena, Zero Raw Heap Allocations)
// ============================================================================

enum class BtStatus : u8 {
    Success = 0,
    Failure = 1,
    Running = 2,
};

enum class BtNodeType : u8 {
    Sequence = 0,
    Selector = 1,
    Parallel = 2,
    Inverter = 3,
    Repeater = 4,
    Cooldown = 5,
    Condition = 6,
    Action = 7,
};

enum class ParallelPolicy : u8 {
    RequireAll = 0,
    RequireOne = 1,
};

using BtNodeId = u32;
inline constexpr BtNodeId kInvalidNodeId = 0xFFFFFFFFu;

using BtConditionFn = std::function<bool(const Blackboard&)>;
using BtActionFn = std::function<BtStatus(Blackboard&, f32)>;

struct BtNode {
    BtNodeType type = BtNodeType::Action;
    ParallelPolicy parallel_policy = ParallelPolicy::RequireAll;
    bool stop_on_failure = true;

    std::vector<BtNodeId> children;

    // Runtime state for composite / decorator nodes
    usize running_child = 0;
    i32 repeat_count = 1;       // <= 0 means repeat indefinitely
    i32 current_repeats = 0;
    f32 cooldown_duration = 0.0f;
    f32 cooldown_remaining = 0.0f;

    // Leaf callbacks
    BtConditionFn condition_fn;
    BtActionFn action_fn;
};

class BehaviorTree {
public:
    static constexpr u32 kMaxEvalDepth = 64;

    BehaviorTree() = default;

    BtNodeId add_sequence(std::initializer_list<BtNodeId> children = {}) {
        BtNode node{};
        node.type = BtNodeType::Sequence;
        node.children.assign(children.begin(), children.end());
        return push_node(std::move(node));
    }

    BtNodeId add_selector(std::initializer_list<BtNodeId> children = {}) {
        BtNode node{};
        node.type = BtNodeType::Selector;
        node.children.assign(children.begin(), children.end());
        return push_node(std::move(node));
    }

    BtNodeId add_parallel(
        ParallelPolicy policy = ParallelPolicy::RequireAll,
        std::initializer_list<BtNodeId> children = {}) {
        BtNode node{};
        node.type = BtNodeType::Parallel;
        node.parallel_policy = policy;
        node.children.assign(children.begin(), children.end());
        return push_node(std::move(node));
    }

    BtNodeId add_inverter(BtNodeId child = kInvalidNodeId) {
        BtNode node{};
        node.type = BtNodeType::Inverter;
        if (child != kInvalidNodeId) {
            node.children.push_back(child);
        }
        return push_node(std::move(node));
    }

    BtNodeId add_repeater(BtNodeId child, i32 repeat_count = 1, bool stop_on_failure = true) {
        BtNode node{};
        node.type = BtNodeType::Repeater;
        node.repeat_count = repeat_count;
        node.stop_on_failure = stop_on_failure;
        if (child != kInvalidNodeId) {
            node.children.push_back(child);
        }
        return push_node(std::move(node));
    }

    BtNodeId add_cooldown(BtNodeId child, f32 duration_sec) {
        BtNode node{};
        node.type = BtNodeType::Cooldown;
        node.cooldown_duration = (std::isfinite(duration_sec) && duration_sec > 0.0f) ? duration_sec : 0.0f;
        node.cooldown_remaining = 0.0f;
        if (child != kInvalidNodeId) {
            node.children.push_back(child);
        }
        return push_node(std::move(node));
    }

    BtNodeId add_condition(BtConditionFn fn) {
        BtNode node{};
        node.type = BtNodeType::Condition;
        node.condition_fn = std::move(fn);
        return push_node(std::move(node));
    }

    BtNodeId add_action(BtActionFn fn) {
        BtNode node{};
        node.type = BtNodeType::Action;
        node.action_fn = std::move(fn);
        return push_node(std::move(node));
    }

    bool add_child(BtNodeId parent, BtNodeId child) {
        if (parent >= nodes_.size() || child >= nodes_.size() || parent == child) {
            return false;
        }
        nodes_[parent].children.push_back(child);
        return true;
    }

    void set_root(BtNodeId root_id) noexcept { root_ = root_id; }
    BtNodeId root() const noexcept { return root_; }
    usize node_count() const noexcept { return nodes_.size(); }

    const BtNode* get_node(BtNodeId id) const noexcept {
        return (id < nodes_.size()) ? &nodes_[id] : nullptr;
    }

    void reset() noexcept {
        for (BtNode& n : nodes_) {
            n.running_child = 0;
            n.current_repeats = 0;
            n.cooldown_remaining = 0.0f;
        }
    }

    BtStatus tick(Blackboard& bb, f32 dt) {
        const f32 safe_dt = (std::isfinite(dt) && dt > 0.0f) ? dt : 0.0f;
        // Advance all cooldown timers deterministically before tree evaluation.
        if (safe_dt > 0.0f) {
            for (BtNode& n : nodes_) {
                if (n.type == BtNodeType::Cooldown && n.cooldown_remaining > 0.0f) {
                    n.cooldown_remaining -= safe_dt;
                    if (n.cooldown_remaining < 0.0f) {
                        n.cooldown_remaining = 0.0f;
                    }
                }
            }
        }
        if (root_ >= nodes_.size()) {
            return BtStatus::Failure;
        }
        return tick_node(root_, bb, safe_dt, 0u);
    }

private:
    BtNodeId push_node(BtNode&& node) {
        const BtNodeId id = static_cast<BtNodeId>(nodes_.size());
        nodes_.push_back(std::move(node));
        if (root_ == kInvalidNodeId) {
            root_ = id;
        }
        return id;
    }

    BtStatus tick_node(BtNodeId id, Blackboard& bb, f32 dt, u32 depth) {
        if (id >= nodes_.size() || depth >= kMaxEvalDepth) {
            return BtStatus::Failure;
        }

        // Access by index rather than holding a reference across recursive calls.
        const BtNodeType type = nodes_[id].type;

        switch (type) {
            case BtNodeType::Sequence: {
                const usize child_count = nodes_[id].children.size();
                if (child_count == 0) {
                    return BtStatus::Success;
                }
                usize start = nodes_[id].running_child;
                if (start >= child_count) {
                    start = 0;
                }
                for (usize i = start; i < child_count; ++i) {
                    const BtNodeId child_id = nodes_[id].children[i];
                    const BtStatus st = tick_node(child_id, bb, dt, depth + 1u);
                    if (st == BtStatus::Running) {
                        nodes_[id].running_child = i;
                        return BtStatus::Running;
                    }
                    if (st == BtStatus::Failure) {
                        nodes_[id].running_child = 0;
                        return BtStatus::Failure;
                    }
                }
                nodes_[id].running_child = 0;
                return BtStatus::Success;
            }

            case BtNodeType::Selector: {
                const usize child_count = nodes_[id].children.size();
                if (child_count == 0) {
                    return BtStatus::Failure;
                }
                usize start = nodes_[id].running_child;
                if (start >= child_count) {
                    start = 0;
                }
                for (usize i = start; i < child_count; ++i) {
                    const BtNodeId child_id = nodes_[id].children[i];
                    const BtStatus st = tick_node(child_id, bb, dt, depth + 1u);
                    if (st == BtStatus::Running) {
                        nodes_[id].running_child = i;
                        return BtStatus::Running;
                    }
                    if (st == BtStatus::Success) {
                        nodes_[id].running_child = 0;
                        return BtStatus::Success;
                    }
                }
                nodes_[id].running_child = 0;
                return BtStatus::Failure;
            }

            case BtNodeType::Parallel: {
                const usize child_count = nodes_[id].children.size();
                if (child_count == 0) {
                    return BtStatus::Success;
                }
                const ParallelPolicy policy = nodes_[id].parallel_policy;
                usize successes = 0;
                usize failures = 0;
                for (usize i = 0; i < child_count; ++i) {
                    const BtNodeId child_id = nodes_[id].children[i];
                    const BtStatus st = tick_node(child_id, bb, dt, depth + 1u);
                    if (st == BtStatus::Success) {
                        ++successes;
                    } else if (st == BtStatus::Failure) {
                        ++failures;
                    }
                }
                if (policy == ParallelPolicy::RequireAll) {
                    if (failures > 0) {
                        return BtStatus::Failure;
                    }
                    if (successes == child_count) {
                        return BtStatus::Success;
                    }
                    return BtStatus::Running;
                }
                // ParallelPolicy::RequireOne
                if (successes > 0) {
                    return BtStatus::Success;
                }
                if (failures == child_count) {
                    return BtStatus::Failure;
                }
                return BtStatus::Running;
            }

            case BtNodeType::Inverter: {
                if (nodes_[id].children.empty()) {
                    return BtStatus::Failure;
                }
                const BtStatus st = tick_node(nodes_[id].children[0], bb, dt, depth + 1u);
                if (st == BtStatus::Success) {
                    return BtStatus::Failure;
                }
                if (st == BtStatus::Failure) {
                    return BtStatus::Success;
                }
                return BtStatus::Running;
            }

            case BtNodeType::Repeater: {
                if (nodes_[id].children.empty()) {
                    return BtStatus::Failure;
                }
                const BtStatus st = tick_node(nodes_[id].children[0], bb, dt, depth + 1u);
                if (st == BtStatus::Running) {
                    return BtStatus::Running;
                }
                if (st == BtStatus::Failure && nodes_[id].stop_on_failure) {
                    nodes_[id].current_repeats = 0;
                    return BtStatus::Failure;
                }
                if (nodes_[id].repeat_count > 0) {
                    ++nodes_[id].current_repeats;
                    if (nodes_[id].current_repeats >= nodes_[id].repeat_count) {
                        nodes_[id].current_repeats = 0;
                        return BtStatus::Success;
                    }
                }
                return BtStatus::Running;
            }

            case BtNodeType::Cooldown: {
                if (nodes_[id].children.empty()) {
                    return BtStatus::Failure;
                }
                if (nodes_[id].cooldown_remaining > 0.0f) {
                    return BtStatus::Failure;
                }
                const BtStatus st = tick_node(nodes_[id].children[0], bb, dt, depth + 1u);
                if (st == BtStatus::Success) {
                    nodes_[id].cooldown_remaining = nodes_[id].cooldown_duration;
                }
                return st;
            }

            case BtNodeType::Condition: {
                if (!nodes_[id].condition_fn) {
                    return BtStatus::Failure;
                }
                return nodes_[id].condition_fn(bb) ? BtStatus::Success : BtStatus::Failure;
            }

            case BtNodeType::Action: {
                if (!nodes_[id].action_fn) {
                    return BtStatus::Failure;
                }
                return nodes_[id].action_fn(bb, dt);
            }
        }
        return BtStatus::Failure;
    }

    std::vector<BtNode> nodes_;
    BtNodeId root_ = kInvalidNodeId;
};

// ============================================================================
// Utility AI (Response Curves + Weighted Considerations)
// ============================================================================

enum class CurveType : u8 {
    Linear = 0,
    Quadratic = 1,
    Logistic = 2,
    Inverse = 3,
};

struct ResponseCurve {
    CurveType type = CurveType::Linear;
    f32 slope = 1.0f;
    f32 exponent = 2.0f;
    f32 x_shift = 0.0f;
    f32 y_shift = 0.0f;

    static constexpr ResponseCurve linear(f32 slope_ = 1.0f, f32 x_shift_ = 0.0f, f32 y_shift_ = 0.0f) noexcept {
        return {CurveType::Linear, slope_, 1.0f, x_shift_, y_shift_};
    }

    static constexpr ResponseCurve quadratic(
        f32 exponent_ = 2.0f,
        f32 slope_ = 1.0f,
        f32 x_shift_ = 0.0f,
        f32 y_shift_ = 0.0f) noexcept {
        return {CurveType::Quadratic, slope_, exponent_, x_shift_, y_shift_};
    }

    static constexpr ResponseCurve logistic(
        f32 steepness = 10.0f,
        f32 midpoint = 0.5f,
        f32 y_shift_ = 0.0f) noexcept {
        return {CurveType::Logistic, 1.0f, steepness, midpoint, y_shift_};
    }

    static constexpr ResponseCurve inverse(f32 slope_ = 1.0f, f32 x_shift_ = 0.0f, f32 y_shift_ = 0.0f) noexcept {
        return {CurveType::Inverse, slope_, 1.0f, x_shift_, y_shift_};
    }

    f32 evaluate(f32 raw_x) const noexcept {
        const f32 x = clamp_f32(sanitize_f32(raw_x, 0.0f), 0.0f, 1.0f);
        f32 y = 0.0f;
        switch (type) {
            case CurveType::Linear:
                y = slope * (x - x_shift) + y_shift;
                break;

            case CurveType::Quadratic: {
                const f32 base = clamp_f32(x - x_shift, 0.0f, 1.0f);
                const f32 exp_val = (std::isfinite(exponent) && exponent >= 0.0f) ? exponent : 1.0f;
                y = slope * std::pow(base, exp_val) + y_shift;
                break;
            }

            case CurveType::Logistic: {
                const f32 arg = clamp_f32(-slope * exponent * (x - x_shift), -40.0f, 40.0f);
                y = (1.0f / (1.0f + std::exp(arg))) + y_shift;
                break;
            }

            case CurveType::Inverse:
                y = 1.0f - (slope * (x - x_shift) + y_shift);
                break;
        }
        return clamp_f32(sanitize_f32(y, 0.0f), 0.0f, 1.0f);
    }
};

using ActionId = u32;
inline constexpr ActionId kInvalidActionId = 0xFFFFFFFFu;

struct Consideration {
    u64 bb_key_hash = 0;
    f32 min_input = 0.0f;
    f32 max_input = 1.0f;
    f32 weight = 1.0f;
    f32 default_input = 0.0f;
    ResponseCurve curve{};

    static constexpr Consideration make(
        std::string_view bb_key,
        f32 min_val,
        f32 max_val,
        ResponseCurve curve_,
        f32 weight_ = 1.0f,
        f32 default_val = 0.0f) noexcept {
        Consideration c{};
        c.bb_key_hash = hash_bb_key(bb_key);
        c.min_input = min_val;
        c.max_input = max_val;
        c.weight = weight_;
        c.default_input = default_val;
        c.curve = curve_;
        return c;
    }
};

struct UtilityAction {
    ActionId id = kInvalidActionId;
    f32 base_weight = 1.0f;
    std::vector<Consideration> considerations;
};

class UtilityScorer {
public:
    UtilityScorer() = default;

    void add_action(ActionId id, std::initializer_list<Consideration> considerations, f32 base_weight = 1.0f) {
        UtilityAction act{};
        act.id = id;
        act.base_weight = (std::isfinite(base_weight) && base_weight > 0.0f) ? base_weight : 0.0f;
        act.considerations.assign(considerations.begin(), considerations.end());
        actions_.push_back(std::move(act));
    }

    void add_action(UtilityAction action) {
        if (!std::isfinite(action.base_weight) || action.base_weight < 0.0f) {
            action.base_weight = 0.0f;
        }
        actions_.push_back(std::move(action));
    }

    void clear() noexcept { actions_.clear(); }
    usize action_count() const noexcept { return actions_.size(); }

    static f32 score_action(const UtilityAction& action, const Blackboard& bb) noexcept {
        if (!std::isfinite(action.base_weight) || action.base_weight <= 0.0f) {
            return 0.0f;
        }
        if (action.considerations.empty()) {
            return action.base_weight;
        }
        f32 weighted_sum = 0.0f;
        f32 total_weight = 0.0f;
        for (const Consideration& c : action.considerations) {
            if (!std::isfinite(c.weight) || c.weight <= 0.0f) {
                continue;
            }
            const f32 raw = sanitize_f32(bb.get_scalar_hashed(c.bb_key_hash, c.default_input), c.default_input);
            const f32 span = c.max_input - c.min_input;
            const f32 norm = (std::isfinite(span) && span > 1e-12f)
                ? clamp_f32((raw - c.min_input) / span, 0.0f, 1.0f)
                : 0.0f;
            const f32 curved = c.curve.evaluate(norm);
            weighted_sum += curved * c.weight;
            total_weight += c.weight;
        }
        if (total_weight <= 0.0f) {
            return 0.0f;
        }
        const f32 score = action.base_weight * (weighted_sum / total_weight);
        return sanitize_f32(score, 0.0f);
    }

    f32 evaluate_action(ActionId id, const Blackboard& bb) const noexcept {
        for (const UtilityAction& act : actions_) {
            if (act.id == id) {
                return score_action(act, bb);
            }
        }
        return 0.0f;
    }

    // Deterministic selection: ties break by earlier registration order.
    ActionId select_best(const Blackboard& bb) const noexcept {
        ActionId best_id = kInvalidActionId;
        f32 best_score = -1.0f;
        for (const UtilityAction& act : actions_) {
            const f32 s = score_action(act, bb);
            if (s > best_score) {
                best_score = s;
                best_id = act.id;
            }
        }
        return best_id;
    }

private:
    std::vector<UtilityAction> actions_;
};

// ============================================================================
// 2D / 3D Deterministic Steering Behaviors
// ============================================================================

namespace steering {

struct Neighbor {
    Vec3f position{};
    Vec3f velocity{};
};

struct WanderState {
    f32 angle = 0.0f;
    f32 pitch = 0.0f;
};

inline Vec3f seek(
    Vec3f position,
    Vec3f velocity,
    Vec3f target,
    f32 max_speed,
    f32 max_force) noexcept {
    if (!position.is_finite() || !velocity.is_finite() || !target.is_finite() ||
        !std::isfinite(max_speed) || !std::isfinite(max_force) ||
        max_speed <= 0.0f || max_force <= 0.0f) {
        return {};
    }
    const Vec3f to_target = target - position;
    if (to_target.length_sq() <= 1e-12f) {
        return {};
    }
    const Vec3f desired = to_target.normalized() * max_speed;
    return (desired - velocity).clamped_length(max_force);
}

inline Vec3f flee(
    Vec3f position,
    Vec3f velocity,
    Vec3f threat,
    f32 max_speed,
    f32 max_force) noexcept {
    if (!position.is_finite() || !velocity.is_finite() || !threat.is_finite() ||
        !std::isfinite(max_speed) || !std::isfinite(max_force) ||
        max_speed <= 0.0f || max_force <= 0.0f) {
        return {};
    }
    const Vec3f away = position - threat;
    if (away.length_sq() <= 1e-12f) {
        // Deterministic fallback direction when overlapping threat exactly.
        const Vec3f fallback = Vec3f{1.0f, 0.0f, 0.0f} * max_speed;
        return (fallback - velocity).clamped_length(max_force);
    }
    const Vec3f desired = away.normalized() * max_speed;
    return (desired - velocity).clamped_length(max_force);
}

inline Vec3f arrive(
    Vec3f position,
    Vec3f velocity,
    Vec3f target,
    f32 max_speed,
    f32 max_force,
    f32 slowing_radius) noexcept {
    if (!position.is_finite() || !velocity.is_finite() || !target.is_finite() ||
        !std::isfinite(max_speed) || !std::isfinite(max_force) ||
        max_speed <= 0.0f || max_force <= 0.0f) {
        return {};
    }
    const Vec3f to_target = target - position;
    const f32 dist = to_target.length();
    if (dist <= 1e-6f) {
        return (-velocity).clamped_length(max_force);
    }
    const f32 safe_radius = (std::isfinite(slowing_radius) && slowing_radius > 1e-6f) ? slowing_radius : 0.0f;
    const f32 target_speed = (safe_radius > 0.0f && dist < safe_radius)
        ? (max_speed * (dist / safe_radius))
        : max_speed;
    const Vec3f desired = (to_target / dist) * target_speed;
    return (desired - velocity).clamped_length(max_force);
}

inline Vec3f pursue(
    Vec3f position,
    Vec3f velocity,
    Vec3f target_pos,
    Vec3f target_vel,
    f32 max_speed,
    f32 max_force,
    f32 max_prediction_time = 2.0f) noexcept {
    if (!position.is_finite() || !velocity.is_finite() ||
        !target_pos.is_finite() || !target_vel.is_finite() ||
        !std::isfinite(max_speed) || !std::isfinite(max_force) ||
        max_speed <= 0.0f || max_force <= 0.0f) {
        return {};
    }
    const f32 safe_max_pred = (std::isfinite(max_prediction_time) && max_prediction_time > 0.0f)
        ? max_prediction_time
        : 0.0f;
    const f32 dist = (target_pos - position).length();
    const f32 speed = velocity.length();
    f32 prediction = safe_max_pred;
    if (speed > 1e-4f) {
        const f32 t = dist / speed;
        prediction = (t < safe_max_pred) ? t : safe_max_pred;
    }
    const Vec3f future_pos = target_pos + target_vel * prediction;
    return seek(position, velocity, future_pos, max_speed, max_force);
}

inline Vec3f evade(
    Vec3f position,
    Vec3f velocity,
    Vec3f threat_pos,
    Vec3f threat_vel,
    f32 max_speed,
    f32 max_force,
    f32 max_prediction_time = 2.0f) noexcept {
    if (!position.is_finite() || !velocity.is_finite() ||
        !threat_pos.is_finite() || !threat_vel.is_finite() ||
        !std::isfinite(max_speed) || !std::isfinite(max_force) ||
        max_speed <= 0.0f || max_force <= 0.0f) {
        return {};
    }
    const f32 safe_max_pred = (std::isfinite(max_prediction_time) && max_prediction_time > 0.0f)
        ? max_prediction_time
        : 0.0f;
    const f32 dist = (threat_pos - position).length();
    const f32 speed = velocity.length();
    f32 prediction = safe_max_pred;
    if (speed > 1e-4f) {
        const f32 t = dist / speed;
        prediction = (t < safe_max_pred) ? t : safe_max_pred;
    }
    const Vec3f future_pos = threat_pos + threat_vel * prediction;
    return flee(position, velocity, future_pos, max_speed, max_force);
}

inline Vec3f wander(
    Vec3f position,
    Vec3f velocity,
    f32 max_speed,
    f32 max_force,
    f32 circle_distance,
    f32 circle_radius,
    f32 jitter,
    WanderState& state,
    PCG32& rng,
    bool is_3d = false) noexcept {
    if (!position.is_finite() || !velocity.is_finite() ||
        !std::isfinite(max_speed) || !std::isfinite(max_force) ||
        max_speed <= 0.0f || max_force <= 0.0f) {
        return {};
    }
    const f32 safe_dist = (std::isfinite(circle_distance) && circle_distance >= 0.0f) ? circle_distance : 0.0f;
    const f32 safe_rad = (std::isfinite(circle_radius) && circle_radius >= 0.0f) ? circle_radius : 0.0f;
    const f32 safe_jit = (std::isfinite(jitter) && jitter >= 0.0f) ? jitter : 0.0f;

    state.angle = sanitize_f32(state.angle, 0.0f) + rng.range_f32(-safe_jit, safe_jit);
    if (state.angle > kPi) {
        state.angle -= kTwoPi;
    } else if (state.angle < -kPi) {
        state.angle += kTwoPi;
    }

    Vec3f offset{};
    if (is_3d) {
        state.pitch = clamp_f32(
            sanitize_f32(state.pitch, 0.0f) + rng.range_f32(-safe_jit, safe_jit),
            -kPi * 0.45f,
            kPi * 0.45f);
        const f32 cos_p = std::cos(state.pitch);
        offset = {
            std::cos(state.angle) * cos_p * safe_rad,
            std::sin(state.angle) * cos_p * safe_rad,
            std::sin(state.pitch) * safe_rad,
        };
    } else {
        offset = {
            std::cos(state.angle) * safe_rad,
            std::sin(state.angle) * safe_rad,
            0.0f,
        };
    }

    Vec3f forward = velocity.normalized();
    if (forward.length_sq() <= 1e-12f) {
        forward = {1.0f, 0.0f, 0.0f};
    }
    const Vec3f target = position + forward * safe_dist + offset;
    return seek(position, velocity, target, max_speed, max_force);
}

inline Vec3f separation(
    Vec3f position,
    Vec3f velocity,
    const Neighbor* neighbors,
    usize count,
    f32 desired_separation,
    f32 max_speed,
    f32 max_force) noexcept {
    if (!neighbors || count == 0 || !position.is_finite() || !velocity.is_finite() ||
        !std::isfinite(desired_separation) || desired_separation <= 0.0f ||
        !std::isfinite(max_speed) || max_speed <= 0.0f ||
        !std::isfinite(max_force) || max_force <= 0.0f) {
        return {};
    }
    const f32 sep_sq = desired_separation * desired_separation;
    Vec3f sum{};
    usize hits = 0;
    for (usize i = 0; i < count; ++i) {
        if (!neighbors[i].position.is_finite()) {
            continue;
        }
        const Vec3f diff = position - neighbors[i].position;
        const f32 dsq = diff.length_sq();
        if (dsq > 1e-12f && dsq < sep_sq) {
            const f32 d = std::sqrt(dsq);
            sum += (diff / d) / d;
            ++hits;
        }
    }
    if (hits == 0) {
        return {};
    }
    const Vec3f avg = sum / static_cast<f32>(hits);
    if (avg.length_sq() <= 1e-12f) {
        return {};
    }
    const Vec3f desired = avg.normalized() * max_speed;
    return (desired - velocity).clamped_length(max_force);
}

inline Vec3f separation(
    Vec3f position,
    Vec3f velocity,
    std::span<const Neighbor> neighbors,
    f32 desired_separation,
    f32 max_speed,
    f32 max_force) noexcept {
    return separation(position, velocity, neighbors.data(), neighbors.size(), desired_separation, max_speed, max_force);
}

inline Vec3f alignment(
    Vec3f position,
    Vec3f velocity,
    const Neighbor* neighbors,
    usize count,
    f32 neighbor_radius,
    f32 max_speed,
    f32 max_force) noexcept {
    if (!neighbors || count == 0 || !position.is_finite() || !velocity.is_finite() ||
        !std::isfinite(neighbor_radius) || neighbor_radius <= 0.0f ||
        !std::isfinite(max_speed) || max_speed <= 0.0f ||
        !std::isfinite(max_force) || max_force <= 0.0f) {
        return {};
    }
    const f32 rad_sq = neighbor_radius * neighbor_radius;
    Vec3f sum_vel{};
    usize hits = 0;
    for (usize i = 0; i < count; ++i) {
        if (!neighbors[i].position.is_finite() || !neighbors[i].velocity.is_finite()) {
            continue;
        }
        const f32 dsq = (position - neighbors[i].position).length_sq();
        if (dsq > 1e-12f && dsq < rad_sq) {
            sum_vel += neighbors[i].velocity;
            ++hits;
        }
    }
    if (hits == 0) {
        return {};
    }
    const Vec3f avg_vel = sum_vel / static_cast<f32>(hits);
    if (avg_vel.length_sq() <= 1e-12f) {
        return {};
    }
    const Vec3f desired = avg_vel.normalized() * max_speed;
    return (desired - velocity).clamped_length(max_force);
}

inline Vec3f alignment(
    Vec3f position,
    Vec3f velocity,
    std::span<const Neighbor> neighbors,
    f32 neighbor_radius,
    f32 max_speed,
    f32 max_force) noexcept {
    return alignment(position, velocity, neighbors.data(), neighbors.size(), neighbor_radius, max_speed, max_force);
}

inline Vec3f cohesion(
    Vec3f position,
    Vec3f velocity,
    const Neighbor* neighbors,
    usize count,
    f32 neighbor_radius,
    f32 max_speed,
    f32 max_force) noexcept {
    if (!neighbors || count == 0 || !position.is_finite() || !velocity.is_finite() ||
        !std::isfinite(neighbor_radius) || neighbor_radius <= 0.0f ||
        !std::isfinite(max_speed) || max_speed <= 0.0f ||
        !std::isfinite(max_force) || max_force <= 0.0f) {
        return {};
    }
    const f32 rad_sq = neighbor_radius * neighbor_radius;
    Vec3f sum_pos{};
    usize hits = 0;
    for (usize i = 0; i < count; ++i) {
        if (!neighbors[i].position.is_finite()) {
            continue;
        }
        const f32 dsq = (position - neighbors[i].position).length_sq();
        if (dsq > 1e-12f && dsq < rad_sq) {
            sum_pos += neighbors[i].position;
            ++hits;
        }
    }
    if (hits == 0) {
        return {};
    }
    const Vec3f center = sum_pos / static_cast<f32>(hits);
    return seek(position, velocity, center, max_speed, max_force);
}

inline Vec3f cohesion(
    Vec3f position,
    Vec3f velocity,
    std::span<const Neighbor> neighbors,
    f32 neighbor_radius,
    f32 max_speed,
    f32 max_force) noexcept {
    return cohesion(position, velocity, neighbors.data(), neighbors.size(), neighbor_radius, max_speed, max_force);
}

}  // namespace steering

}  // namespace geai::ai_behav
