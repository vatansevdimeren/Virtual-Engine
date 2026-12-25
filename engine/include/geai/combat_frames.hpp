#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/types.hpp"

#include <array>
#include <cmath>
#include <type_traits>

namespace geai::combat {

// ============================================================================
// Constants & Internal Math Helpers
// ============================================================================

inline constexpr u32 kNoCancel = 0xFFFFFFFFu;

namespace detail {

inline bool is_finite_vec3(gpu::Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline f32 sanitize_non_negative(f32 v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) {
        return 0.0f;
    }
    return v;
}

inline f32 clamp_01(f32 v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) {
        return 0.0f;
    }
    if (v >= 1.0f) {
        return 1.0f;
    }
    return v;
}

inline gpu::Vec3 normalize_or_default(gpu::Vec3 v, gpu::Vec3 fallback) noexcept {
    if (!is_finite_vec3(v)) {
        return fallback;
    }
    const f32 len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (!std::isfinite(len_sq) || len_sq <= 1e-12f) {
        return fallback;
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    return {v.x * inv_len, v.y * inv_len, v.z * inv_len};
}

}  // namespace detail

// ============================================================================
// Ring InputBuffer (Fixed-Capacity 32 Ticks)
// ============================================================================

struct InputSample {
    u64 tick = 0u;
    u32 buttons = 0u;
    u32 pressed = 0u;
    bool valid = false;
};

class InputBuffer {
public:
    static constexpr usize kCapacity = 32u;

    constexpr InputBuffer() noexcept = default;

    void clear() noexcept {
        samples_ = {};
        write_index_ = 0u;
        count_ = 0u;
        prev_buttons_ = 0u;
        has_prev_ = false;
    }

    // Record the button bitmask for `tick`. Newly pressed bits (rising edge) are
    // computed against the previous sample so held buttons do not re-trigger.
    void push(u64 tick, u32 buttons) noexcept {
        const u32 newly_pressed = has_prev_ ? (buttons & ~prev_buttons_) : buttons;
        prev_buttons_ = buttons;
        has_prev_ = true;

        InputSample& slot = samples_[write_index_];
        slot.tick = tick;
        slot.buttons = buttons;
        slot.pressed = newly_pressed;
        slot.valid = true;

        write_index_ = (write_index_ + 1u) % kCapacity;
        if (count_ < kCapacity) {
            ++count_;
        }
    }

    // Returns true if all bits in `button_mask` were newly pressed on some tick
    // within `[current_tick - window_ticks, current_tick]` and consumes those
    // bits from the earliest matching sample so the input cannot double-fire.
    bool consume_pressed(u64 current_tick, u32 button_mask, u32 window_ticks) noexcept {
        if (button_mask == 0u || count_ == 0u) {
            return false;
        }

        const usize start_index = (count_ == kCapacity) ? write_index_ : 0u;
        const u64 max_age = static_cast<u64>(window_ticks);

        for (usize i = 0u; i < count_; ++i) {
            const usize idx = (start_index + i) % kCapacity;
            InputSample& sample = samples_[idx];
            if (!sample.valid) {
                continue;
            }
            if (sample.tick > current_tick) {
                continue;
            }
            if ((current_tick - sample.tick) > max_age) {
                continue;
            }
            if ((sample.pressed & button_mask) == button_mask) {
                sample.pressed &= ~button_mask;
                return true;
            }
        }
        return false;
    }

    bool is_held(u32 button_mask) const noexcept {
        return has_prev_ && button_mask != 0u && ((prev_buttons_ & button_mask) == button_mask);
    }

    u32 held_buttons() const noexcept { return has_prev_ ? prev_buttons_ : 0u; }
    usize size() const noexcept { return count_; }
    static constexpr usize capacity() noexcept { return kCapacity; }

private:
    std::array<InputSample, kCapacity> samples_{};
    usize write_index_ = 0u;
    usize count_ = 0u;
    u32 prev_buttons_ = 0u;
    bool has_prev_ = false;
};

static_assert(std::is_trivially_copyable_v<InputBuffer>, "InputBuffer must be trivially copyable");

// ============================================================================
// Frame-Exact MoveData & MoveRunner
// ============================================================================

enum class MovePhase : u8 {
    Idle = 0,
    Startup,
    Active,
    Recovery,
};

struct MoveData {
    u32 id = 0u;
    u32 startup_frames = 0u;
    u32 active_frames = 0u;
    u32 recovery_frames = 0u;
    u32 cancel_start_frame = kNoCancel;
    u32 hitstop_frames = 0u;
    f32 damage = 0.0f;
    f32 knockback = 0.0f;
    gpu::Vec3 box_offset{};
    gpu::Vec3 box_half_extents{};

    constexpr u32 total_frames() const noexcept {
        return startup_frames + active_frames + recovery_frames;
    }
};

static_assert(std::is_trivially_copyable_v<MoveData>, "MoveData must be trivially copyable");

class MoveRunner {
public:
    static constexpr usize kMaxHitTargets = 32u;

    constexpr MoveRunner() noexcept = default;

    void reset() noexcept {
        move_ = {};
        frame_ = 0u;
        running_ = false;
        hit_target_count_ = 0u;
    }

    // Begin executing `move` at frame 0 and clear per-swing hit tracking.
    // Moves with 0 total frames immediately remain Idle.
    void start_move(const MoveData& move) noexcept {
        move_ = move;
        frame_ = 0u;
        hit_target_count_ = 0u;
        running_ = (move_.total_frames() > 0u);
    }

    // Advance by exactly 1 simulation frame. Transitions to Idle once all
    // startup + active + recovery frames have elapsed.
    void tick() noexcept {
        if (!running_) {
            return;
        }
        ++frame_;
        if (frame_ >= move_.total_frames()) {
            frame_ = 0u;
            running_ = false;
            hit_target_count_ = 0u;
        }
    }

    MovePhase phase() const noexcept {
        if (!running_) {
            return MovePhase::Idle;
        }
        if (frame_ < move_.startup_frames) {
            return MovePhase::Startup;
        }
        const u32 active_end = move_.startup_frames + move_.active_frames;
        if (frame_ < active_end) {
            return MovePhase::Active;
        }
        return MovePhase::Recovery;
    }

    u32 current_frame() const noexcept { return running_ ? frame_ : 0u; }

    bool is_active() const noexcept { return phase() == MovePhase::Active; }

    // True when Idle or once `current_frame()` reaches `cancel_start_frame`.
    bool can_cancel() const noexcept {
        if (!running_) {
            return true;
        }
        return frame_ >= move_.cancel_start_frame;
    }

    bool has_hit_target(u32 target_id) const noexcept {
        for (u32 i = 0u; i < hit_target_count_; ++i) {
            if (hit_targets_[i] == target_id) {
                return true;
            }
        }
        return false;
    }

    // Records `target_id` as hit on the current swing. Returns true if newly
    // recorded, false if already hit or capacity reached.
    bool mark_hit_target(u32 target_id) noexcept {
        if (has_hit_target(target_id)) {
            return false;
        }
        if (hit_target_count_ >= static_cast<u32>(kMaxHitTargets)) {
            return false;
        }
        hit_targets_[hit_target_count_] = target_id;
        ++hit_target_count_;
        return true;
    }

    const MoveData& active_move() const noexcept { return move_; }
    u32 move_id() const noexcept { return running_ ? move_.id : 0u; }
    u32 hit_target_count() const noexcept { return hit_target_count_; }

private:
    MoveData move_{};
    u32 frame_ = 0u;
    bool running_ = false;
    std::array<u32, kMaxHitTargets> hit_targets_{};
    u32 hit_target_count_ = 0u;
};

static_assert(std::is_trivially_copyable_v<MoveRunner>, "MoveRunner must be trivially copyable");

// ============================================================================
// Hitbox3D / Hurtbox3D & Deterministic Hit Resolution
// ============================================================================

enum class HitOutcome : u8 {
    None = 0,
    Hit,
    Blocked,
    Parried,
    Invulnerable,
};

struct Hitbox3D {
    u32 owner_id = 0u;
    gpu::Vec3 center{};
    gpu::Vec3 half_extents{};
    f32 damage = 0.0f;
    f32 knockback = 0.0f;
    u32 hitstop_frames = 0u;
    gpu::Vec3 knockback_dir{};
    f32 chip_damage_ratio = 0.2f;
    f32 block_knockback_scale = 0.5f;

    static Hitbox3D from_move(u32 owner_id_, gpu::Vec3 attacker_pos, f32 facing_sign,
                              const MoveData& move) noexcept {
        const f32 sign = (facing_sign < 0.0f) ? -1.0f : 1.0f;
        Hitbox3D hb{};
        hb.owner_id = owner_id_;
        hb.center = {
            attacker_pos.x + move.box_offset.x * sign,
            attacker_pos.y + move.box_offset.y,
            attacker_pos.z + move.box_offset.z,
        };
        hb.half_extents = move.box_half_extents;
        hb.damage = move.damage;
        hb.knockback = move.knockback;
        hb.hitstop_frames = move.hitstop_frames;
        hb.knockback_dir = {sign, 0.0f, 0.0f};
        return hb;
    }
};

struct Hurtbox3D {
    u32 owner_id = 0u;
    gpu::Vec3 center{};
    gpu::Vec3 half_extents{};
    u32 invuln_frames = 0u;
    bool guarding = false;
    u32 parry_window_frames = 0u;
};

struct HitResult {
    HitOutcome outcome = HitOutcome::None;
    f32 final_damage = 0.0f;
    u32 hitstop_frames = 0u;
    gpu::Vec3 knockback_vec{};
};

static_assert(std::is_trivially_copyable_v<Hitbox3D>, "Hitbox3D must be trivially copyable");
static_assert(std::is_trivially_copyable_v<Hurtbox3D>, "Hurtbox3D must be trivially copyable");
static_assert(std::is_trivially_copyable_v<HitResult>, "HitResult must be trivially copyable");

inline bool aabb_overlap_3d(gpu::Vec3 a_center, gpu::Vec3 a_half, gpu::Vec3 b_center,
                            gpu::Vec3 b_half) noexcept {
    if (!detail::is_finite_vec3(a_center) || !detail::is_finite_vec3(a_half) ||
        !detail::is_finite_vec3(b_center) || !detail::is_finite_vec3(b_half)) {
        return false;
    }
    if (a_half.x < 0.0f || a_half.y < 0.0f || a_half.z < 0.0f ||
        b_half.x < 0.0f || b_half.y < 0.0f || b_half.z < 0.0f) {
        return false;
    }

    return std::fabs(a_center.x - b_center.x) <= (a_half.x + b_half.x) &&
           std::fabs(a_center.y - b_center.y) <= (a_half.y + b_half.y) &&
           std::fabs(a_center.z - b_center.z) <= (a_half.z + b_half.z);
}

// Deterministic 3D AABB hit resolution.
// Precedence on overlap: Invulnerable (i-frames) > Parried > Blocked > Hit.
inline HitResult resolve_hit(const Hitbox3D& hitbox, const Hurtbox3D& hurtbox) noexcept {
    HitResult result{};

    if (hitbox.owner_id != 0u && hitbox.owner_id == hurtbox.owner_id) {
        return result;
    }
    if (!aabb_overlap_3d(hitbox.center, hitbox.half_extents, hurtbox.center,
                         hurtbox.half_extents)) {
        return result;
    }

    if (hurtbox.invuln_frames > 0u) {
        result.outcome = HitOutcome::Invulnerable;
        return result;
    }

    if (hurtbox.parry_window_frames > 0u) {
        result.outcome = HitOutcome::Parried;
        result.final_damage = 0.0f;
        result.hitstop_frames = hitbox.hitstop_frames;
        result.knockback_vec = {0.0f, 0.0f, 0.0f};
        return result;
    }

    const gpu::Vec3 delta{
        hurtbox.center.x - hitbox.center.x,
        hurtbox.center.y - hitbox.center.y,
        hurtbox.center.z - hitbox.center.z,
    };
    const gpu::Vec3 fallback_dir = detail::normalize_or_default(delta, {1.0f, 0.0f, 0.0f});
    const gpu::Vec3 dir = detail::normalize_or_default(hitbox.knockback_dir, fallback_dir);

    const f32 base_damage = detail::sanitize_non_negative(hitbox.damage);
    const f32 base_kb = detail::sanitize_non_negative(hitbox.knockback);

    if (hurtbox.guarding) {
        const f32 chip_ratio = detail::clamp_01(hitbox.chip_damage_ratio);
        const f32 block_kb_scale = detail::sanitize_non_negative(hitbox.block_knockback_scale);
        const f32 kb_mag = base_kb * block_kb_scale;

        result.outcome = HitOutcome::Blocked;
        result.final_damage = base_damage * chip_ratio;
        result.hitstop_frames = hitbox.hitstop_frames;
        result.knockback_vec = {dir.x * kb_mag, dir.y * kb_mag, dir.z * kb_mag};
        return result;
    }

    result.outcome = HitOutcome::Hit;
    result.final_damage = base_damage;
    result.hitstop_frames = hitbox.hitstop_frames;
    result.knockback_vec = {dir.x * base_kb, dir.y * base_kb, dir.z * base_kb};
    return result;
}

}  // namespace geai::combat
