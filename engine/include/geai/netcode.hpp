#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace geai::netcode {

// ============================================================================
// Constants & Checksum Helpers
// ============================================================================

inline constexpr u32 kMinPlayers = 2;
inline constexpr u32 kMaxPlayers = 8;
inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr f32 kTwoPi = 6.28318530717958647692f;

inline u64 compute_state_checksum(const u8* data, size_t len) noexcept {
    if (data == nullptr || len == 0) {
        return kFnv1aOffsetBasis64;
    }
    return fnv1a_64(data, len);
}

inline f32 wrap_angle_pi(f32 angle) noexcept {
    f32 r = std::fmod(angle + kPi, kTwoPi);
    if (r < 0.0f) {
        r += kTwoPi;
    }
    return r - kPi;
}

inline f32 lerp_angle_shortest(f32 from, f32 to, f32 t) noexcept {
    const f32 delta = wrap_angle_pi(to - from);
    return wrap_angle_pi(from + delta * t);
}

// ============================================================================
// Little-Endian Serialization Helpers
// ============================================================================

namespace detail {

inline void write_u16_le(u8* dst, u16 v) noexcept {
    dst[0] = static_cast<u8>(v & 0xFFu);
    dst[1] = static_cast<u8>((v >> 8u) & 0xFFu);
}

inline u16 read_u16_le(const u8* src) noexcept {
    return static_cast<u16>(static_cast<u16>(src[0]) | (static_cast<u16>(src[1]) << 8u));
}

inline void write_u32_le(u8* dst, u32 v) noexcept {
    dst[0] = static_cast<u8>(v & 0xFFu);
    dst[1] = static_cast<u8>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<u8>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<u8>((v >> 24u) & 0xFFu);
}

inline u32 read_u32_le(const u8* src) noexcept {
    return static_cast<u32>(src[0]) |
           (static_cast<u32>(src[1]) << 8u) |
           (static_cast<u32>(src[2]) << 16u) |
           (static_cast<u32>(src[3]) << 24u);
}

}  // namespace detail

// ============================================================================
// NetInputFrame (Deterministic Little-Endian Wire Format)
// ============================================================================

struct NetInputFrame {
    static constexpr size_t kSerializedSize = 16;

    u32 frame = 0;
    u32 player_id = 0;
    u32 buttons_mask = 0;
    i16 axis_x = 0;
    i16 axis_y = 0;

    constexpr bool operator==(const NetInputFrame& rhs) const noexcept {
        return frame == rhs.frame &&
               player_id == rhs.player_id &&
               buttons_mask == rhs.buttons_mask &&
               axis_x == rhs.axis_x &&
               axis_y == rhs.axis_y;
    }

    constexpr bool operator!=(const NetInputFrame& rhs) const noexcept {
        return !(*this == rhs);
    }

    constexpr bool same_payload(const NetInputFrame& rhs) const noexcept {
        return buttons_mask == rhs.buttons_mask &&
               axis_x == rhs.axis_x &&
               axis_y == rhs.axis_y;
    }

    bool serialize(u8* dst, size_t dst_size) const noexcept {
        if (dst == nullptr || dst_size < kSerializedSize) {
            return false;
        }
        detail::write_u32_le(dst + 0, frame);
        detail::write_u32_le(dst + 4, player_id);
        detail::write_u32_le(dst + 8, buttons_mask);
        detail::write_u16_le(dst + 12, static_cast<u16>(axis_x));
        detail::write_u16_le(dst + 14, static_cast<u16>(axis_y));
        return true;
    }

    std::vector<u8> serialize() const {
        std::vector<u8> buf(kSerializedSize);
        (void)serialize(buf.data(), buf.size());
        return buf;
    }

    bool deserialize(const u8* src, size_t src_size) noexcept {
        if (src == nullptr || src_size < kSerializedSize) {
            return false;
        }
        frame = detail::read_u32_le(src + 0);
        player_id = detail::read_u32_le(src + 4);
        buttons_mask = detail::read_u32_le(src + 8);
        axis_x = static_cast<i16>(detail::read_u16_le(src + 12));
        axis_y = static_cast<i16>(detail::read_u16_le(src + 14));
        return true;
    }

    static bool deserialize(const std::vector<u8>& buf, NetInputFrame& out) noexcept {
        return out.deserialize(buf.data(), buf.size());
    }
};

// ============================================================================
// StateSnapshot
// ============================================================================

struct StateSnapshot {
    u32 frame = 0;
    u64 checksum = kFnv1aOffsetBasis64;
    std::vector<u8> payload;
    bool valid = false;

    void update_checksum() noexcept {
        checksum = compute_state_checksum(payload.data(), payload.size());
    }
};

// ============================================================================
// RollbackSession
// ============================================================================

struct RollbackConfig {
    u32 max_rollback_frames = 16;
    u32 input_delay = 2;
    u32 player_count = 2;
};

class RollbackSession {
public:
    using SaveStateFn = std::function<void(std::vector<u8>& out_payload)>;
    using LoadStateFn = std::function<void(const std::vector<u8>& payload)>;
    using AdvanceFrameFn = std::function<void(u32 frame, const std::vector<NetInputFrame>& inputs)>;

    RollbackSession(RollbackConfig config,
                    SaveStateFn save_state,
                    LoadStateFn load_state,
                    AdvanceFrameFn advance_frame)
        : config_(sanitize_config(config)),
          save_state_(std::move(save_state)),
          load_state_(std::move(load_state)),
          advance_frame_(std::move(advance_frame)),
          ring_size_(std::max<u32>(config_.max_rollback_frames + config_.input_delay + 8u, 32u)),
          snapshots_(ring_size_),
          input_ring_(ring_size_),
          scratch_inputs_(config_.player_count) {
        for (auto& slot : input_ring_) {
            slot.entries.resize(config_.player_count);
        }
    }

    void reset() {
        current_frame_ = 0;
        dirty_ = false;
        earliest_dirty_frame_ = 0;
        rollback_count_ = 0;
        resimulated_frames_ = 0;
        desync_count_ = 0;
        for (auto& snap : snapshots_) {
            snap.valid = false;
            snap.frame = 0;
            snap.checksum = kFnv1aOffsetBasis64;
            snap.payload.clear();
        }
        for (auto& slot : input_ring_) {
            slot.valid = false;
            slot.frame = 0;
            for (auto& entry : slot.entries) {
                entry = PlayerInputEntry{};
            }
        }
    }

    // Schedules a local player input at `in.frame + config_.input_delay`.
    bool submit_local_input(u32 player_id, const NetInputFrame& in) {
        if (player_id >= config_.player_count) {
            return false;
        }
        const u32 target_frame = in.frame + config_.input_delay;
        NetInputFrame stamped = in;
        stamped.frame = target_frame;
        stamped.player_id = player_id;

        return record_authoritative_input(stamped);
    }

    // Records an authoritative remote input for its exact simulation frame.
    // Returns true if a misprediction was detected for an already-simulated frame.
    bool receive_remote_input(const NetInputFrame& in) {
        if (in.player_id >= config_.player_count) {
            return false;
        }
        return record_authoritative_input(in);
    }

    void step_frame() {
        // 1. If a prior remote input mispredicted, roll back and resimulate to current_frame_.
        if (dirty_) {
            const u32 start_frame = earliest_dirty_frame_;
            const StateSnapshot* snap = find_snapshot(start_frame);
            if (snap != nullptr && load_state_) {
                load_state_(snap->payload);
                for (u32 f = start_frame; f < current_frame_; ++f) {
                    if (f > start_frame) {
                        save_snapshot_at(f);
                    }
                    gather_inputs_for_frame(f, scratch_inputs_);
                    store_simulated_inputs(f, scratch_inputs_);
                    if (advance_frame_) {
                        advance_frame_(f, scratch_inputs_);
                    }
                    ++resimulated_frames_;
                }
                ++rollback_count_;
            }
            dirty_ = false;
            earliest_dirty_frame_ = 0;
        }

        // 2. Save snapshot representing the exact state before advancing current_frame_.
        save_snapshot_at(current_frame_);

        // 3. Gather inputs (authoritative if present, else predicted from last known).
        gather_inputs_for_frame(current_frame_, scratch_inputs_);
        store_simulated_inputs(current_frame_, scratch_inputs_);

        // 4. Advance simulation by one deterministic tick.
        if (advance_frame_) {
            advance_frame_(current_frame_, scratch_inputs_);
        }
        ++current_frame_;
    }

    // Compares a remote checksum against our stored snapshot checksum at `frame`.
    // Returns true if matched. Returns false and increments desync_count on mismatch.
    bool confirm_checksum(u32 frame, u64 remote_checksum) noexcept {
        const StateSnapshot* snap = find_snapshot(frame);
        if (snap == nullptr) {
            return false;
        }
        if (snap->checksum != remote_checksum) {
            ++desync_count_;
            return false;
        }
        return true;
    }

    const StateSnapshot* get_snapshot(u32 frame) const noexcept {
        return find_snapshot(frame);
    }

    const RollbackConfig& config() const noexcept { return config_; }
    u32 current_frame() const noexcept { return current_frame_; }
    u64 rollback_count() const noexcept { return rollback_count_; }
    u64 resimulated_frames() const noexcept { return resimulated_frames_; }
    u64 desync_count() const noexcept { return desync_count_; }
    bool is_dirty() const noexcept { return dirty_; }
    u32 earliest_dirty_frame() const noexcept { return earliest_dirty_frame_; }

private:
    struct PlayerInputEntry {
        NetInputFrame authoritative{};
        bool has_authoritative = false;
        NetInputFrame simulated{};
        bool has_simulated = false;
    };

    struct FrameInputSlot {
        u32 frame = 0;
        bool valid = false;
        std::vector<PlayerInputEntry> entries;
    };

    static RollbackConfig sanitize_config(RollbackConfig cfg) noexcept {
        if (cfg.player_count < kMinPlayers) {
            cfg.player_count = kMinPlayers;
        } else if (cfg.player_count > kMaxPlayers) {
            cfg.player_count = kMaxPlayers;
        }
        if (cfg.max_rollback_frames == 0) {
            cfg.max_rollback_frames = 1;
        } else if (cfg.max_rollback_frames > 65536u) {
            cfg.max_rollback_frames = 65536u;
        }
        if (cfg.input_delay > 1024u) {
            cfg.input_delay = 1024u;
        }
        return cfg;
    }

    FrameInputSlot& get_or_reset_input_slot(u32 frame) noexcept {
        FrameInputSlot& slot = input_ring_[frame % ring_size_];
        if (!slot.valid || slot.frame != frame) {
            slot.frame = frame;
            slot.valid = true;
            for (auto& e : slot.entries) {
                e = PlayerInputEntry{};
            }
        }
        return slot;
    }

    const FrameInputSlot* find_input_slot(u32 frame) const noexcept {
        const FrameInputSlot& slot = input_ring_[frame % ring_size_];
        if (!slot.valid || slot.frame != frame) {
            return nullptr;
        }
        return &slot;
    }

    StateSnapshot* find_snapshot_mutable(u32 frame) noexcept {
        StateSnapshot& snap = snapshots_[frame % ring_size_];
        if (!snap.valid || snap.frame != frame) {
            return nullptr;
        }
        return &snap;
    }

    const StateSnapshot* find_snapshot(u32 frame) const noexcept {
        const StateSnapshot& snap = snapshots_[frame % ring_size_];
        if (!snap.valid || snap.frame != frame) {
            return nullptr;
        }
        return &snap;
    }

    void save_snapshot_at(u32 frame) {
        StateSnapshot& snap = snapshots_[frame % ring_size_];
        snap.frame = frame;
        snap.payload.clear();
        if (save_state_) {
            save_state_(snap.payload);
        }
        snap.update_checksum();
        snap.valid = true;
    }

    bool record_authoritative_input(const NetInputFrame& in) {
        const u32 target_frame = in.frame;

        // Ignore inputs that are strictly older than the rollback window.
        if (target_frame < current_frame_) {
            const u32 age = current_frame_ - target_frame;
            if (age > config_.max_rollback_frames) {
                return false;
            }
        } else if ((target_frame - current_frame_) >= (ring_size_ - config_.max_rollback_frames)) {
            // Reject far-future inputs that would alias modulo ring_size_ and
            // overwrite active rollback window slots.
            return false;
        }

        FrameInputSlot& slot = get_or_reset_input_slot(target_frame);
        PlayerInputEntry& entry = slot.entries[in.player_id];
        entry.authoritative = in;
        entry.has_authoritative = true;

        if (target_frame < current_frame_ && entry.has_simulated) {
            if (!entry.simulated.same_payload(in)) {
                if (find_snapshot(target_frame) != nullptr) {
                    if (!dirty_ || target_frame < earliest_dirty_frame_) {
                        earliest_dirty_frame_ = target_frame;
                    }
                    dirty_ = true;
                    return true;
                }
            }
        }
        return false;
    }

    NetInputFrame predict_input_for(u32 frame, u32 player_id) const noexcept {
        u32 remaining = std::min<u32>(frame, config_.max_rollback_frames);
        u32 probe = frame;
        while (remaining > 0) {
            --probe;
            --remaining;
            const FrameInputSlot* slot = find_input_slot(probe);
            if (slot != nullptr && slot->entries[player_id].has_authoritative) {
                NetInputFrame predicted = slot->entries[player_id].authoritative;
                predicted.frame = frame;
                predicted.player_id = player_id;
                return predicted;
            }
        }
        NetInputFrame zero{};
        zero.frame = frame;
        zero.player_id = player_id;
        return zero;
    }

    void gather_inputs_for_frame(u32 frame, std::vector<NetInputFrame>& out_inputs) const {
        const FrameInputSlot* slot = find_input_slot(frame);
        for (u32 p = 0; p < config_.player_count; ++p) {
            if (slot != nullptr && slot->entries[p].has_authoritative) {
                out_inputs[p] = slot->entries[p].authoritative;
            } else {
                out_inputs[p] = predict_input_for(frame, p);
            }
        }
    }

    void store_simulated_inputs(u32 frame, const std::vector<NetInputFrame>& inputs) noexcept {
        FrameInputSlot& slot = get_or_reset_input_slot(frame);
        for (u32 p = 0; p < config_.player_count; ++p) {
            slot.entries[p].simulated = inputs[p];
            slot.entries[p].has_simulated = true;
        }
    }

    RollbackConfig config_{};
    SaveStateFn save_state_{};
    LoadStateFn load_state_{};
    AdvanceFrameFn advance_frame_{};

    u32 ring_size_ = 32;
    u32 current_frame_ = 0;
    bool dirty_ = false;
    u32 earliest_dirty_frame_ = 0;

    u64 rollback_count_ = 0;
    u64 resimulated_frames_ = 0;
    u64 desync_count_ = 0;

    std::vector<StateSnapshot> snapshots_;
    std::vector<FrameInputSlot> input_ring_;
    std::vector<NetInputFrame> scratch_inputs_;
};

// ============================================================================
// SnapshotInterpolator (Client-Server Entity Transform Smoothing)
// ============================================================================

struct EntityPose {
    u32 entity_id = 0;
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
    f32 yaw = 0.0f;
};

class SnapshotInterpolator {
public:
    explicit SnapshotInterpolator(f64 max_extrapolation_seconds = 0.25,
                                  size_t max_snapshots = 64) noexcept
        : max_extrapolation_(max_extrapolation_seconds >= 0.0 ? max_extrapolation_seconds : 0.0),
          max_snapshots_(max_snapshots > 1 ? max_snapshots : 2) {}

    void clear() noexcept {
        snapshots_.clear();
    }

    size_t snapshot_count() const noexcept {
        return snapshots_.size();
    }

    f64 max_extrapolation() const noexcept {
        return max_extrapolation_;
    }

    void set_max_extrapolation(f64 seconds) noexcept {
        max_extrapolation_ = seconds >= 0.0 ? seconds : 0.0;
    }

    void push_snapshot(f64 server_time, std::vector<EntityPose> poses) {
        if (!std::isfinite(server_time)) {
            return;
        }
        std::sort(poses.begin(), poses.end(), [](const EntityPose& a, const EntityPose& b) {
            return a.entity_id < b.entity_id;
        });

        // Fast path: append at back.
        if (snapshots_.empty() || server_time > snapshots_.back().server_time) {
            snapshots_.push_back(TimedSnapshot{server_time, std::move(poses)});
        } else {
            auto it = std::lower_bound(
                snapshots_.begin(), snapshots_.end(), server_time,
                [](const TimedSnapshot& s, f64 t) { return s.server_time < t; });
            if (it != snapshots_.end() && std::abs(it->server_time - server_time) <= 1e-12) {
                it->poses = std::move(poses);
            } else {
                snapshots_.insert(it, TimedSnapshot{server_time, std::move(poses)});
            }
        }

        while (snapshots_.size() > max_snapshots_) {
            snapshots_.erase(snapshots_.begin());
        }
    }

    bool sample(f64 render_time, std::vector<EntityPose>& out_poses) const {
        out_poses.clear();
        if (!std::isfinite(render_time) || snapshots_.empty()) {
            return false;
        }
        if (snapshots_.size() == 1 || render_time <= snapshots_.front().server_time) {
            out_poses = snapshots_.front().poses;
            return true;
        }

        const TimedSnapshot& last = snapshots_.back();
        if (render_time >= last.server_time) {
            const TimedSnapshot& prev = snapshots_[snapshots_.size() - 2];
            const f64 dt = last.server_time - prev.server_time;
            const f64 extra = std::min(render_time - last.server_time, max_extrapolation_);
            if (dt > 1e-9 && extra > 0.0) {
                const f32 alpha = static_cast<f32>(extra / dt);
                interpolate_pair(prev.poses, last.poses, 1.0f + alpha, out_poses);
            } else {
                out_poses = last.poses;
            }
            return true;
        }

        auto upper = std::upper_bound(
            snapshots_.begin(), snapshots_.end(), render_time,
            [](f64 t, const TimedSnapshot& s) { return t < s.server_time; });
        const TimedSnapshot& b = *upper;
        const TimedSnapshot& a = *(upper - 1);
        const f64 dt = b.server_time - a.server_time;
        const f32 alpha = (dt > 1e-9) ? static_cast<f32>((render_time - a.server_time) / dt) : 0.0f;
        interpolate_pair(a.poses, b.poses, alpha, out_poses);
        return true;
    }

private:
    struct TimedSnapshot {
        f64 server_time = 0.0;
        std::vector<EntityPose> poses;
    };

    static const EntityPose* find_pose(const std::vector<EntityPose>& poses, u32 entity_id) noexcept {
        auto it = std::lower_bound(
            poses.begin(), poses.end(), entity_id,
            [](const EntityPose& p, u32 id) { return p.entity_id < id; });
        if (it != poses.end() && it->entity_id == entity_id) {
            return &(*it);
        }
        return nullptr;
    }

    static void interpolate_pair(const std::vector<EntityPose>& a_poses,
                                 const std::vector<EntityPose>& b_poses,
                                 f32 t,
                                 std::vector<EntityPose>& out_poses) {
        out_poses.reserve(b_poses.size());
        for (const EntityPose& b : b_poses) {
            const EntityPose* a = find_pose(a_poses, b.entity_id);
            if (a == nullptr) {
                out_poses.push_back(b);
                continue;
            }
            EntityPose p{};
            p.entity_id = b.entity_id;
            p.x = a->x + (b.x - a->x) * t;
            p.y = a->y + (b.y - a->y) * t;
            p.z = a->z + (b.z - a->z) * t;
            p.yaw = lerp_angle_shortest(a->yaw, b.yaw, t);
            out_poses.push_back(p);
        }
    }

    f64 max_extrapolation_ = 0.25;
    size_t max_snapshots_ = 64;
    std::vector<TimedSnapshot> snapshots_;
};

}  // namespace geai::netcode
