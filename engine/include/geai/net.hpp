#pragma once

#include "geai/types.hpp"

#include <cstring>
#include <type_traits>

namespace geai::net {

// ============================================================================
// Transport Abstraction & Packet Frame
// ============================================================================

inline constexpr u16 kMaxPacketBytes = 256u;

struct NetPacket {
    u8 data[kMaxPacketBytes]{};
    u16 size = 0u;
    u8 from_peer = 0u;
};

struct ITransport {
    virtual ~ITransport() = default;
    virtual bool send(u8 to_peer, const void* data, u16 size) noexcept = 0;
    virtual bool poll(NetPacket& out_pkt) noexcept = 0;
};

// ============================================================================
// Deterministic In-Memory Loopback Network Simulator (Zero Heap)
// ============================================================================

struct SimNetConditions {
    u32 latency_ticks = 2u;
    u32 jitter_ticks = 1u;
    u32 drop_percent = 0u;
    u32 reorder_percent = 0u;
};

class LoopbackNetwork {
public:
    static constexpr u32 kMaxPeers = 4u;
    static constexpr u32 kMaxInFlight = 512u;
    static constexpr u32 kMaxInboxPerPeer = 256u;

    class PeerTransport final : public ITransport {
    public:
        PeerTransport() noexcept = default;

        void bind(LoopbackNetwork* net, u8 peer_id) noexcept {
            net_ = net;
            peer_id_ = peer_id;
        }

        u8 peer_id() const noexcept { return peer_id_; }

        bool send(u8 to_peer, const void* data, u16 size) noexcept override {
            if (net_ == nullptr) {
                return false;
            }
            return net_->enqueue_send(peer_id_, to_peer, data, size);
        }

        bool poll(NetPacket& out_pkt) noexcept override {
            if (net_ == nullptr) {
                return false;
            }
            return net_->poll_peer(peer_id_, out_pkt);
        }

    private:
        LoopbackNetwork* net_ = nullptr;
        u8 peer_id_ = 0u;
    };

    LoopbackNetwork() noexcept = default;

    bool init(u8 peer_count,
              const SimNetConditions& conditions,
              u64 rng_seed = 0xC0FFEE1234567890ULL) noexcept {
        if (peer_count < 2u || peer_count > kMaxPeers) {
            return false;
        }
        peer_count_ = peer_count;
        conditions_ = conditions;
        rng_.seed(rng_seed);
        current_tick_ = 0u;
        in_flight_count_ = 0u;
        packets_sent_ = 0u;
        packets_dropped_ = 0u;
        packets_delivered_ = 0u;
        packets_reordered_ = 0u;

        for (u32 p = 0u; p < kMaxPeers; ++p) {
            inboxes_[p].head = 0u;
            inboxes_[p].count = 0u;
            endpoints_[p].bind(this, static_cast<u8>(p));
        }
        return true;
    }

    void set_conditions(const SimNetConditions& conditions) noexcept {
        conditions_ = conditions;
    }

    const SimNetConditions& conditions() const noexcept { return conditions_; }
    u8 peer_count() const noexcept { return peer_count_; }
    u64 current_tick() const noexcept { return current_tick_; }
    u64 packets_sent() const noexcept { return packets_sent_; }
    u64 packets_dropped() const noexcept { return packets_dropped_; }
    u64 packets_delivered() const noexcept { return packets_delivered_; }
    u64 packets_reordered() const noexcept { return packets_reordered_; }
    u32 in_flight_count() const noexcept { return in_flight_count_; }

    PeerTransport* endpoint(u8 peer_id) noexcept {
        if (peer_id >= peer_count_) {
            return nullptr;
        }
        return &endpoints_[peer_id];
    }

    // Advances the simulated network clock by 1 tick and delivers due packets.
    void tick() noexcept {
        ++current_tick_;
        u32 i = 0u;
        while (i < in_flight_count_) {
            if (in_flight_[i].deliver_tick <= current_tick_) {
                push_inbox(in_flight_[i].to_peer, in_flight_[i].packet);
                --in_flight_count_;
                if (i < in_flight_count_) {
                    in_flight_[i] = in_flight_[in_flight_count_];
                }
            } else {
                ++i;
            }
        }
    }

private:
    struct InFlightEntry {
        u64 deliver_tick = 0u;
        u8 to_peer = 0u;
        NetPacket packet{};
    };

    struct PeerInbox {
        NetPacket ring[kMaxInboxPerPeer]{};
        u32 head = 0u;
        u32 count = 0u;
    };

    bool enqueue_send(u8 from_peer, u8 to_peer, const void* data, u16 size) noexcept {
        if (from_peer >= peer_count_ || to_peer >= peer_count_) {
            return false;
        }
        if (size == 0u || size > kMaxPacketBytes || data == nullptr) {
            return false;
        }

        ++packets_sent_;

        // Deterministic packet loss simulation.
        if (conditions_.drop_percent > 0u) {
            const u32 drop_pct = (conditions_.drop_percent > 100u) ? 100u : conditions_.drop_percent;
            if (rng_.bounded_u32(100u) < drop_pct) {
                ++packets_dropped_;
                return true;
            }
        }

        u32 delay = conditions_.latency_ticks;
        if (conditions_.jitter_ticks > 0u) {
            delay += rng_.bounded_u32(conditions_.jitter_ticks + 1u);
        }

        // Deterministic packet reordering simulation (extra delay pushes packet behind later sends).
        if (conditions_.reorder_percent > 0u) {
            const u32 reorder_pct =
                (conditions_.reorder_percent > 100u) ? 100u : conditions_.reorder_percent;
            if (rng_.bounded_u32(100u) < reorder_pct) {
                delay += 1u + rng_.bounded_u32(3u);
                ++packets_reordered_;
            }
        }

        NetPacket pkt{};
        std::memcpy(pkt.data, data, size);
        pkt.size = size;
        pkt.from_peer = from_peer;

        if (delay == 0u) {
            push_inbox(to_peer, pkt);
            return true;
        }

        if (in_flight_count_ >= kMaxInFlight) {
            ++packets_dropped_;
            return false;
        }

        InFlightEntry& slot = in_flight_[in_flight_count_++];
        slot.deliver_tick = current_tick_ + static_cast<u64>(delay);
        slot.to_peer = to_peer;
        slot.packet = pkt;
        return true;
    }

    void push_inbox(u8 to_peer, const NetPacket& pkt) noexcept {
        PeerInbox& box = inboxes_[to_peer];
        if (box.count >= kMaxInboxPerPeer) {
            ++packets_dropped_;
            return;
        }
        const u32 tail = (box.head + box.count) % kMaxInboxPerPeer;
        box.ring[tail] = pkt;
        ++box.count;
        ++packets_delivered_;
    }

    bool poll_peer(u8 peer_id, NetPacket& out_pkt) noexcept {
        if (peer_id >= peer_count_) {
            return false;
        }
        PeerInbox& box = inboxes_[peer_id];
        if (box.count == 0u) {
            return false;
        }
        out_pkt = box.ring[box.head];
        box.head = (box.head + 1u) % kMaxInboxPerPeer;
        --box.count;
        return true;
    }

    u8 peer_count_ = 0u;
    SimNetConditions conditions_{};
    PCG32 rng_{};
    u64 current_tick_ = 0u;

    InFlightEntry in_flight_[kMaxInFlight]{};
    u32 in_flight_count_ = 0u;

    PeerInbox inboxes_[kMaxPeers]{};
    PeerTransport endpoints_[kMaxPeers]{};

    u64 packets_sent_ = 0u;
    u64 packets_dropped_ = 0u;
    u64 packets_delivered_ = 0u;
    u64 packets_reordered_ = 0u;
};

// ============================================================================
// GGPO-Style Rollback Netcode Session (Zero Heap, Deterministic)
// ============================================================================

struct RollbackConfig {
    u8 player_count = 2u;
    u8 local_player = 0u;
    u8 input_delay_ticks = 2u;
    u8 max_rollback_ticks = 12u;
};

namespace detail {

inline void net_put_le64(u8* dst, u64 v) noexcept {
    dst[0] = static_cast<u8>(v & 0xFFu);
    dst[1] = static_cast<u8>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<u8>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<u8>((v >> 24u) & 0xFFu);
    dst[4] = static_cast<u8>((v >> 32u) & 0xFFu);
    dst[5] = static_cast<u8>((v >> 40u) & 0xFFu);
    dst[6] = static_cast<u8>((v >> 48u) & 0xFFu);
    dst[7] = static_cast<u8>((v >> 56u) & 0xFFu);
}

inline u64 net_get_le64(const u8* src) noexcept {
    return static_cast<u64>(src[0]) |
           (static_cast<u64>(src[1]) << 8u) |
           (static_cast<u64>(src[2]) << 16u) |
           (static_cast<u64>(src[3]) << 24u) |
           (static_cast<u64>(src[4]) << 32u) |
           (static_cast<u64>(src[5]) << 40u) |
           (static_cast<u64>(src[6]) << 48u) |
           (static_cast<u64>(src[7]) << 56u);
}

}  // namespace detail

template <typename InputT, u32 MaxPlayers = 4u, u32 HistorySize = 64u>
class RollbackSession {
    static_assert(std::is_trivially_copyable_v<InputT>, "InputT must be trivially copyable");
    static_assert(MaxPlayers >= 2u && MaxPlayers <= 8u, "MaxPlayers must be in [2, 8]");
    static_assert(HistorySize >= 16u, "HistorySize must be at least 16");
    static_assert(sizeof(InputT) > 0u && sizeof(InputT) <= 220u,
                  "InputT must fit inside NetPacket payload");

public:
    static constexpr u64 kNoTick = 0xFFFFFFFFFFFFFFFFULL;
    static constexpr u8 kPacketMagic = 0x52u;  // 'R'
    static constexpr u8 kPacketVersion = 1u;
    static constexpr u16 kPacketHeaderBytes = 36u;
    static constexpr u32 kMaxInputsPerPacket =
        static_cast<u32>((kMaxPacketBytes - kPacketHeaderBytes) / sizeof(InputT));

    struct StepPlan {
        u64 rollback_to_tick = 0u;
        u32 resim_ticks = 0u;
        bool needs_rollback = false;
        bool wait_for_peer = false;
        bool desync_detected = false;
    };

    RollbackSession() noexcept = default;

    bool init(const RollbackConfig& cfg, ITransport* transport) noexcept {
        if (transport == nullptr) {
            return false;
        }
        if (cfg.player_count < 2u || cfg.player_count > MaxPlayers) {
            return false;
        }
        if (cfg.local_player >= cfg.player_count) {
            return false;
        }
        if (static_cast<u32>(cfg.max_rollback_ticks) + static_cast<u32>(cfg.input_delay_ticks) + 2u >=
            HistorySize) {
            return false;
        }

        cfg_ = cfg;
        transport_ = transport;
        initialized_ = true;
        desync_detected_ = false;
        desync_tick_ = kNoTick;
        rollback_count_ = 0u;
        total_resim_ticks_ = 0u;

        for (u32 p = 0u; p < MaxPlayers; ++p) {
            last_confirmed_tick_[p] = kNoTick;
            last_confirmed_input_[p] = InputT{};
            for (u32 i = 0u; i < HistorySize; ++i) {
                inputs_[p][i] = InputSlot{};
                remote_hashes_[p][i] = HashSlot{};
            }
        }
        for (u32 i = 0u; i < HistorySize; ++i) {
            local_hashes_[i] = HashSlot{};
        }

        // Pre-confirm default neutral inputs for the initial input-delay window [0, input_delay_ticks).
        if (cfg_.input_delay_ticks > 0u) {
            for (u8 p = 0u; p < cfg_.player_count; ++p) {
                for (u8 t = 0u; t < cfg_.input_delay_ticks; ++t) {
                    InputSlot& slot = inputs_[p][t % HistorySize];
                    slot.tick = static_cast<u64>(t);
                    slot.input = InputT{};
                    slot.confirmed = true;
                    slot.predicted = false;
                }
                last_confirmed_tick_[p] = static_cast<u64>(cfg_.input_delay_ticks - 1u);
            }
            confirmed_tick_ = static_cast<u64>(cfg_.input_delay_ticks - 1u);
        } else {
            confirmed_tick_ = kNoTick;
        }

        return true;
    }

    // Optional: allows callers to record updated state hashes while resimulating rolled-back ticks.
    void set_state_hash(u64 tick, u64 state_hash) noexcept {
        HashSlot& slot = local_hashes_[tick % HistorySize];
        slot.tick = tick;
        slot.hash = state_hash;
        slot.valid = true;
    }

    StepPlan advance(u64 current_tick, const InputT& local_input, u64 local_state_hash) noexcept {
        StepPlan plan{};
        if (!initialized_ || transport_ == nullptr) {
            return plan;
        }

        // 1. Record local state hash entering current_tick (valid until invalidated by a rollback).
        {
            HashSlot& hslot = local_hashes_[current_tick % HistorySize];
            hslot.tick = current_tick;
            hslot.hash = local_state_hash;
            hslot.valid = true;
        }

        // 2. Store local input at current_tick + input_delay_ticks.
        const u64 target_tick = current_tick + static_cast<u64>(cfg_.input_delay_ticks);
        {
            InputSlot& lslot = inputs_[cfg_.local_player][target_tick % HistorySize];
            lslot.tick = target_tick;
            lslot.input = local_input;
            lslot.confirmed = true;
            lslot.predicted = false;
            if (last_confirmed_tick_[cfg_.local_player] == kNoTick ||
                target_tick > last_confirmed_tick_[cfg_.local_player]) {
                last_confirmed_tick_[cfg_.local_player] = target_tick;
                last_confirmed_input_[cfg_.local_player] = local_input;
            }
        }

        // 3. Broadcast redundant local input window + latest confirmed sync hash to all peers.
        send_local_packet(target_tick);

        // 4. Ingest all pending remote packets and detect mispredictions.
        u64 earliest_misprediction = kNoTick;
        NetPacket pkt{};
        while (transport_->poll(pkt)) {
            ingest_packet(pkt, current_tick, earliest_misprediction);
        }

        // 5. Recompute global confirmed tick (minimum confirmed tick across all players).
        update_confirmed_tick();

        // 6. Trigger rollback if any already-simulated tick (< current_tick) was mispredicted.
        if (earliest_misprediction != kNoTick && earliest_misprediction < current_tick) {
            plan.needs_rollback = true;
            plan.rollback_to_tick = earliest_misprediction;
            plan.resim_ticks = static_cast<u32>(current_tick - earliest_misprediction);
            ++rollback_count_;
            total_resim_ticks_ += static_cast<u64>(plan.resim_ticks);

            // Invalidate local hashes computed after the mispredicted tick.
            for (u64 t = earliest_misprediction + 1u; t <= current_tick; ++t) {
                HashSlot& hslot = local_hashes_[t % HistorySize];
                if (hslot.tick == t) {
                    hslot.valid = false;
                }
            }

            // Refresh unconfirmed predictions in [earliest_misprediction, current_tick)
            // using the latest confirmed remote inputs so resimulation is as accurate as possible.
            for (u8 p = 0u; p < cfg_.player_count; ++p) {
                if (p == cfg_.local_player) {
                    continue;
                }
                for (u64 t = earliest_misprediction; t < current_tick; ++t) {
                    InputSlot& slot = inputs_[p][t % HistorySize];
                    if (slot.tick != t || !slot.confirmed) {
                        slot.tick = t;
                        slot.input = last_confirmed_input_[p];
                        slot.confirmed = false;
                        slot.predicted = true;
                    }
                }
            }
        }

        // 7. Verify state hash agreement on confirmed ticks.
        check_desync();
        plan.desync_detected = desync_detected_;

        // 8. Enforce max_rollback_ticks window: stall if too far ahead of confirmed_tick_.
        const u64 ahead = (confirmed_tick_ == kNoTick)
                              ? (current_tick + 1u)
                              : ((current_tick > confirmed_tick_) ? (current_tick - confirmed_tick_) : 0u);
        if (ahead > static_cast<u64>(cfg_.max_rollback_ticks)) {
            plan.wait_for_peer = true;
        }

        // 9. Populate predictions for current_tick for any unconfirmed remote player.
        if (!plan.wait_for_peer) {
            for (u8 p = 0u; p < cfg_.player_count; ++p) {
                if (p == cfg_.local_player) {
                    continue;
                }
                InputSlot& slot = inputs_[p][current_tick % HistorySize];
                if (slot.tick != current_tick || !slot.confirmed) {
                    slot.tick = current_tick;
                    slot.input = last_confirmed_input_[p];
                    slot.confirmed = false;
                    slot.predicted = true;
                }
            }
        }

        return plan;
    }

    bool get_inputs_for_tick(u64 tick, InputT out_inputs[MaxPlayers]) const noexcept {
        if (!initialized_ || out_inputs == nullptr) {
            return false;
        }
        for (u8 p = 0u; p < cfg_.player_count; ++p) {
            const InputSlot& slot = inputs_[p][tick % HistorySize];
            if (slot.tick != tick || (!slot.confirmed && !slot.predicted)) {
                return false;
            }
            out_inputs[p] = slot.input;
        }
        for (u32 p = cfg_.player_count; p < MaxPlayers; ++p) {
            out_inputs[p] = InputT{};
        }
        return true;
    }

    u64 confirmed_tick() const noexcept { return confirmed_tick_; }
    u64 rollback_count() const noexcept { return rollback_count_; }
    u64 total_resim_ticks() const noexcept { return total_resim_ticks_; }
    bool desync_detected() const noexcept { return desync_detected_; }
    u64 desync_tick() const noexcept { return desync_tick_; }

private:
    struct InputSlot {
        u64 tick = kNoTick;
        InputT input{};
        bool confirmed = false;
        bool predicted = false;
    };

    struct HashSlot {
        u64 tick = kNoTick;
        u64 hash = 0u;
        bool valid = false;
    };

    bool find_latest_confirmed_local_hash(u64& out_tick, u64& out_hash) const noexcept {
        if (confirmed_tick_ == kNoTick) {
            return false;
        }
        // State entering tick `confirmed_tick_ + 1` depends only on confirmed inputs [0 .. confirmed_tick_].
        const u64 max_sync_tick = confirmed_tick_ + 1u;
        const u64 span = (max_sync_tick + 1u < HistorySize) ? (max_sync_tick + 1u) : HistorySize;
        for (u64 offset = 0u; offset < span; ++offset) {
            const u64 t = max_sync_tick - offset;
            const HashSlot& slot = local_hashes_[t % HistorySize];
            if (slot.valid && slot.tick == t) {
                out_tick = t;
                out_hash = slot.hash;
                return true;
            }
        }
        return false;
    }

    void send_local_packet(u64 newest_tick) noexcept {
        u32 desired_window = static_cast<u32>(cfg_.max_rollback_ticks) +
                             static_cast<u32>(cfg_.input_delay_ticks) + 6u;
        if (desired_window > kMaxInputsPerPacket) {
            desired_window = kMaxInputsPerPacket;
        }
        if (desired_window > 255u) {
            desired_window = 255u;
        }
        if (desired_window > HistorySize - 1u) {
            desired_window = HistorySize - 1u;
        }
        if (desired_window == 0u) {
            desired_window = 1u;
        }

        const u64 avail = newest_tick + 1u;
        const u32 count = (avail < static_cast<u64>(desired_window))
                              ? static_cast<u32>(avail)
                              : desired_window;
        const u64 first_tick = newest_tick + 1u - static_cast<u64>(count);

        u64 sync_tick = kNoTick;
        u64 sync_hash = 0u;
        (void)find_latest_confirmed_local_hash(sync_tick, sync_hash);

        u8 buf[kMaxPacketBytes]{};
        buf[0] = kPacketMagic;
        buf[1] = kPacketVersion;
        buf[2] = cfg_.local_player;
        buf[3] = static_cast<u8>(count);
        detail::net_put_le64(buf + 4u, first_tick);
        // buf + 12u: per-peer ack_tick written in loop below
        detail::net_put_le64(buf + 20u, sync_tick);
        detail::net_put_le64(buf + 28u, sync_hash);

        for (u32 i = 0u; i < count; ++i) {
            const u64 t = first_tick + static_cast<u64>(i);
            const InputSlot& slot = inputs_[cfg_.local_player][t % HistorySize];
            const InputT val = (slot.tick == t && slot.confirmed) ? slot.input : InputT{};
            std::memcpy(buf + kPacketHeaderBytes + i * sizeof(InputT), &val, sizeof(InputT));
        }

        const u16 pkt_size = static_cast<u16>(kPacketHeaderBytes + count * sizeof(InputT));
        for (u8 p = 0u; p < cfg_.player_count; ++p) {
            if (p == cfg_.local_player) {
                continue;
            }
            detail::net_put_le64(buf + 12u, last_confirmed_tick_[p]);
            (void)transport_->send(p, buf, pkt_size);
        }
    }

    void ingest_packet(const NetPacket& pkt,
                       u64 current_tick,
                       u64& earliest_misprediction) noexcept {
        if (pkt.size < kPacketHeaderBytes) {
            return;
        }
        if (pkt.data[0] != kPacketMagic || pkt.data[1] != kPacketVersion) {
            return;
        }
        const u8 sender = pkt.data[2];
        const u8 count = pkt.data[3];
        if (sender >= cfg_.player_count || sender == cfg_.local_player) {
            return;
        }
        const u32 expected_size =
            static_cast<u32>(kPacketHeaderBytes) + static_cast<u32>(count) * static_cast<u32>(sizeof(InputT));
        if (expected_size != static_cast<u32>(pkt.size)) {
            return;
        }

        const u64 first_tick = detail::net_get_le64(pkt.data + 4u);
        const u64 sync_tick = detail::net_get_le64(pkt.data + 20u);
        const u64 sync_hash = detail::net_get_le64(pkt.data + 28u);

        for (u32 i = 0u; i < static_cast<u32>(count); ++i) {
            const u64 t = first_tick + static_cast<u64>(i);
            // Ignore inputs too old for our history buffer.
            if (current_tick >= HistorySize && t <= current_tick - HistorySize) {
                continue;
            }

            InputT remote_input{};
            std::memcpy(&remote_input,
                        pkt.data + kPacketHeaderBytes + i * sizeof(InputT),
                        sizeof(InputT));

            InputSlot& slot = inputs_[sender][t % HistorySize];
            if (slot.tick == t && slot.confirmed) {
                continue;
            }

            // If we already simulated tick t using a prediction, check if it matched.
            if (t < current_tick && slot.tick == t && slot.predicted) {
                if (std::memcmp(&slot.input, &remote_input, sizeof(InputT)) != 0) {
                    if (earliest_misprediction == kNoTick || t < earliest_misprediction) {
                        earliest_misprediction = t;
                    }
                }
            }

            slot.tick = t;
            slot.input = remote_input;
            slot.confirmed = true;
            slot.predicted = false;
        }

        // Advance contiguous confirmed tick for sender.
        for (;;) {
            const u64 next =
                (last_confirmed_tick_[sender] == kNoTick) ? 0u : (last_confirmed_tick_[sender] + 1u);
            const InputSlot& slot = inputs_[sender][next % HistorySize];
            if (slot.tick == next && slot.confirmed) {
                last_confirmed_tick_[sender] = next;
                last_confirmed_input_[sender] = slot.input;
            } else {
                break;
            }
        }

        // Record remote sync hash for desync comparison.
        if (sync_tick != kNoTick) {
            HashSlot& rslot = remote_hashes_[sender][sync_tick % HistorySize];
            if (!rslot.valid || rslot.tick < sync_tick) {
                rslot.tick = sync_tick;
                rslot.hash = sync_hash;
                rslot.valid = true;
            }
        }
    }

    void update_confirmed_tick() noexcept {
        u64 min_tick = kNoTick;
        for (u8 p = 0u; p < cfg_.player_count; ++p) {
            if (last_confirmed_tick_[p] == kNoTick) {
                confirmed_tick_ = kNoTick;
                return;
            }
            if (min_tick == kNoTick || last_confirmed_tick_[p] < min_tick) {
                min_tick = last_confirmed_tick_[p];
            }
        }
        confirmed_tick_ = min_tick;
    }

    void check_desync() noexcept {
        if (confirmed_tick_ == kNoTick) {
            return;
        }
        const u64 max_confirmed_state_tick = confirmed_tick_ + 1u;
        for (u8 p = 0u; p < cfg_.player_count; ++p) {
            if (p == cfg_.local_player) {
                continue;
            }
            for (u32 i = 0u; i < HistorySize; ++i) {
                const HashSlot& rslot = remote_hashes_[p][i];
                if (!rslot.valid || rslot.tick > max_confirmed_state_tick) {
                    continue;
                }
                const HashSlot& lslot = local_hashes_[rslot.tick % HistorySize];
                if (lslot.valid && lslot.tick == rslot.tick) {
                    if (lslot.hash != rslot.hash) {
                        desync_detected_ = true;
                        if (desync_tick_ == kNoTick || rslot.tick < desync_tick_) {
                            desync_tick_ = rslot.tick;
                        }
                    }
                }
            }
        }
    }

    RollbackConfig cfg_{};
    ITransport* transport_ = nullptr;
    bool initialized_ = false;

    InputSlot inputs_[MaxPlayers][HistorySize]{};
    u64 last_confirmed_tick_[MaxPlayers]{};
    InputT last_confirmed_input_[MaxPlayers]{};

    HashSlot local_hashes_[HistorySize]{};
    HashSlot remote_hashes_[MaxPlayers][HistorySize]{};

    u64 confirmed_tick_ = kNoTick;
    u64 rollback_count_ = 0u;
    u64 total_resim_ticks_ = 0u;
    bool desync_detected_ = false;
    u64 desync_tick_ = kNoTick;
};

}  // namespace geai::net
