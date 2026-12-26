#include "test_support.hpp"

#include "geai/netcode.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace geai;
using namespace geai::netcode;

bool near_f32(f32 a, f32 b, f32 eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

struct SimPlayer {
    i32 x = 0;
    i32 y = 0;
    i32 vx = 0;
    i32 vy = 0;
    u32 score = 0;
};

struct SimState {
    u32 tick = 0;
    SimPlayer players[4]{};

    bool operator==(const SimState& rhs) const noexcept {
        if (tick != rhs.tick) {
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (players[i].x != rhs.players[i].x ||
                players[i].y != rhs.players[i].y ||
                players[i].vx != rhs.players[i].vx ||
                players[i].vy != rhs.players[i].vy ||
                players[i].score != rhs.players[i].score) {
                return false;
            }
        }
        return true;
    }
};

void save_sim_state(const SimState& s, std::vector<u8>& out) {
    out.resize(sizeof(SimState));
    std::memcpy(out.data(), &s, sizeof(SimState));
}

void load_sim_state(SimState& s, const std::vector<u8>& in) {
    CHECK(in.size() == sizeof(SimState));
    if (in.size() == sizeof(SimState)) {
        std::memcpy(&s, in.data(), sizeof(SimState));
    }
}

void advance_sim_state(SimState& s, u32 /*frame*/, const std::vector<NetInputFrame>& inputs) {
    for (const NetInputFrame& in : inputs) {
        if (in.player_id >= 4) {
            continue;
        }
        SimPlayer& p = s.players[in.player_id];
        p.vx += static_cast<i32>(in.axis_x);
        p.vy += static_cast<i32>(in.axis_y);
        p.x += p.vx;
        p.y += p.vy;
        if ((in.buttons_mask & 1u) != 0u) {
            p.score += 10u;
        }
        if ((in.buttons_mask & 2u) != 0u) {
            p.score += 3u;
            p.vx = 0;
            p.vy = 0;
        }
    }
    ++s.tick;
}

void test_input_serialization() {
    NetInputFrame src{};
    src.frame = 0x12345678u;
    src.player_id = 3u;
    src.buttons_mask = 0xDEADBEEFu;
    src.axis_x = -32000;
    src.axis_y = 12345;

    std::vector<u8> bytes = src.serialize();
    CHECK(bytes.size() == NetInputFrame::kSerializedSize);

    // Verify exact little-endian wire layout.
    CHECK(bytes[0] == 0x78u);
    CHECK(bytes[1] == 0x56u);
    CHECK(bytes[2] == 0x34u);
    CHECK(bytes[3] == 0x12u);
    CHECK(bytes[4] == 0x03u);
    CHECK(bytes[5] == 0x00u);
    CHECK(bytes[8] == 0xEFu);
    CHECK(bytes[11] == 0xDEu);

    NetInputFrame dst{};
    CHECK(NetInputFrame::deserialize(bytes, dst));
    CHECK(dst == src);

    // Short buffer / null pointer rejection.
    u8 tiny[4]{};
    CHECK(!src.serialize(tiny, sizeof(tiny)));
    CHECK(!src.serialize(nullptr, 32));
    CHECK(!dst.deserialize(tiny, sizeof(tiny)));
    CHECK(!dst.deserialize(nullptr, 32));

    // Boundary i16 values.
    NetInputFrame edge{0u, 7u, 0u, -32768, 32767};
    std::vector<u8> edge_bytes = edge.serialize();
    NetInputFrame edge_out{};
    CHECK(NetInputFrame::deserialize(edge_bytes, edge_out));
    CHECK(edge_out == edge);
}

void test_checksum_helper() {
    const u8 data1[] = {1, 2, 3, 4, 5, 6, 7, 8};
    const u8 data2[] = {1, 2, 3, 4, 5, 6, 7, 9};

    const u64 h_empty = compute_state_checksum(nullptr, 0);
    CHECK(h_empty == kFnv1aOffsetBasis64);

    const u64 h1a = compute_state_checksum(data1, sizeof(data1));
    const u64 h1b = compute_state_checksum(data1, sizeof(data1));
    const u64 h2 = compute_state_checksum(data2, sizeof(data2));

    CHECK(h1a == h1b);
    CHECK(h1a != h2);
    CHECK(h1a != h_empty);
}

void test_rollback_convergence_and_metrics() {
    constexpr u32 kTotalFrames = 32;
    constexpr u32 kInputDelay = 2;

    // Build deterministic per-frame effective inputs for 2 players.
    std::vector<NetInputFrame> p0_inputs(kTotalFrames);
    std::vector<NetInputFrame> p1_inputs(kTotalFrames);
    for (u32 f = 0; f < kTotalFrames; ++f) {
        NetInputFrame i0{};
        i0.frame = f;
        i0.player_id = 0;
        i0.buttons_mask = (f % 5 == 0) ? 1u : 0u;
        i0.axis_x = static_cast<i16>((f % 4 == 0) ? 5 : -2);
        i0.axis_y = static_cast<i16>((f % 3 == 0) ? 1 : 0);
        p0_inputs[f] = i0;

        NetInputFrame i1{};
        i1.frame = f;
        i1.player_id = 1;
        i1.buttons_mask = (f >= 6 && f % 3 == 0) ? 2u : ((f >= 4) ? 1u : 0u);
        i1.axis_x = static_cast<i16>(f >= 5 ? -7 : 0);
        i1.axis_y = static_cast<i16>(f >= 8 ? 4 : 0);
        p1_inputs[f] = i1;
    }

    // Ground-truth lockstep simulation applying the exact same effective inputs per frame.
    // Player 0 uses input_delay = 2, so frames 0..kInputDelay-1 have zero input for player 0.
    SimState truth{};
    std::vector<u64> truth_checksums(kTotalFrames, 0);
    std::vector<u8> scratch;
    for (u32 f = 0; f < kTotalFrames; ++f) {
        save_sim_state(truth, scratch);
        truth_checksums[f] = compute_state_checksum(scratch.data(), scratch.size());

        NetInputFrame eff0{};
        eff0.frame = f;
        eff0.player_id = 0;
        if (f >= kInputDelay) {
            eff0 = p0_inputs[f - kInputDelay];
            eff0.frame = f;
        }
        advance_sim_state(truth, f, {eff0, p1_inputs[f]});
    }

    // Rollback session with delayed remote input delivery (arrives 4 frames late).
    SimState rb_state{};
    RollbackConfig cfg{};
    cfg.max_rollback_frames = 16;
    cfg.input_delay = kInputDelay;
    cfg.player_count = 2;

    RollbackSession session(
        cfg,
        [&](std::vector<u8>& out) { save_sim_state(rb_state, out); },
        [&](const std::vector<u8>& in) { load_sim_state(rb_state, in); },
        [&](u32 f, const std::vector<NetInputFrame>& inputs) { advance_sim_state(rb_state, f, inputs); });

    bool saw_misprediction = false;
    for (u32 f = 0; f < kTotalFrames; ++f) {
        // Submit local input for player 0 (scheduled at f + input_delay).
        if (f + kInputDelay < kTotalFrames) {
            CHECK(!session.submit_local_input(0, p0_inputs[f]));
        }

        // Deliver player 1's remote input 4 frames late (forces misprediction & rollback).
        if (f >= 4) {
            const u32 remote_frame = f - 4;
            if (session.receive_remote_input(p1_inputs[remote_frame])) {
                saw_misprediction = true;
            }
        }

        session.step_frame();
    }

    // Flush the remaining 4 late remote inputs.
    for (u32 remote_frame = kTotalFrames - 4; remote_frame < kTotalFrames; ++remote_frame) {
        if (session.receive_remote_input(p1_inputs[remote_frame])) {
            saw_misprediction = true;
        }
    }

    // Step one extra frame with rollback settling only? Actually let's check via one more frame
    // matching truth by advancing truth once with neutral inputs too.
    NetInputFrame neutral0{kTotalFrames, 0, 0, 0, 0};
    NetInputFrame neutral1{kTotalFrames, 1, 0, 0, 0};
    if constexpr (kTotalFrames >= kInputDelay) {
        neutral0 = p0_inputs[kTotalFrames - kInputDelay];
        neutral0.frame = kTotalFrames;
    }
    CHECK(!session.receive_remote_input(neutral0));
    session.receive_remote_input(neutral1);
    session.step_frame();
    advance_sim_state(truth, kTotalFrames, {neutral0, neutral1});

    CHECK(saw_misprediction);
    CHECK(session.rollback_count() > 0);
    CHECK(session.resimulated_frames() > 0);
    CHECK(rb_state == truth);
    CHECK(session.desync_count() == 0);

    // Checksum of the settled snapshot at the most recent confirmed frame must match truth.
    const u32 check_frame = kTotalFrames - 1;
    CHECK(session.confirm_checksum(check_frame, truth_checksums[check_frame]));
    CHECK(session.desync_count() == 0);

    // Deliberately corrupted checksum must trigger desync detection.
    CHECK(!session.confirm_checksum(check_frame, truth_checksums[check_frame] ^ 0x1ULL));
    CHECK(session.desync_count() == 1);
}

void test_rollback_config_clamping_and_window() {
    SimState s{};
    RollbackConfig too_few{0, 0, 1};
    RollbackSession s_min(
        too_few,
        [&](std::vector<u8>& out) { save_sim_state(s, out); },
        [&](const std::vector<u8>& in) { load_sim_state(s, in); },
        [&](u32 f, const std::vector<NetInputFrame>& in) { advance_sim_state(s, f, in); });
    CHECK(s_min.config().player_count == kMinPlayers);
    CHECK(s_min.config().max_rollback_frames >= 1);

    RollbackConfig too_many{4, 0, 32};
    RollbackSession s_max(
        too_many,
        [&](std::vector<u8>& out) { save_sim_state(s, out); },
        [&](const std::vector<u8>& in) { load_sim_state(s, in); },
        [&](u32 f, const std::vector<NetInputFrame>& in) { advance_sim_state(s, f, in); });
    CHECK(s_max.config().player_count == kMaxPlayers);

    // Advance 10 frames; input for frame 0 is older than max_rollback_frames (4) and must be ignored.
    for (u32 f = 0; f < 10; ++f) {
        s_max.step_frame();
    }
    NetInputFrame stale{0u, 1u, 1u, 99, 99};
    CHECK(!s_max.receive_remote_input(stale));
    CHECK(!s_max.is_dirty());

    // Extreme input_delay is clamped safely without overflowing ring_size_.
    RollbackConfig extreme{16u, 0xFFFFFFFFu, 2u};
    RollbackSession s_ext(
        extreme,
        [&](std::vector<u8>& out) { save_sim_state(s, out); },
        [&](const std::vector<u8>& in) { load_sim_state(s, in); },
        [&](u32 f, const std::vector<NetInputFrame>& in) { advance_sim_state(s, f, in); });
    CHECK(s_ext.config().input_delay <= 1024u);

    // Future input that would alias an active rollback-window slot must be rejected,
    // leaving the active rollback window intact.
    SimState alias_state{};
    RollbackConfig alias_cfg{16u, 20u, 2u};  // ring_size_ = max(16 + 20 + 8, 32) = 44
    RollbackSession s_alias(
        alias_cfg,
        [&](std::vector<u8>& out) { save_sim_state(alias_state, out); },
        [&](const std::vector<u8>& in) { load_sim_state(alias_state, in); },
        [&](u32 f, const std::vector<NetInputFrame>& in) { advance_sim_state(alias_state, f, in); });
    for (u32 f = 0; f < 16u; ++f) {
        s_alias.step_frame();
    }
    // At current_frame_=16, ring_size_=44, max_rollback=16 -> max allowed future delta is 27 (frame 43).
    // Frame 44 (= 16 + 28) aliases frame 0 (which is in the active rollback window [0..15]) and must be rejected.
    NetInputFrame aliasing_future{44u, 1u, 1u, 12, 34};
    CHECK(!s_alias.receive_remote_input(aliasing_future));
    // Verify local input with input_delay=20 (frame 16+20=36) is still accepted without aliasing.
    NetInputFrame local_in{16u, 0u, 1u, 5, 0};
    CHECK(!s_alias.submit_local_input(0u, local_in));
    // Active rollback slot (frame 0) must still detect a late remote misprediction cleanly.
    NetInputFrame late_p1{0u, 1u, 1u, 7, 0};
    CHECK(s_alias.receive_remote_input(late_p1));
    CHECK(s_alias.is_dirty());
    CHECK(s_alias.earliest_dirty_frame() == 0u);
}

void test_snapshot_interpolator() {
    SnapshotInterpolator interp(0.25);
    std::vector<EntityPose> out;

    // Empty interpolator.
    CHECK(!interp.sample(1.0, out));
    CHECK(out.empty());

    // Push two snapshots where entity 1 moves linearly and wraps yaw across +pi / -pi boundary.
    const f32 yaw_a = kPi - 0.2f;   // ~168.5 deg
    const f32 yaw_b = -kPi + 0.2f;  // ~-168.5 deg (shortest delta is +0.4 rad, midpoint is +-pi)
    interp.push_snapshot(1.0, {
        EntityPose{1, 0.0f, 10.0f, -5.0f, yaw_a},
    });

    // Single snapshot returns it directly.
    CHECK(interp.sample(0.5, out));
    CHECK(out.size() == 1);
    CHECK(near_f32(out[0].x, 0.0f));

    interp.push_snapshot(2.0, {
        EntityPose{1, 10.0f, 30.0f, 15.0f, yaw_b},
        EntityPose{2, 5.0f, 6.0f, 7.0f, 0.5f},
    });

    // Midpoint interpolation.
    CHECK(interp.sample(1.5, out));
    CHECK(out.size() == 2);
    CHECK(out[0].entity_id == 1);
    CHECK(near_f32(out[0].x, 5.0f));
    CHECK(near_f32(out[0].y, 20.0f));
    CHECK(near_f32(out[0].z, 5.0f));
    // Shortest-arc midpoint must be near +/- pi, NOT near 0.
    CHECK(near_f32(std::fabs(out[0].yaw), kPi, 1e-3f));

    // Newly spawned entity 2 uses target snapshot pose directly.
    CHECK(out[1].entity_id == 2);
    CHECK(near_f32(out[1].x, 5.0f));
    CHECK(near_f32(out[1].y, 6.0f));

    // Quarter-way interpolation checks yaw moves in the positive direction across +pi.
    CHECK(interp.sample(1.25, out));
    CHECK(near_f32(out[0].x, 2.5f));
    CHECK(near_f32(out[0].yaw, kPi - 0.1f, 1e-3f));

    // Bounded extrapolation: max_extrapolation = 0.25 s, so t=5.0 clamps to t=2.25.
    CHECK(interp.sample(5.0, out));
    CHECK(near_f32(out[0].x, 12.5f));
    CHECK(near_f32(out[0].y, 35.0f));
    CHECK(near_f32(out[0].z, 20.0f));
    // yaw extrapolated by +0.4 * 0.25 = +0.1 from yaw_b.
    CHECK(near_f32(out[0].yaw, wrap_angle_pi(yaw_b + 0.1f), 1e-3f));

    // Before first snapshot clamps to first snapshot.
    CHECK(interp.sample(0.0, out));
    CHECK(out.size() == 1);
    CHECK(near_f32(out[0].x, 0.0f));

    // Non-finite timestamps in push_snapshot and sample must be safely rejected.
    const size_t count_before = interp.snapshot_count();
    const f64 qnan = std::numeric_limits<f64>::quiet_NaN();
    const f64 pinf = std::numeric_limits<f64>::infinity();
    const f64 ninf = -std::numeric_limits<f64>::infinity();
    interp.push_snapshot(qnan, {EntityPose{9, 1.0f, 2.0f, 3.0f, 0.0f}});
    interp.push_snapshot(pinf, {EntityPose{9, 1.0f, 2.0f, 3.0f, 0.0f}});
    interp.push_snapshot(ninf, {EntityPose{9, 1.0f, 2.0f, 3.0f, 0.0f}});
    CHECK(interp.snapshot_count() == count_before);

    CHECK(!interp.sample(qnan, out));
    CHECK(out.empty());
    CHECK(!interp.sample(pinf, out));
    CHECK(out.empty());
    CHECK(!interp.sample(ninf, out));
    CHECK(out.empty());
}

}  // namespace

int main() {
    test_input_serialization();
    test_checksum_helper();
    test_rollback_convergence_and_metrics();
    test_rollback_config_clamping_and_window();
    test_snapshot_interpolator();
    return ::test::finish("test_netcode");
}
