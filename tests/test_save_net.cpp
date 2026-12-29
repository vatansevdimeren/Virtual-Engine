#include "heap_check.hpp"
#include "test_support.hpp"

#include "geai/net.hpp"
#include "geai/save.hpp"

#include <cstddef>
#include <cstdio>
#include <cstring>

namespace {

using namespace geai;

// ============================================================================
// Part A: Deterministic Binary Save/Load Tests
// ============================================================================

void test_bin_writer_reader_roundtrip() {
    byte buf[256]{};
    save::BinWriter w(buf, sizeof(buf));

    const byte raw_in[5] = {0xDE, 0xAD, 0xBE, 0xEF, 0x42};
    w.write_u8(0x7Au);
    w.write_u16(0xBEEFu);
    w.write_u32(0x12345678u);
    w.write_u64(0x0123456789ABCDEFULL);
    w.write_i32(-987654);
    w.write_i64(-123456789012345LL);
    w.write_f32(3.1415925f);
    w.write_f64(-2.718281828459045);
    w.write_bytes(raw_in, sizeof(raw_in));
    w.write_string("GameEngineForAI");
    w.write_string("");

    CHECK(w.ok());
    CHECK(w.pos() > 0u);

    save::BinReader r(buf, w.pos());
    CHECK(r.ok());
    CHECK(r.read_u8() == 0x7Au);
    CHECK(r.read_u16() == 0xBEEFu);
    CHECK(r.read_u32() == 0x12345678u);
    CHECK(r.read_u64() == 0x0123456789ABCDEFULL);
    CHECK(r.read_i32() == -987654);
    CHECK(r.read_i64() == -123456789012345LL);
    CHECK(r.read_f32() == 3.1415925f);
    CHECK(r.read_f64() == -2.718281828459045);

    byte raw_out[5]{};
    CHECK(r.read_bytes(raw_out, sizeof(raw_out)));
    CHECK(std::memcmp(raw_in, raw_out, sizeof(raw_in)) == 0);

    char str1[64]{};
    usize len1 = 0u;
    CHECK(r.read_string(str1, sizeof(str1), &len1));
    CHECK(len1 == 15u);
    CHECK(std::strcmp(str1, "GameEngineForAI") == 0);

    char str2[16]{};
    usize len2 = 99u;
    CHECK(r.read_string(str2, sizeof(str2), &len2));
    CHECK(len2 == 0u);
    CHECK(str2[0] == '\0');
    CHECK(r.ok());
    CHECK(r.eof());

    // Sticky bounds failure on read past EOF
    (void)r.read_u8();
    CHECK(!r.ok());

    // Sticky bounds failure on write overflow
    byte tiny[4]{};
    save::BinWriter tw(tiny, sizeof(tiny));
    tw.write_u32(0x11223344u);
    CHECK(tw.ok());
    tw.write_u8(1u);
    CHECK(!tw.ok());
}

void test_chunks_and_corruption_and_atomic_file() {
    constexpr u32 kChunkPlayer = save::make_fourcc('P', 'L', 'A', 'Y');
    constexpr u32 kChunkFuture = save::make_fourcc('F', 'U', 'T', 'R');
    constexpr u32 kChunkWorld = save::make_fourcc('W', 'R', 'L', 'D');
    constexpr u32 kChunkMissing = save::make_fourcc('N', 'O', 'P', 'E');

    byte buf[512]{};
    save::BinWriter w(buf, sizeof(buf));
    CHECK(w.reserve_header());

    // Chunk 1: PLAY
    {
        const usize mark = w.begin_chunk(kChunkPlayer);
        w.write_i32(420);
        w.write_f32(12.5f);
        w.write_string("Hero");
        w.end_chunk(mark);
    }

    // Chunk 2: Unknown future chunk FUTR (should be skipped cleanly by older readers)
    {
        const usize mark = w.begin_chunk(kChunkFuture);
        w.write_u64(0xCAFEBABEDEADBEEFULL);
        w.write_u32(9999u);
        w.write_string("future_extension_data");
        w.end_chunk(mark);
    }

    // Chunk 3: WRLD
    {
        const usize mark = w.begin_chunk(kChunkWorld);
        w.write_u32(77u);
        w.write_u64(0x55AA55AA12345678ULL);
        w.end_chunk(mark);
    }

    CHECK(w.ok());
    const usize total_bytes = w.pos();
    CHECK(total_bytes > sizeof(save::SaveHeader));

    const u32 schema_ver = 3u;
    const u64 tick = 12345u;
    const u64 state_hash = 0xA1B2C3D4E5F60718ULL;
    CHECK(save::finalize_save_buffer(buf, total_bytes, schema_ver, tick, state_hash));

    // Validate header + checksum
    save::SaveHeader hdr{};
    CHECK(save::validate_save_buffer(buf, total_bytes, hdr));
    CHECK(hdr.magic == save::kSaveMagic);
    CHECK(hdr.format_version == save::kSaveFormatVersion);
    CHECK(hdr.game_schema_version == schema_ver);
    CHECK(hdr.tick == tick);
    CHECK(hdr.state_hash == state_hash);
    CHECK(hdr.payload_bytes == static_cast<u64>(total_bytes - sizeof(save::SaveHeader)));

    // Read chunks skipping unknown FUTR chunk
    save::BinReader payload(buf + sizeof(save::SaveHeader), static_cast<usize>(hdr.payload_bytes));
    save::BinReader world_sub;
    CHECK(payload.find_chunk(kChunkWorld, world_sub));
    CHECK(world_sub.read_u32() == 77u);
    CHECK(world_sub.read_u64() == 0x55AA55AA12345678ULL);
    CHECK(world_sub.ok() && world_sub.eof());

    save::BinReader player_sub;
    CHECK(payload.find_chunk(kChunkPlayer, player_sub));
    CHECK(player_sub.read_i32() == 420);
    CHECK(player_sub.read_f32() == 12.5f);
    char name[32]{};
    CHECK(player_sub.read_string(name, sizeof(name)));
    CHECK(std::strcmp(name, "Hero") == 0);
    CHECK(player_sub.ok() && player_sub.eof());

    save::BinReader missing_sub;
    CHECK(!payload.find_chunk(kChunkMissing, missing_sub));

    // 1-bit corruption in payload MUST be rejected
    byte corrupted[512]{};
    std::memcpy(corrupted, buf, total_bytes);
    corrupted[sizeof(save::SaveHeader) + 5u] ^= 0x01u;
    save::SaveHeader bad_hdr{};
    CHECK(!save::validate_save_buffer(corrupted, total_bytes, bad_hdr));

    // 1-bit corruption in magic MUST be rejected
    std::memcpy(corrupted, buf, total_bytes);
    corrupted[0] ^= 0x01u;
    CHECK(!save::validate_save_buffer(corrupted, total_bytes, bad_hdr));

    // 1-bit corruption in SaveHeader metadata (tick, state_hash, schema_version) MUST be rejected
    std::memcpy(corrupted, buf, total_bytes);
    corrupted[offsetof(save::SaveHeader, tick)] ^= 0x01u;
    CHECK(!save::validate_save_buffer(corrupted, total_bytes, bad_hdr));

    std::memcpy(corrupted, buf, total_bytes);
    corrupted[offsetof(save::SaveHeader, state_hash)] ^= 0x01u;
    CHECK(!save::validate_save_buffer(corrupted, total_bytes, bad_hdr));

    std::memcpy(corrupted, buf, total_bytes);
    corrupted[offsetof(save::SaveHeader, game_schema_version)] ^= 0x01u;
    CHECK(!save::validate_save_buffer(corrupted, total_bytes, bad_hdr));

    // Atomic file write + overwrite + read back
    const char* test_path = "geai_test_save_atomic.gsav";
    CHECK(save::write_file_atomic(test_path, buf, total_bytes));
    // Overwrite existing file atomically
    CHECK(save::write_file_atomic(test_path, buf, total_bytes));

    byte loaded[512]{};
    usize loaded_size = 0u;
    CHECK(save::read_file(test_path, loaded, sizeof(loaded), loaded_size));
    CHECK(loaded_size == total_bytes);
    CHECK(std::memcmp(buf, loaded, total_bytes) == 0);

    save::SaveHeader loaded_hdr{};
    CHECK(save::validate_save_buffer(loaded, loaded_size, loaded_hdr));
    CHECK(loaded_hdr.tick == tick);
    CHECK(loaded_hdr.state_hash == state_hash);

    (void)std::remove(test_path);
}

// ============================================================================
// Part B: GGPO Rollback Netcode & Loopback Simulator Tests
// ============================================================================

struct PlayerInput {
    i8 move_x = 0;
    i8 move_y = 0;
    u8 buttons = 0u;
    u8 pad = 0u;
};
static_assert(std::is_trivially_copyable_v<PlayerInput>);

struct FighterState {
    i32 x[2] = {100, 900};
    i32 y[2] = {0, 0};
    i32 vx[2] = {0, 0};
    i32 vy[2] = {0, 0};
    i32 hp[2] = {1000, 1000};
    u64 score = 0u;
    u64 tick = 0u;
    PCG32 rng{0x123456789ABCDEF0ULL};

    void step(const PlayerInput inputs[2]) noexcept {
        for (u32 p = 0u; p < 2u; ++p) {
            vx[p] += static_cast<i32>(inputs[p].move_x) * 3;
            vy[p] += static_cast<i32>(inputs[p].move_y) * 3;
            // Deterministic drag
            vx[p] = (vx[p] * 7) / 8;
            vy[p] = (vy[p] * 7) / 8;
            x[p] += vx[p];
            y[p] += vy[p];

            if ((inputs[p].buttons & 0x01u) != 0u) {
                const u32 other = 1u - p;
                const i32 dx = x[p] - x[other];
                const i32 dy = y[p] - y[other];
                if (dx * dx + dy * dy < 160000) {
                    const i32 dmg = 5 + static_cast<i32>(rng.bounded_u32(7u));
                    hp[other] -= dmg;
                    score += static_cast<u64>(dmg) * (p + 1u);
                }
            }
        }
        ++tick;
    }

    u64 state_hash() const noexcept {
        u64 h = kFnv1aOffsetBasis64;
        h = fnv1a_64_value(h, x[0]);
        h = fnv1a_64_value(h, x[1]);
        h = fnv1a_64_value(h, y[0]);
        h = fnv1a_64_value(h, y[1]);
        h = fnv1a_64_value(h, vx[0]);
        h = fnv1a_64_value(h, vx[1]);
        h = fnv1a_64_value(h, vy[0]);
        h = fnv1a_64_value(h, vy[1]);
        h = fnv1a_64_value(h, hp[0]);
        h = fnv1a_64_value(h, hp[1]);
        h = fnv1a_64_value(h, score);
        h = fnv1a_64_value(h, tick);
        h = fnv1a_64_value(h, rng.state);
        h = fnv1a_64_value(h, rng.inc);
        return h;
    }
};

PlayerInput scripted_input(u8 player, u64 tick, u64 active_ticks) noexcept {
    if (tick >= active_ticks) {
        return PlayerInput{};
    }
    PlayerInput in{};
    if (player == 0u) {
        const u64 phase = (tick / 7u) % 4u;
        in.move_x = (phase == 0u || phase == 1u) ? 1 : -1;
        in.move_y = (phase == 1u) ? 1 : ((phase == 3u) ? -1 : 0);
        in.buttons = ((tick % 11u) == 0u) ? 1u : 0u;
    } else {
        const u64 phase = (tick / 9u) % 4u;
        in.move_x = (phase == 0u || phase == 2u) ? -1 : 1;
        in.move_y = (phase == 2u) ? 1 : ((phase == 0u) ? -1 : 0);
        in.buttons = ((tick % 13u) == 0u) ? 1u : 0u;
    }
    return in;
}

struct PeerRunner {
    static constexpr u32 kHistory = 64u;
    net::RollbackSession<PlayerInput, 2u, kHistory> session{};
    FighterState sim{};
    FighterState snapshots[kHistory]{};
    u64 sim_tick = 0u;

    void step_frame(u64 active_ticks, u64 target_total_ticks, u64 tamper_tick = 0xFFFFFFFFFFFFFFFFULL) noexcept {
        if (sim_tick >= target_total_ticks) {
            return;
        }
        const PlayerInput local_in = scripted_input(local_player, sim_tick, active_ticks);
        const auto plan = session.advance(sim_tick, local_in, sim.state_hash());

        if (plan.needs_rollback) {
            sim = snapshots[plan.rollback_to_tick % kHistory];
            for (u64 t = plan.rollback_to_tick; t < sim_tick; ++t) {
                PlayerInput frame_in[2]{};
                (void)session.get_inputs_for_tick(t, frame_in);
                snapshots[t % kHistory] = sim;
                session.set_state_hash(t, sim.state_hash());
                sim.step(frame_in);
            }
            session.set_state_hash(sim_tick, sim.state_hash());
        }

        if (plan.wait_for_peer) {
            return;
        }

        snapshots[sim_tick % kHistory] = sim;
        PlayerInput frame_in[2]{};
        (void)session.get_inputs_for_tick(sim_tick, frame_in);
        sim.step(frame_in);
        if (sim_tick == tamper_tick) {
            // Intentional state corruption for negative desync test
            sim.score += 1337u;
        }
        ++sim_tick;
    }

    u8 local_player = 0u;
};

void test_rollback_convergence_under_loss_and_jitter() {
    constexpr u64 kActiveTicks = 200u;
    constexpr u64 kTotalTicks = 224u;  // 200 active ticks + 24 quiet convergence ticks
    constexpr u8 kInputDelay = 2u;

    net::SimNetConditions cond{};
    cond.latency_ticks = 3u;
    cond.jitter_ticks = 2u;
    cond.drop_percent = 15u;
    cond.reorder_percent = 10u;

    net::LoopbackNetwork net;
    CHECK(net.init(2u, cond, 0x9E3779B97F4A7C15ULL));

    PeerRunner peers[2]{};
    for (u8 p = 0u; p < 2u; ++p) {
        peers[p].local_player = p;
        net::RollbackConfig cfg{};
        cfg.player_count = 2u;
        cfg.local_player = p;
        cfg.input_delay_ticks = kInputDelay;
        cfg.max_rollback_ticks = 16u;
        CHECK(peers[p].session.init(cfg, net.endpoint(p)));
    }

    // Drive both peers + simulated network until both complete kTotalTicks.
    u32 safety_iters = 0u;
    while ((peers[0].sim_tick < kTotalTicks || peers[1].sim_tick < kTotalTicks) &&
           safety_iters < 2000u) {
        peers[0].step_frame(kActiveTicks, kTotalTicks);
        peers[1].step_frame(kActiveTicks, kTotalTicks);
        net.tick();
        ++safety_iters;
    }

    CHECK(peers[0].sim_tick == kTotalTicks);
    CHECK(peers[1].sim_tick == kTotalTicks);

    // Verify adverse network conditions actually occurred and both peers rolled back.
    CHECK(net.packets_dropped() > 0u);
    CHECK(net.packets_delivered() > 0u);
    CHECK(peers[0].session.rollback_count() > 0u);
    CHECK(peers[1].session.rollback_count() > 0u);
    CHECK(!peers[0].session.desync_detected());
    CHECK(!peers[1].session.desync_detected());

    // Compute ground-truth offline reference simulation with the exact same delayed inputs.
    FighterState reference{};
    for (u64 t = 0u; t < kTotalTicks; ++t) {
        PlayerInput frame_in[2]{};
        if (t >= kInputDelay) {
            frame_in[0] = scripted_input(0u, t - kInputDelay, kActiveTicks);
            frame_in[1] = scripted_input(1u, t - kInputDelay, kActiveTicks);
        }
        reference.step(frame_in);
    }

    const u64 h0 = peers[0].sim.state_hash();
    const u64 h1 = peers[1].sim.state_hash();
    const u64 href = reference.state_hash();
    CHECK(h0 == h1);
    CHECK(h0 == href);
    CHECK(std::memcmp(&peers[0].sim, &peers[1].sim, sizeof(FighterState)) == 0);
    CHECK(std::memcmp(&peers[0].sim, &reference, sizeof(FighterState)) == 0);
}

void test_rollback_desync_detection() {
    constexpr u64 kActiveTicks = 120u;
    constexpr u64 kTotalTicks = 140u;

    net::SimNetConditions cond{};
    cond.latency_ticks = 2u;
    cond.jitter_ticks = 1u;
    cond.drop_percent = 5u;
    cond.reorder_percent = 0u;

    net::LoopbackNetwork net;
    CHECK(net.init(2u, cond, 0xCAFEBABE12345678ULL));

    PeerRunner peers[2]{};
    for (u8 p = 0u; p < 2u; ++p) {
        peers[p].local_player = p;
        net::RollbackConfig cfg{};
        cfg.player_count = 2u;
        cfg.local_player = p;
        cfg.input_delay_ticks = 2u;
        cfg.max_rollback_ticks = 12u;
        CHECK(peers[p].session.init(cfg, net.endpoint(p)));
    }

    u32 safety_iters = 0u;
    while ((peers[0].sim_tick < kTotalTicks || peers[1].sim_tick < kTotalTicks) &&
           safety_iters < 1000u) {
        peers[0].step_frame(kActiveTicks, kTotalTicks);
        // Intentionally corrupt Peer 1's state at tick 40
        peers[1].step_frame(kActiveTicks, kTotalTicks, 40u);
        net.tick();
        ++safety_iters;
    }

    CHECK(peers[0].session.desync_detected());
    CHECK(peers[1].session.desync_detected());
    CHECK(peers[0].sim.state_hash() != peers[1].sim.state_hash());
}

}  // namespace

int main() {
    test_bin_writer_reader_roundtrip();
    test_chunks_and_corruption_and_atomic_file();
    test_rollback_convergence_under_loss_and_jitter();
    test_rollback_desync_detection();
    return test::finish("test_save_net");
}
