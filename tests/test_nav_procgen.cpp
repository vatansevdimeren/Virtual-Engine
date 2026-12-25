#include "heap_check.hpp"
#include "test_support.hpp"

#include "geai/nav.hpp"
#include "geai/procgen.hpp"

#include <cmath>
#include <cstring>

using namespace geai;

namespace {

void test_nav_grid_and_astar() {
    memory::LinearArena arena;
    memory::FrameStackAllocator scratch;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL));
    CHECK(scratch.init(1024ULL * 1024ULL));

    nav::NavGrid grid;
    CHECK(grid.init(20, 20, 2.0f, Vec2{-10.0f, -10.0f}, arena));

    // Coordinate round-trip
    const nav::GridCoord sample_c{7, 13};
    const Vec2 world_p = grid.grid_to_world(sample_c);
    CHECK(grid.world_to_grid(world_p) == sample_c);
    CHECK(grid.cost_at(sample_c) == 1u);
    CHECK(grid.cost_at(-1, 0) == 0u);
    CHECK(grid.cost_at(20, 5) == 0u);

    // Build an L-shaped wall blocking direct path from (2, 2) to (16, 16)
    for (i32 x = 5; x <= 14; ++x) {
        grid.set_cost(x, 10, 0);
    }
    for (i32 y = 4; y <= 10; ++y) {
        grid.set_cost(14, y, 0);
    }

    CHECK(!grid.line_of_sight({2, 2}, {16, 16}));
    CHECK(grid.line_of_sight({1, 1}, {1, 18}));

    nav::GridCoord raw_path[256]{};
    nav::GridCoord smooth_path[256]{};

    const u32 raw_len = nav::find_path_astar(
        grid, {2, 2}, {16, 16}, raw_path, 256, scratch, true, false);
    CHECK(raw_len > 2u);
    CHECK(raw_path[0] == (nav::GridCoord{2, 2}));
    CHECK(raw_path[raw_len - 1u] == (nav::GridCoord{16, 16}));
    CHECK(scratch.used_bytes() == 0u);

    for (u32 i = 0; i < raw_len; ++i) {
        CHECK(grid.is_walkable(raw_path[i]));
        if (i + 1u < raw_len) {
            const i32 dx = std::abs(raw_path[i + 1u].x - raw_path[i].x);
            const i32 dy = std::abs(raw_path[i + 1u].y - raw_path[i].y);
            CHECK(dx <= 1 && dy <= 1 && (dx + dy) > 0);
        }
    }

    const u32 smooth_len = nav::find_path_astar(
        grid, {2, 2}, {16, 16}, smooth_path, 256, scratch, true, true);
    CHECK(smooth_len >= 2u);
    CHECK(smooth_len < raw_len);
    CHECK(smooth_path[0] == (nav::GridCoord{2, 2}));
    CHECK(smooth_path[smooth_len - 1u] == (nav::GridCoord{16, 16}));
    CHECK(scratch.used_bytes() == 0u);

    for (u32 i = 0; i + 1u < smooth_len; ++i) {
        CHECK(grid.line_of_sight(smooth_path[i], smooth_path[i + 1u]));
    }

    // Blocked goal returns 0
    grid.set_cost(18, 18, 0);
    const u32 blocked_len = nav::find_path_astar(
        grid, {2, 2}, {18, 18}, raw_path, 256, scratch, true, true);
    CHECK(blocked_len == 0u);
    CHECK(scratch.used_bytes() == 0u);

    // Trivial start == goal returns 1
    const u32 same_len = nav::find_path_astar(
        grid, {2, 2}, {2, 2}, raw_path, 256, scratch, true, true);
    CHECK(same_len == 1u);
    CHECK(raw_path[0] == (nav::GridCoord{2, 2}));

    scratch.shutdown();
    arena.shutdown();
}

void test_flow_field_reaches_goal() {
    memory::LinearArena arena;
    memory::FrameStackAllocator scratch;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL));
    CHECK(scratch.init(1024ULL * 1024ULL));

    nav::NavGrid grid;
    CHECK(grid.init(16, 16, 1.0f, Vec2{0.0f, 0.0f}, arena));

    // L-shaped obstacle
    for (i32 x = 4; x <= 11; ++x) {
        grid.set_cost(x, 8, 0);
    }
    for (i32 y = 3; y <= 8; ++y) {
        grid.set_cost(11, y, 0);
    }

    // Completely walled-off unreachable pocket at (14, 14)
    grid.set_cost(13, 13, 0);
    grid.set_cost(14, 13, 0);
    grid.set_cost(15, 13, 0);
    grid.set_cost(13, 14, 0);
    grid.set_cost(15, 14, 0);
    grid.set_cost(13, 15, 0);
    grid.set_cost(14, 15, 0);
    grid.set_cost(15, 15, 0);

    nav::FlowField field;
    CHECK(nav::init_flow_field(field, grid.width, grid.height, arena));

    const nav::GridCoord goal{2, 2};
    CHECK(nav::build_flow_field(grid, goal, field, scratch));
    CHECK(scratch.used_bytes() == 0u);

    const usize pocket_idx = 14u * grid.width + 14u;
    CHECK(field.dist[pocket_idx] == nav::kFlowUnreachable);
    CHECK(field.dist[static_cast<usize>(goal.y) * grid.width + static_cast<usize>(goal.x)] == 0u);

    // Every reachable cell must follow sample_flow to the goal.
    u32 reachable_checked = 0u;
    for (u32 y = 0; y < grid.height; ++y) {
        for (u32 x = 0; x < grid.width; ++x) {
            const usize idx = static_cast<usize>(y) * grid.width + static_cast<usize>(x);
            if (field.dist[idx] == nav::kFlowUnreachable) {
                continue;
            }
            ++reachable_checked;

            nav::GridCoord cur{static_cast<i32>(x), static_cast<i32>(y)};
            u32 steps = 0u;
            const u32 max_steps = grid.width * grid.height;
            while (!(cur == goal) && steps < max_steps) {
                const Vec2 dir = nav::sample_flow(field, grid, grid.grid_to_world(cur));
                CHECK(dir.length_sq() > 0.5f);
                const i32 step_x = (dir.x > 0.25f) ? 1 : ((dir.x < -0.25f) ? -1 : 0);
                const i32 step_y = (dir.y > 0.25f) ? 1 : ((dir.y < -0.25f) ? -1 : 0);
                CHECK(step_x != 0 || step_y != 0);
                cur.x += step_x;
                cur.y += step_y;
                CHECK(grid.is_walkable(cur));
                ++steps;
            }
            CHECK(cur == goal);
        }
    }
    CHECK(reachable_checked > 200u);

    scratch.shutdown();
    arena.shutdown();
}

void test_separation_steering() {
    const Vec2 a{0.0f, 0.0f};
    const Vec2 b{0.5f, 0.0f};
    const Vec2 far_agent{10.0f, 0.0f};

    const Vec2 neighbors_a[2] = {b, far_agent};
    const Vec2 neighbors_b[2] = {a, far_agent};

    const Vec2 steer_a = nav::compute_separation_steering(a, 2.0f, neighbors_a, 2, 1.5f);
    const Vec2 steer_b = nav::compute_separation_steering(b, 2.0f, neighbors_b, 2, 1.5f);

    // Overlapping agents are pushed apart in opposite directions along X
    CHECK(steer_a.x < -0.5f);
    CHECK(std::fabs(steer_a.y) < 1e-5f);
    CHECK(steer_b.x > 0.5f);
    CHECK(std::fabs(steer_a.x + steer_b.x) < 1e-5f);

    // Outside radius -> zero steering
    const Vec2 steer_far = nav::compute_separation_steering(far_agent, 2.0f, neighbors_a, 1, 1.0f);
    CHECK(steer_far.length_sq() == 0.0f);
}

void test_bsp_dungeon_and_astar_connectivity() {
    memory::LinearArena arena;
    memory::FrameStackAllocator scratch;
    CHECK(arena.init(2ULL * 1024ULL * 1024ULL, 128ULL * 1024ULL));
    CHECK(scratch.init(1024ULL * 1024ULL));

    procgen::Tilemap map;
    CHECK(procgen::init_tilemap(map, 64, 64, arena, 0));

    PCG32 rng(0x123456789ABCDEF0ULL);
    procgen::RoomRect rooms[32]{};
    const u32 room_count = procgen::generate_bsp_dungeon(map, rng, rooms, 32, 5, 1, 0);
    CHECK(room_count >= 4u);
    CHECK(room_count <= 32u);

    // Verify rooms are in bounds and pairwise non-overlapping
    for (u32 i = 0; i < room_count; ++i) {
        CHECK(rooms[i].w >= 5 && rooms[i].h >= 5);
        CHECK(rooms[i].x >= 1 && rooms[i].y >= 1);
        CHECK(rooms[i].x + rooms[i].w < static_cast<i32>(map.width));
        CHECK(rooms[i].y + rooms[i].h < static_cast<i32>(map.height));
        for (u32 j = i + 1u; j < room_count; ++j) {
            const bool separated =
                (rooms[i].x + rooms[i].w <= rooms[j].x) ||
                (rooms[j].x + rooms[j].w <= rooms[i].x) ||
                (rooms[i].y + rooms[i].h <= rooms[j].y) ||
                (rooms[j].y + rooms[j].h <= rooms[i].y);
            CHECK(separated);
        }
    }

    // Build NavGrid from Tilemap and verify A* connects Room 0 center to last Room center
    nav::NavGrid nav_grid;
    CHECK(nav_grid.init(map.width, map.height, 1.0f, Vec2{0.0f, 0.0f}, arena));
    for (u32 y = 0; y < map.height; ++y) {
        for (u32 x = 0; x < map.width; ++x) {
            const u16 t = procgen::tile_at(map, static_cast<i32>(x), static_cast<i32>(y));
            nav_grid.set_cost(static_cast<i32>(x), static_cast<i32>(y), t == 1u ? 1u : 0u);
        }
    }

    const nav::GridCoord start{rooms[0].center_x(), rooms[0].center_y()};
    const nav::GridCoord goal{rooms[room_count - 1u].center_x(), rooms[room_count - 1u].center_y()};
    nav::GridCoord path[512]{};
    const u32 path_len = nav::find_path_astar(nav_grid, start, goal, path, 512, scratch, false, false);
    CHECK(path_len >= 2u);
    CHECK(path[0] == start);
    CHECK(path[path_len - 1u] == goal);

    // Determinism check for BSP dungeon
    procgen::Tilemap map2;
    CHECK(procgen::init_tilemap(map2, 64, 64, arena, 0));
    PCG32 rng2(0x123456789ABCDEF0ULL);
    procgen::RoomRect rooms2[32]{};
    const u32 room_count2 = procgen::generate_bsp_dungeon(map2, rng2, rooms2, 32, 5, 1, 0);
    CHECK(room_count == room_count2);
    CHECK(std::memcmp(map.tiles, map2.tiles, static_cast<usize>(map.width) * map.height * sizeof(u16)) == 0);

    // Autotile 4-bit NESW mask check
    procgen::Tilemap mini;
    CHECK(procgen::init_tilemap(mini, 5, 5, arena, 0));
    procgen::set_tile(mini, 2, 2, 1);
    procgen::set_tile(mini, 2, 1, 1);  // North = 1
    procgen::set_tile(mini, 3, 2, 1);  // East  = 2
    CHECK(procgen::autotile_mask4(mini, 2, 2, 1) == (1u | 2u));
    procgen::set_tile(mini, 2, 3, 1);  // South = 4
    procgen::set_tile(mini, 1, 2, 1);  // West  = 8
    CHECK(procgen::autotile_mask4(mini, 2, 2, 1) == 15u);
    CHECK(procgen::autotile_mask4(mini, 0, 0, 1) == 0u);

    scratch.shutdown();
    arena.shutdown();
}

void test_cellular_caves_determinism() {
    memory::LinearArena arena;
    memory::FrameStackAllocator scratch;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL));
    CHECK(scratch.init(1024ULL * 1024ULL));

    procgen::Tilemap cave_a;
    procgen::Tilemap cave_b;
    procgen::Tilemap cave_c;
    CHECK(procgen::init_tilemap(cave_a, 48, 48, arena, 0));
    CHECK(procgen::init_tilemap(cave_b, 48, 48, arena, 0));
    CHECK(procgen::init_tilemap(cave_c, 48, 48, arena, 0));

    PCG32 rng_a(42ULL);
    PCG32 rng_b(42ULL);
    PCG32 rng_c(999ULL);

    procgen::generate_cellular_caves(cave_a, rng_a, scratch, 0.45f, 4, 1, 0);
    procgen::generate_cellular_caves(cave_b, rng_b, scratch, 0.45f, 4, 1, 0);
    procgen::generate_cellular_caves(cave_c, rng_c, scratch, 0.45f, 4, 1, 0);
    CHECK(scratch.used_bytes() == 0u);

    const usize bytes = static_cast<usize>(cave_a.width) * cave_a.height * sizeof(u16);
    CHECK(std::memcmp(cave_a.tiles, cave_b.tiles, bytes) == 0);
    CHECK(std::memcmp(cave_a.tiles, cave_c.tiles, bytes) != 0);

    // Borders must remain walls; interior must contain both floor and wall tiles
    u32 floors = 0u;
    u32 walls = 0u;
    for (u32 y = 0; y < cave_a.height; ++y) {
        for (u32 x = 0; x < cave_a.width; ++x) {
            const u16 t = procgen::tile_at(cave_a, static_cast<i32>(x), static_cast<i32>(y));
            if (x == 0u || y == 0u || x + 1u == cave_a.width || y + 1u == cave_a.height) {
                CHECK(t == 0u);
            }
            if (t == 1u) {
                ++floors;
            } else {
                ++walls;
            }
        }
    }
    CHECK(floors > 100u);
    CHECK(walls > 100u);

    scratch.shutdown();
    arena.shutdown();
}

void test_noise_range_and_determinism() {
    constexpr u64 kSeedA = 0xCAFEBABE12345678ULL;
    constexpr u64 kSeedB = 0xDEADBEEF87654321ULL;

    f32 val_min = 10.0f, val_max = -10.0f;
    f32 grad_min = 10.0f, grad_max = -10.0f;
    f32 worley_min = 10.0f, worley_max = -10.0f;
    f32 fbm_min = 10.0f, fbm_max = -10.0f;
    bool seed_differs = false;

    for (i32 iy = -10; iy < 10; ++iy) {
        for (i32 ix = -10; ix < 10; ++ix) {
            const f32 x = static_cast<f32>(ix) * 0.37f;
            const f32 y = static_cast<f32>(iy) * 0.41f;

            const f32 v1 = procgen::value_noise_2d(x, y, kSeedA);
            const f32 v2 = procgen::value_noise_2d(x, y, kSeedA);
            CHECK(v1 == v2);
            CHECK(v1 >= 0.0f && v1 <= 1.0f);
            if (v1 < val_min) val_min = v1;
            if (v1 > val_max) val_max = v1;

            const f32 g1 = procgen::gradient_noise_2d(x, y, kSeedA);
            const f32 g2 = procgen::gradient_noise_2d(x, y, kSeedA);
            CHECK(g1 == g2);
            CHECK(g1 >= -1.0f && g1 <= 1.0f);
            if (g1 < grad_min) grad_min = g1;
            if (g1 > grad_max) grad_max = g1;

            const f32 w1 = procgen::worley_noise_2d(x, y, kSeedA);
            const f32 w2 = procgen::worley_noise_2d(x, y, kSeedA);
            CHECK(w1 == w2);
            CHECK(w1 >= 0.0f && w1 <= 1.0f);
            if (w1 < worley_min) worley_min = w1;
            if (w1 > worley_max) worley_max = w1;

            const f32 f1 = procgen::fbm_2d(x, y, kSeedA, 4, 2.0f, 0.5f);
            const f32 f2 = procgen::fbm_2d(x, y, kSeedA, 4, 2.0f, 0.5f);
            CHECK(f1 == f2);
            CHECK(f1 >= -1.0f && f1 <= 1.0f);
            if (f1 < fbm_min) fbm_min = f1;
            if (f1 > fbm_max) fbm_max = f1;

            if (procgen::value_noise_2d(x, y, kSeedB) != v1) {
                seed_differs = true;
            }
        }
    }

    CHECK(val_max - val_min > 0.4f);
    CHECK(grad_max - grad_min > 0.6f);
    CHECK(worley_max - worley_min > 0.3f);
    CHECK(fbm_max - fbm_min > 0.4f);
    CHECK(seed_differs);
}

void test_weighted_table_distribution() {
    const procgen::WeightedEntry table[4] = {
        {10u, 10.0f},  // 10%
        {20u, 30.0f},  // 30%
        {30u, 60.0f},  // 60%
        {40u, 0.0f},   // 0% (never picked)
    };

    PCG32 rng(20261225ULL);
    u32 counts[4] = {0u, 0u, 0u, 0u};
    constexpr u32 kSamples = 10000u;

    for (u32 i = 0; i < kSamples; ++i) {
        const u32 picked = procgen::pick_weighted(table, 4u, rng);
        if (picked == 10u) ++counts[0];
        else if (picked == 20u) ++counts[1];
        else if (picked == 30u) ++counts[2];
        else if (picked == 40u) ++counts[3];
        else CHECK(false);
    }

    CHECK(counts[3] == 0u);
    CHECK(counts[0] > 800u && counts[0] < 1200u);
    CHECK(counts[1] > 2700u && counts[1] < 3300u);
    CHECK(counts[2] > 5700u && counts[2] < 6300u);
}

}  // namespace

int main() {
    test_nav_grid_and_astar();
    test_flow_field_reaches_goal();
    test_separation_steering();
    test_bsp_dungeon_and_astar_connectivity();
    test_cellular_caves_determinism();
    test_noise_range_and_determinism();
    test_weighted_table_distribution();
    return test::finish("test_nav_procgen");
}
