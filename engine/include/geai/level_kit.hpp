#pragma once

#include "geai/json.hpp"
#include "geai/types.hpp"

#include <queue>
#include <string>
#include <string_view>
#include <vector>

namespace geai::level {

// ============================================================================
// Declarative Tilemap Level Kit, 4-Bit Auto-Tiler & BFS/A* Reachability Gate
// Replaces manual human TileMap editors and prevents unwinnable AI levels.
// ============================================================================

struct GridPoint {
    u32 x = 0u;
    u32 y = 0u;
};

struct LevelMap {
    std::string name = "level_01";
    u32 width = 0u;
    u32 height = 0u;
    f32 tile_size = 1.0f;
    std::vector<char> tiles;      // '#' wall, '.' floor, 'S' spawn, 'G' goal, 'E' enemy, 'P' pickup
    std::vector<u8> autotile;     // 4-bit cardinal wall neighbor mask (N=1, E=2, S=4, W=8)
    std::vector<GridPoint> spawns;
    std::vector<GridPoint> goals;
    std::vector<GridPoint> enemies;
};

struct LevelValidationReport {
    bool ok = true;
    u32 width = 0u;
    u32 height = 0u;
    u32 spawn_count = 0u;
    u32 goal_count = 0u;
    u32 shortest_path_steps = 0u;
    bool goal_reachable = false;
    std::vector<std::string> errors;
};

inline bool is_solid_tile(char ch) noexcept {
    return ch == '#';
}

inline void compute_autotile_masks(LevelMap& lvl) {
    const usize total = static_cast<usize>(lvl.width) * static_cast<usize>(lvl.height);
    lvl.autotile.assign(total, 0u);
    auto wall_at = [&](i32 x, i32 y) noexcept -> bool {
        if (x < 0 || y < 0 || x >= static_cast<i32>(lvl.width) || y >= static_cast<i32>(lvl.height)) {
            return true;  // Treat out-of-bounds as solid border
        }
        return is_solid_tile(lvl.tiles[static_cast<usize>(y) * lvl.width + static_cast<usize>(x)]);
    };

    for (u32 y = 0u; y < lvl.height; ++y) {
        for (u32 x = 0u; x < lvl.width; ++x) {
            if (!is_solid_tile(lvl.tiles[static_cast<usize>(y) * lvl.width + x])) {
                continue;
            }
            u8 mask = 0u;
            if (wall_at(static_cast<i32>(x), static_cast<i32>(y) - 1)) mask |= 1u;  // N
            if (wall_at(static_cast<i32>(x) + 1, static_cast<i32>(y))) mask |= 2u;  // E
            if (wall_at(static_cast<i32>(x), static_cast<i32>(y) + 1)) mask |= 4u;  // S
            if (wall_at(static_cast<i32>(x) - 1, static_cast<i32>(y))) mask |= 8u;  // W
            lvl.autotile[static_cast<usize>(y) * lvl.width + x] = mask;
        }
    }
}

inline bool parse_and_validate_level_json(std::string_view text,
                                          LevelMap& out,
                                          LevelValidationReport& rep) {
    out = LevelMap{};
    rep = LevelValidationReport{};

    json::Value root;
    json::ParseError perr{};
    if (!json::parse(text, root, perr) || !root.is_object()) {
        rep.ok = false;
        rep.errors.push_back("Invalid level JSON: " + perr.message);
        return false;
    }

    if (const json::Value* n = root.find("name"); n && n->is_string() && !n->as_string().empty()) {
        out.name = n->as_string();
    }
    if (const json::Value* ts = root.find("tile_size"); ts && ts->is_number()) {
        out.tile_size = static_cast<f32>(ts->as_number(1.0));
    }

    const json::Value* rows = root.find("rows");
    if (!rows || !rows->is_array() || rows->size() < 3u) {
        rep.ok = false;
        rep.errors.emplace_back("Level missing 'rows' array (minimum 3 rows)");
        return false;
    }

    out.height = static_cast<u32>(rows->size());
    if (!(*rows)[0u].is_string() || (*rows)[0u].as_string().size() < 3u) {
        rep.ok = false;
        rep.errors.emplace_back("Level rows[0] must be a string of length >= 3");
        return false;
    }
    out.width = static_cast<u32>((*rows)[0u].as_string().size());
    out.tiles.resize(static_cast<usize>(out.width) * static_cast<usize>(out.height), '.');

    for (u32 y = 0u; y < out.height; ++y) {
        if (!(*rows)[y].is_string()) {
            rep.errors.push_back("Row " + std::to_string(y) + " is not a string");
            continue;
        }
        const std::string& r = (*rows)[y].as_string();
        if (r.size() != out.width) {
            rep.errors.push_back("Row " + std::to_string(y) + " width mismatch (expected " +
                                 std::to_string(out.width) + ", got " + std::to_string(r.size()) + ")");
            continue;
        }
        for (u32 x = 0u; x < out.width; ++x) {
            const char ch = r[x];
            out.tiles[static_cast<usize>(y) * out.width + x] = ch;
            if (ch == 'S') out.spawns.push_back({x, y});
            else if (ch == 'G') out.goals.push_back({x, y});
            else if (ch == 'E') out.enemies.push_back({x, y});
        }
    }

    rep.width = out.width;
    rep.height = out.height;
    rep.spawn_count = static_cast<u32>(out.spawns.size());
    rep.goal_count = static_cast<u32>(out.goals.size());

    if (out.spawns.empty()) rep.errors.emplace_back("Level has no 'S' spawn tile");
    if (out.goals.empty()) rep.errors.emplace_back("Level has no 'G' goal tile");

    compute_autotile_masks(out);

    // Deterministic shortest-path reachability check from first spawn to any goal
    if (!out.spawns.empty() && !out.goals.empty() && rep.errors.empty()) {
        const usize n = static_cast<usize>(out.width) * static_cast<usize>(out.height);
        std::vector<i32> dist(n, -1);
        std::queue<GridPoint> q;
        const GridPoint start = out.spawns.front();
        dist[static_cast<usize>(start.y) * out.width + start.x] = 0;
        q.push(start);

        static constexpr i32 kDx[4] = {0, 1, 0, -1};
        static constexpr i32 kDy[4] = {-1, 0, 1, 0};

        while (!q.empty()) {
            const GridPoint cur = q.front();
            q.pop();
            const i32 cur_d = dist[static_cast<usize>(cur.y) * out.width + cur.x];
            if (out.tiles[static_cast<usize>(cur.y) * out.width + cur.x] == 'G') {
                rep.goal_reachable = true;
                rep.shortest_path_steps = static_cast<u32>(cur_d);
                break;
            }
            for (int dir = 0; dir < 4; ++dir) {
                const i32 nx = static_cast<i32>(cur.x) + kDx[dir];
                const i32 ny = static_cast<i32>(cur.y) + kDy[dir];
                if (nx < 0 || ny < 0 || nx >= static_cast<i32>(out.width) || ny >= static_cast<i32>(out.height)) {
                    continue;
                }
                const usize nidx = static_cast<usize>(ny) * out.width + static_cast<usize>(nx);
                if (dist[nidx] != -1 || is_solid_tile(out.tiles[nidx])) {
                    continue;
                }
                dist[nidx] = cur_d + 1;
                q.push({static_cast<u32>(nx), static_cast<u32>(ny)});
            }
        }
        if (!rep.goal_reachable) {
            rep.errors.emplace_back("Goal 'G' is unreachable from spawn 'S' (blocked by walls)");
        }
    }

    rep.ok = rep.errors.empty();
    return rep.ok;
}

}  // namespace geai::level
