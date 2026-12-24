#include "geai/engine_api.h"

#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

// Parses the whole text as a number. Unlike strtoul / operator>>, rejects trailing characters,
// out-of-range values and negative input for unsigned types (which would wrap to huge counts).
template <typename T>
bool parse_number(std::string_view text, T& out) {
    T value{};
    const char* end = text.data() + text.size();
    const auto res = std::from_chars(text.data(), end, value);
    if (res.ec != std::errc{} || res.ptr != end) {
        return false;
    }
    out = value;
    return true;
}

// Reads the next token of a REPL command into out. A missing token keeps the current value and
// succeeds only if the argument is optional.
template <typename T>
bool read_arg(std::istringstream& iss, T& out, bool optional = false) {
    std::string token;
    if (!(iss >> token)) {
        return optional;
    }
    return parse_number(token, out);
}

bool at_end(std::istringstream& iss) {
    std::string extra;
    return !(iss >> extra);
}

// One REPL command must not block the caller for hours; longer runs can be split up.
constexpr uint32_t kMaxStepsPerCommand = 1000000u;

void print_bad_arguments(const char* usage) {
    std::printf("{\"event\":\"error\",\"message\":\"bad_arguments\",\"usage\":\"%s\"}\n", usage);
    std::fflush(stdout);
}

// JSON has no word for nan and inf; null stands for them, as in the output of "observe".
std::string json_number(float value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.9g", static_cast<double>(value));
    return buffer;
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool fetch_semantic_json(const GeaiWorld* world, std::string& out_json) {
    size_t capacity = 8192;
    std::vector<char> buf(capacity);
    size_t written = 0;

    GeaiResult res = geai_observe_json(world, buf.data(), buf.size(), &written);
    if (res == GEAI_ERR_BUFFER_TOO_SMALL && written > 0) {
        buf.resize(written);
        res = geai_observe_json(world, buf.data(), buf.size(), &written);
    }
    if (res != GEAI_OK) {
        return false;
    }
    out_json.assign(buf.data(), written);
    return true;
}

int run_repl(GeaiWorld* world, float default_dt, const std::string& default_ppm_path) {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd.empty()) {
            continue;
        }

        if (cmd == "quit" || cmd == "exit") {
            std::printf("{\"event\":\"quit\",\"ok\":true}\n");
            break;
        } else if (cmd == "spawn") {
            GeaiEntityDesc desc{};
            uint32_t is_static = 0;
            if (!read_arg(iss, desc.pos_x) || !read_arg(iss, desc.pos_y) ||
                !read_arg(iss, desc.vel_x) || !read_arg(iss, desc.vel_y) ||
                !read_arg(iss, desc.half_w) || !read_arg(iss, desc.half_h) ||
                !read_arg(iss, desc.tag, true) || !read_arg(iss, is_static, true) || !at_end(iss)) {
                print_bad_arguments("spawn X Y VX VY HALF_W HALF_H [TAG] [STATIC]");
                continue;
            }
            desc.is_static = static_cast<uint8_t>(is_static != 0 ? 1 : 0);
            const uint64_t id = geai_spawn_entity(world, &desc);
            std::printf("{\"event\":\"spawn\",\"entity_id\":%" PRIu64 ",\"ok\":%s}\n",
                        id, id != 0 ? "true" : "false");
        } else if (cmd == "get") {
            uint64_t id = 0;
            if (!read_arg(iss, id) || !at_end(iss)) {
                print_bad_arguments("get ENTITY_ID");
                continue;
            }
            GeaiEntityState s{};
            const GeaiResult res = geai_get_entity(world, id, &s);
            std::printf("{\"event\":\"entity\",\"entity_id\":%" PRIu64 ",\"result\":%d,\"pos\":[%s,%s],\"vel\":[%s,%s],"
                        "\"half\":[%s,%s],\"tag\":%u}\n",
                        id, static_cast<int>(res), json_number(s.pos_x).c_str(), json_number(s.pos_y).c_str(),
                        json_number(s.vel_x).c_str(), json_number(s.vel_y).c_str(), json_number(s.half_w).c_str(),
                        json_number(s.half_h).c_str(), s.tag);
        } else if (cmd == "position" || cmd == "velocity") {
            uint64_t id = 0;
            float x = 0.0f;
            float y = 0.0f;
            if (!read_arg(iss, id) || !read_arg(iss, x) || !read_arg(iss, y) || !at_end(iss)) {
                print_bad_arguments(cmd == "position" ? "position ENTITY_ID X Y" : "velocity ENTITY_ID VX VY");
                continue;
            }
            const GeaiResult res = cmd == "position" ? geai_set_entity_position(world, id, x, y) : geai_set_entity_velocity(world, id, x, y);
            std::printf("{\"event\":\"%s\",\"entity_id\":%" PRIu64 ",\"result\":%d}\n", cmd.c_str(), id, static_cast<int>(res));
        } else if (cmd == "help") {
            std::printf("{\"event\":\"help\",\"commands\":[\"spawn X Y VX VY HALF_W HALF_H [TAG] [STATIC]\",\"destroy ENTITY_ID\","
                        "\"get ENTITY_ID\",\"position ENTITY_ID X Y\",\"velocity ENTITY_ID VX VY\",\"step [N] [DT]\","
                        "\"save [SLOT]\",\"restore [SLOT]\",\"hash\",\"observe\",\"render [PATH]\",\"quit\"]}\n");
        } else if (cmd == "destroy") {
            uint64_t id = 0;
            if (!read_arg(iss, id) || !at_end(iss)) {
                print_bad_arguments("destroy ENTITY_ID");
                continue;
            }
            const GeaiResult res = geai_destroy_entity(world, id);
            std::printf("{\"event\":\"destroy\",\"entity_id\":%" PRIu64 ",\"result\":%d}\n",
                        id, static_cast<int>(res));
        } else if (cmd == "step") {
            uint32_t n = 1;
            float dt = default_dt;
            if (!read_arg(iss, n, true) || !read_arg(iss, dt, true) || !at_end(iss) ||
                n > kMaxStepsPerCommand) {
                print_bad_arguments("step [N<=1000000] [DT]");
                continue;
            }
            const GeaiResult res = geai_step(world, n, dt);
            std::printf("{\"event\":\"step\",\"tick\":%" PRIu64 ",\"hash\":\"0x%016" PRIx64 "\",\"result\":%d}\n",
                        geai_world_tick(world), geai_state_hash(world), static_cast<int>(res));
        } else if (cmd == "save") {
            uint32_t slot = 0;
            if (!read_arg(iss, slot, true) || !at_end(iss)) {
                print_bad_arguments("save [SLOT]");
                continue;
            }
            const GeaiResult res = geai_snapshot_save(world, slot);
            std::printf("{\"event\":\"snapshot_save\",\"slot\":%u,\"result\":%d}\n",
                        slot, static_cast<int>(res));
        } else if (cmd == "restore") {
            uint32_t slot = 0;
            if (!read_arg(iss, slot, true) || !at_end(iss)) {
                print_bad_arguments("restore [SLOT]");
                continue;
            }
            const GeaiResult res = geai_snapshot_restore(world, slot);
            std::printf("{\"event\":\"snapshot_restore\",\"slot\":%u,\"tick\":%" PRIu64
                        ",\"hash\":\"0x%016" PRIx64 "\",\"result\":%d}\n",
                        slot, geai_world_tick(world), geai_state_hash(world), static_cast<int>(res));
        } else if (cmd == "hash") {
            std::printf("{\"event\":\"hash\",\"tick\":%" PRIu64 ",\"entities\":%u,\"hash\":\"0x%016" PRIx64 "\"}\n",
                        geai_world_tick(world), geai_world_entity_count(world), geai_state_hash(world));
        } else if (cmd == "observe") {
            std::string json;
            if (fetch_semantic_json(world, json)) {
                std::printf("%s\n", json.c_str());
            } else {
                std::printf("{\"event\":\"observe\",\"ok\":false}\n");
            }
        } else if (cmd == "render") {
            std::string path = default_ppm_path;
            // The rest of the line is the path, so it may contain spaces.
            std::string rest;
            std::getline(iss >> std::ws, rest);
            while (!rest.empty() && (rest.back() == '\r' || rest.back() == ' ')) {
                rest.pop_back();
            }
            if (!rest.empty()) {
                path = rest;
            }
            GeaiRenderConfig cfg{};
            cfg.width = 320;
            cfg.height = 240;
            cfg.view_min_x = -20.0f;
            cfg.view_min_y = -15.0f;
            cfg.view_max_x = 20.0f;
            cfg.view_max_y = 15.0f;
            cfg.draw_velocities = 1;
            cfg.draw_collisions = 1;
            cfg.draw_grid = 1;
            const GeaiResult res = geai_render_ppm(world, &cfg, path.c_str());
            const std::string escaped_path = json_escape(path);
            std::printf("{\"event\":\"render\",\"path\":\"%s\",\"result\":%d}\n",
                        escaped_path.c_str(), static_cast<int>(res));
        } else {
            std::printf("{\"event\":\"error\",\"message\":\"unknown_command\"}\n");
        }
        std::fflush(stdout);
    }
    return 0;
}

int run_demo(uint32_t steps, float dt, uint64_t seed, const std::string& ppm_path) {
    GeaiWorldConfig cfg{};
    cfg.max_entities = 1024;
    cfg.rng_seed = seed;
    cfg.bounds_min_x = -20.0f;
    cfg.bounds_min_y = -15.0f;
    cfg.bounds_max_x = 20.0f;
    cfg.bounds_max_y = 15.0f;

    GeaiWorld* world = geai_world_create(&cfg);
    if (!world) {
        std::fprintf(stderr, "geai_cli: failed to create world\n");
        return 1;
    }

    // Arena walls (static)
    const GeaiEntityDesc walls[] = {
        {0.0f, -14.0f, 0.0f, 0.0f, 19.0f, 0.5f, GEAI_TAG_WALL, 1},
        {0.0f, 14.0f, 0.0f, 0.0f, 19.0f, 0.5f, GEAI_TAG_WALL, 1},
        {-19.0f, 0.0f, 0.0f, 0.0f, 0.5f, 14.0f, GEAI_TAG_WALL, 1},
        {19.0f, 0.0f, 0.0f, 0.0f, 0.5f, 14.0f, GEAI_TAG_WALL, 1},
    };
    for (const auto& w : walls) {
        if (geai_spawn_entity(world, &w) == 0) {
            std::fprintf(stderr, "geai_cli: failed to spawn wall\n");
            geai_world_destroy(world);
            return 1;
        }
    }

    // Dynamic entities + hazard + goal
    const GeaiEntityDesc actors[] = {
        {-8.0f, 0.0f, 6.0f, 1.5f, 1.0f, 1.0f, GEAI_TAG_PLAYER, 0},
        {2.0f, 1.0f, -4.0f, -0.5f, 1.0f, 1.0f, GEAI_TAG_ENEMY, 0},
        {6.0f, -4.0f, -3.0f, 3.0f, 0.8f, 0.8f, GEAI_TAG_ENEMY, 0},
        {0.0f, -8.0f, 0.0f, 0.0f, 1.2f, 1.2f, GEAI_TAG_HAZARD, 1},
        {14.0f, 6.0f, 0.0f, 0.0f, 1.2f, 1.2f, GEAI_TAG_GOAL, 1},
    };
    for (const auto& a : actors) {
        if (geai_spawn_entity(world, &a) == 0) {
            std::fprintf(stderr, "geai_cli: failed to spawn actor\n");
            geai_world_destroy(world);
            return 1;
        }
    }

    const uint64_t hash_tick0 = geai_state_hash(world);
    if (geai_snapshot_save(world, 0) != GEAI_OK) {
        std::fprintf(stderr, "geai_cli: snapshot save failed\n");
        geai_world_destroy(world);
        return 1;
    }

    // Run 1
    if (geai_step(world, steps, dt) != GEAI_OK) {
        std::fprintf(stderr, "geai_cli: simulation step failed (run 1)\n");
        geai_world_destroy(world);
        return 1;
    }
    const uint64_t hash_run1 = geai_state_hash(world);
    const uint64_t tick_run1 = geai_world_tick(world);

    std::string semantic_json;
    if (!fetch_semantic_json(world, semantic_json)) {
        std::fprintf(stderr, "geai_cli: observe_json failed\n");
        geai_world_destroy(world);
        return 1;
    }

    // Render offscreen PPM frame
    GeaiRenderConfig rcfg{};
    rcfg.width = 320;
    rcfg.height = 240;
    rcfg.view_min_x = cfg.bounds_min_x;
    rcfg.view_min_y = cfg.bounds_min_y;
    rcfg.view_max_x = cfg.bounds_max_x;
    rcfg.view_max_y = cfg.bounds_max_y;
    rcfg.draw_velocities = 1;
    rcfg.draw_collisions = 1;
    rcfg.draw_grid = 1;

    const GeaiResult render_res = geai_render_ppm(world, &rcfg, ppm_path.c_str());
    if (render_res != GEAI_OK) {
        std::fprintf(stderr, "geai_cli: render_ppm failed (%d)\n", static_cast<int>(render_res));
        geai_world_destroy(world);
        return 1;
    }

    // Time-travel restore to Tick 0 and Run 2
    if (geai_snapshot_restore(world, 0) != GEAI_OK) {
        std::fprintf(stderr, "geai_cli: snapshot restore failed\n");
        geai_world_destroy(world);
        return 1;
    }
    const uint64_t hash_restored = geai_state_hash(world);

    if (geai_step(world, steps, dt) != GEAI_OK) {
        std::fprintf(stderr, "geai_cli: simulation step failed (run 2)\n");
        geai_world_destroy(world);
        return 1;
    }
    const uint64_t hash_run2 = geai_state_hash(world);

    const bool deterministic = (hash_tick0 == hash_restored) && (hash_run1 == hash_run2);

    const std::string escaped_ppm = json_escape(ppm_path);
    std::printf(
        "{\"event\":\"demo_summary\",\"steps\":%u,\"tick\":%" PRIu64 ",\"entities\":%u,"
        "\"hash_tick0\":\"0x%016" PRIx64 "\",\"hash_restored\":\"0x%016" PRIx64 "\","
        "\"hash_run1\":\"0x%016" PRIx64 "\",\"hash_run2\":\"0x%016" PRIx64 "\","
        "\"deterministic\":%s,\"ppm\":\"%s\"}\n",
        steps, tick_run1, geai_world_entity_count(world),
        hash_tick0, hash_restored, hash_run1, hash_run2,
        deterministic ? "true" : "false", escaped_ppm.c_str());

    std::printf("{\"event\":\"semantic_graph\",\"data\":%s}\n", semantic_json.c_str());

    geai_world_destroy(world);
    return deterministic ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t steps = 120;
    float dt = 1.0f / 60.0f;
    uint64_t seed = 1337ULL;
    std::string ppm_path = "geai_frame.ppm";
    bool repl = false;

    constexpr const char* kUsage =
        "Usage: geai_cli [--steps N] [--dt F] [--seed N] [--ppm PATH] [--repl]\n"
        "--repl reads one command per line (\"help\" lists them) and answers each with one line of JSON.\n";

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--repl") {
            repl = true;
            continue;
        }
        if (arg == "--help" || arg == "-h") {
            std::printf("%s", kUsage);
            return 0;
        }

        const char* value = (i + 1 < argc) ? argv[i + 1] : nullptr;
        bool ok = false;
        if (value != nullptr) {
            if (arg == "--steps") {
                ok = parse_number(value, steps);
            } else if (arg == "--dt") {
                ok = parse_number(value, dt);
            } else if (arg == "--seed") {
                ok = parse_number(value, seed);
            } else if (arg == "--ppm") {
                ppm_path = value;
                ok = !ppm_path.empty();
            }
        }
        if (!ok) {
            std::fprintf(stderr, "geai_cli: unknown option or bad value: %s\n%s", argv[i], kUsage);
            return 1;
        }
        ++i;
    }

    if (repl) {
        GeaiWorldConfig cfg{};
        cfg.max_entities = 1024;
        cfg.rng_seed = seed;
        cfg.bounds_min_x = -20.0f;
        cfg.bounds_min_y = -15.0f;
        cfg.bounds_max_x = 20.0f;
        cfg.bounds_max_y = 15.0f;
        GeaiWorld* world = geai_world_create(&cfg);
        if (!world) {
            std::fprintf(stderr, "geai_cli: failed to create world\n");
            return 1;
        }
        const int rc = run_repl(world, dt, ppm_path);
        geai_world_destroy(world);
        return rc;
    }

    return run_demo(steps, dt, seed, ppm_path);
}
