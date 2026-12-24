#include "geai/ecs.hpp"
#include "geai/engine_api.h"
#include "geai/memory.hpp"
#include "geai/observer.hpp"
#include "geai/physics.hpp"
#include "heap_check.hpp"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool read_file_bytes(const char* path, std::vector<geai::u8>& out) {
    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) {
        return false;
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return false;
    }
    const long sz = std::ftell(fp);
    if (sz < 0) {
        std::fclose(fp);
        return false;
    }
    if (std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return false;
    }
    out.resize(static_cast<geai::usize>(sz));
    const geai::usize read_n = (sz > 0) ? std::fread(out.data(), 1u, out.size(), fp) : 0u;
    std::fclose(fp);
    return read_n == out.size();
}

bool verify_ppm_file(const char* path, geai::u32 expected_w, geai::u32 expected_h) {
    std::vector<geai::u8> bytes;
    if (!read_file_bytes(path, bytes)) {
        return false;
    }
    char header[64];
    const int hlen = std::snprintf(header, sizeof(header), "P6\n%u %u\n255\n", expected_w, expected_h);
    if (hlen <= 0) {
        return false;
    }
    const geai::usize expected_total =
        static_cast<geai::usize>(hlen) + static_cast<geai::usize>(expected_w) * expected_h * 3u;
    if (bytes.size() != expected_total) {
        return false;
    }
    if (std::memcmp(bytes.data(), header, static_cast<geai::usize>(hlen)) != 0) {
        return false;
    }
    return true;
}

bool json_delimiters_balanced(const std::string& json) {
    int brace_depth = 0;
    int bracket_depth = 0;
    bool in_string = false;
    for (geai::usize i = 0; i < json.size(); ++i) {
        const char c = json[i];
        if (c == '"' && (i == 0 || json[i - 1] != '\\')) {
            in_string = !in_string;
            continue;
        }
        if (in_string) {
            continue;
        }
        if (c == '{') ++brace_depth;
        else if (c == '}') --brace_depth;
        else if (c == '[') ++bracket_depth;
        else if (c == ']') --bracket_depth;
        if (brace_depth < 0 || bracket_depth < 0) {
            return false;
        }
    }
    return !in_string && brace_depth == 0 && bracket_depth == 0;
}

void test_semantic_observer_json() {
    geai::ecs::World world;
    geai::ecs::WorldConfig cfg{};
    cfg.max_entities = 64;
    cfg.rng_seed = 12345ULL;
    cfg.bounds_min_x = -20.0f;
    cfg.bounds_min_y = -20.0f;
    cfg.bounds_max_x = 20.0f;
    cfg.bounds_max_y = 20.0f;
    CHECK(world.init(cfg));

    geai::ecs::EntityDesc player{};
    player.pos_x = 0.0f;
    player.pos_y = 0.0f;
    player.vel_x = 2.5f;
    player.vel_y = 0.0f;
    player.half_w = 1.0f;
    player.half_h = 1.0f;
    player.tag = geai::ecs::TAG_PLAYER;
    const geai::EntityId pid = world.spawn_entity(player);
    CHECK(pid.is_valid());

    geai::ecs::EntityDesc enemy{};
    enemy.pos_x = 1.5f;
    enemy.pos_y = 0.0f;
    enemy.vel_x = -1.0f;
    enemy.vel_y = 0.0f;
    enemy.half_w = 1.0f;
    enemy.half_h = 1.0f;
    enemy.tag = geai::ecs::TAG_ENEMY;
    const geai::EntityId eid = world.spawn_entity(enemy);
    CHECK(eid.is_valid());

    geai::ecs::EntityDesc hazard{};
    hazard.pos_x = 0.0f;
    hazard.pos_y = 2.0f;
    hazard.half_w = 0.5f;
    hazard.half_h = 0.5f;
    hazard.tag = geai::ecs::TAG_HAZARD;
    hazard.is_static = 1;
    CHECK(world.spawn_entity(hazard).is_valid());

    geai::memory::FrameStackAllocator frame_alloc;
    CHECK(frame_alloc.init(1024u * 1024u, geai::memory::MEM_PHYSICS));

    std::vector<geai::physics::CollisionEvent> ev_storage(64);
    geai::physics::CollisionEventBuffer ev_buf{};
    ev_buf.bind(ev_storage.data(), 64u);

    (void)geai::physics::step_physics(world, frame_alloc, 1.0f / 60.0f, ev_buf);
    world.advance_tick(1);

    geai::observer::AnomalyDetector detector;
    const auto& report = detector.update(world);
    CHECK(!report.has_anomalies());

    const std::string json = geai::observer::SemanticObserver::export_json(world, &ev_buf, &report);
    CHECK(!json.empty());
    CHECK(json_delimiters_balanced(json));
    CHECK(json.find("\"tick\":1") != std::string::npos);
    CHECK(json.find("\"state_hash\":\"0x") != std::string::npos);
    CHECK(json.find("\"entity_count\":3") != std::string::npos);
    CHECK(json.find("\"spatial_summary\":") != std::string::npos);
    CHECK(json.find("\"player_near_enemy\"") != std::string::npos);
    CHECK(json.find("\"player_near_hazard\"") != std::string::npos);
    CHECK(json.find("\"tag\":\"player\"") != std::string::npos);
    CHECK(json.find("\"collisions\":[{") != std::string::npos);

    // Buffer sizing round-trip
    geai::usize needed = 0;
    char tiny[8]{};
    CHECK(!geai::observer::SemanticObserver::export_json_to_buffer(
        world, tiny, sizeof(tiny), &needed, &ev_buf, &report));
    CHECK(needed == json.size() + 1u);

    std::vector<char> exact_buf(needed);
    geai::usize written = 0;
    CHECK(geai::observer::SemanticObserver::export_json_to_buffer(
        world, exact_buf.data(), exact_buf.size(), &written, &ev_buf, &report));
    CHECK(written == json.size());
    CHECK(std::strcmp(exact_buf.data(), json.c_str()) == 0);

    frame_alloc.shutdown();
    world.shutdown();
}

void test_anomaly_detection() {
    geai::ecs::World world;
    geai::ecs::WorldConfig cfg{};
    cfg.max_entities = 32;
    cfg.bounds_min_x = -10.0f;
    cfg.bounds_min_y = -10.0f;
    cfg.bounds_max_x = 10.0f;
    cfg.bounds_max_y = 10.0f;
    CHECK(world.init(cfg));

    // Entity 0: NaN position
    geai::ecs::EntityDesc nan_ent{};
    nan_ent.pos_x = std::numeric_limits<float>::quiet_NaN();
    nan_ent.pos_y = 0.0f;
    nan_ent.tag = geai::ecs::TAG_ENEMY;
    CHECK(world.spawn_entity(nan_ent).is_valid());

    // Entity 1: Inf velocity + Out-of-bounds position
    geai::ecs::EntityDesc oob_inf_ent{};
    oob_inf_ent.pos_x = 50.0f;
    oob_inf_ent.pos_y = 0.0f;
    oob_inf_ent.vel_x = std::numeric_limits<float>::infinity();
    oob_inf_ent.vel_y = 0.0f;
    oob_inf_ent.tag = geai::ecs::TAG_PROJECTILE;
    CHECK(world.spawn_entity(oob_inf_ent).is_valid());

    // Entity 2: Stuck player (stationary for threshold ticks)
    geai::ecs::EntityDesc stuck_player{};
    stuck_player.pos_x = 0.0f;
    stuck_player.pos_y = 0.0f;
    stuck_player.vel_x = 0.0f;
    stuck_player.vel_y = 0.0f;
    stuck_player.tag = geai::ecs::TAG_PLAYER;
    CHECK(world.spawn_entity(stuck_player).is_valid());

    geai::observer::AnomalyDetector detector;
    geai::observer::AnomalyConfig acfg{};
    acfg.stuck_tick_threshold = 4u;

    for (geai::u32 t = 0; t < 6u; ++t) {
        world.advance_tick(1);
        (void)detector.update(world, acfg);
    }

    const auto& report = detector.last_report();
    CHECK(report.has_anomalies());
    CHECK(report.nan_inf_count >= 2u);
    CHECK(report.out_of_bounds_count == 1u);
    CHECK(report.stuck_count == 1u);

    bool found_nan_pos = false;
    bool found_inf_vel = false;
    bool found_oob = false;
    bool found_stuck = false;
    for (const auto& rec : report.records) {
        if (rec.type == geai::observer::ANOMALY_NAN_POSITION) found_nan_pos = true;
        if (rec.type == geai::observer::ANOMALY_INF_VELOCITY) found_inf_vel = true;
        if (rec.type == geai::observer::ANOMALY_OUT_OF_BOUNDS) found_oob = true;
        if (rec.type == geai::observer::ANOMALY_STUCK) found_stuck = true;
    }
    CHECK(found_nan_pos);
    CHECK(found_inf_vel);
    CHECK(found_oob);
    CHECK(found_stuck);

    // Ensure SemanticObserver emits valid JSON (null instead of nan/inf)
    const std::string json = geai::observer::SemanticObserver::export_json(world, nullptr, &report);
    CHECK(json_delimiters_balanced(json));
    CHECK(json.find("null") != std::string::npos);
    CHECK(json.find("\"nan_position\"") != std::string::npos);
    CHECK(json.find("\"inf_velocity\"") != std::string::npos);
    CHECK(json.find("\"out_of_bounds\"") != std::string::npos);
    CHECK(json.find("\"stuck\"") != std::string::npos);

    world.shutdown();
}

void test_software_renderer_ppm() {
    geai::ecs::World world;
    geai::ecs::WorldConfig cfg{};
    cfg.max_entities = 32;
    cfg.bounds_min_x = -10.0f;
    cfg.bounds_min_y = -10.0f;
    cfg.bounds_max_x = 10.0f;
    cfg.bounds_max_y = 10.0f;
    CHECK(world.init(cfg));

    geai::ecs::EntityDesc a{};
    a.pos_x = -0.5f;
    a.pos_y = 0.0f;
    a.vel_x = 8.0f;
    a.vel_y = 2.0f;
    a.half_w = 1.0f;
    a.half_h = 1.0f;
    a.tag = geai::ecs::TAG_PLAYER;
    CHECK(world.spawn_entity(a).is_valid());

    geai::ecs::EntityDesc b{};
    b.pos_x = 0.5f;
    b.pos_y = 0.0f;
    b.vel_x = -8.0f;
    b.vel_y = 0.0f;
    b.half_w = 1.0f;
    b.half_h = 1.0f;
    b.tag = geai::ecs::TAG_ENEMY;
    CHECK(world.spawn_entity(b).is_valid());

    geai::memory::FrameStackAllocator frame_alloc;
    CHECK(frame_alloc.init(512u * 1024u, geai::memory::MEM_PHYSICS));
    std::vector<geai::physics::CollisionEvent> ev_storage(32);
    geai::physics::CollisionEventBuffer ev_buf{};
    ev_buf.bind(ev_storage.data(), 32u);

    (void)geai::physics::step_physics(world, frame_alloc, 1.0f / 60.0f, ev_buf);
    CHECK(ev_buf.count >= 1u);

    geai::observer::RenderConfig rcfg{};
    rcfg.width = 128;
    rcfg.height = 96;
    rcfg.viewport = world.bounds();
    rcfg.draw_velocities = true;
    rcfg.draw_collisions = true;
    rcfg.draw_grid = true;

    geai::observer::SoftwareRenderer renderer;
    CHECK(renderer.render(world, rcfg, &ev_buf));
    CHECK(renderer.width() == 128u);
    CHECK(renderer.height() == 96u);
    CHECK(renderer.byte_size() == 128u * 96u * 3u);

    // Verify rendered pixels contain non-background colors
    geai::u32 non_bg_pixels = 0;
    const geai::u8* px = renderer.data();
    for (geai::usize i = 0; i < 128u * 96u; ++i) {
        if (px[i * 3 + 0] != rcfg.background.r ||
            px[i * 3 + 1] != rcfg.background.g ||
            px[i * 3 + 2] != rcfg.background.b) {
            ++non_bg_pixels;
        }
    }
    CHECK(non_bg_pixels > 100u);

    const char* ppm_path = "test_observer_renderer.ppm";
    CHECK(renderer.write_ppm(ppm_path));
    CHECK(verify_ppm_file(ppm_path, 128u, 96u));
    (void)std::remove(ppm_path);

    frame_alloc.shutdown();
    world.shutdown();
}

void test_c_api_round_trip() {
    GeaiWorldConfig cfg{};
    cfg.max_entities = 256;
    cfg.rng_seed = 999ULL;
    cfg.bounds_min_x = -20.0f;
    cfg.bounds_min_y = -15.0f;
    cfg.bounds_max_x = 20.0f;
    cfg.bounds_max_y = 15.0f;

    GeaiWorld* world = geai_world_create(&cfg);
    CHECK(world != nullptr);
    CHECK(geai_world_tick(world) == 0ULL);
    CHECK(geai_world_entity_count(world) == 0u);

    const GeaiEntityDesc wall{0.0f, -10.0f, 0.0f, 0.0f, 15.0f, 1.0f, GEAI_TAG_WALL, 1};
    const GeaiEntityDesc player{-4.0f, 0.0f, 5.0f, -3.0f, 1.0f, 1.0f, GEAI_TAG_PLAYER, 0};
    const GeaiEntityDesc enemy{4.0f, 0.0f, -5.0f, -2.0f, 1.0f, 1.0f, GEAI_TAG_ENEMY, 0};

    const uint64_t wall_id = geai_spawn_entity(world, &wall);
    const uint64_t player_id = geai_spawn_entity(world, &player);
    const uint64_t enemy_id = geai_spawn_entity(world, &enemy);
    CHECK(wall_id != 0ULL);
    CHECK(player_id != 0ULL);
    CHECK(enemy_id != 0ULL);
    CHECK(geai_world_entity_count(world) == 3u);

    const uint64_t hash0 = geai_state_hash(world);
    CHECK(geai_snapshot_save(world, 0u) == GEAI_OK);
    CHECK(geai_snapshot_save(world, GEAI_MAX_SNAPSHOT_SLOTS) == GEAI_ERR_INVALID_SLOT);

    // Step 90 ticks
    CHECK(geai_step(world, 90u, 1.0f / 60.0f) == GEAI_OK);
    CHECK(geai_world_tick(world) == 90ULL);
    const uint64_t hash_run1 = geai_state_hash(world);
    CHECK(hash_run1 != hash0);

    // Observe JSON via C ABI
    size_t required = 0;
    CHECK(geai_observe_json(world, nullptr, 0u, &required) == GEAI_ERR_BUFFER_TOO_SMALL);
    CHECK(required > 32u);

    std::vector<char> json_buf(required);
    size_t written = 0;
    CHECK(geai_observe_json(world, json_buf.data(), json_buf.size(), &written) == GEAI_OK);
    CHECK(written + 1u == required);
    const std::string json_str(json_buf.data(), written);
    CHECK(json_delimiters_balanced(json_str));
    CHECK(json_str.find("\"tick\":90") != std::string::npos);

    // Render PPM via C ABI
    GeaiRenderConfig rcfg{};
    rcfg.width = 160;
    rcfg.height = 120;
    rcfg.view_min_x = cfg.bounds_min_x;
    rcfg.view_min_y = cfg.bounds_min_y;
    rcfg.view_max_x = cfg.bounds_max_x;
    rcfg.view_max_y = cfg.bounds_max_y;
    rcfg.draw_velocities = 1;
    rcfg.draw_collisions = 1;
    rcfg.draw_grid = 1;

    const char* capi_ppm = "test_observer_capi.ppm";
    CHECK(geai_render_ppm(world, &rcfg, capi_ppm) == GEAI_OK);
    CHECK(verify_ppm_file(capi_ppm, 160u, 120u));
    (void)std::remove(capi_ppm);

    // Time-travel restore & bit-exact determinism check
    CHECK(geai_snapshot_restore(world, 0u) == GEAI_OK);
    CHECK(geai_world_tick(world) == 0ULL);
    CHECK(geai_state_hash(world) == hash0);

    CHECK(geai_step(world, 90u, 1.0f / 60.0f) == GEAI_OK);
    const uint64_t hash_run2 = geai_state_hash(world);
    CHECK(hash_run2 == hash_run1);

    // Destroy entity & invalid destroy
    CHECK(geai_destroy_entity(world, enemy_id) == GEAI_OK);
    CHECK(geai_destroy_entity(world, enemy_id) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_world_entity_count(world) == 2u);

    geai_world_destroy(world);
}

geai::ecs::World make_world(geai::u32 max_entities, float bound) {
    geai::ecs::World world;
    geai::ecs::WorldConfig cfg{};
    cfg.max_entities = max_entities;
    cfg.bounds_min_x = cfg.bounds_min_y = -bound;
    cfg.bounds_max_x = cfg.bounds_max_y = bound;
    CHECK(world.init(cfg));
    return world;
}

geai::EntityId spawn_at(geai::ecs::World& world, float x, float y, geai::u32 tag, float half = 0.5f) {
    geai::ecs::EntityDesc desc{};
    desc.pos_x = x;
    desc.pos_y = y;
    desc.half_w = desc.half_h = half;
    desc.tag = tag;
    return world.spawn_entity(desc);
}

bool contains(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

void test_json_number_formatting() {
    using geai::observer::SemanticObserver;
    geai::ecs::World world = make_world(8, 10.0f);
    (void)spawn_at(world, std::numeric_limits<float>::max(), -0.001f, geai::ecs::TAG_ENEMY);

    const std::string plain = SemanticObserver::export_json(world);
    CHECK(contains(plain, "\"pos\":[340282346638528859811704183484516925440.00,0.00]"));
    CHECK(plain.find('\0') == std::string::npos);

    // A host application may select a locale whose decimal separator is a comma.
    const char* const locales[] = {"tr-TR", "de-DE", "tr_TR.UTF-8", "de_DE.UTF-8"};
    for (const char* name : locales) {
        if (std::setlocale(LC_ALL, name) != nullptr) {
            CHECK(SemanticObserver::export_json(world) == plain);
        }
    }
    (void)std::setlocale(LC_ALL, "C");
}

void test_relations_consider_all_players_and_extents() {
    using geai::observer::SemanticObserver;
    geai::ecs::World world = make_world(8, 100.0f);
    (void)spawn_at(world, 50.0f, 50.0f, geai::ecs::TAG_PLAYER);
    (void)spawn_at(world, 0.0f, 0.0f, geai::ecs::TAG_PLAYER);
    (void)spawn_at(world, 1.0f, 0.0f, geai::ecs::TAG_ENEMY);
    (void)spawn_at(world, 65.0f, 50.0f, geai::ecs::TAG_HAZARD, 20.0f);  // Player 1 is inside it
    (void)spawn_at(world, -50.0f, -50.0f, geai::ecs::TAG_GOAL);
    const std::string json = SemanticObserver::export_json(world);
    CHECK(contains(json, "\"relations\":[\"player_near_enemy\",\"player_near_hazard\"]"));
}

void test_stuck_detection_ignores_slow_movement() {
    geai::ecs::World world = make_world(8, 100.0f);
    const geai::EntityId slow = spawn_at(world, 0.0f, 0.0f, geai::ecs::TAG_ENEMY);
    const geai::EntityId blocked = spawn_at(world, 5.0f, 0.0f, geai::ecs::TAG_ENEMY);
    world.velocities().vel_x[0] = 0.2f;
    world.velocities().vel_x[1] = 0.2f;
    geai::observer::AnomalyDetector detector;
    for (int i = 0; i < 300; ++i) {
        world.transforms().pos_x[0] += 0.2f / 240.0f;  // Less than epsilon per tick, but moving
        world.advance_tick();
        (void)detector.update(world);
    }
    CHECK(detector.last_report().stuck_count == 1u);
    CHECK(detector.last_report().records[0].entity == blocked);
    CHECK(world.is_alive(slow));

    // After clear() the slots and generations repeat, but the history must not carry over.
    world.clear();
    (void)spawn_at(world, 0.0f, 0.0f, geai::ecs::TAG_PLAYER);
    (void)spawn_at(world, 5.0f, 0.0f, geai::ecs::TAG_PLAYER);
    world.advance_tick();
    CHECK(!detector.update(world).has_anomalies());
}

void test_nan_is_not_hidden_by_other_anomalies() {
    using geai::observer::AnomalyDetector;
    using geai::observer::SemanticObserver;
    geai::ecs::World world = make_world(512, 10.0f);
    for (int i = 0; i < 300; ++i) {
        (void)spawn_at(world, 1000.0f, 0.0f, geai::ecs::TAG_ENEMY);
    }
    (void)spawn_at(world, std::numeric_limits<float>::quiet_NaN(), 0.0f, geai::ecs::TAG_PLAYER);
    const auto report = AnomalyDetector::analyze_stateless(world);
    const std::string json = SemanticObserver::export_json(world, nullptr, &report);
    CHECK(contains(json, "\"nan_position\""));
    CHECK(contains(json, "\"anomaly_counts\":{\"nan_inf\":1,\"out_of_bounds\":300,\"stuck\":0}"));

    geai::observer::AnomalyConfig counts_only{};
    counts_only.max_records = 0u;
    CHECK(AnomalyDetector::analyze_stateless(world, counts_only).has_anomalies());
}

void test_renderer_extreme_scenes() {
    using geai::u8;
    using geai::usize;
    geai::ecs::World world = make_world(8, 1e9f);
    (void)spawn_at(world, 0.0f, 0.0f, geai::ecs::TAG_WALL, 1e9f);
    (void)spawn_at(world, 1e30f, -1e30f, geai::ecs::TAG_ENEMY);
    world.velocities().vel_x[0] = 1e30f;

    // Each of these used to loop for billions of iterations or forever.
    geai::observer::SoftwareRenderer renderer;
    geai::observer::RenderConfig cfg{};
    cfg.width = 100;
    cfg.height = 100;
    cfg.viewport = world.bounds();
    CHECK(renderer.render(world, cfg));
    cfg.viewport = {{-1.0f, -1.0f}, {1.0f, 1.0f}};
    CHECK(renderer.render(world, cfg));
    cfg.width = 70000;
    CHECK(!renderer.render(world, cfg));

    // The grid includes lines on all four viewport borders.
    geai::ecs::World empty = make_world(8, 10.0f);
    cfg.width = 100;
    cfg.viewport = empty.bounds();
    CHECK(renderer.render(empty, cfg));
    const auto red_at = [&](usize x, usize y) -> u8 { return renderer.data()[(y * 100u + x) * 3u]; };
    CHECK(red_at(0, 7) == cfg.grid_color.r && red_at(99, 7) == cfg.grid_color.r);
    CHECK(red_at(7, 0) == cfg.grid_color.r && red_at(7, 99) == cfg.grid_color.r);

    // A long velocity vector keeps its direction: from the centre along (4, 1) it leaves the
    // right edge a quarter of the way up, not through the corner.
    (void)spawn_at(empty, 0.0f, 0.0f, geai::ecs::TAG_PROJECTILE);
    empty.velocities().vel_x[0] = 400.0f;
    empty.velocities().vel_y[0] = 100.0f;
    cfg.draw_grid = false;
    CHECK(renderer.render(empty, cfg));
    usize lit_row = 0;
    for (usize y = 0; y < 100u; ++y) {
        if (red_at(99, y) == 255u) {
            lit_row = y;
        }
    }
    CHECK(lit_row >= 35u && lit_row <= 39u);
}

void test_utf8_file_names() {
    GeaiWorld* world = geai_world_create(nullptr);
    const char* path = "test_\xC3\xA7\xC4\xB1kt\xC4\xB1.ppm";  // "test_cikti.ppm" with Turkish letters
    CHECK(geai_render_ppm(world, nullptr, path) == GEAI_OK);
    const std::filesystem::path fs_path(reinterpret_cast<const char8_t*>(path));
    CHECK(std::filesystem::exists(fs_path));
    std::error_code ec;
    (void)std::filesystem::remove(fs_path, ec);
    geai_world_destroy(world);
}

void test_large_world_still_collides() {
    GeaiWorldConfig cfg{};
    cfg.max_entities = 1500000u;  // Too big for a fixed 4 MiB scratch stack
    GeaiWorld* world = geai_world_create(&cfg);
    CHECK(world != nullptr);
    GeaiEntityDesc desc{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, GEAI_TAG_ENEMY, 0};
    for (int i = 0; i < 100000; ++i) {
        desc.pos_x = static_cast<float>(i % 400) * 3.0f + 50.0f;
        desc.pos_y = static_cast<float>(i / 400) * 3.0f + 50.0f;
        CHECK(geai_spawn_entity(world, &desc) != 0ULL);
    }
    desc.pos_x = desc.pos_y = 0.0f;
    (void)geai_spawn_entity(world, &desc);
    desc.pos_x = 0.5f;
    (void)geai_spawn_entity(world, &desc);
    CHECK(geai_step(world, 1u, 1.0f / 60.0f) == GEAI_OK);
    size_t size = 0;
    (void)geai_observe_json(world, nullptr, 0u, &size);
    std::vector<char> json(size);
    CHECK(geai_observe_json(world, json.data(), json.size(), nullptr) == GEAI_OK);
    CHECK(contains(std::string(json.data()), "\"collision_count\":1,"));
    geai_world_destroy(world);
}

}  // namespace

int main() {
    geai::memory::MemoryTracker::instance().reset();

    test_semantic_observer_json();
    test_anomaly_detection();
    test_software_renderer_ppm();
    test_c_api_round_trip();
    test_json_number_formatting();
    test_relations_consider_all_players_and_extents();
    test_stuck_detection_ignores_slow_movement();
    test_nan_is_not_hidden_by_other_anomalies();
    test_renderer_extreme_scenes();
    test_utf8_file_names();
    test_large_world_still_collides();

    // Verify zero OS-tracked memory leaks across all tests
    CHECK(geai::memory::MemoryTracker::instance().current_bytes() == 0u);
    CHECK(geai::memory::MemoryTracker::instance().active_allocations() == 0u);

    if (g_failures == 0) {
        std::printf("[PASS] test_observer: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_observer: %d failure(s)\n", g_failures);
    return 1;
}
