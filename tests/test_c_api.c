/* Compiled as C11 and linked against the shared library: checks that engine_api.h is valid C and
 * that every function is exported, as needed by ctypes / cffi and other foreign callers. */
#include "geai/engine_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#endif
#if defined(_MSC_VER) && defined(_DEBUG)
#include <crtdbg.h>
#endif

/* Other languages declare these structs by hand, so their layout must not change. */
_Static_assert(sizeof(GeaiWorldConfig) == 32, "GeaiWorldConfig");
_Static_assert(sizeof(GeaiEntityDesc) == 32, "GeaiEntityDesc");
_Static_assert(sizeof(GeaiRenderConfig) == 28, "GeaiRenderConfig");
_Static_assert(sizeof(GeaiEntityState) == 48, "GeaiEntityState");
_Static_assert(sizeof(GeaiRayHit) == 32, "GeaiRayHit");
_Static_assert(sizeof(GeaiCollision) == 48, "GeaiCollision");
_Static_assert(sizeof(GeaiGameInfo) == 80, "GeaiGameInfo");
_Static_assert(sizeof(GeaiPlaytestConfig) == 32, "GeaiPlaytestConfig");

static int g_failures = 0;

#define CHECK(expr)                                                          \
    do {                                                                     \
        if (!(expr)) {                                                       \
            fprintf(stderr, "[FAIL] test_c_api.c:%d: %s\n", __LINE__, #expr); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

static char* observe(const GeaiWorld* world) {
    size_t size = 0;
    char* json = NULL;
    CHECK(geai_observe_json(world, NULL, 0, &size) == GEAI_ERR_BUFFER_TOO_SMALL);
    json = (char*)malloc(size);
    if (json == NULL) {
        exit(1);
    }
    CHECK(geai_observe_json(world, json, size, NULL) == GEAI_OK);
    return json;
}

static void test_create_arguments(void) {
    GeaiWorldConfig cfg;
    GeaiWorld* world = geai_world_create(NULL);
    CHECK(world != NULL);
    geai_world_destroy(world);
    geai_world_destroy(NULL);

    /* A zeroed config selects the defaults, including usable bounds. */
    memset(&cfg, 0, sizeof(cfg));
    world = geai_world_create(&cfg);
    CHECK(world != NULL);
    CHECK(geai_render_ppm(world, NULL, "test_c_api_default.ppm") == GEAI_OK);
    (void)remove("test_c_api_default.ppm");
    geai_world_destroy(world);

    cfg.bounds_min_x = 5.0f;
    cfg.bounds_max_x = -5.0f;
    CHECK(geai_world_create(&cfg) == NULL);
    cfg.bounds_min_x = NAN;
    CHECK(geai_world_create(&cfg) == NULL);

    memset(&cfg, 0, sizeof(cfg));
    cfg.max_entities = 0xFFFFFFFFu;
    CHECK(geai_world_create(&cfg) == NULL);
}

static void test_simulation_and_time_travel(void) {
    const GeaiEntityDesc player = {-1.0f, 0.0f, 3.0f, 0.0f, 1.0f, 1.0f, GEAI_TAG_PLAYER, 0};
    const GeaiEntityDesc enemy = {0.5f, 0.0f, -3.0f, 0.0f, 1.0f, 1.0f, GEAI_TAG_ENEMY, 0};
    GeaiWorld* world = geai_world_create(NULL);
    char* before;
    char* after;
    uint64_t enemy_id;

    CHECK(geai_spawn_entity(world, &player) != 0);
    enemy_id = geai_spawn_entity(world, &enemy);
    CHECK(enemy_id != 0);
    CHECK(geai_world_entity_count(world) == 2);
    CHECK(geai_step(world, 1, 1.0f / 60.0f) == GEAI_OK);
    CHECK(geai_step(world, 1, NAN) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_world_tick(world) == 1);

    /* Restoring must bring back the whole observation, including the collision list. */
    CHECK(geai_snapshot_save(world, 3) == GEAI_OK);
    before = observe(world);
    CHECK(strstr(before, "\"collision_count\":1") != NULL);
    CHECK(geai_step(world, 30, 1.0f / 60.0f) == GEAI_OK);
    CHECK(geai_destroy_entity(world, enemy_id) == GEAI_OK);
    CHECK(geai_snapshot_restore(world, 3) == GEAI_OK);
    after = observe(world);
    CHECK(strcmp(before, after) == 0);
    CHECK(geai_snapshot_restore(world, 4) == GEAI_ERR_INVALID_SLOT);
    CHECK(geai_state_hash(world) != 0);
    free(before);
    free(after);
    geai_world_destroy(world);
}

static void test_anomalies_are_current(void) {
    GeaiEntityDesc bad = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, GEAI_TAG_ENEMY, 0};
    GeaiWorld* world = geai_world_create(NULL);
    uint64_t id;
    char* json;

    CHECK(geai_step(world, 5, 1.0f / 60.0f) == GEAI_OK);
    bad.pos_x = NAN;
    id = geai_spawn_entity(world, &bad);
    json = observe(world);
    CHECK(strstr(json, "nan_position") != NULL);
    free(json);
    CHECK(geai_destroy_entity(world, id) == GEAI_OK);
    json = observe(world);
    CHECK(strstr(json, "nan_position") == NULL);
    free(json);
    geai_world_destroy(world);
}

static void test_render_limits(void) {
    GeaiRenderConfig cfg;
    GeaiWorld* world = geai_world_create(NULL);
    memset(&cfg, 0, sizeof(cfg));
    cfg.view_max_x = 1.0f;
    cfg.view_max_y = 1.0f;
    cfg.width = 65535u;
    cfg.height = 65535u;
    CHECK(geai_render_ppm(world, &cfg, "test_c_api_huge.ppm") == GEAI_ERR_INVALID_ARG);
    cfg.width = 4u;
    cfg.height = 4u;
    CHECK(geai_render_ppm(world, &cfg, "no_such_directory/x.ppm") == GEAI_ERR_IO_FAILED);
    geai_world_destroy(world);
}

static uint64_t spawn_box(GeaiWorld* world, float x, float y, uint32_t tag) {
    GeaiEntityDesc desc = {0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f, GEAI_TAG_NONE, 0};
    desc.pos_x = x;
    desc.pos_y = y;
    desc.tag = tag;
    desc.is_static = tag == GEAI_TAG_WALL ? 1u : 0u;
    return geai_spawn_entity(world, &desc);
}

static void test_entities(void) {
    GeaiWorld* world = geai_world_create(NULL);
    const uint64_t body = spawn_box(world, 1.0f, 2.0f, GEAI_TAG_ENEMY);
    const uint64_t wall = spawn_box(world, 10.0f, 0.0f, GEAI_TAG_WALL);
    const uint64_t gone = spawn_box(world, 20.0f, 0.0f, GEAI_TAG_NONE);
    GeaiEntityState s;
    uint64_t hash;

    CHECK(geai_destroy_entity(world, gone) == GEAI_OK);
    CHECK(geai_get_entity(world, body, &s) == GEAI_OK);
    CHECK(s.id == body && s.pos_x == 1.0f && s.pos_y == 2.0f && s.half_w == 0.5f && s.half_h == 0.5f);
    CHECK(s.tag == GEAI_TAG_ENEMY && s.flags == GEAI_ENTITY_ACTIVE && s.inv_mass == 1.0f);
    CHECK(geai_get_entity(world, wall, &s) == GEAI_OK);
    CHECK(s.flags == (GEAI_ENTITY_ACTIVE | GEAI_ENTITY_STATIC) && s.inv_mass == 0.0f);

    CHECK(geai_set_entity_position(world, body, -3.0f, 4.0f) == GEAI_OK);
    CHECK(geai_set_entity_velocity(world, body, 1.0f, -1.0f) == GEAI_OK);
    CHECK(geai_add_entity_velocity(world, body, 0.5f, 0.25f) == GEAI_OK);
    CHECK(geai_add_entity_impulse(world, body, 2.0f, 0.0f) == GEAI_OK);
    CHECK(geai_add_entity_impulse(world, wall, 2.0f, 0.0f) == GEAI_OK);
    CHECK(geai_get_entity(world, body, &s) == GEAI_OK);
    CHECK(s.pos_x == -3.0f && s.pos_y == 4.0f && s.vel_x == 3.5f && s.vel_y == -0.75f);
    CHECK(geai_get_entity(world, wall, &s) == GEAI_OK);
    CHECK(s.vel_x == 0.0f);

    /* What is refused changes nothing. */
    hash = geai_state_hash(world);
    CHECK(geai_set_entity_position(world, body, NAN, 0.0f) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_set_entity_velocity(world, body, 0.0f, INFINITY) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_add_entity_velocity(world, body, 0.0f, NAN) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_add_entity_impulse(world, body, -INFINITY, 0.0f) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_set_entity_position(world, gone, 0.0f, 0.0f) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_set_entity_velocity(world, gone, 0.0f, 0.0f) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_add_entity_velocity(world, 0, 0.0f, 0.0f) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_add_entity_impulse(world, 0xFFFFFFFFFFFFFFFFu, 0.0f, 0.0f) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_set_entity_active(world, gone, 1) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_get_entity(world, gone, &s) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_get_entity(world, body, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_get_entity(NULL, body, &s) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_set_entity_position(NULL, body, 0.0f, 0.0f) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_state_hash(world) == hash);

    /* Finite numbers must not add up to infinity either. */
    CHECK(geai_set_entity_velocity(world, body, 3e38f, 0.0f) == GEAI_OK);
    CHECK(geai_add_entity_velocity(world, body, 3e38f, 0.0f) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_get_entity(world, body, &s) == GEAI_OK && s.vel_x == 3e38f);
    geai_world_destroy(world);
}

static void test_lists_and_queries(void) {
    GeaiWorld* world = geai_world_create(NULL);
    uint64_t ids[10];
    uint64_t out[10];
    uint32_t total = 0;
    GeaiRayHit hit;
    int i;

    for (i = 0; i < 10; ++i) {
        ids[i] = spawn_box(world, (float)(i * 2), 0.0f, i % 2 == 0 ? GEAI_TAG_ENEMY : GEAI_TAG_WALL);
    }
    CHECK(geai_list_entities(world, GEAI_ALL_TAGS, 0, NULL, 0, &total) == GEAI_OK && total == 10);
    CHECK(geai_list_entities(world, GEAI_TAG_WALL, 0, NULL, 0, &total) == GEAI_OK && total == 5);
    CHECK(geai_list_entities(world, 77, 0, out, 10, &total) == GEAI_OK && total == 0);

    /* Pages; nothing is written behind the capacity or the end. */
    memset(out, 0, sizeof(out));
    CHECK(geai_list_entities(world, GEAI_TAG_WALL, 0, out, 2, &total) == GEAI_OK && total == 5);
    CHECK(out[0] == ids[1] && out[1] == ids[3] && out[2] == 0);
    CHECK(geai_list_entities(world, GEAI_TAG_WALL, 3, out, 10, &total) == GEAI_OK && total == 5);
    CHECK(out[0] == ids[7] && out[1] == ids[9] && out[2] == 0);
    CHECK(geai_list_entities(world, GEAI_ALL_TAGS, 0xFFFFFFFFu, out, 10, &total) == GEAI_OK && total == 10);
    CHECK(geai_list_entities(world, GEAI_ALL_TAGS, 0, NULL, 1, &total) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_list_entities(world, GEAI_ALL_TAGS, 0, out, 10, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_list_entities(NULL, GEAI_ALL_TAGS, 0, out, 10, &total) == GEAI_ERR_INVALID_ARG);

    CHECK(geai_raycast(world, -5.0f, 0.0f, 3.0f, 0.0f, 100.0f, GEAI_ALL_TAGS, 0, &hit) == GEAI_OK);
    CHECK(hit.entity == ids[0] && hit.distance == 4.5f && hit.point_x == -0.5f && hit.point_y == 0.0f);
    CHECK(hit.normal_x == -1.0f && hit.normal_y == 0.0f);
    CHECK(geai_raycast(world, -5.0f, 0.0f, 1.0f, 0.0f, INFINITY, GEAI_TAG_BIT(GEAI_TAG_WALL), 0, &hit) == GEAI_OK);
    CHECK(hit.entity == ids[1]);
    CHECK(geai_raycast(world, 0.0f, 0.0f, 1.0f, 0.0f, 100.0f, GEAI_ALL_TAGS, ids[0], &hit) == GEAI_OK);
    CHECK(hit.entity == ids[1]);
    CHECK(geai_raycast(world, -5.0f, 0.0f, 1.0f, 0.0f, 4.0f, GEAI_ALL_TAGS, 0, &hit) == GEAI_OK);
    CHECK(hit.entity == 0 && hit.distance == 0.0f && hit.point_x == 0.0f);
    CHECK(geai_raycast(world, NAN, 0.0f, 1.0f, 0.0f, 1.0f, GEAI_ALL_TAGS, 0, &hit) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_raycast(world, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, GEAI_ALL_TAGS, 0, &hit) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_raycast(world, 0.0f, 0.0f, 1.0f, INFINITY, 1.0f, GEAI_ALL_TAGS, 0, &hit) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_raycast(world, 0.0f, 0.0f, 1.0f, 0.0f, NAN, GEAI_ALL_TAGS, 0, &hit) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_raycast(world, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, GEAI_ALL_TAGS, 0, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_raycast(world, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, GEAI_ALL_TAGS, 12345, &hit) == GEAI_ERR_NOT_FOUND);

    /* The box touches the entities 1 to 4; too little room keeps the smallest ids. */
    memset(out, 0, sizeof(out));
    CHECK(geai_query_box(world, 2.0f, -1.0f, 8.0f, 1.0f, GEAI_ALL_TAGS, 0, out, 10, &total) == GEAI_OK && total == 4);
    CHECK(out[0] == ids[1] && out[3] == ids[4] && out[4] == 0);
    memset(out, 0, sizeof(out));
    CHECK(geai_query_box(world, 2.0f, -1.0f, 8.0f, 1.0f, GEAI_ALL_TAGS, 0, out, 2, &total) == GEAI_OK && total == 4);
    CHECK(out[0] == ids[1] && out[1] == ids[2] && out[2] == 0);
    CHECK(geai_query_box(world, 2.0f, -1.0f, 8.0f, 1.0f, GEAI_TAG_BIT(GEAI_TAG_WALL), ids[1], NULL, 0, &total) ==
              GEAI_OK && total == 1);
    CHECK(geai_query_box(world, 1.0f, 0.0f, 0.0f, 1.0f, GEAI_ALL_TAGS, 0, out, 10, &total) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_query_box(world, 0.0f, NAN, 1.0f, 1.0f, GEAI_ALL_TAGS, 0, out, 10, &total) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_query_box(world, 0.0f, 0.0f, 1.0f, 1.0f, GEAI_ALL_TAGS, 9, out, 10, &total) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_query_box(world, 0.0f, 0.0f, 1.0f, 1.0f, GEAI_ALL_TAGS, 0, NULL, 3, &total) == GEAI_ERR_INVALID_ARG);

    /* Inactive entities are not found, but still listed. */
    CHECK(geai_set_entity_active(world, ids[0], 0) == GEAI_OK);
    CHECK(geai_raycast(world, -5.0f, 0.0f, 1.0f, 0.0f, 100.0f, GEAI_ALL_TAGS, 0, &hit) == GEAI_OK);
    CHECK(hit.entity == ids[1]);
    CHECK(geai_query_box(world, 0.0f, 0.0f, 0.0f, 0.0f, GEAI_ALL_TAGS, 0, NULL, 0, &total) == GEAI_OK && total == 0);
    CHECK(geai_list_entities(world, GEAI_ALL_TAGS, 0, NULL, 0, &total) == GEAI_OK && total == 10);
    CHECK(geai_set_entity_active(world, ids[0], 1) == GEAI_OK);
    CHECK(geai_query_box(world, 0.0f, 0.0f, 0.0f, 0.0f, GEAI_ALL_TAGS, 0, NULL, 0, &total) == GEAI_OK && total == 1);
    geai_world_destroy(world);
}

/* What a body looks like after bouncing off a wall, and what happens when there are too many contacts. */
static void test_bounce_and_capacity(void) {
    GeaiWorld* world = geai_world_create(NULL);
    GeaiEntityDesc wall = {0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.5f, GEAI_TAG_WALL, 1};
    GeaiEntityDesc ball = {0.0f, 2.0f, 0.0f, -6.0f, 0.5f, 0.5f, GEAI_TAG_HAZARD, 0};
    GeaiEntityDesc pile = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0, 0};
    char* json;
    int i;
    CHECK(world != NULL && geai_spawn_entity(world, &wall) != 0 && geai_spawn_entity(world, &ball) != 0);
    CHECK(geai_step(world, 16, 1.0f / 60.0f) == GEAI_OK);
    json = observe(world);
    CHECK(json != NULL && strstr(json, "\"tag\":\"hazard\"") != NULL && strstr(json, "\"vel\":[0.00,3.00]") != NULL);
    free(json);
    geai_world_destroy(world);

    world = geai_world_create(NULL);
    for (i = 0; i < 1000; ++i) {
        CHECK(geai_spawn_entity(world, &pile) != 0);
    }
    CHECK(geai_step(world, 1, 1.0f / 60.0f) == GEAI_ERR_CAPACITY && geai_world_tick(world) == 1);
    geai_world_destroy(world);
}

static void test_collisions(void) {
    GeaiWorld* world = geai_world_create(NULL);
    GeaiCollision hits[4];
    uint32_t total = 9;
    const uint64_t a = spawn_box(world, 0.0f, 0.0f, GEAI_TAG_WALL);
    const uint64_t b = spawn_box(world, 0.75f, 0.0f, GEAI_TAG_ENEMY);
    const uint64_t c = spawn_box(world, 0.0f, 0.75f, GEAI_TAG_ENEMY);

    CHECK(geai_list_collisions(world, 0, hits, 4, &total) == GEAI_OK && total == 0);
    CHECK(geai_step(world, 1, 1.0f / 60.0f) == GEAI_OK);
    memset(hits, 0, sizeof(hits));
    CHECK(geai_list_collisions(world, 0, hits, 4, &total) == GEAI_OK && total >= 2);
    CHECK(hits[0].entity_a == a && hits[0].entity_b == b && hits[0].normal_x == 1.0f && hits[0].normal_y == 0.0f);
    CHECK(hits[0].penetration > 0.2f && hits[0].penetration < 0.3f && hits[0].tick == 0);
    CHECK(hits[1].entity_a == a && hits[1].entity_b == c && hits[1].normal_y == 1.0f);
    memset(hits, 0, sizeof(hits));
    CHECK(geai_list_collisions(world, 1, hits, 1, &total) == GEAI_OK);
    CHECK(hits[0].entity_b == c && hits[1].entity_a == 0);
    CHECK(geai_list_collisions(world, total, hits, 4, &total) == GEAI_OK && hits[0].entity_b == c);
    CHECK(geai_list_collisions(world, 0xFFFFFFFFu, hits, 4, &total) == GEAI_OK && hits[0].entity_b == c);
    CHECK(geai_list_collisions(world, 0, NULL, 4, &total) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_list_collisions(NULL, 0, hits, 4, &total) == GEAI_ERR_INVALID_ARG);
    geai_world_destroy(world);
}

#if defined(_WIN32)
static DWORD WINAPI check_other_thread(LPVOID unused) {
    (void)unused;
    CHECK(strcmp(geai_last_error(), "") == 0);
    CHECK(geai_step(NULL, 1, 0.1f) == GEAI_ERR_INVALID_ARG);
    CHECK(strstr(geai_last_error(), "world") != NULL);
    return 0;
}
#endif

static void test_last_error(void) {
    GeaiWorldConfig cfg;
    GeaiWorld* world = geai_world_create(NULL);
    char path[601];
    char kept[256];
    size_t n;

    CHECK(geai_step(world, 1, NAN) == GEAI_ERR_INVALID_ARG);
    CHECK(strstr(geai_last_error(), "dt") != NULL);
    CHECK(geai_step(world, 1, 0.1f) == GEAI_OK);
    CHECK(strstr(geai_last_error(), "dt") != NULL);
#if defined(_WIN32)
    {
        const HANDLE thread = CreateThread(NULL, 0, check_other_thread, NULL, 0, NULL);
        CHECK(thread != NULL);
        if (thread != NULL) {
            (void)WaitForSingleObject(thread, INFINITE);
            (void)CloseHandle(thread);
        }
        CHECK(strstr(geai_last_error(), "dt") != NULL);
    }
#endif
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_entities = 1;
    cfg.bounds_max_x = -1.0f;
    CHECK(geai_world_create(&cfg) == NULL);
    CHECK(strstr(geai_last_error(), "bounds") != NULL);

    /* Long texts are cut between two characters, here of 2 bytes each. */
    memcpy(path, "no_such_directory/", 18);
    for (n = 18; n < 600; n += 2) {
        memcpy(path + n, "\xC3\xA7", 2);
    }
    path[600] = '\0';
    CHECK(geai_render_ppm(world, NULL, path) == GEAI_ERR_IO_FAILED);
    n = strlen(geai_last_error());
    CHECK(n >= 253 && n <= 255);
    memcpy(kept, geai_last_error(), n + 1);
    CHECK((unsigned char)kept[n - 1] == 0xA7u);
    geai_world_destroy(world);
}

/* A room with a coin to the right of the player, then one with a flag. A click on a lamp turns it into
 * a point, and rain falls at random places. */
static const char* const kGame =
    "{\"format\":\"geai.blueprint/1\",\"title\":\"C\",\"seed\":5,"
    "\"settings\":{\"view\":\"side\",\"gravity\":30,\"lives\":2,\"view_size\":[20,10]},"
    "\"vars\":{\"score\":0,\"clicks\":7},"
    "\"prefabs\":{"
    "\"hero\":{\"size\":[0.8,1.2],\"controller\":{\"type\":\"platformer\",\"speed\":6}},"
    "\"ground\":{\"tag\":\"wall\",\"color\":\"#6496c8\"},"
    "\"coin\":{\"size\":[0.5,0.5],\"body\":\"sensor\"},"
    "\"lamp\":{\"body\":\"sensor\"},"
    "\"ghost\":{\"body\":\"sensor\",\"visible\":false},"
    "\"lift\":{\"tag\":\"hazard\",\"body\":\"sensor\","
    "\"behaviors\":[{\"type\":\"path\",\"points\":[[0,3]],\"speed\":3}]},"
    "\"drop\":{\"tag\":\"projectile\",\"size\":[0.2,0.2],\"body\":\"sensor\","
    "\"behaviors\":[{\"type\":\"linear\",\"velocity\":[0,-9]}]},"
    "\"flag\":{\"tag\":\"goal\",\"body\":\"sensor\"}},"
    "\"levels\":["
    "{\"name\":\"One\",\"message\":\"Score \\\"{score}\\\"\",\"bounds\":[0,0,20,10],\"entities\":["
    "{\"prefab\":\"hero\",\"at\":[2,1.6]},{\"prefab\":\"ground\",\"at\":[10,0.5],\"size\":[20,1]},"
    "{\"prefab\":\"coin\",\"at\":[6,1.5]},{\"prefab\":\"lamp\",\"at\":[10,8]},{\"prefab\":\"ghost\",\"at\":[17,8]},"
    "{\"prefab\":\"lift\",\"at\":[14,5]}]},"
    "{\"name\":\"Two\",\"bounds\":[0,0,20,10],\"entities\":["
    "{\"prefab\":\"hero\",\"at\":[2,1.6]},{\"prefab\":\"ground\",\"at\":[10,0.5],\"size\":[20,1]},"
    "{\"prefab\":\"flag\",\"at\":[8,1.5]}]}],"
    "\"rules\":["
    "{\"id\":\"coin\",\"when\":{\"event\":\"touch\",\"a\":\"hero\",\"b\":\"coin\"},"
    "\"do\":[{\"action\":\"add_var\",\"var\":\"score\",\"value\":1},{\"action\":\"next_level\"}]},"
    "{\"id\":\"click\",\"when\":{\"event\":\"click\",\"a\":\"lamp\"},"
    "\"do\":[{\"action\":\"add_var\",\"var\":\"clicks\",\"value\":1}]},"
    "{\"id\":\"rain\",\"when\":{\"event\":\"timer\",\"every\":0.1},"
    "\"do\":[{\"action\":\"spawn\",\"prefab\":\"drop\",\"at\":[1,8,19,9.5]}]},"
    "{\"id\":\"flag\",\"when\":{\"event\":\"touch\",\"a\":\"hero\",\"b\":\"flag\"},\"do\":[{\"action\":\"win\"}]}]}";

static GeaiGame* load_game(void) {
    GeaiGame* game = NULL;
    char text[2048];
    size_t size = 0;
    CHECK(geai_game_create(kGame, strlen(kGame), &game, text, sizeof(text), &size) == GEAI_OK);
    if (game == NULL) {
        fprintf(stderr, "%s\n", text);
        exit(1);
    }
    CHECK(strstr(text, "\"ok\":true") != NULL && size == strlen(text) + 1);
    return game;
}

static char* observe_game(const GeaiGame* game, float radius, uint32_t max_things) {
    size_t size = 0;
    size_t written = 0;
    char* json;
    CHECK(geai_game_observe_json(game, radius, max_things, NULL, 0, &size) == GEAI_ERR_BUFFER_TOO_SMALL);
    json = (char*)malloc(size);
    if (json == NULL) {
        exit(1);
    }
    json[0] = 'x';
    CHECK(geai_game_observe_json(game, radius, max_things, json, size - 1, NULL) == GEAI_ERR_BUFFER_TOO_SMALL);
    CHECK(json[0] == 'x');
    CHECK(geai_game_observe_json(game, radius, max_things, json, size, &written) == GEAI_OK);
    CHECK(written == size - 1 && strlen(json) == written);
    return json;
}

static void test_blueprint_errors(void) {
    static const char* const kBad = "{\"format\":\"geai.blueprint/1\",\"titel\":\"x\"}";
    GeaiGame* game = (GeaiGame*)&g_failures;
    char text[8192];
    uint32_t errors = 0;
    size_t size = 0;

    CHECK(geai_blueprint_validate(kBad, strlen(kBad), &errors, NULL, 0, &size) == GEAI_ERR_BUFFER_TOO_SMALL);
    CHECK(errors > 0 && size > 1 && size <= sizeof(text));
    CHECK(geai_blueprint_validate(kBad, strlen(kBad), NULL, text, sizeof(text), &size) == GEAI_OK);
    CHECK(strstr(text, "\"path\":\"/titel\"") != NULL && size == strlen(text));
    CHECK(geai_blueprint_validate(kGame, strlen(kGame), &errors, text, sizeof(text), NULL) == GEAI_OK && errors == 0);
    CHECK(geai_blueprint_validate("", 0, &errors, text, sizeof(text), NULL) == GEAI_OK && errors == 1);
    CHECK(geai_blueprint_validate(NULL, 5, &errors, text, sizeof(text), NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_blueprint_validate(kBad, 5, &errors, NULL, 5, NULL) == GEAI_ERR_INVALID_ARG);

    CHECK(geai_game_create(kBad, strlen(kBad), &game, text, sizeof(text), &size) == GEAI_ERR_INVALID_BLUEPRINT);
    CHECK(game == NULL && strstr(text, "\"ok\":false") != NULL && size == strlen(text) + 1);
    CHECK(strstr(geai_last_error(), "blueprint") != NULL && strchr(geai_last_error(), '/') != NULL);
    /* Diagnostics that do not fit never change the result. */
    CHECK(geai_game_create(kBad, strlen(kBad), &game, text, size - 1, NULL) == GEAI_ERR_INVALID_BLUEPRINT);
    CHECK(text[0] == '\0');
    CHECK(geai_game_create(kGame, strlen(kGame) - 1, &game, NULL, 0, NULL) == GEAI_ERR_INVALID_BLUEPRINT);
    CHECK(geai_game_create(kGame, strlen(kGame), &game, NULL, 0, &size) == GEAI_OK && game != NULL && size > 1);
    geai_game_destroy(game);
    CHECK(geai_game_create(kGame, strlen(kGame), NULL, NULL, 0, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_create(NULL, 0, &game, NULL, 0, NULL) == GEAI_ERR_INVALID_ARG && game == NULL);
    CHECK(geai_game_create(kGame, strlen(kGame), &game, NULL, 9, NULL) == GEAI_ERR_INVALID_ARG && game == NULL);
}

static void test_play(void) {
    GeaiGame* game = load_game();
    GeaiGameInfo info;
    const uint64_t start = geai_game_state_hash(game);
    uint64_t end;
    int32_t value = -1;

    CHECK(start != 0);
    CHECK(geai_game_info(game, &info) == GEAI_OK);
    CHECK(info.tick == 0 && info.status == GEAI_GAME_PLAYING && info.level == 1 && info.level_count == 2);
    CHECK(info.lives == 2 && info.lives_lost == 0 && info.entity_count == 6 && info.dropped == 0);
    CHECK(info.player_id != 0 && info.player_x == 2.0f && info.player_y == 1.6f && info.player_health == 1);
    CHECK(info.player_half_w == 0.4f && info.player_half_h == 0.6f);
    CHECK(geai_game_variable(game, "score", &value) == GEAI_OK && value == 0);
    CHECK(geai_game_variable(game, "clicks", &value) == GEAI_OK && value == 7);
    CHECK(geai_game_variable(game, "lives", &value) == GEAI_OK && value == 2);
    CHECK(geai_game_variable(game, "level", &value) == GEAI_OK && value == 1);
    CHECK(geai_game_variable(game, "health", &value) == GEAI_OK && value == 1);

    CHECK(geai_game_step(game, 20, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, &info) == GEAI_OK);
    CHECK(info.tick == 20 && info.player_x > 2.5f && info.player_vel_x > 5.0f && info.player_on_ground == 1);
    CHECK(geai_game_step(game, 0, 0, 0.0f, 0.0f, &info) == GEAI_OK && info.tick == 20);

    /* Through the coin into the second level, then to the flag; time stops there. */
    CHECK(geai_game_step(game, 600, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, &info) == GEAI_OK);
    CHECK(info.status == GEAI_GAME_WON && info.level == 2 && info.tick < 300 && info.level_tick < info.tick);
    CHECK(geai_game_variable(game, "score", &value) == GEAI_OK && value == 1);
    end = geai_game_state_hash(game);
    CHECK(geai_game_step(game, 0xFFFFFFFFu, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, NULL) == GEAI_OK);
    CHECK(geai_game_state_hash(game) == end && end != start);

    /* A restart is a new game: the same input leads to the same end. */
    CHECK(geai_game_restart(game) == GEAI_OK);
    CHECK(geai_game_state_hash(game) == start);
    CHECK(geai_game_step(game, 20, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, NULL) == GEAI_OK);
    CHECK(geai_game_step(game, 600, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, NULL) == GEAI_OK);
    CHECK(geai_game_state_hash(game) == end);
    geai_game_destroy(game);
    geai_game_destroy(NULL);
}

static void test_game_arguments(void) {
    GeaiGame* game = load_game();
    const uint64_t hash = geai_game_state_hash(game);
    GeaiPlaytestConfig config;
    GeaiGameInfo info;
    uint8_t pixel[8] = {0, 0, 0, 0, 0, 77, 0, 0};
    char name[300];
    int32_t value = 42;
    float x = 0.0f;
    size_t size = 0;

    CHECK(geai_game_step(game, 1, 256, 0.0f, 0.0f, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_step(game, 1, 0, NAN, 0.0f, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_step(game, 1, 0, 0.0f, INFINITY, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_step(NULL, 1, 0, 0.0f, 0.0f, &info) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_step(game, 0, GEAI_SECOND_PLAYER(GEAI_BUTTON_MOUSE), 0.0f, 0.0f, NULL) == GEAI_OK);
    CHECK(geai_game_step(game, 0, GEAI_SECOND_PLAYER(256), 0.0f, 0.0f, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_info(NULL, &info) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_info(game, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_restart(NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_state_hash(NULL) == 0);

    memset(name, 'a', sizeof(name));
    name[299] = '\0';
    CHECK(geai_game_variable(game, name, &value) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_game_variable(game, "", &value) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_game_variable(game, "scor", &value) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_game_variable(game, "12", &value) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_game_variable(game, "score}{lives", &value) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_game_variable(game, NULL, &value) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_variable(game, "score", NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(value == 42);

    CHECK(geai_game_observe_json(NULL, 0.0f, 0, NULL, 0, &size) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_observe_json(game, NAN, 0, NULL, 0, &size) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_observe_json(game, -1.0f, 0, NULL, 0, &size) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_observe_json(game, 0.0f, 0, NULL, 7, &size) == GEAI_ERR_INVALID_ARG);

    CHECK(geai_game_render(game, 0, 5, pixel, 3) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_render(game, 65535, 65535, pixel, 3) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_render(game, 70000, 1, pixel, 3) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_render(game, 2, 1, pixel, 5) == GEAI_ERR_BUFFER_TOO_SMALL);
    CHECK(geai_game_render(game, 1, 1, NULL, 3) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_render(NULL, 1, 1, pixel, 3) == GEAI_ERR_INVALID_ARG);
    CHECK(pixel[5] == 77);
    CHECK(geai_game_render(game, 1, 1, pixel, 3) == GEAI_OK);
    CHECK(geai_game_pixel_to_world(game, 10, 10, NAN, 0.0f, &x, &x) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_pixel_to_world(game, 0, 10, 0.0f, 0.0f, &x, &x) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_pixel_to_world(game, 10, 10, 0.0f, 0.0f, &x, NULL) == GEAI_ERR_INVALID_ARG);

    CHECK(geai_game_snapshot_save(game, GEAI_MAX_SNAPSHOT_SLOTS) == GEAI_ERR_INVALID_SLOT);
    CHECK(geai_game_snapshot_restore(game, 0) == GEAI_ERR_INVALID_SLOT);
    CHECK(geai_game_snapshot_restore(game, 0xFFFFFFFFu) == GEAI_ERR_INVALID_SLOT);
    CHECK(geai_game_snapshot_save(NULL, 0) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_snapshot_restore(NULL, 0) == GEAI_ERR_INVALID_ARG);

    memset(&config, 0, sizeof(config));
    config.reserved = 1;
    CHECK(geai_game_playtest(game, &config, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_playtest(NULL, NULL, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_playtest_json(game, NULL, 0, &size) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_game_playtest_json(NULL, NULL, 0, &size) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_state_hash(game) == hash);
    geai_game_destroy(game);
}

static void test_game_observation(void) {
    GeaiGame* game = load_game();
    char* json = observe_game(game, 0.0f, 0);

    CHECK(strstr(json, "{\"tick\":0,\"status\":\"playing\",\"lives\":2,\"level\":{\"number\":1,\"count\":2,"
                       "\"name\":\"One\",\"seconds\":0,\"bounds\":[0,0,20,10]},"
                       "\"vars\":{\"score\":0,\"clicks\":7},"
                       "\"message\":\"Score \\\"0\\\"\",\"player\":{\"id\":") == json);
    CHECK(strstr(json, "\"prefab\":\"hero\",\"tag\":\"player\",\"pos\":[2,1.6],\"size\":[0.8,1.2],\"vel\":[0,0],"
                       "\"health\":1,\"on_ground\":false,\"facing\":[1,0],\"controller\":\"platformer\"}") != NULL);
    CHECK(strstr(json, "\"things_total\":5,") != NULL);
    CHECK(strstr(json, "\"prefab\":\"coin\",\"tag\":\"none\",\"body\":\"sensor\",\"distance\":3.35,"
                       "\"pos\":[6,1.5],\"size\":[0.5,0.5]}") != NULL);
    CHECK(strstr(json, "\"size\":[1,1],\"hidden\":true}") != NULL);
    /* The ground, on which the player stands, comes first although its center is far away. */
    CHECK(strstr(json, "\"ground\"") < strstr(json, "\"coin\""));
    CHECK(strstr(json, "\"coin\"") < strstr(json, "\"lamp\""));
    CHECK(strstr(json, "\"vel\":[0,3]") == NULL);
    free(json);

    json = observe_game(game, 5.0f, 0);
    CHECK(strstr(json, "\"things_total\":2,") != NULL && strstr(json, "\"lamp\"") == NULL);
    free(json);
    json = observe_game(game, 0.0f, 1);
    CHECK(strstr(json, "\"things_total\":5,") != NULL && strstr(json, "\"coin\"") == NULL);
    free(json);

    /* Things on a path report the velocity they really have. */
    CHECK(geai_game_step(game, 5, 0, 0.0f, 0.0f, NULL) == GEAI_OK);
    json = observe_game(game, 0.0f, 0);
    CHECK(strstr(json, "\"vel\":[0,3]") != NULL);
    free(json);
    geai_game_destroy(game);
}

static void test_render_and_pointer(void) {
    enum { kWidth = 200, kHeight = 100, kSize = kWidth * kHeight * 3 };
    GeaiGame* game = load_game();
    GeaiGameInfo info;
    uint8_t* a = (uint8_t*)malloc(kSize + 1);
    uint8_t* b = (uint8_t*)malloc(kSize);
    const uint8_t* p;
    float x = 0.0f;
    float y = 0.0f;
    int32_t value = 0;

    if (a == NULL || b == NULL) {
        exit(1);
    }
    /* The view is 20 x 10 units, so that a unit has 10 pixels. The lamp is at (10, 8). */
    a[kSize] = 77;
    CHECK(geai_game_step(game, 200, 0, 0.0f, 0.0f, NULL) == GEAI_OK);
    CHECK(geai_game_render(game, kWidth, kHeight, a, kSize) == GEAI_OK);
    CHECK(a[kSize] == 77);
    CHECK(geai_game_render(game, kWidth, kHeight, b, kSize) == GEAI_OK);
    CHECK(memcmp(a, b, kSize) == 0);
    p = a + (95 * kWidth + 100) * 3; /* The ground, #6496c8, is at the bottom */
    CHECK(p[0] == 0x64 && p[1] == 0x96 && p[2] == 0xc8);
    CHECK(geai_game_pixel_to_world(game, kWidth, kHeight, 100.0f, 20.0f, &x, &y) == GEAI_OK);
    CHECK(fabsf(x - 10.0f) < 0.01f && fabsf(y - 8.0f) < 0.01f);

    CHECK(geai_game_step(game, 1, GEAI_BUTTON_MOUSE, x, y, NULL) == GEAI_OK);
    CHECK(geai_game_variable(game, "clicks", &value) == GEAI_OK && value == 8);
    CHECK(geai_game_step(game, 1, 0, 0.0f, 0.0f, NULL) == GEAI_OK);
    CHECK(geai_game_step(game, 1, GEAI_BUTTON_MOUSE, x + 3.0f, y, NULL) == GEAI_OK);
    CHECK(geai_game_variable(game, "clicks", &value) == GEAI_OK && value == 8);
    CHECK(geai_game_step(game, 60, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, &info) == GEAI_OK);
    CHECK(geai_game_render(game, kWidth, kHeight, b, kSize) == GEAI_OK);
    CHECK(memcmp(a, b, kSize) != 0);
    free(a);
    free(b);
    geai_game_destroy(game);
}

static void test_game_snapshots(void) {
    GeaiGame* game = load_game();
    GeaiGame* other = load_game();
    uint64_t saved;
    uint64_t later;

    CHECK(geai_game_step(game, 30, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, NULL) == GEAI_OK);
    CHECK(geai_game_snapshot_save(game, 15) == GEAI_OK);
    saved = geai_game_state_hash(game);
    CHECK(geai_game_step(game, 50, GEAI_BUTTON_JUMP, 0.0f, 0.0f, NULL) == GEAI_OK);
    later = geai_game_state_hash(game);
    CHECK(later != saved);
    CHECK(geai_game_snapshot_restore(game, 15) == GEAI_OK);
    CHECK(geai_game_state_hash(game) == saved);
    CHECK(geai_game_step(game, 50, GEAI_BUTTON_JUMP, 0.0f, 0.0f, NULL) == GEAI_OK);
    CHECK(geai_game_state_hash(game) == later);

    /* Slots belong to one game and outlive a restart. */
    CHECK(geai_game_snapshot_restore(other, 15) == GEAI_ERR_INVALID_SLOT);
    CHECK(geai_game_restart(game) == GEAI_OK);
    CHECK(geai_game_snapshot_restore(game, 15) == GEAI_OK);
    CHECK(geai_game_state_hash(game) == saved);
    geai_game_destroy(game);
    geai_game_destroy(other);
}

static void test_playtest(void) {
    GeaiGame* game = load_game();
    const uint64_t hash = geai_game_state_hash(game);
    GeaiPlaytestConfig config;
    char text[8192];
    uint32_t errors = 99;
    size_t size = 0;

    memset(&config, 0, sizeof(config));
    config.idle_ticks = 60;
    config.random_ticks = 120;
    config.search_ticks_per_level = 20000;
    CHECK(geai_game_playtest(game, &config, &errors) == GEAI_OK && errors == 0);
    CHECK(geai_game_playtest_json(game, NULL, 0, &size) == GEAI_ERR_BUFFER_TOO_SMALL && size > 1);
    CHECK(geai_game_playtest_json(game, text, sizeof(text), &size) == GEAI_OK && size == strlen(text));
    CHECK(strstr(text, "{\"ok\":true,") == text);
    CHECK(strstr(text, "{\"level\":2,\"completed\":true,") != NULL);
    CHECK(strstr(text, "\"diagnostics\":{") != NULL);
    CHECK(geai_game_state_hash(game) == hash);
    geai_game_destroy(game);
}

static void test_blueprint_docs(void) {
    size_t size = 0;
    size_t written = 0;
    uint32_t errors = 99;
    char* ref = NULL;
    char* ex = NULL;
    GeaiGame* game = NULL;

    CHECK(geai_blueprint_reference(NULL, 5, &size) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_blueprint_reference(NULL, 0, &size) == GEAI_ERR_BUFFER_TOO_SMALL && size > 64);
    ref = (char*)malloc(size);
    if (ref == NULL) {
        exit(1);
    }
    CHECK(geai_blueprint_reference(ref, size - 1, NULL) == GEAI_ERR_BUFFER_TOO_SMALL);
    CHECK(geai_blueprint_reference(ref, size, &written) == GEAI_OK);
    CHECK(written == size - 1 && strlen(ref) == written);
    CHECK(strstr(ref, "geai.blueprint/1") != NULL);
    free(ref);

    CHECK(geai_blueprint_example(NULL, 5, &size) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_blueprint_example(NULL, 0, &size) == GEAI_ERR_BUFFER_TOO_SMALL && size > 32);
    ex = (char*)malloc(size);
    if (ex == NULL) {
        exit(1);
    }
    CHECK(geai_blueprint_example(ex, size, &written) == GEAI_OK);
    CHECK(written == size - 1 && strlen(ex) == written);
    CHECK(geai_blueprint_validate(ex, written, &errors, NULL, 0, NULL) == GEAI_ERR_BUFFER_TOO_SMALL && errors == 0);
    CHECK(geai_game_create(ex, written, &game, NULL, 0, NULL) == GEAI_OK && game != NULL);
    geai_game_destroy(game);
    free(ex);
}

static void test_level_var_and_hot_reload(void) {
    static const char* const kUpdated =
        "{\"format\":\"geai.blueprint/1\",\"title\":\"C2\",\"seed\":5,"
        "\"settings\":{\"view\":\"side\",\"gravity\":30,\"lives\":2,\"view_size\":[20,10]},"
        "\"vars\":{\"score\":0,\"clicks\":7,\"bonus\":99},"
        "\"prefabs\":{"
        "\"hero\":{\"size\":[0.8,1.2],\"controller\":{\"type\":\"platformer\",\"speed\":9}},"
        "\"ground\":{\"tag\":\"wall\",\"color\":\"#6496c8\"},"
        "\"coin\":{\"size\":[0.5,0.5],\"body\":\"sensor\"},"
        "\"lamp\":{\"body\":\"sensor\"},"
        "\"ghost\":{\"body\":\"sensor\",\"visible\":false},"
        "\"lift\":{\"tag\":\"hazard\",\"body\":\"sensor\","
        "\"behaviors\":[{\"type\":\"path\",\"points\":[[0,3]],\"speed\":3}]},"
        "\"drop\":{\"tag\":\"projectile\",\"size\":[0.2,0.2],\"body\":\"sensor\","
        "\"behaviors\":[{\"type\":\"linear\",\"velocity\":[0,-9]}]},"
        "\"flag\":{\"tag\":\"goal\",\"body\":\"sensor\"}},"
        "\"levels\":["
        "{\"name\":\"One\",\"message\":\"Score \\\"{score}\\\"\",\"bounds\":[0,0,20,10],\"entities\":["
        "{\"prefab\":\"hero\",\"at\":[2,1.6]},{\"prefab\":\"ground\",\"at\":[10,0.5],\"size\":[20,1]},"
        "{\"prefab\":\"coin\",\"at\":[6,1.5]},{\"prefab\":\"lamp\",\"at\":[10,8]},{\"prefab\":\"ghost\",\"at\":[17,8]},"
        "{\"prefab\":\"lift\",\"at\":[14,5]}]},"
        "{\"name\":\"Two\",\"bounds\":[0,0,20,10],\"entities\":["
        "{\"prefab\":\"hero\",\"at\":[2,1.6]},{\"prefab\":\"ground\",\"at\":[10,0.5],\"size\":[20,1]},"
        "{\"prefab\":\"flag\",\"at\":[8,1.5]}]}],"
        "\"rules\":["
        "{\"id\":\"coin\",\"when\":{\"event\":\"touch\",\"a\":\"hero\",\"b\":\"coin\"},"
        "\"do\":[{\"action\":\"add_var\",\"var\":\"score\",\"value\":1},{\"action\":\"next_level\"}]},"
        "{\"id\":\"flag\",\"when\":{\"event\":\"touch\",\"a\":\"hero\",\"b\":\"flag\"},\"do\":[{\"action\":\"win\"}]}]}";
    static const char* const kBroken = "{\"format\":\"geai.blueprint/1\",\"titel\":\"bad\"}";
    GeaiGame* game = load_game();
    GeaiGameInfo before;
    GeaiGameInfo after;
    char diag[4096];
    size_t diag_size = 0;
    int32_t value = 0;
    uint64_t hash = 0;

    /* Variable mutation */
    CHECK(geai_game_set_variable(NULL, "score", 10) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_set_variable(game, NULL, 10) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_set_variable(game, "nonexistent", 10) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_game_set_variable(game, "lives", 10) == GEAI_ERR_NOT_FOUND);
    CHECK(geai_game_set_variable(game, "score", 42) == GEAI_OK);
    CHECK(geai_game_variable(game, "score", &value) == GEAI_OK && value == 42);

    /* Step slightly, then hot-reload with invalid JSON: state must not change */
    CHECK(geai_game_step(game, 15, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, &before) == GEAI_OK);
    hash = geai_game_state_hash(game);
    CHECK(geai_game_hot_reload(NULL, kUpdated, strlen(kUpdated), NULL, 0, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_hot_reload(game, NULL, 0, NULL, 0, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_hot_reload(game, kUpdated, strlen(kUpdated), NULL, 8, NULL) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_hot_reload(game, kBroken, strlen(kBroken), diag, sizeof(diag), &diag_size) ==
          GEAI_ERR_INVALID_BLUEPRINT);
    CHECK(strstr(diag, "\"ok\":false") != NULL && diag_size == strlen(diag) + 1);
    CHECK(geai_game_state_hash(game) == hash);

    /* Valid hot-reload preserves live state (tick, score, player_x) and adds new variable */
    CHECK(geai_game_hot_reload(game, kUpdated, strlen(kUpdated), diag, sizeof(diag), &diag_size) == GEAI_OK);
    CHECK(strstr(diag, "\"ok\":true") != NULL && diag_size == strlen(diag) + 1);
    CHECK(geai_game_info(game, &after) == GEAI_OK);
    CHECK(after.tick == before.tick && fabsf(after.player_x - before.player_x) < 0.001f);
    CHECK(geai_game_variable(game, "score", &value) == GEAI_OK && value == 42);
    CHECK(geai_game_variable(game, "bonus", &value) == GEAI_OK && value == 99);

    /* Load level (0-based) preserves variables */
    CHECK(geai_game_load_level(NULL, 0) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_load_level(game, 2) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_load_level(game, 1) == GEAI_OK);
    CHECK(geai_game_info(game, &after) == GEAI_OK && after.level == 2 && after.level_tick == 0);
    CHECK(geai_game_variable(game, "score", &value) == GEAI_OK && value == 42);
    geai_game_destroy(game);
}

static void test_audio_pcm(void) {
    static const char* const kAudioGame =
        "{\"format\":\"geai.blueprint/1\",\"title\":\"Audio\",\"seed\":1,"
        "\"settings\":{\"view\":\"side\",\"gravity\":0,\"view_size\":[20,10]},"
        "\"prefabs\":{"
        "\"hero\":{\"size\":[1,1],\"controller\":{\"type\":\"topdown\",\"speed\":5}}},"
        "\"levels\":[{\"name\":\"Room\",\"bounds\":[0,0,20,10],\"entities\":["
        "{\"prefab\":\"hero\",\"at\":[10,5]}]}],"
        "\"rules\":[{\"id\":\"beep\",\"when\":{\"event\":\"timer\",\"every\":0.05},"
        "\"do\":[{\"action\":\"sound\",\"sound\":\"coin\"}]}]}";
    GeaiGame* game = NULL;
    int16_t pcm[735 * 2];
    int i;
    int non_zero = 0;

    CHECK(geai_game_create(kAudioGame, strlen(kAudioGame), &game, NULL, 0, NULL) == GEAI_OK && game != NULL);
    CHECK(geai_game_poll_audio_pcm(NULL, pcm, 735) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_poll_audio_pcm(game, NULL, 0) == GEAI_OK);
    CHECK(geai_game_poll_audio_pcm(game, NULL, 16) == GEAI_ERR_INVALID_ARG);

    CHECK(geai_game_step(game, 5, 0, 0.0f, 0.0f, NULL) == GEAI_OK);
    memset(pcm, 0, sizeof(pcm));
    CHECK(geai_game_poll_audio_pcm(game, pcm, 735) == GEAI_OK);
    for (i = 0; i < 735 * 2; ++i) {
        if (pcm[i] != 0) {
            ++non_zero;
        }
    }
    CHECK(non_zero > 100);
    geai_game_destroy(game);
}

static void test_api_version_and_batch_step(void) {
    GeaiWorld* worlds[8];
    GeaiWorld* ref_worlds[8];
    GeaiGame* games[4];
    GeaiGame* ref_games[4];
    const uint32_t buttons[4] = {0u, GEAI_BUTTON_RIGHT, GEAI_BUTTON_LEFT, GEAI_BUTTON_RIGHT | GEAI_BUTTON_JUMP};
    uint32_t bad_buttons[4] = {0u, 256u, 0u, 0u};
    GeaiWorld* with_null[4];
    GeaiGame* game_with_null[4];
    int i;

    memset(worlds, 0, sizeof(worlds));
    memset(ref_worlds, 0, sizeof(ref_worlds));
    memset(games, 0, sizeof(games));
    memset(ref_games, 0, sizeof(ref_games));

    CHECK(geai_api_version() == GEAI_API_VERSION);
    CHECK(geai_api_version() == 4u);

    /* World batch validation */
    CHECK(geai_world_step_batch(NULL, 0u, 1.0f / 60.0f, 1u) == GEAI_OK);
    CHECK(geai_world_step_batch(NULL, 1u, 1.0f / 60.0f, 1u) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_world_step_batch(worlds, 1u, 0.0f, 1u) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_world_step_batch(worlds, 1u, -1.0f, 1u) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_world_step_batch(worlds, 1u, NAN, 1u) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_world_step_batch(worlds, 1u, INFINITY, 1u) == GEAI_ERR_INVALID_ARG);

    for (i = 0; i < 8; ++i) {
        GeaiEntityDesc a;
        GeaiEntityDesc b;
        worlds[i] = geai_world_create(NULL);
        ref_worlds[i] = geai_world_create(NULL);
        CHECK(worlds[i] != NULL && ref_worlds[i] != NULL);

        memset(&a, 0, sizeof(a));
        memset(&b, 0, sizeof(b));
        a.pos_x = -2.0f - (float)i * 0.25f;
        a.vel_x = 3.0f + (float)i * 0.5f;
        a.half_w = 0.5f;
        a.half_h = 0.5f;
        a.tag = GEAI_TAG_PLAYER;

        b.pos_x = 2.0f + (float)i * 0.25f;
        b.vel_x = -2.5f;
        b.half_w = 0.5f;
        b.half_h = 0.5f;
        b.tag = GEAI_TAG_ENEMY;

        CHECK(geai_spawn_entity(worlds[i], &a) != 0 && geai_spawn_entity(worlds[i], &b) != 0);
        CHECK(geai_spawn_entity(ref_worlds[i], &a) != 0 && geai_spawn_entity(ref_worlds[i], &b) != 0);
    }

    with_null[0] = worlds[0];
    with_null[1] = NULL;
    with_null[2] = worlds[2];
    with_null[3] = worlds[3];
    CHECK(geai_world_step_batch(with_null, 4u, 1.0f / 60.0f, 1u) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_world_step_batch(worlds, 8u, 1.0f / 60.0f, 0u) == GEAI_OK);
    CHECK(geai_world_tick(worlds[0]) == 0u);

    CHECK(geai_world_step_batch(worlds, 8u, 1.0f / 60.0f, 20u) == GEAI_OK);
    for (i = 0; i < 8; ++i) {
        CHECK(geai_step(ref_worlds[i], 20u, 1.0f / 60.0f) == GEAI_OK);
        CHECK(geai_world_tick(worlds[i]) == 20u);
        CHECK(geai_state_hash(worlds[i]) == geai_state_hash(ref_worlds[i]));
        geai_world_destroy(worlds[i]);
        geai_world_destroy(ref_worlds[i]);
    }

    /* Game batch validation */
    CHECK(geai_game_step_batch(NULL, NULL, 0u, 1u) == GEAI_OK);
    CHECK(geai_game_step_batch(NULL, NULL, 1u, 1u) == GEAI_ERR_INVALID_ARG);

    for (i = 0; i < 4; ++i) {
        games[i] = load_game();
        ref_games[i] = load_game();
    }

    game_with_null[0] = games[0];
    game_with_null[1] = games[1];
    game_with_null[2] = NULL;
    game_with_null[3] = games[3];
    CHECK(geai_game_step_batch(game_with_null, buttons, 4u, 1u) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_step_batch(games, bad_buttons, 4u, 1u) == GEAI_ERR_INVALID_ARG);
    CHECK(geai_game_step_batch(games, buttons, 4u, 0u) == GEAI_OK);

    CHECK(geai_game_step_batch(games, buttons, 4u, 30u) == GEAI_OK);
    for (i = 0; i < 4; ++i) {
        CHECK(geai_game_step(ref_games[i], 30u, buttons[i], 0.0f, 0.0f, NULL) == GEAI_OK);
        CHECK(geai_game_state_hash(games[i]) == geai_game_state_hash(ref_games[i]));
    }

    /* NULL buttons_per_game means 0 buttons for all games. */
    CHECK(geai_game_step_batch(games, NULL, 4u, 10u) == GEAI_OK);
    for (i = 0; i < 4; ++i) {
        CHECK(geai_game_step(ref_games[i], 10u, 0u, 0.0f, 0.0f, NULL) == GEAI_OK);
        CHECK(geai_game_state_hash(games[i]) == geai_game_state_hash(ref_games[i]));
        geai_game_destroy(games[i]);
        geai_game_destroy(ref_games[i]);
    }
}

/* Counts the heap allocations of the whole process, the library included. Only debug builds can. */
static long g_allocations = 0;

#if defined(_MSC_VER) && defined(_DEBUG)
static int __cdecl count_allocation(int type, void* data, size_t size, int use, long request,
                                    const unsigned char* file, int line) {
    (void)data;
    (void)size;
    (void)use;
    (void)request;
    (void)file;
    (void)line;
    g_allocations += type != _HOOK_FREE ? 1 : 0;
    return 1;
}

static void set_counting(int on) {
    (void)_CrtSetAllocHook(on ? count_allocation : NULL);
}
#else
static void set_counting(int on) {
    (void)on;
}
#endif

/* Reset, step, observe: an episode of a learning agent takes no heap memory from the engine. */
static void test_agent_loop(void) {
    enum { kWidth = 64, kHeight = 32 };
    static uint8_t pixels[kWidth * kHeight * 3];
    GeaiGame* game = load_game();
    GeaiGameInfo info;
    int32_t value = 0;
    int episode;
    int wins = 0;

    CHECK(geai_game_render(game, kWidth, kHeight, pixels, sizeof(pixels)) == GEAI_OK);
    CHECK(geai_game_snapshot_save(game, 0) == GEAI_OK);
    set_counting(1);
    for (episode = 0; episode < 5; ++episode) {
        CHECK(geai_game_restart(game) == GEAI_OK);
        do {
            CHECK(geai_game_step(game, 4, GEAI_BUTTON_RIGHT, 0.0f, 0.0f, &info) == GEAI_OK);
            CHECK(geai_game_render(game, kWidth, kHeight, pixels, sizeof(pixels)) == GEAI_OK);
            CHECK(geai_game_variable(game, "score", &value) == GEAI_OK);
            CHECK(geai_game_snapshot_save(game, 0) == GEAI_OK);
            CHECK(geai_game_snapshot_restore(game, 0) == GEAI_OK);
            CHECK(geai_game_state_hash(game) != 0);
        } while (info.status == GEAI_GAME_PLAYING && info.tick < 1000);
        wins += info.status == GEAI_GAME_WON ? 1 : 0;
    }
    set_counting(0);
    CHECK(g_allocations == 0);
    CHECK(wins == 5);

    /* The JSON does allocate, which shows that the counter sees into the library. */
    set_counting(1);
    CHECK(geai_game_observe_json(game, 0.0f, 0, NULL, 0, NULL) == GEAI_ERR_BUFFER_TOO_SMALL);
    set_counting(0);
#if defined(_MSC_VER) && defined(_DEBUG) && !defined(__SANITIZE_ADDRESS__)
    CHECK(g_allocations > 0);
#endif
    geai_game_destroy(game);
}

int main(void) {
#if defined(_MSC_VER) && defined(_DEBUG)
    /* The library shares this heap: CTest fails if anything is left at exit. */
    (void)_CrtSetDbgFlag(_CrtSetDbgFlag(_CRTDBG_REPORT_FLAG) | _CRTDBG_LEAK_CHECK_DF);
    {
        /* Errors go to the log as well, instead of a message box that waits for somebody. */
        static const int kKinds[] = {_CRT_WARN, _CRT_ERROR, _CRT_ASSERT};
        int i;
        for (i = 0; i < 3; ++i) {
            (void)_CrtSetReportMode(kKinds[i], _CRTDBG_MODE_FILE);
            (void)_CrtSetReportFile(kKinds[i], _CRTDBG_FILE_STDERR);
        }
    }
#endif
    test_create_arguments();
    test_simulation_and_time_travel();
    test_anomalies_are_current();
    test_render_limits();
    test_entities();
    test_lists_and_queries();
    test_collisions();
    test_bounce_and_capacity();
    test_last_error();
    test_blueprint_errors();
    test_play();
    test_game_arguments();
    test_game_observation();
    test_render_and_pointer();
    test_game_snapshots();
    test_playtest();
    test_blueprint_docs();
    test_level_var_and_hot_reload();
    test_audio_pcm();
    test_api_version_and_batch_step();
    test_agent_loop();
    if (g_failures == 0) {
        printf("[PASS] test_c_api: all checks passed\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] test_c_api: %d failure(s)\n", g_failures);
    return 1;
}
