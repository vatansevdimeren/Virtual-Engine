#ifndef GEAI_ENGINE_API_H
#define GEAI_ENGINE_API_H

#include <stddef.h>
#include <stdint.h>

// Define GEAI_SHARED when using the engine as a shared library (the CMake target geai_capi does it).
#if !defined(GEAI_SHARED)
#define GEAI_API
#elif defined(_WIN32)
#if defined(GEAI_BUILDING_SHARED)
#define GEAI_API __declspec(dllexport)
#else
#define GEAI_API __declspec(dllimport)
#endif
#else
#define GEAI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// GameEngineForAI - Pure C ABI (C, Python ctypes, CLI, other engines)
//
// Two independent layers: a GeaiWorld is a bare physics world that the caller fills with entities; a
// GeaiGame runs a complete game from a blueprint (JSON). examples/python wraps both.
//
// Errors: no function lets a C++ exception escape: running out of memory is reported as
// GEAI_ERR_OUT_OF_MEMORY (or NULL / 0 where the function returns a handle / id). NULL, NaN, dead ids
// and empty slots are errors, not crashes, and a call that fails for such an argument changes
// nothing. Only a handle that was already destroyed or never came from this library is undefined
// behavior. geai_last_error() describes the last failure in words.
//
// Memory: the caller owns every buffer it passes in, and the library keeps no pointer to one after
// the call. A handle belongs to the caller until it is given to its ..._destroy() function.
//  - Texts are UTF-8, end with '\0' and are copied into the caller's buffer. If it is too small (or
//    NULL with size 0, to ask for the size), nothing is copied, the result is
//    GEAI_ERR_BUFFER_TOO_SMALL and *out_written receives the bytes needed including '\0'. On GEAI_OK
//    it receives the bytes written excluding '\0'. out_written may be NULL.
//  - Lists fill at most `capacity` elements and never fail for being too long: *out_total receives
//    how many elements there are. Pass NULL and capacity 0 to ask only for that. Where there is an
//    `offset`, it skips that many elements, so min(capacity, *out_total - offset) are written, or
//    none if it is past the end.
//
// Threads: different handles can be used from different threads at the same time. For one handle,
// functions that take it as a pointer to const may run at the same time as each other; any other
// call needs the handle for itself. Functions without a handle can be called from any thread.
// ============================================================================

#define GEAI_API_VERSION 4u
#define GEAI_MAX_SNAPSHOT_SLOTS 16u

// Tag filter that accepts everything. Where a function takes a tag_mask, combine GEAI_TAG_BIT() of
// the wanted tags instead; it can name the tags 0 to 31.
#define GEAI_ALL_TAGS 0xFFFFFFFFu
#define GEAI_TAG_BIT(tag) (1u << (tag))

typedef struct GeaiWorld GeaiWorld;
typedef struct GeaiGame GeaiGame;

typedef enum GeaiResult {
    GEAI_OK = 0,
    GEAI_ERR_INVALID_ARG = -1,
    GEAI_ERR_OUT_OF_MEMORY = -2,
    GEAI_ERR_BUFFER_TOO_SMALL = -3,
    GEAI_ERR_INVALID_SLOT = -4,
    GEAI_ERR_IO_FAILED = -5,
    GEAI_ERR_CAPACITY = -6,
    GEAI_ERR_NOT_FOUND = -7,         // Dead entity id, unknown variable, no report yet
    GEAI_ERR_INVALID_BLUEPRINT = -8  // The blueprint has errors; see its diagnostics
} GeaiResult;

typedef enum GeaiEntityTag {
    GEAI_TAG_NONE = 0,
    GEAI_TAG_PLAYER = 1,
    GEAI_TAG_ENEMY = 2,
    GEAI_TAG_WALL = 3,
    GEAI_TAG_PROJECTILE = 4,
    GEAI_TAG_HAZARD = 5,
    GEAI_TAG_GOAL = 6
} GeaiEntityTag;

typedef struct GeaiWorldConfig {
    uint32_t max_entities;
    uint64_t rng_seed;
    float bounds_min_x;
    float bounds_min_y;
    float bounds_max_x;
    float bounds_max_y;
} GeaiWorldConfig;

typedef struct GeaiEntityDesc {
    float pos_x;
    float pos_y;
    float vel_x;
    float vel_y;
    float half_w;
    float half_h;
    uint32_t tag;
    uint8_t is_static;
} GeaiEntityDesc;

typedef struct GeaiRenderConfig {
    uint32_t width;
    uint32_t height;
    float view_min_x;
    float view_min_y;
    float view_max_x;
    float view_max_y;
    uint8_t draw_velocities;
    uint8_t draw_collisions;
    uint8_t draw_grid;
} GeaiRenderConfig;

typedef enum GeaiEntityFlag {
    GEAI_ENTITY_STATIC = 1,  // Never moved by physics; its velocity has no effect
    GEAI_ENTITY_ACTIVE = 2   // Takes part in collisions, raycasts and box queries
} GeaiEntityFlag;

typedef struct GeaiEntityState {
    uint64_t id;
    float pos_x;  // Center
    float pos_y;
    float vel_x;
    float vel_y;
    float half_w;
    float half_h;
    float inv_mass;  // 0 = cannot be pushed
    float restitution;
    uint32_t tag;
    uint32_t flags;  // GeaiEntityFlag bits
} GeaiEntityState;

typedef struct GeaiRayHit {
    uint64_t entity;  // 0 = nothing was hit, and all other members are 0
    float point_x;
    float point_y;
    float normal_x;  // Unit normal of the side that was hit
    float normal_y;
    float distance;
    uint32_t reserved;
} GeaiRayHit;

typedef struct GeaiCollision {
    uint64_t entity_a;  // Always entity_a < entity_b
    uint64_t entity_b;
    float normal_x;  // Unit normal pointing from entity_a to entity_b
    float normal_y;
    float point_x;  // Middle of the overlap
    float point_y;
    float penetration;
    float impulse;
    uint64_t tick;
} GeaiCollision;

// ABI version (matches GEAI_API_VERSION).
GEAI_API uint32_t geai_api_version(void);

// Text of the last failure on the calling thread, "" if there was none; never NULL. Calls that
// succeed leave it alone, so look at it only after an error. The library owns the text; it is valid
// until the next call on this thread. The wording may change: branch on GeaiResult instead.
GEAI_API const char* geai_last_error(void);

// World lifecycle
// config may be NULL for defaults. max_entities == 0 selects 4096, and bounds that are all zero
// select [-100, 100] on both axes. Returns NULL if the bounds are not finite or min > max, if
// max_entities is too large, or if memory runs out.
GEAI_API GeaiWorld* geai_world_create(const GeaiWorldConfig* config);
GEAI_API void geai_world_destroy(GeaiWorld* world);

// Entity management (returns 0 on failure, valid 64-bit EntityId on success)
// Spawning fails if an argument is NULL or the world already holds max_entities entities.
GEAI_API uint64_t geai_spawn_entity(GeaiWorld* world, const GeaiEntityDesc* desc);
GEAI_API GeaiResult geai_destroy_entity(GeaiWorld* world, uint64_t entity_id);

// Reads one entity. All functions below return GEAI_ERR_NOT_FOUND for the id of an entity that does
// not exist (any more).
GEAI_API GeaiResult geai_get_entity(const GeaiWorld* world, uint64_t entity_id, GeaiEntityState* out_state);

// All of these need finite numbers. An impulse changes the velocity by impulse * inv_mass, which is
// nothing for static entities. Setting a position teleports: nothing in between is hit.
GEAI_API GeaiResult geai_set_entity_position(GeaiWorld* world, uint64_t entity_id, float x, float y);
GEAI_API GeaiResult geai_set_entity_velocity(GeaiWorld* world, uint64_t entity_id, float x, float y);
GEAI_API GeaiResult geai_add_entity_velocity(GeaiWorld* world, uint64_t entity_id, float x, float y);
GEAI_API GeaiResult geai_add_entity_impulse(GeaiWorld* world, uint64_t entity_id, float x, float y);

// An inactive entity (active == 0) still moves with its velocity, but collides with nothing and is
// not found by raycasts and box queries.
GEAI_API GeaiResult geai_set_entity_active(GeaiWorld* world, uint64_t entity_id, uint8_t active);

// Lists the ids of all entities (GEAI_ALL_TAGS) or of those with one tag. The order is deterministic
// and stays the same between pages until an entity is spawned or destroyed or a snapshot restored.
GEAI_API GeaiResult geai_list_entities(const GeaiWorld* world,
                                       uint32_t tag,
                                       uint32_t offset,
                                       uint64_t* out_ids,
                                       uint32_t capacity,
                                       uint32_t* out_total);

// First active entity on a ray. The direction need not be normalized but must not be zero;
// max_distance >= 0 may be infinite. ignore_entity is an entity to look through, usually the one
// that asks, or 0. Hitting nothing is GEAI_OK with out_hit->entity == 0. A ray that starts inside an
// entity hits it at distance 0.
GEAI_API GeaiResult geai_raycast(const GeaiWorld* world,
                                 float origin_x,
                                 float origin_y,
                                 float dir_x,
                                 float dir_y,
                                 float max_distance,
                                 uint32_t tag_mask,
                                 uint64_t ignore_entity,
                                 GeaiRayHit* out_hit);

// Active entities that touch a box (min <= max), in ascending order of their ids. If there are more
// than capacity, those with the smallest ids are written.
GEAI_API GeaiResult geai_query_box(const GeaiWorld* world,
                                   float min_x,
                                   float min_y,
                                   float max_x,
                                   float max_y,
                                   uint32_t tag_mask,
                                   uint64_t ignore_entity,
                                   uint64_t* out_ids,
                                   uint32_t capacity,
                                   uint32_t* out_total);

// Deterministic fixed-timestep simulation
// Always advances num_steps ticks. Returns GEAI_ERR_CAPACITY if in any of them the scene was too
// dense for the physics scratch memory, so that some collisions were left unresolved.
GEAI_API GeaiResult geai_step(GeaiWorld* world, uint32_t num_steps, float dt);

// Steps `count` independent GeaiWorld instances for `substeps` fixed ticks of `dt` seconds each.
// Uses the engine job system to step worlds in parallel when count >= 4.
// Returns GEAI_OK when count == 0. Returns GEAI_ERR_INVALID_ARG if worlds or any element is NULL,
// or if dt is not finite or <= 0. Returns GEAI_ERR_CAPACITY if any world left collisions unresolved.
GEAI_API GeaiResult geai_world_step_batch(GeaiWorld* const* worlds,
                                          uint32_t count,
                                          float dt,
                                          uint32_t substeps);

// Collisions of the last tick, in ascending (entity_a, entity_b) order. At most 4096 are kept. They may
// name entities destroyed since.
GEAI_API GeaiResult geai_list_collisions(const GeaiWorld* world,
                                         uint32_t offset,
                                         GeaiCollision* out_collisions,
                                         uint32_t capacity,
                                         uint32_t* out_total);

// Time-travel snapshots (slot in [0, GEAI_MAX_SNAPSHOT_SLOTS))
// A slot also keeps the last collisions and the anomaly history, so geai_observe_json() returns
// the same document after a restore as it did at save time.
GEAI_API GeaiResult geai_snapshot_save(GeaiWorld* world, uint32_t slot);
GEAI_API GeaiResult geai_snapshot_restore(GeaiWorld* world, uint32_t slot);

// World inspection
GEAI_API uint64_t geai_state_hash(const GeaiWorld* world);
GEAI_API uint64_t geai_world_tick(const GeaiWorld* world);
GEAI_API uint32_t geai_world_entity_count(const GeaiWorld* world);

// Semantic Scene Graph + Anomaly Report (compact null-terminated JSON)
// Lists at most 256 entities, 64 collisions and 64 anomalies; entity_count, collision_count and
// anomaly_counts give the full totals. Collisions are those of the last step and may name entities
// destroyed since. Ids are 64-bit integers: JavaScript needs a BigInt-aware JSON parser.
// On GEAI_OK, *out_written (if non-NULL) receives bytes written excluding '\0'.
// On GEAI_ERR_BUFFER_TOO_SMALL, *out_written receives required bytes including '\0'.
GEAI_API GeaiResult geai_observe_json(const GeaiWorld* world,
                                      char* out_buffer,
                                      size_t buffer_size,
                                      size_t* out_written);

// Headless CPU software renderer -> binary PPM (P6) file
// config may be NULL to render the world bounds at 640x480. Width and height are limited to 65535
// each and 2^28 pixels in total. file_path is UTF-8.
GEAI_API GeaiResult geai_render_ppm(const GeaiWorld* world,
                                    const GeaiRenderConfig* config,
                                    const char* file_path);

// ============================================================================
// Games: load a blueprint ("geai.blueprint/1", see `geai_studio schema`) and play it
//
// The loop of a learning agent is geai_game_restart(), then geai_game_step() and an observation
// until status is no longer GEAI_GAME_PLAYING. Restart, step, info, variables, state hash,
// restoring, saving to a slot used before, and rendering at the size of the last picture do not
// allocate memory; the JSON functions do.
//
// A game is a function of its blueprint and its input: the same calls give the same
// geai_game_state_hash() on every build. Levels are counted from 1, as in the blueprint's rules.
// One tick is 1/60 second; x grows to the right and y grows up.
// ============================================================================

typedef enum GeaiGameStatus {
    GEAI_GAME_PLAYING = 0,
    GEAI_GAME_WON = 1,
    GEAI_GAME_LOST = 2
} GeaiGameStatus;

typedef enum GeaiButton {
    GEAI_BUTTON_LEFT = 1,
    GEAI_BUTTON_RIGHT = 2,
    GEAI_BUTTON_UP = 4,
    GEAI_BUTTON_DOWN = 8,
    GEAI_BUTTON_JUMP = 16,
    GEAI_BUTTON_FIRE = 32,
    GEAI_BUTTON_ACTION = 64,
    GEAI_BUTTON_MOUSE = 128
} GeaiButton;

// Buttons of the second player, in games for two: GEAI_BUTTON_LEFT | GEAI_SECOND_PLAYER(GEAI_BUTTON_UP)
#define GEAI_SECOND_PLAYER(buttons) ((uint32_t)(buttons) << 16)

typedef struct GeaiGameInfo {
    uint64_t tick;  // Ticks since the game started
    uint32_t status;  // GeaiGameStatus
    uint32_t level;
    uint32_t level_count;
    uint32_t level_tick;  // Ticks since the level started
    int32_t lives;
    uint32_t lives_lost;
    uint32_t entity_count;
    uint32_t dropped;  // Things the game could not create because the level was full
    uint64_t player_id;  // 0 = there is no player, and all members below are 0
    float player_x;  // Center
    float player_y;
    float player_vel_x;
    float player_vel_y;
    float player_half_w;
    float player_half_h;
    int32_t player_health;
    uint32_t player_on_ground;  // 1 if it stands on something (side view)
} GeaiGameInfo;

// 0 selects the default of a member.
typedef struct GeaiPlaytestConfig {
    uint32_t idle_ticks;  // How long to play without input: 600
    uint32_t random_ticks;  // ... with random input: 1200
    uint32_t search_ticks_per_level;  // Longest search for a way to finish a level: 600000
    uint32_t reserved;  // Must be 0
    uint64_t max_snapshot_bytes;  // 96 MiB
    uint64_t seed;  // 1
} GeaiPlaytestConfig;

// Checks a blueprint without running it. json need not end with '\0'. The text is the diagnostics:
// {"ok":false,"errors":1,"warnings":0,"items":[{"severity","code","path","message","hint"}]}
// where path is a JSON pointer into the blueprint. GEAI_OK only means that the text was written; the
// blueprint is valid if *out_errors (may be NULL; also set if the buffer is too small) is 0.
GEAI_API GeaiResult geai_blueprint_validate(const char* json,
                                            size_t json_size,
                                            uint32_t* out_errors,
                                            char* out_buffer,
                                            size_t buffer_size,
                                            size_t* out_written);

// Full blueprint format reference ("geai.blueprint/1") as UTF-8 text.
GEAI_API GeaiResult geai_blueprint_reference(char* out_buffer, size_t buffer_size, size_t* out_written);

// A small valid example blueprint ("geai.blueprint/1") as UTF-8 JSON text.
GEAI_API GeaiResult geai_blueprint_example(char* out_buffer, size_t buffer_size, size_t* out_written);

// Loads a blueprint and starts its first level. On success *out_game is the new game, otherwise NULL.
// Returns GEAI_ERR_INVALID_BLUEPRINT if the blueprint has errors. In both cases the diagnostics (as
// above; a valid blueprint can have warnings) are written to diagnostics_buffer, which may be NULL
// with size 0. They never change the result: *out_diagnostics_size (may be NULL) receives the bytes
// they need including '\0', and if they do not fit, the buffer receives an empty text.
GEAI_API GeaiResult geai_game_create(const char* json,
                                     size_t json_size,
                                     GeaiGame** out_game,
                                     char* diagnostics_buffer,
                                     size_t diagnostics_buffer_size,
                                     size_t* out_diagnostics_size);
GEAI_API void geai_game_destroy(GeaiGame* game);

// Compiles a new blueprint and hot-reloads it into a running game, preserving live state (lives,
// variables by name, and in-place entities where possible). Returns GEAI_ERR_INVALID_BLUEPRINT if
// the blueprint has errors, leaving the running game unchanged. Diagnostics follow the same buffer
// rules as geai_game_create().
GEAI_API GeaiResult geai_game_hot_reload(GeaiGame* game,
                                         const char* json,
                                         size_t json_size,
                                         char* diagnostics_buffer,
                                         size_t diagnostics_buffer_size,
                                         size_t* out_diagnostics_size);

// Starts again from the first level, exactly as after geai_game_create(). Snapshots stay valid.
GEAI_API GeaiResult geai_game_restart(GeaiGame* game);

// Loads a level by 0-based index (0 <= level_index < info.level_count), keeping lives and variables.
GEAI_API GeaiResult geai_game_load_level(GeaiGame* game, uint32_t level_index);

// Plays up to num_ticks ticks with the same input: buttons is a mask of GeaiButton, the pointer is in
// world coordinates (pass 0, 0 if the game does not use it). Stops when the game is won or lost, and
// does nothing after that. out_info may be NULL; num_ticks may be 0.
GEAI_API GeaiResult geai_game_step(GeaiGame* game,
                                   uint32_t num_ticks,
                                   uint32_t buttons,
                                   float pointer_x,
                                   float pointer_y,
                                   GeaiGameInfo* out_info);

// Steps `count` independent GeaiGame instances for up to `ticks` ticks each.
// `buttons_per_game` may be NULL (meaning 0 buttons for every game).
// Uses the engine job system to step games in parallel when count >= 4.
// Returns GEAI_OK when count == 0. Returns GEAI_ERR_INVALID_ARG if games or any element is NULL,
// or if any buttons entry contains bits outside GeaiButton.
GEAI_API GeaiResult geai_game_step_batch(GeaiGame* const* games,
                                         const uint32_t* buttons_per_game,
                                         uint32_t count,
                                         uint32_t ticks);

GEAI_API GeaiResult geai_game_info(const GeaiGame* game, GeaiGameInfo* out_info);

// Value of one of the blueprint's variables, or of lives, level, time, time_left (whole seconds) or
// health. GEAI_ERR_NOT_FOUND if there is no such variable.
GEAI_API GeaiResult geai_game_variable(const GeaiGame* game, const char* name, int32_t* out_value);

// Sets one of the blueprint's declared variables (and its level-start value). GEAI_ERR_NOT_FOUND if
// there is no such blueprint variable.
GEAI_API GeaiResult geai_game_set_variable(GeaiGame* game, const char* name, int32_t value);

// Mixes pending sound effects and music from the game into an internal 44.1 kHz stereo synthesizer
// and renders frame_count interleaved stereo int16 PCM frames (frame_count * 2 samples) into
// out_stereo_pcm. Does not allocate memory.
GEAI_API GeaiResult geai_game_poll_audio_pcm(GeaiGame* game, int16_t* out_stereo_pcm, uint32_t frame_count);

// Hash of everything that decides how the game goes on. 0 if game is NULL.
GEAI_API uint64_t geai_game_state_hash(const GeaiGame* game);

// The state as compact JSON, made for a language model or a learning agent:
// {"tick","status":"playing"|"won"|"lost","lives",
//  "level":{"number","count","name","seconds","seconds_left","bounds":[min_x,min_y,max_x,max_y]},
//  "vars":{name:value},"message",
//  "player":{"id","prefab","tag","pos":[x,y],"size":[w,h],"vel":[x,y],"health","on_ground",
//            "facing":[x,y],"controller":"platformer"|"topdown"},
//  "things_total",
//  "things":[{"id","prefab","tag","body","distance","pos","size","vel","hidden"}]}
// "pos" is a center. "things" lists everything else within radius (0 = everywhere) of the player,
// nearest first, at most max_things (0 = 64); things_total counts all of them. "distance" is the gap
// between the boxes, 0 if they touch. Left out: "seconds_left" without a time limit, "message" if
// none is shown, "vel" of things at rest, "hidden" of visible things, and "distance" without a
// player ("player" is null then, and radius has no effect).
GEAI_API GeaiResult geai_game_observe_json(const GeaiGame* game,
                                           float radius,
                                           uint32_t max_things,
                                           char* out_buffer,
                                           size_t buffer_size,
                                           size_t* out_written);

// Draws what a person would see (camera, HUD, messages) as RGB24: rows from top to bottom without
// padding, 3 bytes per pixel. buffer_size must be at least width * height * 3. Width and height are
// limited to 65535 each and 2^28 pixels in total.
GEAI_API GeaiResult geai_game_render(GeaiGame* game,
                                     uint32_t width,
                                     uint32_t height,
                                     uint8_t* out_rgb,
                                     size_t buffer_size);

// World position, e.g. for the pointer of geai_game_step(), of a point in such a picture. (0, 0) is
// its top left corner. Changes whenever the camera moves.
GEAI_API GeaiResult geai_game_pixel_to_world(const GeaiGame* game,
                                             uint32_t width,
                                             uint32_t height,
                                             float pixel_x,
                                             float pixel_y,
                                             float* out_x,
                                             float* out_y);

// Time-travel snapshots (slot in [0, GEAI_MAX_SNAPSHOT_SLOTS)). Restoring a slot that was never saved
// is GEAI_ERR_INVALID_SLOT.
GEAI_API GeaiResult geai_game_snapshot_save(GeaiGame* game, uint32_t slot);
GEAI_API GeaiResult geai_game_snapshot_restore(GeaiGame* game, uint32_t slot);

// Plays the game's blueprint automatically: does it survive without input, can the player move, can
// every level be finished? The game itself is not touched. This can take many seconds; config may be
// NULL for the defaults. GEAI_OK means that the test ran; *out_errors (may be NULL) receives the
// number of errors it found. The report is kept in the game, to be read with
// geai_game_playtest_json():
// {"ok","ticks","levels":[{"level","completed","seconds","details"}],"diagnostics":{...}}
GEAI_API GeaiResult geai_game_playtest(GeaiGame* game, const GeaiPlaytestConfig* config, uint32_t* out_errors);

// Report of the last playtest of this game, GEAI_ERR_NOT_FOUND if there was none.
GEAI_API GeaiResult geai_game_playtest_json(const GeaiGame* game,
                                            char* out_buffer,
                                            size_t buffer_size,
                                            size_t* out_written);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // GEAI_ENGINE_API_H
