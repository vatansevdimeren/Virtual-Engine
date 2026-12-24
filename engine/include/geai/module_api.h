#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GEAI_MODULE_API_VERSION 3u

#if defined(_WIN32) || defined(_WIN64)
#define GEAI_MODULE_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define GEAI_MODULE_EXPORT __attribute__((visibility("default")))
#else
#define GEAI_MODULE_EXPORT
#endif

/* ============================================================================
 * Component Ownership Bitmask Flags (uint64_t)
 * ============================================================================ */

typedef uint64_t GeaiComponentMask;

enum GeaiComponentBit {
    GEAI_COMP_NONE      = 0ULL,
    GEAI_COMP_TRANSFORM = 1ULL << 0,
    GEAI_COMP_VELOCITY  = 1ULL << 1,
    GEAI_COMP_COLLIDER  = 1ULL << 2,
    GEAI_COMP_TAG       = 1ULL << 3,
    GEAI_COMP_HEALTH    = 1ULL << 4,
    GEAI_COMP_LIGHT     = 1ULL << 5,
    GEAI_COMP_PARTICLES = 1ULL << 6,
    GEAI_COMP_INVENTORY = 1ULL << 7,
    GEAI_COMP_AI        = 1ULL << 8,
    GEAI_COMP_CAMERA    = 1ULL << 9,
    GEAI_COMP_AUDIO     = 1ULL << 10,
    GEAI_COMP_UI        = 1ULL << 11
};

/* ============================================================================
 * Execution Phases
 * ============================================================================ */

typedef enum GeaiSystemPhase {
    GEAI_PHASE_INPUT        = 0,
    GEAI_PHASE_AI           = 1,
    GEAI_PHASE_SIMULATION   = 2,
    GEAI_PHASE_PHYSICS      = 3,
    GEAI_PHASE_POST_PHYSICS = 4,
    GEAI_PHASE_RENDER       = 5,
    GEAI_PHASE_UI           = 6
} GeaiSystemPhase;

/* ============================================================================
 * Procedural Sound Effect Identifiers
 * ============================================================================ */

typedef enum GeaiSfxId {
    GEAI_SFX_NONE      = 0,
    GEAI_SFX_SHOOT     = 1,
    GEAI_SFX_HIT       = 2,
    GEAI_SFX_EXPLOSION = 3,
    GEAI_SFX_PICKUP    = 4,
    GEAI_SFX_DASH      = 5,
    GEAI_SFX_BOSS_ROAR = 6,
    GEAI_SFX_LEVEL_UP  = 7,
    GEAI_SFX_GAME_OVER = 8
} GeaiSfxId;

/* Forward declaration for per-system tick callback. */
struct GeaiHostContext;

typedef int (*GeaiSystemTickFn)(struct GeaiHostContext* ctx);

/* ============================================================================
 * System Manifest (Declared by Each Hot-Reloadable System)
 * ============================================================================ */

typedef struct GeaiSystemManifest {
    const char* name;
    const char* owner_agent;
    GeaiSystemPhase phase;
    uint64_t reads_mask;
    uint64_t writes_mask;
    const char* after_systems; /* Comma-separated dependency system names, nullable */
    const char* owned_files;   /* Comma-separated relative file paths, nullable */
    GeaiSystemTickFn tick_fn;  /* Optional per-system tick entry point for global scheduling */
} GeaiSystemManifest;

/* ============================================================================
 * Host Render / Debug Primitives
 * ============================================================================ */

typedef struct GeaiDrawQuad {
    float x;
    float y;
    float w;
    float h;
    float rot;
    float r;
    float g;
    float b;
    float a;
    float emissive;
    uint32_t texture_id; /* 0 = untextured solid quad */
    float u0;
    float v0;
    float u1;
    float v1;
} GeaiDrawQuad;

typedef struct GeaiPointLight {
    float x;
    float y;
    float radius;
    float intensity;
    float r;
    float g;
    float b;
} GeaiPointLight;

typedef struct GeaiDebugBox {
    float min_x;
    float min_y;
    float max_x;
    float max_y;
    float r;
    float g;
    float b;
} GeaiDebugBox;

/* Screen-space text primitive.
 * x, y are in virtual pixel coordinates: [0..width], [0..height]. */
typedef struct GeaiDrawText {
    float x;
    float y;
    float scale;
    float r;
    float g;
    float b;
    float a;
    const char* text;
} GeaiDrawText;

/* ============================================================================
 * Host Context Passed to Module Callbacks
 * ============================================================================ */

/* Button bitmask flags for GeaiHostContext::buttons and prev_buttons */
enum GeaiButtonBit {
    GEAI_BTN_LEFT   = 1u << 0,
    GEAI_BTN_RIGHT  = 1u << 1,
    GEAI_BTN_UP     = 1u << 2,
    GEAI_BTN_DOWN   = 1u << 3,
    GEAI_BTN_ACTION = 1u << 4,
    GEAI_BTN_DASH   = 1u << 5
};

/* Mouse button bitmask flags for GeaiHostContext::mouse_buttons */
enum GeaiMouseButtonBit {
    GEAI_MOUSE_LMB = 1u << 0,
    GEAI_MOUSE_RMB = 1u << 1
};

typedef struct GeaiHostContext {
    uint32_t api_version;
    uint64_t tick;
    float dt;
    uint32_t buttons;      /* 1=left, 2=right, 4=up, 8=down, 16=fire/action, 32=dash/alt */
    uint32_t prev_buttons; /* Previous tick's button mask for edge detection */
    uint32_t mouse_buttons;/* 1=LMB, 2=RMB */
    float mouse_x;
    float mouse_y;
    float mouse_world_x;
    float mouse_world_y;
    void* persistent_state;      /* Host-owned buffer preserved across hot-reloads */
    size_t persistent_capacity;
    /* All callbacks below are nullable and must be null-checked by modules. */
    void (*set_camera_2d)(void* user, float center_x, float center_y, float view_w, float view_h, float ambient);
    void (*emit_quad)(void* user, const GeaiDrawQuad* q);
    void (*emit_light)(void* user, const GeaiPointLight* l);
    void (*emit_debug_box)(void* user, const GeaiDebugBox* b);
    void (*emit_text)(void* user, const GeaiDrawText* text);
    void (*emit_sfx)(void* user, GeaiSfxId sfx, float volume, float pitch);
    void (*log_msg)(void* user, const char* msg);
    void* render_user;
} GeaiHostContext;

/* ============================================================================
 * Module Export Table & Entry Point
 * ============================================================================ */

typedef struct GeaiModuleExports {
    uint32_t api_version;
    const char* module_name;
    uint32_t system_count;
    const GeaiSystemManifest* (*get_manifest)(uint32_t index);
    int (*on_init)(GeaiHostContext* ctx);
    int (*on_tick)(GeaiHostContext* ctx);
    int (*on_hot_reload)(GeaiHostContext* ctx);
    void (*on_shutdown)(GeaiHostContext* ctx);
    uint64_t (*state_hash)(const GeaiHostContext* ctx);
} GeaiModuleExports;

typedef const GeaiModuleExports* (*GeaiModuleEntryFn)(void);

#define GEAI_MODULE_ENTRY_SYMBOL "geai_module_exports"

#ifdef __cplusplus
} /* extern "C" */
#endif
