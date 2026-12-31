#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GEAI_MODULE_API_VERSION 5u
#define GEAI_MODULE_ABI_MINOR 6u

#define GEAI_HOST_HAS(ctx, field) \
    ((ctx) != NULL && (size_t)((ctx)->struct_size) >= (offsetof(GeaiHostContext, field) + sizeof((ctx)->field)))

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
    const char* after_systems;     /* Comma-separated dependency system names, nullable */
    const char* owned_files;       /* Comma-separated relative file paths, nullable */
    GeaiSystemTickFn tick_fn;      /* Optional per-system tick entry point for global scheduling */
    const char* events_published;  /* Comma-separated published event names, nullable */
    const char* events_subscribed; /* Comma-separated subscribed event names, nullable */
} GeaiSystemManifest;

/* ============================================================================
 * Deterministic Inter-Module Event Primitive
 * ============================================================================ */

typedef struct GeaiEvent {
    uint32_t type_id;
    uint32_t sender_id;
    float a;
    float b;
    float c;
    float d;
    uint64_t payload;
} GeaiEvent;

/* ============================================================================
 * Host Render / Debug Primitives
 * ============================================================================ */

typedef enum GeaiBlendMode {
    GEAI_BLEND_ALPHA    = 0,
    GEAI_BLEND_ADDITIVE = 1
} GeaiBlendMode;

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
    uint32_t blend_mode; /* GeaiBlendMode: 0 = alpha, 1 = additive */
} GeaiDrawQuad;

/* Built-in 3D mesh_id values: 0..3 (v4) + 4..7 (v5.2) */
enum GeaiBuiltinMeshId {
    GEAI_MESH_CUBE     = 0,
    GEAI_MESH_PLANE    = 1,
    GEAI_MESH_SPHERE   = 2,
    GEAI_MESH_CYLINDER = 3,
    GEAI_MESH_CONE     = 4,
    GEAI_MESH_CAPSULE  = 5,
    GEAI_MESH_TORUS    = 6,
    GEAI_MESH_WEDGE    = 7
};

typedef struct GeaiMesh3DInstance {
    uint32_t mesh_id;
    float model_mat4[16];
    float r;
    float g;
    float b;
    float a;
    uint32_t texture_id;
} GeaiMesh3DInstance;

typedef struct GeaiCamera3D {
    float px;
    float py;
    float pz;
    float tx;
    float ty;
    float tz;
    float ux;
    float uy;
    float uz;
    float fov_deg;
    float near_z;
    float far_z;
} GeaiCamera3D;

typedef struct GeaiPointLight3D {
    float x;
    float y;
    float z;
    float radius;
    float r;
    float g;
    float b;
    float intensity;
} GeaiPointLight3D;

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
    GEAI_BTN_LEFT     = 1u << 0,
    GEAI_BTN_RIGHT    = 1u << 1,
    GEAI_BTN_UP       = 1u << 2,
    GEAI_BTN_DOWN     = 1u << 3,
    GEAI_BTN_ACTION   = 1u << 4,
    GEAI_BTN_DASH     = 1u << 5,
    GEAI_BTN_JUMP     = 1u << 6,
    GEAI_BTN_INTERACT = 1u << 7,
    GEAI_BTN_PAUSE    = 1u << 8
};

/* Post-processing parameters configurable by modules or user style.json */
typedef struct GeaiPostProcess {
    uint32_t enable_bloom;
    float bloom_threshold;
    float bloom_intensity;
    float exposure;
    float vignette;
} GeaiPostProcess;

/* 3D atmospheric fog parameters */
typedef struct GeaiFog3D {
    uint32_t enabled;
    float start;
    float end;
    float r;
    float g;
    float b;
} GeaiFog3D;

/* 3D procedural skybox parameters (ABI v4.2) */
typedef struct GeaiSkybox3D {
    uint32_t enabled;
    float zenith_r, zenith_g, zenith_b;
    float horizon_r, horizon_g, horizon_b;
    float ground_r, ground_g, ground_b;
    float sun_dir_x, sun_dir_y, sun_dir_z;
    float sun_r, sun_g, sun_b;
    float sun_intensity;
} GeaiSkybox3D;

/* 3D PBR mesh instance with material maps & shadow casting (ABI v4.2) */
typedef struct GeaiMesh3DPbrInstance {
    uint32_t mesh_id;
    float model_mat4[16];
    float r, g, b, a;
    float roughness;
    float metallic;
    float emissive;
    float normal_scale;
    uint32_t albedo_tex_id;
    uint32_t normal_tex_id;
    uint32_t orm_tex_id;
    uint32_t cast_shadow;
} GeaiMesh3DPbrInstance;

/* 3D camera-facing billboard particle primitive (ABI v4.2) */
typedef struct GeaiBillboard3D {
    float x, y, z;
    float size;
    float r, g, b, a;
    float emissive;
    uint32_t texture_id;
    uint32_t blend_mode; /* 0 = alpha, 1 = additive */
} GeaiBillboard3D;

/* Extended AAA Post-Processing config (ABI v4.3, append-only) */
typedef struct GeaiPostProcessV2 {
    uint32_t enable_bloom;
    float bloom_threshold;
    float bloom_intensity;
    float exposure;
    float vignette;
    float ssao_strength;
    float saturation;
    float contrast;
    float temperature;
    float chromatic_aberration;
    float film_grain;
} GeaiPostProcessV2;

/* 3D Directional Shadow Map config (ABI v4.3) */
typedef struct GeaiShadowConfig3D {
    uint32_t enabled;
    float ortho_half_size;
    float near_z;
    float far_z;
    float bias;
    float strength;
} GeaiShadowConfig3D;

/* Hardware GPU-Skinned 3D Mesh Instance (ABI v4.3) */
typedef struct GeaiSkinnedMesh3DInstance {
    uint32_t skinned_mesh_id;
    float model_mat4[16];
    const float* bone_matrices_16; /* bone_count * 16 floats (row-major Mat4), max 64 bones */
    uint32_t bone_count;
    float roughness;
    float metallic;
    float emissive;
    float normal_scale;
    uint32_t albedo_tex_id;
    uint32_t normal_tex_id;
    uint32_t orm_tex_id;
} GeaiSkinnedMesh3DInstance;

/* 3D Audio Listener (ABI v4.3) */
typedef struct GeaiAudioListener3D {
    float px, py, pz;
    float vx, vy, vz;
    float fx, fy, fz;
    float ux, uy, uz;
} GeaiAudioListener3D;

/* 3D Projected Decal (ABI v4.3) */
typedef struct GeaiDecal3D {
    float x, y, z;
    float width, depth;
    float rotation_y;
    float r, g, b, a;
    uint32_t texture_id;
} GeaiDecal3D;

/* 3D Animated Gerstner Water Plane (ABI v4.3) */
typedef struct GeaiWaterPlane3D {
    float cx, cy, cz;
    float width, depth;
    float wave_amp, wave_freq;
    float shallow_r, shallow_g, shallow_b;
    float deep_r, deep_g, deep_b;
    float alpha;
} GeaiWaterPlane3D;

/* Full glTF 2.0 Scene Info (ABI v4.4, returned by load_glb_scene) */
typedef struct GeaiGlbSceneInfo {
    uint32_t mesh_id;          /* Static 3D mesh handle (100-based) for emit_mesh_3d / emit_mesh_3d_pbr */
    uint32_t skinned_mesh_id;  /* Skinned 3D mesh handle (1-based) for emit_mesh_3d_skinned, or 0 if unskinned */
    uint32_t albedo_tex_id;    /* Auto-uploaded embedded albedo texture handle (or 0) */
    uint32_t normal_tex_id;    /* Auto-uploaded embedded normal texture handle (or 0) */
    uint32_t orm_tex_id;       /* Auto-uploaded embedded ORM texture handle (or 0) */
    float roughness;
    float metallic;
    float emissive;
    uint32_t bone_count;       /* Joint count of skin 0 (capped at 64) */
    uint32_t anim_count;       /* Number of animation clips */
    float bounds_min[3];
    float bounds_max[3];
} GeaiGlbSceneInfo;

/* User-configured art direction & game-feel profile (from style.json / --style) */
typedef struct GeaiArtStyle {
    uint32_t pixel_art;
    float bg_r, bg_g, bg_b;
    float primary_r, primary_g, primary_b;
    float secondary_r, secondary_g, secondary_b;
    float accent_r, accent_g, accent_b;
    float danger_r, danger_g, danger_b;
    float ambient;
    float bloom_intensity;
    float exposure;
    float vignette;
    float screen_shake_scale;
    float hitstop_ms;
    float particle_density;
    float camera_smoothing;
} GeaiArtStyle;

/* Mouse button bitmask flags for GeaiHostContext::mouse_buttons */
enum GeaiMouseButtonBit {
    GEAI_MOUSE_LMB = 1u << 0,
    GEAI_MOUSE_RMB = 1u << 1,
    GEAI_MOUSE_MMB = 1u << 2
};

/* Full per-tick keyboard, raw mouse delta, gamepad analogs & UTF-32 text input (ABI v4.5) */
typedef struct GeaiInputState {
    uint8_t keys[256];          /* 1 if Win32 VK_* key is currently held */
    uint8_t keys_pressed[256];  /* 1 on the tick the key transitioned up -> down */
    float mouse_dx;             /* Per-tick mouse delta X in pixels (raw or cursor delta) */
    float mouse_dy;             /* Per-tick mouse delta Y in pixels */
    float gamepad_lx;           /* Left stick X [-1..1] */
    float gamepad_ly;           /* Left stick Y [-1..1] */
    float gamepad_rx;           /* Right stick X [-1..1] */
    float gamepad_ry;           /* Right stick Y [-1..1] */
    float gamepad_lt;           /* Left trigger [0..1] */
    float gamepad_rt;           /* Right trigger [0..1] */
    uint32_t gamepad_buttons;   /* Raw XInput button bitmask */
    uint32_t text_utf32[16];    /* UTF-32 code points typed this tick (WM_CHAR) */
    uint32_t text_len;          /* Number of valid entries in text_utf32 (0..16) */
} GeaiInputState;

/* Live window / swap-chain state exposed to modules (ABI v4.5) */
typedef struct GeaiWindowInfo {
    uint32_t framebuffer_w;
    uint32_t framebuffer_h;
    uint32_t is_fullscreen;
    uint32_t cursor_locked;
    uint32_t vsync;
    float render_alpha;         /* Fixed-step interpolation alpha [0..1] */
} GeaiWindowInfo;

/* Live semantic entity telemetry primitive (ABI v4.6) */
typedef struct GeaiEntityMeta {
    uint32_t entity_id;
    const char* name;
    const char* tag;
    float x, y, z;
    float radius;
    float health;
    uint32_t flags;
} GeaiEntityMeta;

/* 3D Physics Raycast Hit result (ABI v4.6) */
typedef struct GeaiRaycastHit3D {
    uint32_t hit;
    uint32_t body_id;
    float t;
    float px, py, pz;
    float nx, ny, nz;
} GeaiRaycastHit3D;

/* 3D PBR v2 mesh instance with emissive map, alpha mode & culling (ABI v4.6) */
typedef struct GeaiMesh3DPbrV2Instance {
    uint32_t mesh_id;
    float model_mat4[16];
    float r, g, b, a;
    float roughness;
    float metallic;
    float emissive;
    float normal_scale;
    uint32_t albedo_tex_id;
    uint32_t normal_tex_id;
    uint32_t orm_tex_id;
    uint32_t emissive_tex_id;
    uint32_t cast_shadow;
    uint32_t alpha_mode;   /* 0=Opaque, 1=Mask, 2=Blend */
    float alpha_cutoff;    /* Default 0.5 */
    uint32_t double_sided; /* 0=back-face cull, 1=double-sided */
} GeaiMesh3DPbrV2Instance;

/* Hardware GPU-Skinned 3D PBR v2 Mesh Instance (ABI v4.8) */
typedef struct GeaiSkinnedMesh3DPbrV2Instance {
    uint32_t skinned_mesh_id;
    float model_mat4[16];
    const float* bone_matrices_16; /* bone_count * 16 floats (row-major Mat4), max 64 bones */
    uint32_t bone_count;
    float roughness;
    float metallic;
    float emissive;
    float normal_scale;
    uint32_t albedo_tex_id;
    uint32_t normal_tex_id;
    uint32_t orm_tex_id;
    uint32_t emissive_tex_id;
    uint32_t alpha_mode;   /* 0=Opaque, 1=Mask, 2=Blend */
    float alpha_cutoff;    /* Default 0.5 */
    uint32_t double_sided; /* 0=back-face cull, 1=double-sided */
} GeaiSkinnedMesh3DPbrV2Instance;

/* 3D Spot Light primitive (ABI v4.11) */
typedef struct GeaiSpotLight3D {
    float x;
    float y;
    float z;
    float dir_x;
    float dir_y;
    float dir_z;
    float range;
    float inner_cos;
    float outer_cos;
    float r;
    float g;
    float b;
    float intensity;
} GeaiSpotLight3D;

/* 3D Character Controller move-and-slide result (ABI v4.11) */
typedef struct GeaiCharMoveResult3D {
    float x;
    float y;
    float z;
    float vx;
    float vy;
    float vz;
    uint32_t grounded;
    uint32_t hit_wall;
    uint32_t hit_ceiling;
    uint32_t hit_body_id;
} GeaiCharMoveResult3D;

/* 3D Physics Contact Report primitive (ABI v5.1) */
typedef struct GeaiPhysicsContact3D {
    uint32_t body_a;
    uint32_t body_b;
    float px, py, pz;
    float nx, ny, nz;
    float penetration;
    float normal_impulse;
} GeaiPhysicsContact3D;

/* 3D Shading Mode (ABI v5.1 / v5.6) */
typedef enum GeaiShadingMode3D {
    GEAI_SHADING_PBR           = 0,
    GEAI_SHADING_TOON          = 1,
    GEAI_SHADING_UNLIT         = 2,
    GEAI_SHADING_FOLIAGE       = 3, /* Wind-swaying vegetation with subsurface translucency (ABI v5.6) */
    GEAI_SHADING_TERRAIN_SPLAT = 4  /* Height/slope triplanar rock/grass/snow splatting (ABI v5.6) */
} GeaiShadingMode3D;

/* Extended 3D PBR Material instance with UV transform & shading mode (ABI v5.1) */
typedef struct GeaiMesh3DMaterialExt {
    GeaiMesh3DPbrV2Instance base;
    float uv_scale_x;
    float uv_scale_y;
    float uv_offset_x;
    float uv_offset_y;
    uint32_t shading_mode;
    float outline_width;
} GeaiMesh3DMaterialExt;

/* Screen-space text alignment (ABI v5.1) */
typedef enum GeaiTextAlign {
    GEAI_TEXT_ALIGN_LEFT   = 0,
    GEAI_TEXT_ALIGN_CENTER = 1,
    GEAI_TEXT_ALIGN_RIGHT  = 2
} GeaiTextAlign;

/* Styled screen-space text primitive with alignment, outline & drop shadow (ABI v5.1) */
typedef struct GeaiTextStyle {
    float x, y, scale, r, g, b, a;
    uint32_t align;
    float outline_thickness, outline_r, outline_g, outline_b, outline_a;
    float shadow_dx, shadow_dy, shadow_r, shadow_g, shadow_b, shadow_a;
} GeaiTextStyle;

/* Standalone 3D Directional Light (sun) independent of skybox (ABI v5.2) */
typedef struct GeaiDirectionalLight3D {
    float dir_x, dir_y, dir_z;
    float r, g, b;
    float intensity;
    float ambient;
} GeaiDirectionalLight3D;

/* Extended 3D billboard with roll rotation, sprite-sheet UV rect & depth soft-fade (ABI v5.2) */
typedef struct GeaiBillboard3DEx {
    float x, y, z;
    float size;
    float r, g, b, a;
    float emissive;
    uint32_t texture_id;
    uint32_t blend_mode; /* 0 = alpha, 1 = additive */
    float rotation;      /* Radians around view axis */
    float u0, v0, u1, v1;
    float soft_fade;     /* 0 = hard, >0 = depth fade distance */
} GeaiBillboard3DEx;

/* Oriented 3D decal supporting walls, slopes & arbitrary surface normals (ABI v5.2) */
typedef struct GeaiDecal3DEx {
    float x, y, z;
    float nx, ny, nz;    /* Surface normal (0,0,0 defaults to 0,1,0) */
    float width, depth;
    float rotation;      /* Radians around surface normal */
    float r, g, b, a;
    uint32_t texture_id;
} GeaiDecal3DEx;

/* 3D ribbon / motion trail control point (ABI v5.2) */
typedef struct GeaiTrailPoint3D {
    float x, y, z;
    float width;
    float r, g, b, a;
} GeaiTrailPoint3D;

/* GPU-instanced 3D mesh element (ABI v5.2) */
typedef struct GeaiMesh3DInstanceData {
    float model_mat4[16];
    float r, g, b, a;
} GeaiMesh3DInstanceData;

/* 3D Physics joint / constraint descriptor (ABI v5.2) */
typedef enum GeaiPhysicsJointKind {
    GEAI_JOINT_DISTANCE = 0,
    GEAI_JOINT_SPRING   = 1
} GeaiPhysicsJointKind;

typedef struct GeaiPhysicsJoint3D {
    uint32_t body_a;
    uint32_t body_b;
    float anchor_a_x, anchor_a_y, anchor_a_z; /* Local-space offset on body_a */
    float anchor_b_x, anchor_b_y, anchor_b_z; /* Local-space offset on body_b */
    float rest_length;
    float stiffness; /* Spring stiffness (or compliance for distance) */
    float damping;
    uint32_t kind;   /* GeaiPhysicsJointKind */
} GeaiPhysicsJoint3D;

/* 3D Swept Sphere-Cast hit result (ABI v5.2) */
typedef struct GeaiSphereCastHit3D {
    uint32_t hit;
    uint32_t body_id;
    float distance;
    float hx, hy, hz;
    float nx, ny, nz;
} GeaiSphereCastHit3D;

/* Screen-space rounded UI rectangle with optional border (ABI v5.2) */
typedef struct GeaiUiRoundedRect {
    float x, y, w, h;
    float radius;
    float r, g, b, a;
    float border_thickness;
    float br, bg, bb, ba;
} GeaiUiRoundedRect;

/* Procedural 3D heightmap terrain config (ABI v5.3) */
typedef struct GeaiTerrainConfig3D {
    uint32_t grid_x;
    uint32_t grid_z;
    float cell_size;
    float max_height;
    float noise_scale;
    uint32_t octaves;
    uint32_t seed;
    uint32_t island_falloff;
} GeaiTerrainConfig3D;

/* Two-bone 3D Inverse Kinematics solver result (ABI v5.3) */
typedef struct GeaiTwoBoneIkResult3D {
    float mid_x, mid_y, mid_z;
    float end_x, end_y, end_z;
    float root_qx, root_qy, root_qz, root_qw;
    float mid_qx, mid_qy, mid_qz, mid_qw;
    uint32_t reachable;
} GeaiTwoBoneIkResult3D;

/* Procedural 3D material impact foley SFX kinds (ABI v5.3) */
typedef enum GeaiMaterialSfxKind {
    GEAI_MAT_SFX_WOOD   = 0,
    GEAI_MAT_SFX_GLASS  = 1,
    GEAI_MAT_SFX_METAL  = 2,
    GEAI_MAT_SFX_STONE  = 3,
    GEAI_MAT_SFX_BOUNCE = 4,
    GEAI_MAT_SFX_SPLASH = 5
} GeaiMaterialSfxKind;

/* Cinematic post-process tonemapping operators (ABI v5.4) */
typedef enum GeaiTonemapMode {
    GEAI_TONEMAP_ACES    = 0,
    GEAI_TONEMAP_AGX     = 1,
    GEAI_TONEMAP_NEUTRAL = 2
} GeaiTonemapMode;

/* Extended post-processing v3: AgX tonemapping, Depth-of-Field & Sun Shafts (ABI v5.4) */
typedef struct GeaiPostProcessV3 {
    uint32_t tonemap_mode;      /* GeaiTonemapMode: 0=ACES, 1=AgX, 2=Neutral */
    float sharpen_strength;     /* 0.0..1.0 CAS */
    float dof_focus_dist;       /* World-space focus distance (<= 0 disables DoF) */
    float dof_aperture;         /* 0.0..1.0 bokeh blur strength */
    float god_rays_intensity;   /* 0.0..1.0 radial volumetric sun shafts */
} GeaiPostProcessV3;

/* Extended 3D Physics joint kinds (ABI v5.4: adds Fixed, Hinge, Slider) */
typedef enum GeaiPhysicsJointKindEx {
    GEAI_JOINT_EX_DISTANCE = 0,
    GEAI_JOINT_EX_SPRING   = 1,
    GEAI_JOINT_EX_FIXED    = 2,
    GEAI_JOINT_EX_HINGE    = 3,
    GEAI_JOINT_EX_SLIDER   = 4
} GeaiPhysicsJointKindEx;

/* Extended 3D Physics joint descriptor with axis, limits & motor (ABI v5.4) */
typedef struct GeaiPhysicsJoint3DEx {
    uint32_t body_a;
    uint32_t body_b;
    float anchor_a_x, anchor_a_y, anchor_a_z;
    float anchor_b_x, anchor_b_y, anchor_b_z;
    float axis_x, axis_y, axis_z; /* Hinge rotation axis or Slider translation axis */
    float min_limit;              /* Radians (Hinge) or meters (Slider); min > max = free */
    float max_limit;
    float motor_speed;            /* Target rad/s (Hinge) or m/s (Slider) */
    float max_motor_force;
    float rest_length;            /* Used by Distance / Spring */
    float stiffness;
    float damping;
    uint32_t kind;                /* GeaiPhysicsJointKindEx */
} GeaiPhysicsJoint3DEx;

/* Persistent 3D particle emitter descriptor (ABI v5.4) */
typedef struct GeaiParticleEmitter3DDesc {
    float x, y, z;
    float dir_x, dir_y, dir_z;
    float spread_rad;
    float speed_min, speed_max;
    float life_min, life_max;
    float size_start, size_end;
    float gravity_y;
    float start_r, start_g, start_b, start_a;
    float end_r, end_g, end_b, end_a;
    float emit_rate;      /* Particles per second (0 = burst-only) */
    uint32_t texture_id;
    uint32_t blend_mode;  /* GeaiBlendMode: 0=alpha, 1=additive */
    uint32_t mesh_id;     /* 0xFFFFFFFFu = billboard particle; otherwise 3D spinning mesh debris */
} GeaiParticleEmitter3DDesc;

/* Post-processing v4: PostProcessV3 + SSR, Spotlight Shadows & Custom Toon Ink Color (ABI v5.5) */
typedef struct GeaiPostProcessV4 {
    GeaiPostProcessV3 base;
    float ssr_intensity;          /* [0..1] Screen-Space Reflections blend (0 = disabled). */
    float ssr_max_distance;       /* Screen-space march distance in view units (default 18.0f). */
    float ssr_thickness;          /* Depth-hit thickness threshold (default 0.08f). */
    float ssr_roughness_fade;     /* Grazing/roughness fade factor [0..1] (default 0.65f). */
    float toon_outline_r;         /* Inverted-hull toon outline ink color R (default 0.03f). */
    float toon_outline_g;         /* Inverted-hull toon outline ink color G (default 0.025f). */
    float toon_outline_b;         /* Inverted-hull toon outline ink color B (default 0.035f). */
    uint32_t spot_shadow_enabled; /* 1 = primary spotlight casts real-time 1024x1024 shadow map. */
} GeaiPostProcessV4;

/* 4-Wheel Raycast Vehicle Configuration (ABI v5.5) */
typedef struct GeaiVehicleConfig3D {
    float mass;
    float wheelbase;
    float track_width;
    float max_engine_force;
    float brake_force;
    float max_steer_rad;
    float drag_coeff;
    float downforce_coeff;
    float lateral_grip;
    float drift_grip;
    float suspension_rest;
    float suspension_stiffness;
    float suspension_damping;
    float redline_rpm;
    float nitro_force;
    float nitro_capacity;
} GeaiVehicleConfig3D;

/* 4-Wheel Vehicle Per-Tick Input (ABI v5.5) */
typedef struct GeaiVehicleInput3D {
    float throttle;     /* [-1..1] */
    float steer;        /* [-1..1] (-1 = left, +1 = right) */
    float brake;        /* [0..1] */
    uint32_t handbrake; /* 0 or 1 */
    uint32_t nitro;     /* 0 or 1 */
} GeaiVehicleInput3D;

/* 4-Wheel Vehicle Readback State (ABI v5.5) */
typedef struct GeaiVehicleState3D {
    float x, y, z;
    float vx, vy, vz;
    float yaw, pitch, roll;
    float speed_mps;
    float rpm;
    int32_t gear;
    float slip_angle_rad;
    float nitro_remaining;
    float wheel_compression[4]; /* FL, FR, RL, RR normalized [0..1] */
    uint32_t wheels_grounded;
} GeaiVehicleState3D;

/* Cinemachine-Style 3D Camera Rig Configuration (ABI v5.5) */
typedef struct GeaiCameraRig3DConfig {
    float follow_stiffness;
    float follow_damping;
    float orbit_stiffness;
    float orbit_damping;
    float min_pitch;
    float max_pitch;
    float min_distance;
    float max_distance;
    float trauma_decay;
    float max_shake_pos;
    float max_shake_roll_rad;
    float base_fov_deg;
} GeaiCameraRig3DConfig;

/* Cinemachine-Style 3D Camera Rig State (ABI v5.5) */
typedef struct GeaiCameraRig3DState {
    float pos_x, pos_y, pos_z;
    float look_x, look_y, look_z;
    float roll_rad;
    float fov_deg;
    float trauma;
} GeaiCameraRig3DState;

/* Time-of-Day & Weather Presets (ABI v5.5) */
typedef enum GeaiWeatherType3D {
    GEAI_WEATHER_CLEAR     = 0,
    GEAI_WEATHER_OVERCAST  = 1,
    GEAI_WEATHER_RAIN      = 2,
    GEAI_WEATHER_STORM     = 3,
    GEAI_WEATHER_SNOW      = 4,
    GEAI_WEATHER_FOG       = 5,
    GEAI_WEATHER_SANDSTORM = 6
} GeaiWeatherType3D;

typedef struct GeaiTimeOfDay3D {
    float hour_of_day;       /* [0..24) */
    uint32_t weather_type;   /* GeaiWeatherType3D */
    float wind_angle_rad;    /* Base wind direction in radians */
    uint32_t apply_to_scene; /* 1 = auto-sync Skybox3D, DirectionalLight3D, and Fog3D */
} GeaiTimeOfDay3D;

typedef struct GeaiAtmosphereOut3D {
    float sun_dir_x, sun_dir_y, sun_dir_z;
    float sun_r, sun_g, sun_b, sun_intensity;
    float ambient_intensity;
    float wind_x, wind_y, wind_z;
    float precipitation;
    float lightning_flash;
} GeaiAtmosphereOut3D;

/* Mesh LOD Group Descriptor with Distance Thresholds & Hysteresis (ABI v5.6) */
typedef struct GeaiMeshLodGroup3D {
    uint32_t lod_mesh_ids[4]; /* Mesh IDs for LOD 0 (highest) .. LOD 3 (lowest) */
    float lod_distances[4];   /* Max camera distance for each LOD level */
    uint32_t lod_count;       /* Number of valid LODs in [1..4] */
    float hysteresis;         /* Distance hysteresis band in meters (default 1.5f) */
} GeaiMeshLodGroup3D;

/* Received UDP Packet Metadata (ABI v5.6) */
typedef struct GeaiNetPacketOut {
    uint32_t sender_ipv4;     /* Host byte order IPv4 (0x7F000001 = 127.0.0.1) */
    uint16_t sender_port;
    uint8_t msg_type;
    uint8_t reserved;
    uint32_t seq;
    uint32_t payload_bytes;
} GeaiNetPacketOut;

typedef struct GeaiHostContext {
    uint32_t api_version;
    uint32_t struct_size;
    uint32_t abi_minor;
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
    /* v4 callbacks (all nullable; modules must null-check before invoking). */
    int (*publish_event)(void* user, const GeaiEvent* ev);
    uint32_t (*poll_events)(void* user, const GeaiEvent** out_events);
    void (*set_camera_3d)(void* user, const GeaiCamera3D* cam);
    void (*emit_mesh_3d)(void* user, const GeaiMesh3DInstance* mesh);
    void (*emit_light_3d)(void* user, const GeaiPointLight3D* light);
    void (*emit_sfx_spatial)(void* user, GeaiSfxId sfx, float world_x, float world_y, float volume, float pitch);
    void (*set_music_state)(void* user, uint32_t track_id, float intensity);
    void* event_user; /* Opaque pointer passed to publish_event / poll_events */
    /* Screen-space post-tonemap UI rectangle in virtual [0..640] x [0..360] coordinates. */
    void (*emit_ui_rect)(void* user, float x, float y, float w, float h, float r, float g, float b, float a);
    /* v4.1 rich asset, shadow, post-FX & user-style extensions (append-only, all nullable). */
    uint32_t (*create_texture_rgba8)(void* user, uint32_t w, uint32_t h, const uint8_t* rgba, uint32_t pixel_art);
    uint32_t (*load_texture_png)(void* user, const char* path_utf8, uint32_t pixel_art);
    uint32_t (*load_mesh_obj)(void* user, const char* path_utf8, float r, float g, float b);
    void (*emit_occluder_2d)(void* user, float min_x, float min_y, float max_x, float max_y);
    void (*set_post_process)(void* user, const GeaiPostProcess* pp);
    void (*set_fog_3d)(void* user, const GeaiFog3D* fog);
    const GeaiArtStyle* art_style; /* User-selected style.json profile (nullable) */
    float mouse_wheel;             /* Mouse wheel delta for zoom/cycling */
    /* v4.2 3D PBR, Shadows, Skybox, Instancing, Billboards, GLB, Procedural Mesh & WAV (append-only, all nullable). */
    void (*set_skybox_3d)(void* user, const GeaiSkybox3D* sky);
    void (*emit_mesh_3d_pbr)(void* user, const GeaiMesh3DPbrInstance* mesh);
    void (*emit_billboard_3d)(void* user, const GeaiBillboard3D* bb);
    uint32_t (*create_mesh_3d)(void* user,
                               const float* pos_xyz,
                               const float* norm_xyz,
                               const float* uv_xy,
                               const float* col_rgba,
                               uint32_t vert_count,
                               const uint32_t* indices,
                               uint32_t index_count);
    uint32_t (*load_mesh_glb)(void* user, const char* path_utf8);
    uint32_t (*load_wav_clip)(void* user, const char* path_utf8);
    void (*play_wav_clip)(void* user, uint32_t clip_id, float volume, float pan);
    /* v4.3 AAA Runtime Wiring: GPU Skinning, SSAO/Grading, Shadows, 3D Debug, VFS .gpak, 3D Audio/Reverb (append-only, all nullable). */
    void (*set_post_process_v2)(void* user, const GeaiPostProcessV2* pp);
    void (*set_shadow_config_3d)(void* user, const GeaiShadowConfig3D* scfg);
    uint32_t (*create_skinned_mesh_3d)(void* user,
                                       const float* pos_xyz,
                                       const float* norm_xyz,
                                       const float* uv_xy,
                                       const float* col_rgba,
                                       const uint32_t* bone_idx4,
                                       const float* bone_weight4,
                                       uint32_t vert_count,
                                       const uint32_t* indices,
                                       uint32_t index_count);
    void (*emit_mesh_3d_skinned)(void* user, const GeaiSkinnedMesh3DInstance* inst);
    void (*emit_debug_box_3d)(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z, float r, float g, float b);
    void (*destroy_texture)(void* user, uint32_t texture_id);
    int (*mount_pak)(void* user, const char* pak_path_utf8);
    void (*set_audio_listener_3d)(void* user, const GeaiAudioListener3D* listener);
    void (*play_wav_clip_ex)(void* user, uint32_t clip_id, float volume, float pan, float pitch, uint32_t loop);
    void (*play_wav_clip_3d)(void* user, uint32_t clip_id, float x, float y, float z, float min_dist, float max_dist, float volume, uint32_t loop);
    void (*set_audio_reverb)(void* user, float room_size, float damping, float wet_mix);
    void (*emit_decal_3d)(void* user, const GeaiDecal3D* decal);
    void (*emit_water_3d)(void* user, const GeaiWaterPlane3D* water);
    /* v4.4 Full glTF 2.0 Scene Loader & Runtime Keyframe Animation Sampler (append-only, all nullable). */
    uint32_t (*load_glb_scene)(void* user, const char* path_utf8, GeaiGlbSceneInfo* out_info);
    uint32_t (*sample_glb_animation)(void* user,
                                     uint32_t scene_id,
                                     uint32_t anim_index,
                                     float time_sec,
                                     uint32_t loop,
                                     float* out_bone_matrices_16,
                                     uint32_t max_bones);
    /* v4.5 Full Input, Window Control, Audio Voice/Bus & Sandboxed Save-Load (append-only, all nullable). */
    const GeaiInputState* input_state;
    const GeaiWindowInfo* window_info;
    void (*set_cursor_locked)(void* user, uint32_t locked);
    void (*set_window_title)(void* user, const char* title_utf8);
    void (*set_fullscreen)(void* user, uint32_t fullscreen);
    void (*set_vsync)(void* user, uint32_t vsync);
    void (*request_quit)(void* user);
    uint32_t (*play_wav_voice)(void* user, uint32_t clip_id, float volume, float pan, float pitch, uint32_t loop, uint32_t bus_id);
    void (*stop_wav_voice)(void* user, uint32_t voice_id);
    void (*update_wav_voice_3d)(void* user, uint32_t voice_id, float x, float y, float z, float min_dist, float max_dist, float volume);
    void (*set_audio_bus_volume)(void* user, uint32_t bus_id, float volume);
    int (*save_write)(void* user, const char* slot_name, const void* data, size_t size);
    int (*save_read)(void* user, const char* slot_name, void* out_buf, size_t capacity, size_t* out_size);
    /* v4.6 Live semantic entity telemetry (append-only, nullable). */
    void (*report_entity_meta)(void* user, const GeaiEntityMeta* meta);
    /* v4.6 Live 3D Physics/Raycast, Immediate UI Widgets, InputMap Runtime & Gizmo/PBRv2 (append-only, all nullable). */
    void (*physics_3d_clear)(void* user);
    uint32_t (*physics_3d_add_box)(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z, uint32_t layer_mask);
    int (*physics_3d_raycast)(void* user, float ox, float oy, float oz, float dx, float dy, float dz, float max_dist, uint32_t layer_mask, GeaiRaycastHit3D* out_hit);
    int (*physics_3d_sphere_overlap)(void* user, float cx, float cy, float cz, float radius, uint32_t layer_mask, uint32_t* out_body_id);
    int (*ui_button)(void* user, uint32_t id, float x, float y, float w, float h, const char* label, float r, float g, float b);
    int (*ui_slider)(void* user, uint32_t id, float x, float y, float w, float h, const char* label, float* value_inout, float min_val, float max_val);
    void (*emit_line_3d)(void* user, float ax, float ay, float az, float bx, float by, float bz, float r, float g, float b);
    void (*emit_sphere_wire_3d)(void* user, float cx, float cy, float cz, float radius, float r, float g, float b);
    void (*emit_line_2d)(void* user, float x0, float y0, float x1, float y1, float r, float g, float b);
    void (*emit_mesh_3d_pbr_v2)(void* user, const GeaiMesh3DPbrV2Instance* mesh);
    int (*load_input_map)(void* user, const char* json_path_utf8);
    int (*is_action_down)(void* user, const char* action_name);
    /* v4.7 Dynamic 3D Physics Body Management & Stepping (append-only, all nullable). */
    uint32_t (*physics_3d_add_dynamic_box)(void* user, float cx, float cy, float cz, float hx, float hy, float hz, float mass, uint32_t layer_mask);
    void (*physics_3d_step)(void* user, float dt, float gravity_y);
    int (*physics_3d_get_body_pos)(void* user, uint32_t body_id, float* out_x, float* out_y, float* out_z);
    int (*physics_3d_set_body_vel)(void* user, uint32_t body_id, float vx, float vy, float vz);
    /* v4.8 Skinned 3D PBR v2 Mesh Emission (append-only, nullable). */
    void (*emit_mesh_3d_skinned_pbr_v2)(void* user, const GeaiSkinnedMesh3DPbrV2Instance* inst);
    /* Dynamic 3D Physics Extensions, 3D Picking & 3D NavMesh (ABI v4.9) */
    uint32_t (*physics_3d_add_sphere)(void* user,
                                      float cx, float cy, float cz,
                                      float radius, float mass,
                                      uint32_t layer_mask);
    int (*physics_3d_remove_body)(void* user, uint32_t body_id);
    int (*camera_screen_to_ray_3d)(void* user,
                                   float screen_x, float screen_y,
                                   float* out_ox, float* out_oy, float* out_oz,
                                   float* out_dx, float* out_dy, float* out_dz);
    void (*nav_3d_clear)(void* user);
    uint32_t (*nav_3d_add_poly)(void* user, const float* xyz_verts, uint32_t vert_count);
    uint32_t (*nav_3d_find_path)(void* user,
                                 float sx, float sy, float sz,
                                 float gx, float gy, float gz,
                                 float* out_xyz_points, uint32_t max_points);
    /* v4.10 Error Diagnostics (append-only, nullable). */
    const char* (*get_last_error)(void* user);
    /* v4.11 3D Spot Lights, Capsule Physics, Character Controller & Animation Crossfade (append-only, all nullable). */
    void (*emit_spot_light_3d)(void* user, const GeaiSpotLight3D* spot);
    uint32_t (*physics_3d_add_capsule)(void* user,
                                       float cx, float cy, float cz,
                                       float radius, float half_height, float mass,
                                       uint32_t layer_mask);
    int (*character_3d_move_and_slide)(void* user,
                                       float x, float y, float z,
                                       float vx, float vy, float vz,
                                       float radius, float half_height,
                                       float dt, float gravity_y, float step_height,
                                       uint32_t layer_mask,
                                       GeaiCharMoveResult3D* out_res);
    uint32_t (*blend_glb_animations)(void* user,
                                     uint32_t scene_id,
                                     uint32_t anim_a, float time_a,
                                     uint32_t anim_b, float time_b,
                                     float blend_alpha,
                                     uint32_t loop,
                                     float* out_bone_matrices_16,
                                     uint32_t max_bones);
    /* v5.1 Rigid-Body Rotation/Torque/Sleep/Contacts, World-to-Screen, PBR v3, Styled Text & UI Image (append-only, all nullable). */
    int (*physics_3d_get_body_rot)(void* user, uint32_t body_id, float* out_qx, float* out_qy, float* out_qz, float* out_qw);
    int (*physics_3d_set_body_rot)(void* user, uint32_t body_id, float qx, float qy, float qz, float qw);
    int (*physics_3d_get_body_ang_vel)(void* user, uint32_t body_id, float* out_wx, float* out_wy, float* out_wz);
    int (*physics_3d_set_body_ang_vel)(void* user, uint32_t body_id, float wx, float wy, float wz);
    int (*physics_3d_apply_impulse_at_point)(void* user, uint32_t body_id, float ix, float iy, float iz, float px, float py, float pz);
    int (*physics_3d_set_body_sleeping)(void* user, uint32_t body_id, uint32_t sleeping);
    int (*physics_3d_is_body_sleeping)(void* user, uint32_t body_id);
    uint32_t (*physics_3d_poll_contacts)(void* user, GeaiPhysicsContact3D* out_contacts, uint32_t max_contacts);
    int (*world_to_screen_3d)(void* user, float wx, float wy, float wz, float* out_sx, float* out_sy, float* out_ndc_z);
    void (*emit_mesh_3d_pbr_v3)(void* user, const GeaiMesh3DMaterialExt* mesh);
    void (*measure_text)(void* user, const char* text_utf8, float scale, float* out_width, float* out_height);
    void (*emit_text_ex)(void* user, const GeaiTextStyle* style, const char* text_utf8);
    void (*emit_ui_image)(void* user, float x, float y, float w, float h, uint32_t texture_id, float u0, float v0, float u1, float v1, float r, float g, float b, float a);
    /* v5.2 3D Dynamic Meshes, Instancing, DirLight, Oriented Decals, BillboardEx, Trails, Physics Joints/Filters/SphereCast, Frustum/SpringArm, Rounded UI & 3D Doppler Audio (append-only, all nullable). */
    int (*update_mesh_3d)(void* user, uint32_t mesh_id, const float* pos_xyz, const float* norm_xyz, const float* uv_xy, const float* color_rgba, uint32_t vertex_count, const uint32_t* indices, uint32_t index_count);
    void (*emit_mesh_3d_instanced)(void* user, uint32_t mesh_id, const GeaiMesh3DInstanceData* instances, uint32_t count, uint32_t texture_id, uint32_t cast_shadow);
    void (*set_directional_light_3d)(void* user, const GeaiDirectionalLight3D* light);
    void (*emit_billboard_3d_ex)(void* user, const GeaiBillboard3DEx* bb);
    void (*emit_decal_3d_ex)(void* user, const GeaiDecal3DEx* decal);
    void (*emit_trail_3d)(void* user, const GeaiTrailPoint3D* points, uint32_t point_count, uint32_t texture_id, uint32_t blend_mode);
    int (*physics_3d_set_body_material)(void* user, uint32_t body_id, float friction, float restitution);
    int (*physics_3d_set_body_filter)(void* user, uint32_t body_id, uint32_t layer_mask, uint32_t collide_mask, uint32_t is_trigger);
    uint32_t (*physics_3d_add_joint)(void* user, const GeaiPhysicsJoint3D* joint);
    int (*physics_3d_remove_joint)(void* user, uint32_t joint_id);
    uint32_t (*physics_3d_raycast_all)(void* user, float ox, float oy, float oz, float dx, float dy, float dz, float max_dist, uint32_t layer_mask, GeaiRaycastHit3D* out_hits, uint32_t max_hits);
    int (*physics_3d_sphere_cast)(void* user, float ox, float oy, float oz, float dx, float dy, float dz, float radius, float max_dist, uint32_t layer_mask, GeaiSphereCastHit3D* out_hit);
    int (*camera_is_aabb_visible_3d)(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z);
    int (*camera_spring_arm_3d)(void* user, float pivot_x, float pivot_y, float pivot_z, float desired_x, float desired_y, float desired_z, float probe_radius, uint32_t layer_mask, float* out_x, float* out_y, float* out_z);
    void (*emit_ui_rounded_rect)(void* user, const GeaiUiRoundedRect* rect);
    void (*emit_ui_circle)(void* user, float cx, float cy, float radius, float r, float g, float b, float a, float fill_fraction);
    int (*update_wav_voice_3d_ex)(void* user, uint32_t voice_id, float x, float y, float z, float vx, float vy, float vz, float occlusion);
    void (*set_post_process_sharpen)(void* user, float sharpen_strength);
    /* v5.3 Multi-Viewport 3D, Procedural Terrain, 3D Splines, Two-Bone IK, Physics Forces/Pos/Vel, Material Foley SFX & 3D Reverb Zones (append-only, all nullable). */
    void (*set_viewport_3d)(void* user, uint32_t x, uint32_t y, uint32_t w, uint32_t h);
    uint32_t (*create_terrain_3d)(void* user, const GeaiTerrainConfig3D* cfg, uint32_t* out_mesh_id);
    int (*terrain_3d_sample_height)(void* user, uint32_t terrain_id, float world_x, float world_z, float* out_y, float* out_nx, float* out_ny, float* out_nz);
    uint32_t (*spline_3d_create)(void* user, const float* xyz_points, uint32_t point_count, uint32_t closed);
    int (*spline_3d_sample)(void* user, uint32_t spline_id, float t, float* out_px, float* out_py, float* out_pz, float* out_tx, float* out_ty, float* out_tz);
    int (*spline_3d_destroy)(void* user, uint32_t spline_id);
    int (*ik_solve_two_bone_3d)(void* user, float root_x, float root_y, float root_z, float mid_x, float mid_y, float mid_z, float end_x, float end_y, float end_z, float target_x, float target_y, float target_z, float pole_x, float pole_y, float pole_z, GeaiTwoBoneIkResult3D* out_result);
    int (*physics_3d_get_body_vel)(void* user, uint32_t body_id, float* out_vx, float* out_vy, float* out_vz);
    int (*physics_3d_set_body_pos)(void* user, uint32_t body_id, float x, float y, float z);
    int (*physics_3d_add_force)(void* user, uint32_t body_id, float fx, float fy, float fz);
    int (*physics_3d_add_torque)(void* user, uint32_t body_id, float tx, float ty, float tz);
    void (*emit_sfx_material_3d)(void* user, uint32_t material_kind, float x, float y, float z, float intensity, float pitch);
    uint32_t (*audio_3d_add_reverb_zone)(void* user, float cx, float cy, float cz, float radius, float room_size, float damping, float wet_mix);
    void (*audio_3d_clear_reverb_zones)(void* user);
    /* v5.4 PostProcessV3 (AgX/DoF/GodRays), Physics Terrain/CCD/Kinematic/JointEx/DebugDraw & Persistent 3D Particle Emitters (append-only, all nullable). */
    void (*set_post_process_v3)(void* user, const GeaiPostProcessV3* cfg);
    int (*physics_3d_set_terrain)(void* user, uint32_t terrain_id);
    int (*physics_3d_set_body_flags)(void* user, uint32_t body_id, uint32_t is_kinematic, uint32_t enable_ccd, float gravity_scale);
    uint32_t (*physics_3d_add_joint_ex)(void* user, const GeaiPhysicsJoint3DEx* joint);
    void (*physics_3d_debug_draw)(void* user, uint32_t enabled);
    uint32_t (*particle_3d_create_emitter)(void* user, const GeaiParticleEmitter3DDesc* desc);
    int (*particle_3d_update_emitter)(void* user, uint32_t emitter_id, float x, float y, float z, float dir_x, float dir_y, float dir_z, float emit_rate);
    int (*particle_3d_burst)(void* user, uint32_t emitter_id, uint32_t count);
    void (*particle_3d_step)(void* user, float dt);
    int (*particle_3d_destroy_emitter)(void* user, uint32_t emitter_id);
    /* v5.5 PostProcessV4 (SSR/SpotShadow/ToonInk), 4-Wheel Vehicle3D, Cinemachine CameraRig3D, FABRIK IK, TimeOfDay3D & Audio Bus Low-Pass DSP (append-only, all nullable). */
    void (*set_post_process_v4)(void* user, const GeaiPostProcessV4* cfg);
    uint32_t (*vehicle_3d_create)(void* user, const GeaiVehicleConfig3D* cfg, float start_x, float start_y, float start_z, float start_yaw);
    int (*vehicle_3d_step)(void* user, uint32_t vehicle_id, const GeaiVehicleInput3D* input, float dt, uint32_t terrain_id, GeaiVehicleState3D* out_state);
    int (*vehicle_3d_get_state)(void* user, uint32_t vehicle_id, GeaiVehicleState3D* out_state);
    int (*vehicle_3d_destroy)(void* user, uint32_t vehicle_id);
    uint32_t (*camera_rig_3d_create)(void* user, const GeaiCameraRig3DConfig* cfg);
    int (*camera_rig_3d_update)(void* user, uint32_t rig_id, float target_x, float target_y, float target_z, float desired_yaw, float desired_pitch, float desired_dist, float dt, uint32_t apply_to_camera, GeaiCameraRig3DState* out_state);
    int (*camera_rig_3d_add_trauma)(void* user, uint32_t rig_id, float trauma, float fov_kick_deg);
    int (*camera_rig_3d_destroy)(void* user, uint32_t rig_id);
    int (*ik_solve_fabrik_3d)(void* user, float* io_xyz_joints, uint32_t joint_count, float target_x, float target_y, float target_z, uint32_t max_iters, float tolerance);
    int (*set_time_of_day_3d)(void* user, const GeaiTimeOfDay3D* tod, GeaiAtmosphereOut3D* out_atmo);
    void (*audio_set_bus_lowpass)(void* user, uint32_t bus_id, float cutoff_hz, float resonance_q);
    /* v5.6 Mesh LOD + Auto-Frustum Culling, Verlet Rope/Cloth Chains, Dynamic Atmosphere Step & Deterministic Rollback/UDP Netcode (append-only, all nullable). */
    uint32_t (*mesh_lod_group_create)(void* user, const GeaiMeshLodGroup3D* desc);
    int (*emit_mesh_3d_lod)(void* user, uint32_t lod_group_id, const GeaiMesh3DMaterialExt* mesh, float bounding_radius, uint32_t* out_selected_lod);
    int (*mesh_lod_group_destroy)(void* user, uint32_t lod_group_id);
    uint32_t (*verlet_chain_3d_create)(void* user, const float* xyz_nodes, uint32_t node_count, float gravity_y, float damping, uint32_t iterations);
    int (*verlet_chain_3d_set_pin)(void* user, uint32_t chain_id, uint32_t node_index, uint32_t pinned, float x, float y, float z);
    int (*verlet_chain_3d_step)(void* user, uint32_t chain_id, float dt, float* out_xyz_nodes, uint32_t max_nodes);
    int (*verlet_chain_3d_destroy)(void* user, uint32_t chain_id);
    int (*step_atmosphere_3d)(void* user, float dt, float day_length_sec, uint32_t target_weather, float weather_blend_sec, uint32_t apply_to_scene, GeaiAtmosphereOut3D* out_atmo);
    uint32_t (*net_udp_bind)(void* user, uint16_t port);
    int (*net_udp_send)(void* user, uint32_t socket_id, const char* ipv4, uint16_t port, uint8_t msg_type, uint32_t seq, const void* payload, uint32_t payload_bytes);
    int (*net_udp_recv)(void* user, uint32_t socket_id, GeaiNetPacketOut* out_packet, void* out_payload, uint32_t max_payload_bytes);
    int (*net_udp_close)(void* user, uint32_t socket_id);
    uint32_t (*net_rollback_create)(void* user, uint32_t player_count, uint32_t input_delay, uint32_t max_rollback_frames);
    int (*net_rollback_submit_input)(void* user, uint32_t session_id, uint32_t frame, uint32_t player_id, uint32_t buttons_mask, float axis_x, float axis_y, uint32_t is_remote);
    int (*net_rollback_step)(void* user, uint32_t session_id, uint32_t* out_frame, uint32_t* out_rollbacks, uint32_t* out_desyncs);
    int (*net_rollback_destroy)(void* user, uint32_t session_id);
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
