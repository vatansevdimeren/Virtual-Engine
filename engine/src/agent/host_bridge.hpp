#pragma once

// ============================================================================
// File Purpose & Data-Flow Overview: host_bridge.hpp
// ============================================================================
// Declares the shared `FrameCaptureBuffer` state and all ABI v5.3 host
// callback entry points (`cb_*`) that bridge hot-reloadable gameplay DLLs to
// the engine's concrete subsystems:
//   - Gameplay DLL  --[GeaiHostContext callbacks]--> FrameCaptureBuffer
//   - FrameCaptureBuffer --[render_captured_frame]--> Dx11Renderer (2D/3D/UI)
//   - FrameCaptureBuffer --[cb_physics_3d_*]--------> PhysicsWorld3D
//   - FrameCaptureBuffer --[mix_wav_clips_into_pcm]-> AudioOutput / Mixer
//
// `host_bridge.cpp` implements rendering/camera callbacks and frame flushing.
// `host_bridge_assets.cpp` owns meshes, textures, .gpak VFS, GLB, terrain, and splines.
// `host_bridge_physics.cpp` owns 3D rigid bodies, raycasts, character controller, NavMesh, and IK.
// `host_bridge_audio_io.cpp` owns audio, window control, saves, UI widgets, and input maps.
// ============================================================================

#include "geai/atmosphere.hpp"
#include "geai/audio.hpp"
#include "geai/audio_3d.hpp"
#include "geai/audio_dsp.hpp"
#include "geai/camera_i18n.hpp"
#include "geai/character_joints.hpp"
#include "geai/gltf.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/ik_solver.hpp"
#include "geai/input_map.hpp"
#include "geai/module_api.h"
#include "geai/navmesh_3d.hpp"
#include "geai/netcode.hpp"
#include "geai/pak_archive.hpp"
#include "geai/physics3d.hpp"
#include "geai/splines_triggers.hpp"
#include "geai/terrain.hpp"
#include "geai/types.hpp"
#include "geai/udp_transport.hpp"
#include "geai/vehicle.hpp"
#include "geai/wav_loader.hpp"
#include "geai/world_streaming.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace geai::agent {

// ============================================================================
// Built-in Procedural 3D Mesh Cache (cube, plane, sphere, cylinder)
// ============================================================================

struct LocalBounds3D {
    f32 cx = 0.0f;
    f32 cy = 0.0f;
    f32 cz = 0.0f;
    f32 radius = 2.5f;
};

struct HostBodyMeta {
    geai::physics3d::ShapeType shape = geai::physics3d::ShapeType::AABB;
    f32 radius = 0.0f;
    f32 half_height = 0.0f;
    u8 is_static = 0u;
};

struct BuiltinMesh3D {
    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
    LocalBounds3D bounds{};
};

struct CustomSkinnedMesh3D {
    std::vector<geai::gpu::SkinnedVertex3D> verts;
    std::vector<u32> indices;
    LocalBounds3D bounds{};
};

struct CapturedSkinnedDraw3D {
    u32 skinned_mesh_id = 0u;
    geai::gpu::Mat4 model = geai::gpu::Mat4::identity();
    std::vector<geai::gpu::Mat4> bones;
    geai::gpu::Material3D material{};
    u32 emissive_tex_id = 0u;
    u32 alpha_mode = 0u;
    f32 alpha_cutoff = 0.5f;
    u32 double_sided = 0u;
};

struct DebugBox3DDraw {
    geai::gpu::Vec3 min_p{};
    geai::gpu::Vec3 max_p{};
    f32 r = 0.0f, g = 1.0f, b = 0.0f;
};

struct Line3DDraw {
    geai::gpu::Vec3 a{};
    geai::gpu::Vec3 b{};
    f32 r = 1.0f, g = 1.0f, b_col = 1.0f;
};

struct SphereWire3DDraw {
    geai::gpu::Vec3 center{};
    f32 radius = 0.5f;
    f32 r = 1.0f, g = 1.0f, b_col = 1.0f;
};

struct Line2DDraw {
    f32 x0 = 0.0f, y0 = 0.0f;
    f32 x1 = 0.0f, y1 = 0.0f;
    f32 r = 1.0f, g = 1.0f, b_col = 1.0f;
};

struct BuiltinMeshCache {
    BuiltinMesh3D meshes[8];  // 0=cube, 1=plane, 2=sphere, 3=cylinder, 4=cone, 5=capsule, 6=torus, 7=wedge
    std::vector<geai::gpu::MeshVertex3D> tinted_scratch;
    bool initialized = false;

    void init();
};

struct InstancedMeshCmd3D {
    u32 mesh_id = 0u;
    std::vector<geai::gpu::MeshInstance3D> instances;
    u32 texture_id = 0u;
    bool cast_shadow = false;
};

struct TrailCmd3D {
    std::vector<geai::gpu::TrailPoint3D> points;
    u32 texture_id = 0u;
    geai::gpu::BlendMode blend = geai::gpu::BlendMode::Additive;
};

struct UiRoundedRectDraw {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 w = 0.0f;
    f32 h = 0.0f;
    f32 radius = 0.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    f32 border_thickness = 0.0f;
    f32 br = 1.0f;
    f32 bg = 1.0f;
    f32 bb = 1.0f;
    f32 ba = 0.0f;
};

struct UiCircleDraw {
    f32 cx = 0.0f;
    f32 cy = 0.0f;
    f32 radius = 0.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    f32 fill_fraction = 1.0f;
};

// ============================================================================
// Frame Capture Callbacks (ABI v4)
// ============================================================================

struct AnomalyRecord {
    u64 tick = 0u;
    std::string callback;
    std::string reason;
};

struct UiRectDraw {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 w = 0.0f;
    f32 h = 0.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    u32 texture_id = 0u;
    f32 u0 = 0.0f;
    f32 v0 = 0.0f;
    f32 u1 = 1.0f;
    f32 v1 = 1.0f;
};

struct Mesh3DDraw {
    GeaiMesh3DPbrV2Instance base{};
    f32 uv_scale_x = 1.0f;
    f32 uv_scale_y = 1.0f;
    f32 uv_offset_x = 0.0f;
    f32 uv_offset_y = 0.0f;
    u32 shading_mode = 0u;
    f32 outline_width = 0.0f;
};

struct DeferredTexture {
    u32 w = 0u;
    u32 h = 0u;
    std::vector<u8> rgba;
    std::vector<u8> encoded_image_bytes;
    std::string png_path;
    bool pixel_art = true;
    u32 gpu_id = 0u;
    bool attempted = false;
};

struct CapturedEntityMeta {
    u32 entity_id = 0u;
    std::string name;
    std::string tag;
    f32 x = 0.0f, y = 0.0f, z = 0.0f;
    f32 radius = 0.5f;
    f32 health = 0.0f;
    u32 flags = 0u;
};

struct SomMark {
    u32 mark = 0u;
    u32 entity_id = 0u;
    std::string name;
    std::string tag;
    f32 wx = 0.0f, wy = 0.0f, wz = 0.0f;
    f32 sx = 0.0f, sy = 0.0f, sw = 0.0f, sh = 0.0f;
    f32 health = 0.0f;
};

struct SplineSlot {
    bool active = false;
    geai::spline::Spline3D spline;
};

struct ReverbZone3D {
    f32 cx = 0.0f, cy = 0.0f, cz = 0.0f;
    f32 radius = 1.0f;
    f32 room_size = 0.5f;
    f32 damping = 0.5f;
    f32 wet_mix = 0.0f;
};

// Persistent 3D particle simulation state (ABI v5.4)
inline constexpr u32 kMaxParticleEmitters3D = 64u;
inline constexpr u32 kMaxLiveParticles3D = 2048u;

struct Particle3DItem {
    f32 px = 0.0f, py = 0.0f, pz = 0.0f;
    f32 vx = 0.0f, vy = 0.0f, vz = 0.0f;
    f32 rx = 0.0f, ry = 0.0f, rz = 0.0f;
    f32 avx = 0.0f, avy = 0.0f, avz = 0.0f;
    f32 age = 0.0f;
    f32 max_life = 1.0f;
    f32 size_start = 0.5f;
    f32 size_end = 0.1f;
    f32 gravity_y = 0.0f;
    f32 start_r = 1.0f, start_g = 1.0f, start_b = 1.0f, start_a = 1.0f;
    f32 end_r = 1.0f, end_g = 1.0f, end_b = 1.0f, end_a = 0.0f;
    u32 texture_id = 0u;
    u32 blend_mode = 0u;
    u32 mesh_id = 0xFFFFFFFFu;
};

struct ParticleEmitter3DSlot {
    bool active = false;
    GeaiParticleEmitter3DDesc desc{};
    f32 emit_accum = 0.0f;
    u32 rng_state = 0x9E3779B9u;
};

// Persistent 4-Wheel Vehicle3D, CameraRig3D, Atmosphere & Audio Bus DSP state (ABI v5.5)
inline constexpr u32 kMaxVehicles3D = 32u;
inline constexpr u32 kMaxCameraRigs3D = 16u;
inline constexpr u32 kMaxAudioBuses = 4u;

// Persistent ABI v5.6 Mesh LOD, Verlet Chain, UDP Socket & Rollback Netcode limits
inline constexpr u32 kMaxMeshLodGroups3D = 64u;
inline constexpr u32 kMaxVerletChains3D = 32u;
inline constexpr u32 kMaxUdpSockets = 16u;
inline constexpr u32 kMaxRollbackSessions = 8u;

struct HostWavVoice {
    u32 handle = 0u;
    u32 clip_id = 0u;
    u32 bus_id = 0u;
    f64 position = 0.0;
    f32 gain_left = 0.0f;
    f32 gain_right = 0.0f;
    f32 pitch = 1.0f;
    u64 age = 0u;
    bool loop = false;
    bool active = false;
};

struct MeshLodGroup3DSlot {
    bool active = false;
    u32 lod_mesh_ids[4]{0u, 0u, 0u, 0u};
    geai::world_stream::LodThresholds thresholds{};
    u32 prev_lod = 0u;
};

struct VerletChain3DSlot {
    bool active = false;
    geai::joints::VerletChainT<128u> chain{};
};

struct UdpSocketSlot {
    bool active = false;
    geai::net::udp::UdpSocket socket{};
};

struct RollbackSessionSlot {
    bool active = false;
    std::unique_ptr<geai::netcode::RollbackSession> session;
    u64 sim_hash = kFnv1aOffsetBasis64;
    u32 sim_ticks = 0u;
};

struct Vehicle3DSlot {
    bool active = false;
    geai::vehicle::VehicleBody body{};
};

struct CameraRig3DSlot {
    bool active = false;
    geai::cam::CameraRig3D rig{};
    f32 base_fov_deg = 60.0f;
    f32 fov_kick_deg = 0.0f;
};

struct FrameCaptureBuffer {
    std::vector<geai::gpu::Quad2D> quads;
    std::vector<geai::gpu::PointLight2D> lights;
    std::vector<geai::gpu::DebugBox2D> debug_boxes;
    std::vector<geai::gpu::Occluder2D> occluders;
    std::vector<geai::gpu::TextDraw> texts;
    std::vector<UiRectDraw> ui_rects;
    std::vector<UiRoundedRectDraw> ui_rounded_rects;
    std::vector<UiCircleDraw> ui_circles;
    std::vector<GeaiMesh3DInstance> meshes_3d;
    std::vector<GeaiMesh3DPbrInstance> meshes_3d_pbr;
    std::vector<InstancedMeshCmd3D> instanced_meshes_3d;
    std::vector<CapturedSkinnedDraw3D> skinned_meshes_3d;
    std::vector<DebugBox3DDraw> debug_boxes_3d;
    std::vector<geai::gpu::Billboard3D> billboards_3d;
    std::vector<geai::gpu::Decal3D> decals_3d;
    std::vector<TrailCmd3D> trails_3d;
    std::vector<geai::gpu::WaterPlane3D> waters_3d;
    std::vector<geai::gpu::PointLight3D> lights_3d;
    std::vector<geai::gpu::SpotLight3D> spot_lights_3d;
    std::vector<CapturedEntityMeta> entities_meta;
    std::vector<DeferredTexture> textures;             // 1-based handles returned to DLLs (0 = none/invalid)
    std::vector<u32> free_texture_slots;
    std::vector<u32> pending_destroy_gpu_textures;     // Flushed on the DX11 render thread in render_captured_frame
    std::unordered_map<std::string, u32> texture_path_cache;
    std::string last_error;
    // 100-based handles separate custom/procedural/loaded meshes from built-in primitives (0..7).
    std::vector<BuiltinMesh3D> custom_meshes;
    std::vector<CustomSkinnedMesh3D> skinned_meshes;   // 1-based handles returned to DLLs
    std::vector<geai::gltf::GltfScene> glb_scenes;     // 1-based handles returned by load_glb_scene
    std::vector<std::unique_ptr<geai::pak::PakReader>> mounted_paks;
    // Protects live audio voices, WAV clips, Mixer, and reverb state accessed concurrently
    // by gameplay callbacks and the WASAPI audio thread (`mix_wav_clips_into_pcm`).
    mutable std::mutex audio_mutex;
    std::atomic<f32> master_volume{1.0f};
    geai::audio::wav::SampleMixer wav_mixer;
    std::vector<geai::audio::wav::AudioClip> host_wav_clips;
    std::array<HostWavVoice, geai::audio::wav::SampleMixer::kMaxVoices> host_wav_voices{};
    std::array<f32, kMaxAudioBuses> host_bus_volumes{1.0f, 1.0f, 1.0f, 1.0f};
    u64 host_wav_next_age = 1u;
    u32 host_wav_next_handle = 1u;
    geai::audio3d::Listener3D audio_listener_3d{};
    geai::audio::dsp::SchroederReverb live_reverb{};
    bool live_reverb_enabled = false;
    geai::gpu::Camera2D camera{};
    geai::gpu::Camera3D camera_3d{};
    f32 target_aspect = 16.0f / 9.0f;
    bool has_camera_3d = false;
    bool has_viewport_3d = false;
    u32 vp3d_x = 0u, vp3d_y = 0u, vp3d_w = 0u, vp3d_h = 0u;
    std::vector<geai::terrain::TerrainGrid> terrains_3d;  // 1-based handles, cap 32
    std::vector<SplineSlot> splines_3d;                   // 1-based handles, cap 128
    std::vector<ReverbZone3D> reverb_zones_3d;            // 1-based handles, cap 32
    f32 ambient_intensity = 0.18f;
    f32 clear_r = 0.03f;
    f32 clear_g = 0.04f;
    f32 clear_b = 0.07f;
    bool has_post_process_override = false;
    geai::gpu::PostProcessConfig post_process_override{};
    bool has_post_v3_override = false;
    GeaiPostProcessV3 post_v3_override{};
    bool has_post_v4_override = false;
    GeaiPostProcessV4 post_v4_override{};
    std::vector<Vehicle3DSlot> vehicles_3d;            // 1-based handles, cap 32
    std::vector<CameraRig3DSlot> camera_rigs_3d;       // 1-based handles, cap 16
    geai::atmo::AtmosphereController atmosphere_3d{};
    geai::PCG32 atmosphere_rng{0xA7405EEDULL};
    geai::audio::dsp::BiquadFilter bus_lowpass[kMaxAudioBuses]{};
    bool bus_lowpass_enabled[kMaxAudioBuses]{};
    f32 env_time_sec = 0.0f;
    std::vector<MeshLodGroup3DSlot> mesh_lod_groups_3d;      // 1-based handles, cap 64
    std::vector<VerletChain3DSlot> verlet_chains_3d;         // 1-based handles, cap 32
    std::array<UdpSocketSlot, kMaxUdpSockets> udp_sockets{}; // 1-based handles, cap 16
    std::array<RollbackSessionSlot, kMaxRollbackSessions> rollback_sessions{}; // 1-based handles, cap 8

    FrameCaptureBuffer() = default;
    FrameCaptureBuffer(const FrameCaptureBuffer&) = delete;
    FrameCaptureBuffer& operator=(const FrameCaptureBuffer&) = delete;
    FrameCaptureBuffer(FrameCaptureBuffer&&) = delete;
    FrameCaptureBuffer& operator=(FrameCaptureBuffer&&) = delete;

    ~FrameCaptureBuffer() noexcept {
        for (auto& slot : udp_sockets) {
            if (slot.active) {
                slot.socket.close();
                slot.active = false;
            }
        }
    }
    bool has_sharpen_override = false;
    f32 sharpen_override = 0.22f;
    bool has_bloom_user_override = false;
    bool bloom_user_value = true;
    bool has_dir_light_3d_override = false;
    geai::gpu::DirectionalLight3D dir_light_3d_override{};
    bool has_shadow_config_override = false;
    geai::gpu::ShadowConfig3D shadow_config_override{};
    bool has_fog_3d_override = false;
    geai::gpu::Fog3D fog_3d_override{};
    bool has_skybox_3d_override = false;
    geai::gpu::Skybox3D skybox_3d_override{};
    GeaiArtStyle art_style{};
    bool has_art_style = false;
    u32 music_track_id = geai::audio::Mixer::kNoMusic;
    f32 music_intensity = 0.0f;
    u64 sfx_events = 0u;
    u64 anomalies = 0u;
    u64 current_tick = 0u;
    std::vector<AnomalyRecord> anomaly_log;
    u32 culled_3d_count = 0u;
    geai::audio::Mixer* mixer = nullptr;  // Non-null in --window or --export-wav mode
    // v4.5 Full Input, Window Control & Sandboxed Save-Load state
    GeaiInputState input_state{};
    GeaiWindowInfo window_info{};
    bool want_cursor_lock_change = false;
    bool req_cursor_locked = false;
    bool want_fullscreen_change = false;
    bool req_fullscreen = false;
    bool want_title_change = false;
    std::string req_window_title;
    bool req_vsync = true;
    bool req_quit = false;
    std::string save_dir = "saves";
    std::string asset_root;  // Empty defaults to current working directory
    // v4.6 Live 3D Physics/Raycast, Immediate UI Widgets, InputMap Runtime & Gizmo/PBRv2
    geai::memory::LinearArena physics_3d_arena;
    geai::physics3d::PhysicsWorld3D physics_3d;
    std::vector<u32> physics_3d_layers;
    std::vector<HostBodyMeta> physics_3d_bodies;
    bool physics_3d_debug_draw = false;
    std::vector<ParticleEmitter3DSlot> particle_emitters_3d;  // 1-based handles, cap 64
    std::vector<Particle3DItem> particles_3d;                 // cap 2048 live particles
    // v4.9 Dynamic 3D NavMesh
    geai::nav3d::NavMesh3D nav_3d;
    bool nav_3d_dirty = false;
    geai::input::InputMap input_map;
    bool has_input_map = false;
    std::vector<Line3DDraw> lines_3d;
    std::vector<SphereWire3DDraw> spheres_wire_3d;
    std::vector<Line2DDraw> lines_2d;
    std::vector<GeaiMesh3DPbrV2Instance> meshes_3d_pbr_v2;
    std::vector<Mesh3DDraw> meshes_3d_pbr_v3;
    u32 ui_prev_mouse_buttons = 0u;
    u32 ui_active_button_id = 0u;
    u32 ui_active_slider_id = 0u;
    f32 ui_mouse_x = 0.0f;
    f32 ui_mouse_y = 0.0f;
    u32 ui_mouse_buttons = 0u;
    u32 ui_buttons_mask = 0u;
    // Persistent per-frame scratch buffers (zero per-frame heap allocations in render_captured_frame)
    std::vector<geai::gpu::Quad2D> scratch_quads;
    std::vector<geai::gpu::Decal3D> scratch_decals;
    std::vector<geai::gpu::Billboard3D> scratch_billboards;
    std::vector<geai::gpu::PointLight3D> scratch_lights_3d;
    std::vector<const GeaiMesh3DPbrInstance*> scratch_visible_pbr;
    std::vector<geai::gpu::MeshInstance3D> scratch_inst_batch;
    std::vector<const GeaiMesh3DPbrV2Instance*> scratch_visible_pbr_v2_opaque;
    std::vector<const GeaiMesh3DPbrV2Instance*> scratch_visible_pbr_v2_blend;
    std::vector<const Mesh3DDraw*> scratch_visible_pbr_v3_opaque;
    std::vector<const Mesh3DDraw*> scratch_visible_pbr_v3_blend;

    void clear_frame() noexcept {
        quads.clear();
        lights.clear();
        debug_boxes.clear();
        occluders.clear();
        texts.clear();
        ui_rects.clear();
        ui_rounded_rects.clear();
        ui_circles.clear();
        meshes_3d.clear();
        meshes_3d_pbr.clear();
        meshes_3d_pbr_v2.clear();
        meshes_3d_pbr_v3.clear();
        instanced_meshes_3d.clear();
        skinned_meshes_3d.clear();
        debug_boxes_3d.clear();
        lines_3d.clear();
        spheres_wire_3d.clear();
        lines_2d.clear();
        billboards_3d.clear();
        decals_3d.clear();
        trails_3d.clear();
        waters_3d.clear();
        lights_3d.clear();
        spot_lights_3d.clear();
        entities_meta.clear();
        has_camera_3d = false;
        has_viewport_3d = false;
        vp3d_x = vp3d_y = vp3d_w = vp3d_h = 0u;
        has_post_v3_override = false;
        post_v3_override = GeaiPostProcessV3{};
        has_post_v4_override = false;
        post_v4_override = GeaiPostProcessV4{};
        culled_3d_count = 0u;
    }
};

inline bool finite_f32(f32 v) noexcept {
    return std::isfinite(v);
}

inline void set_host_error(FrameCaptureBuffer* frame_buffer, std::string_view msg) {
    if (frame_buffer) {
        frame_buffer->last_error.assign(msg.data(), msg.size());
    }
}

inline void clear_host_error(FrameCaptureBuffer* frame_buffer) noexcept {
    if (frame_buffer) {
        frame_buffer->last_error.clear();
    }
}

inline void record_anomaly(FrameCaptureBuffer* frame_buffer, const char* callback, const char* reason) {
    if (!frame_buffer) {
        return;
    }
    ++frame_buffer->anomalies;
    if (frame_buffer->anomaly_log.size() < 64u) {
        frame_buffer->anomaly_log.push_back(AnomalyRecord{
            frame_buffer->current_tick,
            callback ? std::string(callback) : std::string(),
            reason ? std::string(reason) : std::string(),
        });
    }
}

inline void sync_input_state_from_buttons(FrameCaptureBuffer& capture,
                                          u32 buttons,
                                          u32 prev_buttons) noexcept {
    auto sync_key = [&](u8 vk, bool down, bool was_down) noexcept {
        capture.input_state.keys[vk] = down ? 1u : 0u;
        capture.input_state.keys_pressed[vk] = (down && !was_down) ? 1u : 0u;
    };
    sync_key('W', (buttons & GEAI_BTN_UP) != 0u, (prev_buttons & GEAI_BTN_UP) != 0u);
    sync_key('S', (buttons & GEAI_BTN_DOWN) != 0u, (prev_buttons & GEAI_BTN_DOWN) != 0u);
    sync_key('A', (buttons & GEAI_BTN_LEFT) != 0u, (prev_buttons & GEAI_BTN_LEFT) != 0u);
    sync_key('D', (buttons & GEAI_BTN_RIGHT) != 0u, (prev_buttons & GEAI_BTN_RIGHT) != 0u);
    sync_key('E', (buttons & GEAI_BTN_INTERACT) != 0u, (prev_buttons & GEAI_BTN_INTERACT) != 0u);
    sync_key(0x20u, (buttons & (GEAI_BTN_JUMP | GEAI_BTN_ACTION)) != 0u,
             (prev_buttons & (GEAI_BTN_JUMP | GEAI_BTN_ACTION)) != 0u);
    sync_key(0x10u, (buttons & GEAI_BTN_DASH) != 0u, (prev_buttons & GEAI_BTN_DASH) != 0u);
}

bool resolve_sandboxed_asset_path(const FrameCaptureBuffer& frame_buffer,
                                  std::string_view raw_path,
                                  std::filesystem::path& out_disk_path,
                                  std::string& out_error);

int host_mount_pak(FrameCaptureBuffer& capture, const std::string& pak_path_utf8);
int host_load_input_map(FrameCaptureBuffer& capture, const std::string& json_path_utf8);

bool try_read_mounted_pak(const FrameCaptureBuffer& frame_buffer,
                          const char* vpath,
                          std::vector<u8>& out_bytes);

const BuiltinMesh3D& resolve_gpu_mesh(const FrameCaptureBuffer& capture,
                                      const BuiltinMeshCache& mesh_cache,
                                      u32 mesh_id) noexcept;

const CustomSkinnedMesh3D* resolve_gpu_skinned_mesh(const FrameCaptureBuffer& capture,
                                                    u32 skinned_mesh_id) noexcept;


void cb_set_camera_2d(void* user, float center_x, float center_y, float view_w, float view_h, float ambient);
void cb_emit_ui_rect(void* user, float x, float y, float w, float h, float r, float g, float b, float a);
void cb_emit_quad(void* user, const GeaiDrawQuad* q);
void cb_emit_light(void* user, const GeaiPointLight* l);
void cb_emit_debug_box(void* user, const GeaiDebugBox* b);
void cb_emit_text(void* user, const GeaiDrawText* text);
void cb_emit_sfx(void* user, GeaiSfxId sfx, float volume, float pitch);
void cb_emit_sfx_spatial(void* user, GeaiSfxId sfx, float world_x, float world_y, float volume, float pitch);
void cb_set_music_state(void* user, uint32_t track_id, float intensity);
void cb_set_camera_3d(void* user, const GeaiCamera3D* cam);
void cb_emit_mesh_3d(void* user, const GeaiMesh3DInstance* mesh);
void cb_emit_light_3d(void* user, const GeaiPointLight3D* light);
void cb_log_msg(void* user, const char* msg);
uint32_t cb_create_texture_rgba8(void* user, uint32_t w, uint32_t h, const uint8_t* rgba, uint32_t pixel_art);
uint32_t cb_load_texture_png(void* user, const char* path_utf8, uint32_t pixel_art);
uint32_t cb_load_mesh_obj(void* user, const char* path_utf8, float r, float g, float b);
void cb_emit_occluder_2d(void* user, float min_x, float min_y, float max_x, float max_y);
void cb_set_post_process(void* user, const GeaiPostProcess* pp);
void cb_set_fog_3d(void* user, const GeaiFog3D* fog);
void cb_set_skybox_3d(void* user, const GeaiSkybox3D* sky);
void cb_emit_mesh_3d_pbr(void* user, const GeaiMesh3DPbrInstance* mesh);
void cb_emit_billboard_3d(void* user, const GeaiBillboard3D* bb);
uint32_t cb_create_mesh_3d(void* user,
                           const float* pos_xyz,
                           const float* norm_xyz,
                           const float* uv_xy,
                           const float* col_rgba,
                           uint32_t vert_count,
                           const uint32_t* indices,
                           uint32_t index_count);
uint32_t cb_load_mesh_glb(void* user, const char* path_utf8);
uint32_t cb_load_wav_clip(void* user, const char* path_utf8);
void cb_play_wav_clip(void* user, uint32_t clip_id, float volume, float pan);
void cb_set_post_process_v2(void* user, const GeaiPostProcessV2* pp);
void cb_set_shadow_config_3d(void* user, const GeaiShadowConfig3D* scfg);
uint32_t cb_create_skinned_mesh_3d(void* user,
                                   const float* pos_xyz,
                                   const float* norm_xyz,
                                   const float* uv_xy,
                                   const float* col_rgba,
                                   const uint32_t* bone_idx4,
                                   const float* bone_weight4,
                                   uint32_t vert_count,
                                   const uint32_t* indices,
                                   uint32_t index_count);
void cb_emit_mesh_3d_skinned(void* user, const GeaiSkinnedMesh3DInstance* inst);
void cb_emit_mesh_3d_skinned_pbr_v2(void* user, const GeaiSkinnedMesh3DPbrV2Instance* inst);
void cb_emit_debug_box_3d(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z, float r, float g, float b);
void cb_destroy_texture(void* user, uint32_t texture_id);
int cb_mount_pak(void* user, const char* pak_path_utf8);
void cb_set_audio_listener_3d(void* user, const GeaiAudioListener3D* listener);
void cb_play_wav_clip_ex(void* user, uint32_t clip_id, float volume, float pan, float pitch, uint32_t loop);
void cb_play_wav_clip_3d(void* user, uint32_t clip_id, float x, float y, float z, float min_dist, float max_dist, float volume, uint32_t loop);
void cb_set_audio_reverb(void* user, float room_size, float damping, float wet_mix);
void cb_emit_decal_3d(void* user, const GeaiDecal3D* decal);
void cb_emit_water_3d(void* user, const GeaiWaterPlane3D* water);
uint32_t cb_load_glb_scene(void* user, const char* path_utf8, GeaiGlbSceneInfo* out_info);
uint32_t cb_sample_glb_animation(void* user,
                                 uint32_t scene_id,
                                 uint32_t anim_index,
                                 float time_sec,
                                 uint32_t loop,
                                 float* out_bone_matrices_16,
                                 uint32_t max_bones);
void cb_set_cursor_locked(void* user, uint32_t locked);
void cb_set_window_title(void* user, const char* title_utf8);
void cb_set_fullscreen(void* user, uint32_t fullscreen);
void cb_set_vsync(void* user, uint32_t vsync);
void cb_request_quit(void* user);
uint32_t cb_play_wav_voice(void* user, uint32_t clip_id, float volume, float pan, float pitch, uint32_t loop, uint32_t bus_id);
void cb_stop_wav_voice(void* user, uint32_t voice_id);
void cb_update_wav_voice_3d(void* user, uint32_t voice_id, float x, float y, float z, float min_dist, float max_dist, float volume);
void cb_set_audio_bus_volume(void* user, uint32_t bus_id, float volume);
int cb_save_write(void* user, const char* slot_name, const void* data, size_t size);
int cb_save_read(void* user, const char* slot_name, void* out_buf, size_t capacity, size_t* out_size);
void cb_report_entity_meta(void* user, const GeaiEntityMeta* meta);
void cb_physics_3d_clear(void* user);
uint32_t cb_physics_3d_add_box(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z, uint32_t layer_mask);
uint32_t cb_physics_3d_add_dynamic_box(void* user,
                                       float cx, float cy, float cz,
                                       float hx, float hy, float hz,
                                       float mass,
                                       uint32_t layer_mask);
void cb_physics_3d_step(void* user, float dt, float gravity_y);
int cb_physics_3d_get_body_pos(void* user,
                               uint32_t body_id,
                               float* out_x, float* out_y, float* out_z);
int cb_physics_3d_set_body_vel(void* user,
                               uint32_t body_id,
                               float vx, float vy, float vz);
int cb_physics_3d_raycast(void* user, float ox, float oy, float oz, float dx, float dy, float dz, float max_dist, uint32_t layer_mask, GeaiRaycastHit3D* out_hit);
int cb_physics_3d_sphere_overlap(void* user, float cx, float cy, float cz, float radius, uint32_t layer_mask, uint32_t* out_body_id);
int cb_ui_button(void* user, uint32_t id, float x, float y, float w, float h, const char* label, float r, float g, float b);
int cb_ui_slider(void* user, uint32_t id, float x, float y, float w, float h, const char* label, float* value_inout, float min_val, float max_val);
void cb_emit_line_3d(void* user, float ax, float ay, float az, float bx, float by, float bz, float r, float g, float b);
void cb_emit_sphere_wire_3d(void* user, float cx, float cy, float cz, float radius, float r, float g, float b);
void cb_emit_line_2d(void* user, float x0, float y0, float x1, float y1, float r, float g, float b);
void cb_emit_mesh_3d_pbr_v2(void* user, const GeaiMesh3DPbrV2Instance* mesh);
int cb_load_input_map(void* user, const char* json_path_utf8);
int cb_is_action_down(void* user, const char* action_name);
uint32_t cb_physics_3d_add_sphere(void* user,
                                  float cx, float cy, float cz,
                                  float radius, float mass,
                                  uint32_t layer_mask);
int cb_physics_3d_remove_body(void* user, uint32_t body_id);
int cb_camera_screen_to_ray_3d(void* user,
                               float screen_x, float screen_y,
                               float* out_ox, float* out_oy, float* out_oz,
                               float* out_dx, float* out_dy, float* out_dz);
void cb_nav_3d_clear(void* user);
uint32_t cb_nav_3d_add_poly(void* user, const float* xyz_verts, uint32_t vert_count);
uint32_t cb_nav_3d_find_path(void* user,
                             float sx, float sy, float sz,
                             float gx, float gy, float gz,
                             float* out_xyz_points, uint32_t max_points);
const char* cb_get_last_error(void* user);
void cb_emit_spot_light_3d(void* user, const GeaiSpotLight3D* spot);
uint32_t cb_physics_3d_add_capsule(void* user,
                                   float cx, float cy, float cz,
                                   float radius, float half_height, float mass,
                                   uint32_t layer_mask);
int cb_character_3d_move_and_slide(void* user,
                                   float x, float y, float z,
                                   float vx, float vy, float vz,
                                   float radius, float half_height,
                                   float dt, float gravity_y, float step_height,
                                   uint32_t layer_mask,
                                   GeaiCharMoveResult3D* out_res);
uint32_t cb_blend_glb_animations(void* user,
                                 uint32_t scene_id,
                                 uint32_t anim_a, float time_a,
                                 uint32_t anim_b, float time_b,
                                 float blend_alpha,
                                 uint32_t loop,
                                 float* out_bone_matrices_16,
                                 uint32_t max_bones);
/* ABI v5.1 callbacks */
int cb_physics_3d_get_body_rot(void* user, uint32_t body_id, float* out_qx, float* out_qy, float* out_qz, float* out_qw);
int cb_physics_3d_set_body_rot(void* user, uint32_t body_id, float qx, float qy, float qz, float qw);
int cb_physics_3d_get_body_ang_vel(void* user, uint32_t body_id, float* out_wx, float* out_wy, float* out_wz);
int cb_physics_3d_set_body_ang_vel(void* user, uint32_t body_id, float wx, float wy, float wz);
int cb_physics_3d_apply_impulse_at_point(void* user, uint32_t body_id, float ix, float iy, float iz, float px, float py, float pz);
int cb_physics_3d_set_body_sleeping(void* user, uint32_t body_id, uint32_t sleeping);
int cb_physics_3d_is_body_sleeping(void* user, uint32_t body_id);
uint32_t cb_physics_3d_poll_contacts(void* user, GeaiPhysicsContact3D* out_contacts, uint32_t max_contacts);
int cb_world_to_screen_3d(void* user, float wx, float wy, float wz, float* out_sx, float* out_sy, float* out_ndc_z);
void cb_emit_mesh_3d_pbr_v3(void* user, const GeaiMesh3DMaterialExt* mesh);
void cb_measure_text(void* user, const char* text_utf8, float scale, float* out_width, float* out_height);
void cb_emit_text_ex(void* user, const GeaiTextStyle* style, const char* text_utf8);
void cb_emit_ui_image(void* user, float x, float y, float w, float h, uint32_t texture_id, float u0, float v0, float u1, float v1, float r, float g, float b, float a);
/* ABI v5.2 callbacks */
int cb_update_mesh_3d(void* user, uint32_t mesh_id, const float* pos_xyz, const float* norm_xyz, const float* uv_xy, const float* color_rgba, uint32_t vertex_count, const uint32_t* indices, uint32_t index_count);
void cb_emit_mesh_3d_instanced(void* user, uint32_t mesh_id, const GeaiMesh3DInstanceData* instances, uint32_t count, uint32_t texture_id, uint32_t cast_shadow);
void cb_set_directional_light_3d(void* user, const GeaiDirectionalLight3D* light);
void cb_emit_billboard_3d_ex(void* user, const GeaiBillboard3DEx* bb);
void cb_emit_decal_3d_ex(void* user, const GeaiDecal3DEx* decal);
void cb_emit_trail_3d(void* user, const GeaiTrailPoint3D* points, uint32_t point_count, uint32_t texture_id, uint32_t blend_mode);
int cb_physics_3d_set_body_material(void* user, uint32_t body_id, float friction, float restitution);
int cb_physics_3d_set_body_filter(void* user, uint32_t body_id, uint32_t layer_mask, uint32_t collide_mask, uint32_t is_trigger);
uint32_t cb_physics_3d_add_joint(void* user, const GeaiPhysicsJoint3D* joint);
int cb_physics_3d_remove_joint(void* user, uint32_t joint_id);
uint32_t cb_physics_3d_raycast_all(void* user, float ox, float oy, float oz, float dx, float dy, float dz, float max_dist, uint32_t layer_mask, GeaiRaycastHit3D* out_hits, uint32_t max_hits);
int cb_physics_3d_sphere_cast(void* user, float ox, float oy, float oz, float dx, float dy, float dz, float radius, float max_dist, uint32_t layer_mask, GeaiSphereCastHit3D* out_hit);
int cb_camera_is_aabb_visible_3d(void* user, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z);
int cb_camera_spring_arm_3d(void* user, float pivot_x, float pivot_y, float pivot_z, float desired_x, float desired_y, float desired_z, float probe_radius, uint32_t layer_mask, float* out_x, float* out_y, float* out_z);
void cb_emit_ui_rounded_rect(void* user, const GeaiUiRoundedRect* rect);
void cb_emit_ui_circle(void* user, float cx, float cy, float radius, float r, float g, float b, float a, float fill_fraction);
int cb_update_wav_voice_3d_ex(void* user, uint32_t voice_id, float x, float y, float z, float vx, float vy, float vz, float occlusion);
void cb_set_post_process_sharpen(void* user, float sharpen_strength);
/* ABI v5.3 callbacks */
void cb_set_viewport_3d(void* user, uint32_t x, uint32_t y, uint32_t w, uint32_t h);
uint32_t cb_create_terrain_3d(void* user, const GeaiTerrainConfig3D* cfg, uint32_t* out_mesh_id);
int cb_terrain_3d_sample_height(void* user, uint32_t terrain_id, float world_x, float world_z, float* out_y, float* out_nx, float* out_ny, float* out_nz);
uint32_t cb_spline_3d_create(void* user, const float* xyz_points, uint32_t point_count, uint32_t closed);
int cb_spline_3d_sample(void* user, uint32_t spline_id, float t, float* out_px, float* out_py, float* out_pz, float* out_tx, float* out_ty, float* out_tz);
int cb_spline_3d_destroy(void* user, uint32_t spline_id);
int cb_ik_solve_two_bone_3d(void* user, float root_x, float root_y, float root_z, float mid_x, float mid_y, float mid_z, float end_x, float end_y, float end_z, float target_x, float target_y, float target_z, float pole_x, float pole_y, float pole_z, GeaiTwoBoneIkResult3D* out_result);
int cb_physics_3d_get_body_vel(void* user, uint32_t body_id, float* out_vx, float* out_vy, float* out_vz);
int cb_physics_3d_set_body_pos(void* user, uint32_t body_id, float x, float y, float z);
int cb_physics_3d_add_force(void* user, uint32_t body_id, float fx, float fy, float fz);
int cb_physics_3d_add_torque(void* user, uint32_t body_id, float tx, float ty, float tz);
void cb_emit_sfx_material_3d(void* user, uint32_t material_kind, float x, float y, float z, float intensity, float pitch);
uint32_t cb_audio_3d_add_reverb_zone(void* user, float cx, float cy, float cz, float radius, float room_size, float damping, float wet_mix);
void cb_audio_3d_clear_reverb_zones(void* user);
/* ABI v5.4 callbacks */
void cb_set_post_process_v3(void* user, const GeaiPostProcessV3* cfg);
int cb_physics_3d_set_terrain(void* user, uint32_t terrain_id);
int cb_physics_3d_set_body_flags(void* user, uint32_t body_id, uint32_t is_kinematic, uint32_t enable_ccd, float gravity_scale);
uint32_t cb_physics_3d_add_joint_ex(void* user, const GeaiPhysicsJoint3DEx* joint);
void cb_physics_3d_debug_draw(void* user, uint32_t enabled);
uint32_t cb_particle_3d_create_emitter(void* user, const GeaiParticleEmitter3DDesc* desc);
int cb_particle_3d_update_emitter(void* user, uint32_t emitter_id, float x, float y, float z, float dir_x, float dir_y, float dir_z, float emit_rate);
int cb_particle_3d_burst(void* user, uint32_t emitter_id, uint32_t count);
void cb_particle_3d_step(void* user, float dt);
int cb_particle_3d_destroy_emitter(void* user, uint32_t emitter_id);
/* ABI v5.5 callbacks */
void cb_set_post_process_v4(void* user, const GeaiPostProcessV4* cfg);
uint32_t cb_vehicle_3d_create(void* user, const GeaiVehicleConfig3D* cfg, float start_x, float start_y, float start_z, float start_yaw);
int cb_vehicle_3d_step(void* user, uint32_t vehicle_id, const GeaiVehicleInput3D* input, float dt, uint32_t terrain_id, GeaiVehicleState3D* out_state);
int cb_vehicle_3d_get_state(void* user, uint32_t vehicle_id, GeaiVehicleState3D* out_state);
int cb_vehicle_3d_destroy(void* user, uint32_t vehicle_id);
uint32_t cb_camera_rig_3d_create(void* user, const GeaiCameraRig3DConfig* cfg);
int cb_camera_rig_3d_update(void* user, uint32_t rig_id, float target_x, float target_y, float target_z, float desired_yaw, float desired_pitch, float desired_dist, float dt, uint32_t apply_to_camera, GeaiCameraRig3DState* out_state);
int cb_camera_rig_3d_add_trauma(void* user, uint32_t rig_id, float trauma, float fov_kick_deg);
int cb_camera_rig_3d_destroy(void* user, uint32_t rig_id);
int cb_ik_solve_fabrik_3d(void* user, float* io_xyz_joints, uint32_t joint_count, float target_x, float target_y, float target_z, uint32_t max_iters, float tolerance);
int cb_set_time_of_day_3d(void* user, const GeaiTimeOfDay3D* tod, GeaiAtmosphereOut3D* out_atmo);
void cb_audio_set_bus_lowpass(void* user, uint32_t bus_id, float cutoff_hz, float resonance_q);
/* ABI v5.6 callbacks */
uint32_t cb_mesh_lod_group_create(void* user, const GeaiMeshLodGroup3D* desc);
int cb_emit_mesh_3d_lod(void* user, uint32_t lod_group_id, const GeaiMesh3DMaterialExt* mesh, float bounding_radius, uint32_t* out_selected_lod);
int cb_mesh_lod_group_destroy(void* user, uint32_t lod_group_id);
uint32_t cb_verlet_chain_3d_create(void* user, const float* xyz_nodes, uint32_t node_count, float gravity_y, float damping, uint32_t iterations);
int cb_verlet_chain_3d_set_pin(void* user, uint32_t chain_id, uint32_t node_index, uint32_t pinned, float x, float y, float z);
int cb_verlet_chain_3d_step(void* user, uint32_t chain_id, float dt, float* out_xyz_nodes, uint32_t max_nodes);
int cb_verlet_chain_3d_destroy(void* user, uint32_t chain_id);
int cb_step_atmosphere_3d(void* user, float dt, float day_length_sec, uint32_t target_weather, float weather_blend_sec, uint32_t apply_to_scene, GeaiAtmosphereOut3D* out_atmo);
uint32_t cb_net_udp_bind(void* user, uint16_t port);
int cb_net_udp_send(void* user, uint32_t socket_id, const char* ipv4, uint16_t port, uint8_t msg_type, uint32_t seq, const void* payload, uint32_t payload_bytes);
int cb_net_udp_recv(void* user, uint32_t socket_id, GeaiNetPacketOut* out_packet, void* out_payload, uint32_t max_payload_bytes);
int cb_net_udp_close(void* user, uint32_t socket_id);
uint32_t cb_net_rollback_create(void* user, uint32_t player_count, uint32_t input_delay, uint32_t max_rollback_frames);
int cb_net_rollback_submit_input(void* user, uint32_t session_id, uint32_t frame, uint32_t player_id, uint32_t buttons_mask, float axis_x, float axis_y, uint32_t is_remote);
int cb_net_rollback_step(void* user, uint32_t session_id, uint32_t* out_frame, uint32_t* out_rollbacks, uint32_t* out_desyncs);
int cb_net_rollback_destroy(void* user, uint32_t session_id);

void mix_wav_clips_into_pcm(FrameCaptureBuffer& capture, std::span<i16> stereo_pcm) noexcept;

void init_host_context(GeaiHostContext& ctx, FrameCaptureBuffer& capture) noexcept;

void draw_captured_ui(geai::gpu::Dx11Renderer& renderer,
                      FrameCaptureBuffer& capture,
                      const std::vector<UiRectDraw>& ui_rects,
                      const std::vector<geai::gpu::TextDraw>& texts);

std::vector<SomMark> draw_som_overlay(geai::gpu::Dx11Renderer& renderer,
                                      const FrameCaptureBuffer& capture);

std::string serialize_som_marks_json(const std::vector<SomMark>& marks);
std::string serialize_entities_meta_json(const FrameCaptureBuffer& capture);

u32 resolve_gpu_texture(geai::gpu::Dx11Renderer& renderer,
                        FrameCaptureBuffer& capture,
                        u32 handle);

void render_captured_frame(geai::gpu::Dx11Renderer& renderer,
                           FrameCaptureBuffer& capture,
                           BuiltinMeshCache& mesh_cache,
                           bool debug,
                           f32 sim_time_sec,
                           bool call_end_frame = true,
                           bool auto_3d_bloom = true,
                           bool draw_som = false,
                           std::vector<SomMark>* out_som_marks = nullptr);

}  // namespace geai::agent
