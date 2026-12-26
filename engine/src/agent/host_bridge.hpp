#pragma once

#include "geai/audio.hpp"
#include "geai/audio_3d.hpp"
#include "geai/audio_dsp.hpp"
#include "geai/gltf.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/module_api.h"
#include "geai/pak_archive.hpp"
#include "geai/types.hpp"
#include "geai/wav_loader.hpp"

#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace geai::agent {

// ============================================================================
// Built-in Procedural 3D Mesh Cache (cube, plane, sphere, cylinder)
// ============================================================================

struct BuiltinMesh3D {
    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
};

struct CustomSkinnedMesh3D {
    std::vector<geai::gpu::SkinnedVertex3D> verts;
    std::vector<u32> indices;
};

struct CapturedSkinnedDraw3D {
    u32 skinned_mesh_id = 0u;
    geai::gpu::Mat4 model = geai::gpu::Mat4::identity();
    std::vector<geai::gpu::Mat4> bones;
    geai::gpu::Material3D material{};
};

struct DebugBox3DDraw {
    geai::gpu::Vec3 min_p{};
    geai::gpu::Vec3 max_p{};
    f32 r = 0.0f, g = 1.0f, b = 0.0f;
};

struct BuiltinMeshCache {
    BuiltinMesh3D meshes[4];  // 0=cube, 1=plane, 2=sphere, 3=cylinder
    std::vector<geai::gpu::MeshVertex3D> tinted_scratch;
    bool initialized = false;

    void init();
};

// ============================================================================
// Frame Capture Callbacks (ABI v4)
// ============================================================================

struct UiRectDraw {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 w = 0.0f;
    f32 h = 0.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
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

struct FrameCaptureBuffer {
    std::vector<geai::gpu::Quad2D> quads;
    std::vector<geai::gpu::PointLight2D> lights;
    std::vector<geai::gpu::DebugBox2D> debug_boxes;
    std::vector<geai::gpu::Occluder2D> occluders;
    std::vector<geai::gpu::TextDraw> texts;
    std::vector<UiRectDraw> ui_rects;
    std::vector<GeaiMesh3DInstance> meshes_3d;
    std::vector<GeaiMesh3DPbrInstance> meshes_3d_pbr;
    std::vector<CapturedSkinnedDraw3D> skinned_meshes_3d;
    std::vector<DebugBox3DDraw> debug_boxes_3d;
    std::vector<geai::gpu::Billboard3D> billboards_3d;
    std::vector<geai::gpu::Decal3D> decals_3d;
    std::vector<geai::gpu::WaterPlane3D> waters_3d;
    std::vector<geai::gpu::PointLight3D> lights_3d;
    std::vector<DeferredTexture> textures;             // 1-based handles returned to DLLs
    std::vector<u32> free_texture_slots;
    std::vector<u32> pending_destroy_gpu_textures;
    std::vector<BuiltinMesh3D> custom_meshes;          // 100-based handles returned to DLLs
    std::vector<CustomSkinnedMesh3D> skinned_meshes;   // 1-based handles returned to DLLs
    std::vector<geai::gltf::GltfScene> glb_scenes;     // 1-based handles returned by load_glb_scene
    std::vector<std::unique_ptr<geai::pak::PakReader>> mounted_paks;
    mutable std::mutex audio_mutex;
    std::atomic<f32> master_volume{1.0f};
    geai::audio::wav::SampleMixer wav_mixer;
    geai::audio3d::Listener3D audio_listener_3d{};
    geai::audio::dsp::SchroederReverb live_reverb{};
    bool live_reverb_enabled = false;
    geai::gpu::Camera2D camera{};
    geai::gpu::Camera3D camera_3d{};
    f32 target_aspect = 16.0f / 9.0f;
    bool has_camera_3d = false;
    f32 ambient_intensity = 0.18f;
    f32 clear_r = 0.03f;
    f32 clear_g = 0.04f;
    f32 clear_b = 0.07f;
    bool has_post_process_override = false;
    geai::gpu::PostProcessConfig post_process_override{};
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
    u32 culled_3d_count = 0u;
    geai::audio::Mixer* mixer = nullptr;  // Non-null in --window or --export-wav mode

    void clear_frame() noexcept {
        quads.clear();
        lights.clear();
        debug_boxes.clear();
        occluders.clear();
        texts.clear();
        ui_rects.clear();
        meshes_3d.clear();
        meshes_3d_pbr.clear();
        skinned_meshes_3d.clear();
        debug_boxes_3d.clear();
        billboards_3d.clear();
        decals_3d.clear();
        waters_3d.clear();
        lights_3d.clear();
        has_camera_3d = false;
        culled_3d_count = 0u;
    }
};

inline bool finite_f32(f32 v) noexcept {
    return std::isfinite(v);
}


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

void mix_wav_clips_into_pcm(FrameCaptureBuffer& capture, std::span<i16> stereo_pcm) noexcept;

void init_host_context(GeaiHostContext& ctx, FrameCaptureBuffer& capture) noexcept;

void draw_captured_ui(geai::gpu::Dx11Renderer& renderer,
                      const std::vector<UiRectDraw>& ui_rects,
                      const std::vector<geai::gpu::TextDraw>& texts);

u32 resolve_gpu_texture(geai::gpu::Dx11Renderer& renderer,
                        FrameCaptureBuffer& capture,
                        u32 handle);

void render_captured_frame(geai::gpu::Dx11Renderer& renderer,
                           FrameCaptureBuffer& capture,
                           BuiltinMeshCache& mesh_cache,
                           bool debug,
                           f32 sim_time_sec,
                           bool call_end_frame = true,
                           bool auto_3d_bloom = true);

}  // namespace geai::agent
