#pragma once

#include "geai/types.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace geai::gpu {

// ============================================================================
// Constants
// ============================================================================

inline constexpr u32 kMaxPointLights = 64u;
inline constexpr u32 kMaxPointLights3D = 64u;
inline constexpr u32 kMaxSpotLights3D = 16u;
inline constexpr u32 kMaxOccluders2D = 32u;
inline constexpr u32 kMaxBones = 64u;

// ============================================================================
// Data Types
// ============================================================================

enum class BlendMode : u8 {
    Alpha = 0,
    Additive = 1,
};

enum class AlphaMode3D : u8 {
    Opaque = 0,
    Mask = 1,
    Blend = 2,
};

enum class ShadingMode3D : u32 {
    Pbr = 0u,
    Toon = 1u,
    Unlit = 2u,
    Foliage = 3u,
    TerrainSplat = 4u,
};

enum class DebugViewMode : u32 {
    Lit = 0,
    Depth = 1,
    WorldNormal = 2,
    Wireframe = 3,
};

struct Vec3 {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
};

struct Mat4 {
    f32 m[16]{};

    static Mat4 identity() noexcept;
    static Mat4 translation(f32 x, f32 y, f32 z) noexcept;
    static Mat4 scale(f32 x, f32 y, f32 z) noexcept;
    static Mat4 rotation_x(f32 rad) noexcept;
    static Mat4 rotation_y(f32 rad) noexcept;
    static Mat4 rotation_z(f32 rad) noexcept;
    static Mat4 multiply(const Mat4& a, const Mat4& b) noexcept;
};

struct Quad2D {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 w = 1.0f;
    f32 h = 1.0f;
    f32 rotation = 0.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    f32 emissive = 0.0f;
    u32 texture_id = 0u;
    f32 u0 = 0.0f;
    f32 v0 = 0.0f;
    f32 u1 = 1.0f;
    f32 v1 = 1.0f;
    BlendMode blend = BlendMode::Alpha;
};

struct Occluder2D {
    f32 min_x = 0.0f;
    f32 min_y = 0.0f;
    f32 max_x = 0.0f;
    f32 max_y = 0.0f;
};

struct PointLight2D {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 radius = 4.0f;
    f32 intensity = 1.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
};

struct PointLight3D {
    Vec3 pos{};
    f32 radius = 10.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 intensity = 1.0f;
};

struct SpotLight3D {
    Vec3 pos{};
    Vec3 dir{0.0f, -1.0f, 0.0f};
    f32 range = 16.0f;
    f32 inner_cos = 0.90f;
    f32 outer_cos = 0.75f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 intensity = 2.0f;
};

enum class TonemapMode : u32 {
    Aces    = 0u,
    Agx     = 1u,
    Neutral = 2u
};

struct PostProcessConfig {
    bool enable_bloom = true;
    f32 bloom_threshold = 0.85f;
    f32 bloom_intensity = 0.65f;
    f32 exposure = 1.15f;
    f32 vignette = 0.25f;
    f32 time_sec = 0.0f;
    // AAA v5.0 Depth-based SSAO & Cinematic Color Grading
    f32 ssao_strength = 0.32f;
    f32 saturation = 1.0f;
    f32 contrast = 1.0f;
    f32 temperature = 0.0f;          // -1.0 (cool) .. +1.0 (warm)
    f32 chromatic_aberration = 0.0f; // 0.0 .. 1.0 radial lens CA
    f32 film_grain = 0.0f;           // 0.0 .. 1.0 cinema grain
    f32 sharpen_strength = 0.22f;    // 0.0 .. 1.0 Contrast Adaptive Sharpening (CAS)
    // AAA v10.4 AgX Tonemapping, Depth-of-Field & Volumetric Sun Shafts
    TonemapMode tonemap_mode = TonemapMode::Aces;
    f32 dof_focus_dist = 0.0f;       // World-space focus distance (<= 0 disables DoF)
    f32 dof_aperture = 0.0f;         // 0.0 .. 1.0 bokeh blur strength
    f32 god_rays_intensity = 0.0f;   // 0.0 .. 1.0 radial sun shafts
    // AAA v10.5 Screen-Space Reflections, Primary Spot-Light Shadow Map & Custom Toon Ink Color
    f32 ssr_intensity = 0.0f;        // 0.0 .. 1.0 screen-space reflection blend
    f32 ssr_max_distance = 18.0f;    // View-space march distance
    f32 ssr_thickness = 0.08f;       // Depth hit thickness threshold
    f32 ssr_roughness_fade = 0.65f;  // Grazing/roughness fade factor
    f32 toon_outline_r = 0.03f;      // Custom inverted-hull toon outline ink R
    f32 toon_outline_g = 0.025f;     // Custom inverted-hull toon outline ink G
    f32 toon_outline_b = 0.035f;     // Custom inverted-hull toon outline ink B
    bool spot_shadow_enabled = false;// 1024x1024 shadow map for primary spotlight (spot_lights[0])
    // AAA v11.0 Foliage Wind Animation & Environment Parameters
    f32 env_time_sec = 0.0f;         // Elapsed world time in seconds for foliage wind sway
    f32 wind_strength = 0.35f;       // Foliage wind sway amplitude [0..5]
    f32 wind_dir_x = 1.0f;           // Wind direction X
    f32 wind_dir_z = 0.35f;          // Wind direction Z
};

struct TextDraw {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 scale = 1.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    std::string text;
};

struct DebugBox2D {
    f32 min_x = 0.0f;
    f32 min_y = 0.0f;
    f32 max_x = 0.0f;
    f32 max_y = 0.0f;
    f32 r = 0.0f;
    f32 g = 1.0f;
    f32 b = 0.0f;
};

struct MeshVertex3D {
    f32 px = 0.0f;
    f32 py = 0.0f;
    f32 pz = 0.0f;
    f32 nx = 0.0f;
    f32 ny = 1.0f;
    f32 nz = 0.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    f32 u = 0.0f;
    f32 v = 0.0f;
};

struct SkinnedVertex3D {
    f32 px = 0.0f, py = 0.0f, pz = 0.0f;
    f32 nx = 0.0f, ny = 1.0f, nz = 0.0f;
    f32 r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;
    f32 u = 0.0f, v = 0.0f;
    u32 bone_idx[4]{0u, 0u, 0u, 0u};
    f32 bone_weight[4]{1.0f, 0.0f, 0.0f, 0.0f};
};

struct Fog3D {
    bool enabled = false;
    f32 start = 14.0f;
    f32 end = 55.0f;
    f32 r = 0.04f;
    f32 g = 0.05f;
    f32 b = 0.09f;
};

struct Skybox3D {
    bool enabled = false;
    f32 zenith_r = 0.08f;
    f32 zenith_g = 0.18f;
    f32 zenith_b = 0.42f;
    f32 horizon_r = 0.52f;
    f32 horizon_g = 0.68f;
    f32 horizon_b = 0.88f;
    f32 ground_r = 0.14f;
    f32 ground_g = 0.16f;
    f32 ground_b = 0.19f;
    Vec3 sun_dir{0.4f, 0.7f, -0.5f};
    f32 sun_r = 1.0f;
    f32 sun_g = 0.94f;
    f32 sun_b = 0.82f;
    f32 sun_intensity = 2.2f;
    u32 env_tex_id = 0u;
};

struct Material3D {
    f32 roughness = 0.36f;
    f32 metallic = 0.15f;
    f32 emissive = 0.0f;
    f32 normal_scale = 1.0f;
    u32 albedo_tex_id = 0u;
    u32 normal_tex_id = 0u;
    u32 orm_tex_id = 0u;       // R = AO, G = Roughness, B = Metallic
    u32 emissive_tex_id = 0u;  // RGB emissive map
    AlphaMode3D alpha_mode = AlphaMode3D::Opaque;
    f32 alpha_cutoff = 0.5f;
    bool double_sided = false;
    f32 uv_scale_x = 1.0f;
    f32 uv_scale_y = 1.0f;
    f32 uv_offset_x = 0.0f;
    f32 uv_offset_y = 0.0f;
    ShadingMode3D shading_mode = ShadingMode3D::Pbr;
    f32 outline_width = 0.0f;
};

struct ShadowConfig3D {
    bool enabled = false;
    Vec3 light_dir{0.4f, 0.8f, -0.4f};
    Vec3 focus_pos{0.0f, 0.0f, 0.0f};
    f32 ortho_half_size = 32.0f;
    f32 near_z = 0.5f;
    f32 far_z = 120.0f;
    f32 bias = 0.0025f;
    f32 strength = 0.72f;
    u32 cascade_count = 3u;          // 1 = single shadow map, 3 = 3-cascade CSM atlas
};

struct MeshInstance3D {
    Mat4 model{};
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
};

struct Billboard3D {
    Vec3 pos{};
    f32 size = 1.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    f32 emissive = 0.0f;
    u32 texture_id = 0u;
    BlendMode blend = BlendMode::Alpha;
    f32 rotation = 0.0f;
    f32 u0 = 0.0f;
    f32 v0 = 0.0f;
    f32 u1 = 1.0f;
    f32 v1 = 1.0f;
    f32 soft_fade = 0.0f;
};

struct Decal3D {
    Vec3 pos{};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    f32 width = 2.0f;
    f32 depth = 2.0f;
    f32 rotation_y = 0.0f;
    f32 r = 0.08f;
    f32 g = 0.08f;
    f32 b = 0.09f;
    f32 a = 0.82f;
    u32 texture_id = 0u;
};

struct DirectionalLight3D {
    bool enabled = false;
    Vec3 dir{0.4f, 0.8f, -0.4f};
    f32 r = 1.0f;
    f32 g = 0.96f;
    f32 b = 0.90f;
    f32 intensity = 1.0f;
    f32 ambient = 0.18f;
};

struct TrailPoint3D {
    Vec3 pos{};
    f32 width = 0.25f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
};

struct WaterPlane3D {
    Vec3 center{0.0f, 0.0f, 0.0f};
    f32 width = 40.0f;
    f32 depth = 40.0f;
    f32 time_sec = 0.0f;
    f32 wave_amp = 0.18f;
    f32 wave_freq = 0.45f;
    f32 shallow_r = 0.08f;
    f32 shallow_g = 0.48f;
    f32 shallow_b = 0.56f;
    f32 deep_r = 0.02f;
    f32 deep_g = 0.12f;
    f32 deep_b = 0.24f;
    f32 alpha = 0.86f;
};

struct Camera2D {
    f32 center_x = 0.0f;
    f32 center_y = 0.0f;
    f32 view_width = 32.0f;
    f32 view_height = 18.0f;
};

struct Camera3D {
    Vec3 pos{0.0f, 4.0f, -8.0f};
    Vec3 target{0.0f, 0.0f, 0.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    f32 fov_deg = 60.0f;
    f32 near_z = 0.1f;
    f32 far_z = 200.0f;
};

struct GpuConfig {
    u32 width = 640u;
    u32 height = 360u;
    bool headless = true;
    void* native_hwnd = nullptr;
    bool prefer_warp = false;
};

struct GpuFrameStats {
    u32 quads_drawn = 0;
    u32 lights_active = 0;
    u32 triangles_3d = 0;
    bool used_warp = false;
    f32 gpu_frame_ms = 0.0f;
};

// ============================================================================
// Procedural 3D Mesh Helpers
// ============================================================================

void build_cube_mesh(f32 size,
                     f32 r,
                     f32 g,
                     f32 b,
                     std::vector<MeshVertex3D>& out_v,
                     std::vector<u32>& out_i);

void build_plane_mesh(f32 width,
                      f32 depth,
                      f32 r,
                      f32 g,
                      f32 b,
                      std::vector<MeshVertex3D>& out_v,
                      std::vector<u32>& out_i);

void build_sphere_mesh(f32 radius,
                       u32 rings,
                       u32 sectors,
                       f32 r,
                       f32 g,
                       f32 b,
                       std::vector<MeshVertex3D>& out_v,
                       std::vector<u32>& out_i);

void build_cylinder_mesh(f32 radius,
                         f32 height,
                         u32 segments,
                         f32 r,
                         f32 g,
                         f32 b,
                         std::vector<MeshVertex3D>& out_v,
                         std::vector<u32>& out_i);

void build_cone_mesh(f32 radius,
                     f32 height,
                     u32 segments,
                     f32 r,
                     f32 g,
                     f32 b,
                     std::vector<MeshVertex3D>& out_v,
                     std::vector<u32>& out_i);

void build_capsule_mesh(f32 radius,
                        f32 cylinder_height,
                        u32 rings,
                        u32 segments,
                        f32 r,
                        f32 g,
                        f32 b,
                        std::vector<MeshVertex3D>& out_v,
                        std::vector<u32>& out_i);

void build_torus_mesh(f32 major_radius,
                      f32 minor_radius,
                      u32 major_segments,
                      u32 minor_segments,
                      f32 r,
                      f32 g,
                      f32 b,
                      std::vector<MeshVertex3D>& out_v,
                      std::vector<u32>& out_i);

void build_wedge_mesh(f32 width,
                      f32 height,
                      f32 depth,
                      f32 r,
                      f32 g,
                      f32 b,
                      std::vector<MeshVertex3D>& out_v,
                      std::vector<u32>& out_i);

bool load_obj_mesh(const std::string& obj_text,
                   f32 r,
                   f32 g,
                   f32 b,
                   std::vector<MeshVertex3D>& out_v,
                   std::vector<u32>& out_i,
                   std::string& out_error);

struct ObjMaterial {
    std::string name;
    f32 kd[3]{1.0f, 1.0f, 1.0f};
    f32 ks[3]{0.0f, 0.0f, 0.0f};
    f32 roughness = 0.5f;
    f32 metallic = 0.0f;
    std::string map_kd;
    std::string map_bump;
};

struct ObjSubMesh {
    std::string name;
    std::string material_name;
    u32 first_index = 0u;
    u32 index_count = 0u;
};

struct ObjScene {
    std::vector<MeshVertex3D> verts;
    std::vector<u32> indices;
    std::vector<ObjSubMesh> submeshes;
    std::vector<ObjMaterial> materials;
    std::string mtllib;
};

bool parse_mtl_materials(const std::string& mtl_text, std::vector<ObjMaterial>& out_materials);

bool load_obj_scene(const std::string& obj_text,
                    const std::string& mtl_text,
                    ObjScene& out_scene,
                    std::string& out_error);

// ============================================================================
// Zero-Dependency DirectX 11 GPU Renderer (PIMPL: no Windows headers exposed)
// ============================================================================

class Dx11Renderer {
public:
    using DebugViewMode = geai::gpu::DebugViewMode;

    Dx11Renderer();
    ~Dx11Renderer();

    Dx11Renderer(const Dx11Renderer&) = delete;
    Dx11Renderer& operator=(const Dx11Renderer&) = delete;
    Dx11Renderer(Dx11Renderer&& other) noexcept;
    Dx11Renderer& operator=(Dx11Renderer&& other) noexcept;

    bool init(const GpuConfig& config, std::string& out_error);
    bool resize(u32 new_width, u32 new_height, std::string& out_error);
    void shutdown();

    bool is_initialized() const noexcept;
    u32 width() const noexcept;
    u32 height() const noexcept;
    const GpuFrameStats& stats() const noexcept;
    f32 last_gpu_frame_ms() const noexcept;

    void set_post_process(const PostProcessConfig& cfg);
    const PostProcessConfig& post_process() const noexcept;

    void set_fog_3d(const Fog3D& fog);
    const Fog3D& fog_3d() const noexcept;

    void add_spot_light_3d(const SpotLight3D& light);

    void set_debug_view_mode(DebugViewMode mode);
    void set_wireframe_3d(bool enabled);
    void set_viewport(u32 x, u32 y, u32 w, u32 h);
    void reset_viewport();

    void set_skybox_3d(const Skybox3D& sky);
    const Skybox3D& skybox_3d() const noexcept;
    void draw_skybox_3d(const Camera3D& cam);

    void set_directional_light_3d(const DirectionalLight3D& light);
    const DirectionalLight3D& directional_light_3d() const noexcept;

    void begin_shadow_pass(const ShadowConfig3D& cfg);
    void draw_shadow_caster(const MeshVertex3D* verts,
                            u32 vert_count,
                            const u32* indices,
                            u32 index_count,
                            const Mat4* model_matrix = nullptr);
    void draw_shadow_caster_instanced(const MeshVertex3D* verts,
                                      u32 vert_count,
                                      const u32* indices,
                                      u32 index_count,
                                      const MeshInstance3D* instances,
                                      u32 instance_count);
    void draw_shadow_caster_skinned(const SkinnedVertex3D* verts,
                                    u32 vert_count,
                                    const u32* indices,
                                    u32 index_count,
                                    const Mat4* bone_matrices,
                                    u32 bone_count,
                                    const Mat4* model_matrix = nullptr);
    void end_shadow_pass();

    bool compile_custom_2d_shader(const std::string& hlsl_source, std::string& out_compiler_error);
    void reset_default_2d_shader();

    bool compile_custom_post_shader(const std::string& hlsl_source, std::string& out_compiler_error);
    void reset_default_post_shader();

    static bool validate_hlsl_source(const std::string& hlsl_source,
                                     const std::string& entry_point,
                                     const std::string& profile,
                                     std::string& out_error);

    u32 create_texture_rgba8(u32 width, u32 height, const u8* rgba_pixels, bool pixel_art = true);
    u32 create_texture_from_png_file(const std::string& path_utf8, bool pixel_art = true);
    u32 create_texture_from_png_memory(const u8* data, usize size, bool pixel_art = false);
    void destroy_texture(u32 texture_id);

    void begin_frame(f32 clear_r = 0.03f, f32 clear_g = 0.04f, f32 clear_b = 0.07f);

    void draw_2d_scene(const Camera2D& cam,
                       const Quad2D* quads,
                       u32 quad_count,
                       const PointLight2D* lights,
                       u32 light_count,
                       f32 ambient_intensity = 0.18f,
                       const DebugBox2D* debug_boxes = nullptr,
                       u32 debug_count = 0,
                       const Occluder2D* occluders = nullptr,
                       u32 occluder_count = 0);

    void draw_3d_mesh(const Camera3D& cam,
                      const MeshVertex3D* verts,
                      u32 vert_count,
                      const u32* indices,
                      u32 index_count,
                      Vec3 light_dir = {0.4f, 0.8f, -0.4f},
                      const PointLight3D* lights = nullptr,
                      u32 light_count = 0,
                      const Mat4* model_matrix = nullptr,
                      u32 texture_id = 0u);

    void draw_3d_mesh_pbr(const Camera3D& cam,
                          const MeshVertex3D* verts,
                          u32 vert_count,
                          const u32* indices,
                          u32 index_count,
                          const Material3D& material,
                          Vec3 light_dir = {0.4f, 0.8f, -0.4f},
                          const PointLight3D* lights = nullptr,
                          u32 light_count = 0,
                          const Mat4* model_matrix = nullptr);

    void draw_3d_mesh_instanced(const Camera3D& cam,
                                const MeshVertex3D* verts,
                                u32 vert_count,
                                const u32* indices,
                                u32 index_count,
                                const MeshInstance3D* instances,
                                u32 instance_count,
                                const Material3D& material,
                                Vec3 light_dir = {0.4f, 0.8f, -0.4f},
                                const PointLight3D* lights = nullptr,
                                u32 light_count = 0);

    void draw_3d_mesh_skinned(const Camera3D& cam,
                              const SkinnedVertex3D* verts,
                              u32 vert_count,
                              const u32* indices,
                              u32 index_count,
                              const Mat4* bone_matrices,
                              u32 bone_count,
                              const Material3D& material,
                              Vec3 light_dir = {0.4f, 0.8f, -0.4f},
                              const PointLight3D* lights = nullptr,
                              u32 light_count = 0,
                              const Mat4* model_matrix = nullptr);

    void draw_3d_billboards(const Camera3D& cam,
                            const Billboard3D* billboards,
                            u32 count);

    void draw_3d_decals(const Camera3D& cam,
                        const Decal3D* decals,
                        u32 count,
                        const Vec3& light_dir = {0.4f, 0.8f, -0.4f},
                        const PointLight3D* point_lights = nullptr,
                        u32 point_light_count = 0u);

    void draw_3d_water(const Camera3D& cam,
                       const WaterPlane3D& water,
                       Vec3 light_dir = {0.4f, 0.8f, -0.4f});

    void draw_3d_trail(const Camera3D& cam,
                       const TrailPoint3D* points,
                       u32 point_count,
                       u32 texture_id = 0u,
                       BlendMode blend = BlendMode::Additive);

    void draw_3d_debug_box(const Camera3D& cam,
                           Vec3 min_p,
                           Vec3 max_p,
                           f32 r,
                           f32 g,
                           f32 b);

    void draw_3d_line(const Camera3D& cam,
                      Vec3 a,
                      Vec3 b,
                      f32 r,
                      f32 g,
                      f32 b_col);

    void draw_3d_sphere_wire(const Camera3D& cam,
                             Vec3 center,
                             f32 radius,
                             f32 r,
                             f32 g,
                             f32 b_col,
                             u32 segments = 16u);

    void draw_2d_line(const Camera2D& cam,
                      f32 x0,
                      f32 y0,
                      f32 x1,
                      f32 y1,
                      f32 r,
                      f32 g,
                      f32 b_col);

    void draw_ui_rect_screen(f32 x_px,
                             f32 y_px,
                             f32 w_px,
                             f32 h_px,
                             f32 r,
                             f32 g,
                             f32 b,
                             f32 a);

    void draw_ui_image_screen(f32 x,
                              f32 y,
                              f32 w,
                              f32 h,
                              u32 texture_id,
                              f32 u0,
                              f32 v0,
                              f32 u1,
                              f32 v1,
                              f32 r,
                              f32 g,
                              f32 b,
                              f32 a);

    void draw_ui_rounded_rect_screen(f32 x,
                                     f32 y,
                                     f32 w,
                                     f32 h,
                                     f32 radius,
                                     f32 r,
                                     f32 g,
                                     f32 b,
                                     f32 a,
                                     f32 border_thickness = 0.0f,
                                     f32 br = 1.0f,
                                     f32 bg = 1.0f,
                                     f32 bb = 1.0f,
                                     f32 ba = 0.0f);

    void draw_ui_circle_screen(f32 cx,
                               f32 cy,
                               f32 radius,
                               f32 r,
                               f32 g,
                               f32 b,
                               f32 a,
                               f32 fill_fraction = 1.0f);

    void draw_text_screen(f32 x_px,
                          f32 y_px,
                          f32 scale,
                          f32 r,
                          f32 g,
                          f32 b,
                          f32 a,
                          std::string_view text);

    void measure_text_px(std::string_view text,
                         f32 scale,
                         f32& out_w,
                         f32& out_h) const;

    void end_frame();

    bool present(bool vsync = true);
    bool readback_rgb24(std::vector<u8>& out_rgb24);
    bool save_png(const std::string& path_utf8);

    // Opaque pImpl forward-declaration (defined privately in engine/src/render/dx11_internal.hpp).
    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Keyframe Strip (side-by-side PNG contact sheet for Vision AI agents)
// ============================================================================

class KeyframeStrip {
public:
    void init(u32 frame_w, u32 frame_h, u32 max_frames);
    void push_frame(const u8* rgb24);
    void clear() noexcept;

    u32 frame_count() const noexcept { return frame_count_; }
    u32 frame_width() const noexcept { return frame_w_; }
    u32 frame_height() const noexcept { return frame_h_; }
    u32 max_frames() const noexcept { return max_frames_; }

    bool save_png(const std::string& path_utf8) const;

private:
    u32 frame_w_ = 0;
    u32 frame_h_ = 0;
    u32 max_frames_ = 0;
    u32 frame_count_ = 0;
    std::vector<u8> pixels_;
};

}  // namespace geai::gpu
