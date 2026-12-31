#pragma once

#include "geai/gpu_renderer.hpp"

#include "font_atlas.hpp"
#include "shaders_hlsl.hpp"

#include "geai/image.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if GEAI_PLATFORM_WINDOWS
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <d3d11.h>
    #include <d3dcompiler.h>
    #include <dxgi.h>
    #include <wrl/client.h>

    #pragma comment(lib, "d3d11.lib")
    #pragma comment(lib, "dxgi.lib")
    #pragma comment(lib, "d3dcompiler.lib")
#endif

namespace geai::gpu {

// ============================================================================
// Vertex Layout Assertions & Renderer Constants
// ============================================================================

static_assert(sizeof(Quad2D) == 64, "Quad2D layout must match vertex input layout");
static_assert(offsetof(Quad2D, x) == 0, "Quad2D::x offset");
static_assert(offsetof(Quad2D, w) == 8, "Quad2D::w offset");
static_assert(offsetof(Quad2D, rotation) == 16, "Quad2D::rotation offset");
static_assert(offsetof(Quad2D, r) == 20, "Quad2D::r offset");
static_assert(offsetof(Quad2D, emissive) == 36, "Quad2D::emissive offset");
static_assert(offsetof(Quad2D, texture_id) == 40, "Quad2D::texture_id offset");
static_assert(offsetof(Quad2D, u0) == 44, "Quad2D::u0 offset");
static_assert(offsetof(Quad2D, blend) == 60, "Quad2D::blend offset");

static_assert(sizeof(MeshVertex3D) == 48, "MeshVertex3D layout must match vertex input layout");
static_assert(offsetof(MeshVertex3D, px) == 0, "MeshVertex3D::px offset");
static_assert(offsetof(MeshVertex3D, nx) == 12, "MeshVertex3D::nx offset");
static_assert(offsetof(MeshVertex3D, r) == 24, "MeshVertex3D::r offset");
static_assert(offsetof(MeshVertex3D, u) == 40, "MeshVertex3D::u offset");

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr u32 kMaxRenderTargetDim = 16384u;
inline constexpr u64 kMaxTextureBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr u32 kShadowCascadeCount = 3u;
inline constexpr u32 kShadowCascadeSize = 1024u;
inline constexpr u32 kShadowAtlasWidth = kShadowCascadeSize * kShadowCascadeCount;
inline constexpr u32 kShadowAtlasHeight = kShadowCascadeSize;
inline constexpr u32 kShadowMapSize = kShadowCascadeSize;

// ============================================================================
// Left-Handed Vector / Matrix Helpers (Shared Across 3D & Light Passes)
// ============================================================================

inline Vec3 vec3_sub(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline f32 vec3_dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 vec3_cross(Vec3 a, Vec3 b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline Vec3 vec3_normalize(Vec3 v) noexcept {
    const f32 len_sq = vec3_dot(v, v);
    if (len_sq <= 1e-12f) {
        return {0.0f, 1.0f, 0.0f};
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    return {v.x * inv_len, v.y * inv_len, v.z * inv_len};
}

inline Vec3 safe_right_axis(Vec3 up, Vec3 z_axis) noexcept {
    Vec3 raw_x = vec3_cross(up, z_axis);
    if (vec3_dot(raw_x, raw_x) <= 1e-10f) {
        const Vec3 alt_up = (std::fabs(z_axis.y) > 0.98f)
                                ? Vec3{0.0f, 0.0f, 1.0f}
                                : Vec3{0.0f, 1.0f, 0.0f};
        raw_x = vec3_cross(alt_up, z_axis);
    }
    return vec3_normalize(raw_x);
}

inline Mat4 mat4_look_at_lh(Vec3 eye, Vec3 target, Vec3 up) noexcept {
    const Vec3 z_axis = vec3_normalize(vec3_sub(target, eye));
    const Vec3 x_axis = safe_right_axis(up, z_axis);
    const Vec3 y_axis = vec3_cross(z_axis, x_axis);

    Mat4 out{};
    out.m[0] = x_axis.x;
    out.m[4] = x_axis.y;
    out.m[8] = x_axis.z;
    out.m[12] = -vec3_dot(x_axis, eye);

    out.m[1] = y_axis.x;
    out.m[5] = y_axis.y;
    out.m[9] = y_axis.z;
    out.m[13] = -vec3_dot(y_axis, eye);

    out.m[2] = z_axis.x;
    out.m[6] = z_axis.y;
    out.m[10] = z_axis.z;
    out.m[14] = -vec3_dot(z_axis, eye);

    out.m[15] = 1.0f;
    return out;
}

inline Mat4 mat4_perspective_fov_lh(f32 fov_deg, f32 aspect, f32 near_z, f32 far_z) noexcept {
    const f32 fov_rad = fov_deg * (kPi / 180.0f);
    const f32 y_scale = 1.0f / std::tan(fov_rad * 0.5f);
    const f32 x_scale = y_scale / (aspect > 1e-5f ? aspect : 1.0f);
    const f32 span = far_z - near_z;
    const f32 q = span > 1e-5f ? (far_z / span) : 1.0f;

    Mat4 out{};
    out.m[0] = x_scale;
    out.m[5] = y_scale;
    out.m[10] = q;
    out.m[11] = 1.0f;
    out.m[14] = -q * near_z;
    return out;
}

inline Mat4 mat4_ortho_lh(f32 width, f32 height, f32 near_z, f32 far_z) noexcept {
    const f32 inv_w = (width > 1e-5f) ? (2.0f / width) : 1.0f;
    const f32 inv_h = (height > 1e-5f) ? (2.0f / height) : 1.0f;
    const f32 span = far_z - near_z;
    const f32 inv_d = (span > 1e-5f) ? (1.0f / span) : 1.0f;

    Mat4 out{};
    out.m[0] = inv_w;
    out.m[5] = inv_h;
    out.m[10] = inv_d;
    out.m[14] = -near_z * inv_d;
    out.m[15] = 1.0f;
    return out;
}

#if GEAI_PLATFORM_WINDOWS

using Microsoft::WRL::ComPtr;

// ============================================================================
// GPU Constant Buffers & Vertex Types
// ============================================================================

struct GpuPointLight {
    f32 pos_x = 0.0f;
    f32 pos_y = 0.0f;
    f32 radius = 1.0f;
    f32 intensity = 0.0f;
    f32 r = 0.0f;
    f32 g = 0.0f;
    f32 b = 0.0f;
    f32 pad = 0.0f;
};

struct GpuOccluder2D {
    f32 min_x = 0.0f;
    f32 min_y = 0.0f;
    f32 max_x = 0.0f;
    f32 max_y = 0.0f;
};

struct alignas(16) SceneCB {
    f32 cam_center_x = 0.0f;
    f32 cam_center_y = 0.0f;
    f32 cam_view_w = 32.0f;
    f32 cam_view_h = 18.0f;

    f32 ambient_intensity = 0.18f;
    f32 light_count = 0.0f;
    f32 inv_width = 1.0f / 640.0f;
    f32 inv_height = 1.0f / 360.0f;

    GpuPointLight lights[kMaxPointLights]{};

    f32 occluder_count = 0.0f;
    f32 occ_pad0 = 0.0f;
    f32 occ_pad1 = 0.0f;
    f32 occ_pad2 = 0.0f;
    GpuOccluder2D occluders[kMaxOccluders2D]{};
};

struct DebugVertex {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 r = 0.0f;
    f32 g = 1.0f;
    f32 b = 0.0f;
};

struct DebugVertex3D {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
    f32 r = 0.0f;
    f32 g = 1.0f;
    f32 b = 0.0f;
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

struct HudCmd {
    enum class Kind : u8 {
        Rect = 0,
        Text = 1,
        Triangles = 2,
    };
    Kind kind = Kind::Rect;
    usize index = 0u;
};

struct UiTriBatch {
    usize first_vertex = 0u;
    usize vertex_count = 0u;
};

struct GpuPointLight3D {
    f32 pos_x = 0.0f;
    f32 pos_y = 0.0f;
    f32 pos_z = 0.0f;
    f32 radius = 1.0f;
    f32 r = 0.0f;
    f32 g = 0.0f;
    f32 b = 0.0f;
    f32 intensity = 0.0f;
};

struct alignas(16) MeshCB {
    Mat4 model{};
    Mat4 view_proj{};
    Mat4 light_view_proj{};
    f32 light_dir_x = 0.4f;
    f32 light_dir_y = 0.8f;
    f32 light_dir_z = -0.4f;
    f32 ambient = 0.22f;
    f32 point_light_count = 0.0f;
    f32 cam_pos_x = 0.0f;
    f32 cam_pos_y = 0.0f;
    f32 cam_pos_z = 0.0f;
    f32 fog_r = 0.04f;
    f32 fog_g = 0.05f;
    f32 fog_b = 0.09f;
    f32 fog_enabled = 0.0f;
    f32 fog_start = 14.0f;
    f32 fog_end = 55.0f;
    f32 pbr_roughness = 0.36f;
    f32 pbr_metallic = 0.15f;
    f32 pbr_emissive = 0.0f;
    f32 pbr_normal_scale = 1.0f;
    f32 has_normal_map = 0.0f;
    f32 has_orm_map = 0.0f;
    f32 shadow_enabled = 0.0f;
    f32 shadow_bias = 0.0025f;
    f32 shadow_strength = 0.72f;
    f32 inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
    f32 has_emissive_map = 0.0f;
    f32 alpha_cutoff = -1.0f;
    f32 debug_view_mode = 0.0f;
    f32 pbr_alpha_mode = 0.0f;
    f32 uv_scale_x = 1.0f;
    f32 uv_scale_y = 1.0f;
    f32 uv_offset_x = 0.0f;
    f32 uv_offset_y = 0.0f;
    f32 shading_mode = 0.0f;
    f32 outline_width = 0.0f;
    f32 outline_extrude = 0.0f;
    f32 shading_pad1 = 0.0f;
    GpuPointLight3D point_lights[kMaxPointLights3D]{};
    f32 dir_light_r = 1.0f;
    f32 dir_light_g = 1.0f;
    f32 dir_light_b = 1.0f;
    f32 dir_light_pad = 0.0f;
    f32 sky_zenith_r = 0.16f;
    f32 sky_zenith_g = 0.24f;
    f32 sky_zenith_b = 0.38f;
    f32 sky_zenith_pad = 0.0f;
    f32 sky_horizon_r = 0.35f;
    f32 sky_horizon_g = 0.40f;
    f32 sky_horizon_b = 0.48f;
    f32 sky_horizon_pad = 0.0f;
    f32 sky_ground_r = 0.10f;
    f32 sky_ground_g = 0.10f;
    f32 sky_ground_b = 0.12f;
    f32 sky_ground_pad = 0.0f;
    // 3-cascade directional shadow atlas metadata (cascade 0 reuses light_view_proj)
    Mat4 shadow_vp_c1{};
    Mat4 shadow_vp_c2{};
    f32 active_cascades = 1.0f;
    f32 inv_shadow_atlas_w = 1.0f / static_cast<f32>(kShadowAtlasWidth);
    f32 shadow_half_c0 = 32.0f;
    f32 shadow_half_c1 = 32.0f;
};
static_assert(sizeof(MeshCB) % 16 == 0, "MeshCB must be 16-byte aligned");

struct GpuSpotLight3D {
    f32 pos_x = 0.0f;
    f32 pos_y = 0.0f;
    f32 pos_z = 0.0f;
    f32 range = 16.0f;
    f32 dir_x = 0.0f;
    f32 dir_y = -1.0f;
    f32 dir_z = 0.0f;
    f32 inner_cos = 0.90f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 outer_cos = 0.75f;
    f32 intensity = 0.0f;
    f32 pad0 = 0.0f;
    f32 pad1 = 0.0f;
    f32 pad2 = 0.0f;
};

struct alignas(16) SpotLightsCB {
    f32 spot_count = 0.0f;
    f32 pad0 = 0.0f;
    f32 pad1 = 0.0f;
    f32 pad2 = 0.0f;
    GpuSpotLight3D spot_lights[kMaxSpotLights3D]{};
};
static_assert(sizeof(SpotLightsCB) % 16 == 0, "SpotLightsCB must be 16-byte aligned");

struct alignas(16) SkyCB {
    f32 cam_fwd_x = 0.0f, cam_fwd_y = 0.0f, cam_fwd_z = 1.0f, tan_half_fov = 0.577f;
    f32 cam_right_x = 1.0f, cam_right_y = 0.0f, cam_right_z = 0.0f, aspect = 1.777f;
    f32 cam_up_x = 0.0f, cam_up_y = 1.0f, cam_up_z = 0.0f, pad0 = 0.0f;
    f32 zenith_r = 0.08f, zenith_g = 0.18f, zenith_b = 0.42f, pad1 = 0.0f;
    f32 horizon_r = 0.52f, horizon_g = 0.68f, horizon_b = 0.88f, pad2 = 0.0f;
    f32 ground_r = 0.14f, ground_g = 0.16f, ground_b = 0.19f, pad3 = 0.0f;
    f32 sun_dir_x = 0.4f, sun_dir_y = 0.7f, sun_dir_z = -0.5f, sun_intensity = 2.2f;
    f32 sun_r = 1.0f, sun_g = 0.94f, sun_b = 0.82f, pad4 = 0.0f;
};

struct alignas(16) BillboardCB {
    Mat4 view_proj{};
    f32 cam_right_x = 1.0f, cam_right_y = 0.0f, cam_right_z = 0.0f, has_texture = 0.0f;
    f32 cam_up_x = 0.0f, cam_up_y = 1.0f, cam_up_z = 0.0f, pad1 = 0.0f;
};

struct GpuBillboard3D {
    f32 x = 0.0f, y = 0.0f, z = 0.0f, size = 1.0f;
    f32 r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;
    f32 emissive = 0.0f, rotation = 0.0f, soft_fade = 0.0f;
    f32 u0 = 0.0f, v0 = 0.0f, u1 = 1.0f, v1 = 1.0f;
};

struct alignas(16) PostCB {
    // params0: time_sec, exposure, bloom_intensity, vignette
    f32 time_sec = 0.0f;
    f32 exposure = 1.15f;
    f32 bloom_intensity = 0.65f;
    f32 vignette = 0.25f;

    // params1: inv_width, inv_height, bloom_threshold, enable_bloom
    f32 inv_width = 1.0f / 640.0f;
    f32 inv_height = 1.0f / 360.0f;
    f32 bloom_threshold = 0.85f;
    f32 enable_bloom = 1.0f;

    // params2: ssao_strength, saturation, contrast, temperature
    f32 ssao_strength = 0.32f;
    f32 saturation = 1.0f;
    f32 contrast = 1.0f;
    f32 temperature = 0.0f;

    // params3: chromatic_aberration, film_grain, debug_bypass, sharpen_strength
    f32 chromatic_aberration = 0.0f;
    f32 film_grain = 0.0f;
    f32 pad0 = 0.0f;
    f32 sharpen_strength = 0.22f;

    // params4: cam_near_z, cam_far_z, pad2, pad3
    f32 cam_near_z = 0.1f;
    f32 cam_far_z = 200.0f;
    f32 pad2 = 0.0f;
    f32 pad3 = 0.0f;

    // params5: tonemap_mode, dof_focus_dist, dof_aperture, god_rays_intensity
    f32 tonemap_mode = 0.0f;
    f32 dof_focus_dist = 0.0f;
    f32 dof_aperture = 0.0f;
    f32 god_rays_intensity = 0.0f;

    // params6: sun_screen_x, sun_screen_y, sun_visible, sun_pad
    f32 sun_screen_x = 0.5f;
    f32 sun_screen_y = 0.5f;
    f32 sun_visible = 0.0f;
    f32 sun_pad = 0.0f;
};
static_assert(sizeof(PostCB) % 16 == 0, "PostCB must be 16-byte aligned");

struct alignas(16) BonePaletteCB {
    Mat4 bones[kMaxBones]{};
};

struct alignas(16) WaterCB {
    Mat4 view_proj{};
    f32 cam_pos_x = 0.0f, cam_pos_y = 0.0f, cam_pos_z = 0.0f, time_sec = 0.0f;
    f32 wave_amp = 0.18f, wave_freq = 0.45f, alpha = 0.86f, pad0 = 0.0f;
    f32 shallow_r = 0.08f, shallow_g = 0.48f, shallow_b = 0.56f, pad1 = 0.0f;
    f32 deep_r = 0.02f, deep_g = 0.12f, deep_b = 0.24f, pad2 = 0.0f;
    f32 sun_dir_x = 0.4f, sun_dir_y = 0.8f, sun_dir_z = -0.4f, pad3 = 0.0f;
};

struct alignas(16) BlurCB {
    f32 dir_x = 1.0f;
    f32 dir_y = 0.0f;
    f32 inv_bloom_w = 1.0f / 320.0f;
    f32 inv_bloom_h = 1.0f / 180.0f;
};

struct alignas(16) HudCB {
    f32 inv_width = 1.0f / 640.0f;
    f32 inv_height = 1.0f / 360.0f;
    f32 pad0 = 0.0f;
    f32 pad1 = 0.0f;
};

struct TextVertex {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 u = 0.0f;
    f32 v = 0.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
};

struct TextureEntry {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    bool pixel_art = true;
    bool alive = false;
};

// ============================================================================
// Shared D3D11 Helpers
// ============================================================================

inline std::string blob_to_string(ID3DBlob* blob) {
    if (!blob || !blob->GetBufferPointer() || blob->GetBufferSize() == 0) {
        return {};
    }
    return std::string(static_cast<const char*>(blob->GetBufferPointer()), blob->GetBufferSize());
}

inline bool compile_hlsl_blob(const std::string& source,
                              const char* entry_point,
                              const char* profile,
                              ComPtr<ID3DBlob>& out_blob,
                              std::string& out_error) {
    ComPtr<ID3DBlob> err_blob;
    const UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
    const HRESULT hr = D3DCompile(source.data(),
                                  source.size(),
                                  nullptr,
                                  nullptr,
                                  nullptr,
                                  entry_point,
                                  profile,
                                  flags,
                                  0u,
                                  out_blob.GetAddressOf(),
                                  err_blob.GetAddressOf());
    if (FAILED(hr)) {
        out_error = blob_to_string(err_blob.Get());
        if (out_error.empty()) {
            out_error = "D3DCompile failed with HRESULT " + std::to_string(static_cast<long>(hr));
        }
        return false;
    }
    out_error.clear();
    return true;
}

inline std::string hr_message(const char* prefix, HRESULT hr) {
    return std::string(prefix) + " (HRESULT=" + std::to_string(static_cast<long>(hr)) + ")";
}

inline bool ensure_dynamic_buffer(ID3D11Device* device,
                                  ComPtr<ID3D11Buffer>& buf,
                                  usize& capacity_bytes,
                                  usize required_bytes,
                                  UINT bind_flags) {
    if (required_bytes == 0) {
        return true;
    }
    const usize max_u32 = static_cast<usize>(std::numeric_limits<UINT>::max());
    if (required_bytes > max_u32) {
        return false;
    }
    if (buf && capacity_bytes >= required_bytes) {
        return true;
    }
    const usize doubled = (capacity_bytes <= (max_u32 / 2u)) ? (capacity_bytes * 2u) : max_u32;
    const usize new_cap = std::max(required_bytes, doubled);
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = static_cast<UINT>(new_cap);
    desc.Usage = D3D11_USAGE_DYNAMIC;
    desc.BindFlags = bind_flags;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

    ComPtr<ID3D11Buffer> new_buf;
    if (FAILED(device->CreateBuffer(&desc, nullptr, new_buf.GetAddressOf()))) {
        return false;
    }
    buf = std::move(new_buf);
    capacity_bytes = new_cap;
    return true;
}

#endif  // GEAI_PLATFORM_WINDOWS

// ============================================================================
// Dx11Renderer::Impl — Shared Private State & Subsystem Entry Points
// ============================================================================

struct Dx11Renderer::Impl {
    // Frame / viewport / render state
    bool initialized = false;
    bool headless = true;
    bool frame_finalized = true;
    u32 width = 0;
    u32 height = 0;
    u32 vp_x = 0;
    u32 vp_y = 0;
    u32 vp_width = 0;
    u32 vp_height = 0;
    u32 bloom_width = 0;
    u32 bloom_height = 0;
    u32 bloom_q_width = 0;
    u32 bloom_q_height = 0;

    // Public configuration & per-frame queues
    GpuFrameStats stats{};
    PostProcessConfig post_cfg{};
    Fog3D fog_3d{};
    Skybox3D skybox_3d{};
    ShadowConfig3D shadow_cfg{};
    DirectionalLight3D dir_light_cfg{};
    DebugViewMode debug_view_mode = DebugViewMode::Lit;
    bool wireframe_3d = false;
    Mat4 light_view_proj = Mat4::identity();
    Mat4 shadow_vp_cascades[kShadowCascadeCount] = {Mat4::identity(), Mat4::identity(), Mat4::identity()};
    f32 shadow_cascade_half_sizes[kShadowCascadeCount] = {32.0f, 32.0f, 32.0f};
    u32 active_shadow_cascades = 1u;
    bool shadow_map_valid = false;
    std::vector<SpotLight3D> spot_lights_3d;
    std::vector<TextDraw> pending_texts;
    std::vector<UiRectDraw> pending_ui_rects;
    std::vector<UiTriBatch> pending_ui_tri_batches;
    std::vector<TextVertex> pending_ui_tris;
    std::vector<HudCmd> pending_hud_cmds;
    f32 last_cam_near_z = 0.1f;
    f32 last_cam_far_z = 200.0f;
    Mat4 last_cam_view_proj = Mat4::identity();
    Vec3 last_cam_pos{};
    bool has_last_3d_cam = false;

#if GEAI_PLATFORM_WINDOWS
    // Core D3D11 device & swap chain
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<IDXGISwapChain> swap_chain;

    // Size-dependent render targets (HDR scene, 2-level bloom pyramid, depth, staging)
    ComPtr<ID3D11Texture2D> rt_tex;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11Texture2D> hdr_tex;
    ComPtr<ID3D11RenderTargetView> hdr_rtv;
    ComPtr<ID3D11ShaderResourceView> hdr_srv;
    ComPtr<ID3D11Texture2D> bloom_a_tex;
    ComPtr<ID3D11RenderTargetView> bloom_a_rtv;
    ComPtr<ID3D11ShaderResourceView> bloom_a_srv;
    ComPtr<ID3D11Texture2D> bloom_b_tex;
    ComPtr<ID3D11RenderTargetView> bloom_b_rtv;
    ComPtr<ID3D11ShaderResourceView> bloom_b_srv;
    ComPtr<ID3D11Texture2D> bloom_q_a_tex;
    ComPtr<ID3D11RenderTargetView> bloom_q_a_rtv;
    ComPtr<ID3D11ShaderResourceView> bloom_q_a_srv;
    ComPtr<ID3D11Texture2D> bloom_q_b_tex;
    ComPtr<ID3D11RenderTargetView> bloom_q_b_rtv;
    ComPtr<ID3D11ShaderResourceView> bloom_q_b_srv;
    ComPtr<ID3D11Texture2D> depth_tex;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11ShaderResourceView> depth_srv;
    ComPtr<ID3D11Texture2D> staging_tex;

    // Built-in textures, font atlas, samplers & texture registry
    ComPtr<ID3D11Texture2D> white_tex;
    ComPtr<ID3D11ShaderResourceView> white_srv;
    detail::FontAtlas font_atlas;
    ComPtr<ID3D11Texture2D> font_tex;
    ComPtr<ID3D11ShaderResourceView> font_srv;
    ComPtr<ID3D11SamplerState> sampler_point_clamp;
    ComPtr<ID3D11SamplerState> sampler_linear_clamp;
    ComPtr<ID3D11SamplerState> sampler_point_wrap;
    ComPtr<ID3D11SamplerState> sampler_linear_wrap;
    ComPtr<ID3D11SamplerState> sampler_aniso_wrap;
    std::vector<TextureEntry> textures;

    // 2D instanced quad pipeline
    ComPtr<ID3D11VertexShader> quad_vs;
    ComPtr<ID3D11PixelShader> default_quad_ps;
    ComPtr<ID3D11PixelShader> custom_quad_ps;
    ComPtr<ID3D11InputLayout> quad_layout;
    ComPtr<ID3D11Buffer> scene_cb;
    ComPtr<ID3D11Buffer> quad_vb;
    usize quad_vb_cap = 0;

    // 2D debug line pipeline (persistent CPU buffer to avoid per-frame alloc)
    ComPtr<ID3D11VertexShader> debug_vs;
    ComPtr<ID3D11PixelShader> debug_ps;
    ComPtr<ID3D11InputLayout> debug_layout;
    ComPtr<ID3D11Buffer> debug_vb;
    usize debug_vb_cap = 0;
    std::vector<DebugVertex> debug_verts;

    // 3D debug line pipeline
    ComPtr<ID3D11VertexShader> debug3d_vs;
    ComPtr<ID3D11InputLayout> debug3d_layout;
    ComPtr<ID3D11Buffer> debug3d_vb;
    usize debug3d_vb_cap = 0;

    // 3D lit PBR mesh pipeline (static, instanced, skinned & shadow casters)
    ComPtr<ID3D11VertexShader> mesh_vs;
    ComPtr<ID3D11VertexShader> mesh_inst_vs;
    ComPtr<ID3D11VertexShader> mesh_skinned_vs;
    ComPtr<ID3D11VertexShader> shadow_vs;
    ComPtr<ID3D11VertexShader> shadow_inst_vs;
    ComPtr<ID3D11VertexShader> shadow_skinned_vs;
    ComPtr<ID3D11PixelShader> mesh_ps;
    ComPtr<ID3D11InputLayout> mesh_layout;
    ComPtr<ID3D11InputLayout> mesh_inst_layout;
    ComPtr<ID3D11InputLayout> mesh_skinned_layout;
    ComPtr<ID3D11InputLayout> shadow_skinned_layout;
    ComPtr<ID3D11Buffer> mesh_cb;
    ComPtr<ID3D11Buffer> spot_lights_cb;
    ComPtr<ID3D11Buffer> bone_cb;
    ComPtr<ID3D11Buffer> mesh_vb;
    usize mesh_vb_cap = 0;
    ComPtr<ID3D11Buffer> mesh_skinned_vb;
    usize mesh_skinned_vb_cap = 0;
    ComPtr<ID3D11Buffer> mesh_ib;
    usize mesh_ib_cap = 0;
    ComPtr<ID3D11Buffer> mesh_inst_vb;
    usize mesh_inst_vb_cap = 0;

    // 3D Shadow Map (2048x2048 D32_FLOAT + PCF comparison sampler)
    ComPtr<ID3D11Texture2D> shadow_tex;
    ComPtr<ID3D11DepthStencilView> shadow_dsv;
    ComPtr<ID3D11ShaderResourceView> shadow_srv;
    ComPtr<ID3D11SamplerState> sampler_shadow_pcf;

    // 3D Procedural Skybox, Billboards & Gerstner Water
    ComPtr<ID3D11PixelShader> skybox_ps;
    ComPtr<ID3D11Buffer> sky_cb;
    ComPtr<ID3D11VertexShader> bb_vs;
    ComPtr<ID3D11PixelShader> bb_ps;
    ComPtr<ID3D11InputLayout> bb_layout;
    ComPtr<ID3D11Buffer> bb_cb;
    ComPtr<ID3D11Buffer> bb_vb;
    usize bb_vb_cap = 0;
    ComPtr<ID3D11VertexShader> water_vs;
    ComPtr<ID3D11PixelShader> water_ps;
    ComPtr<ID3D11Buffer> water_cb;
    ComPtr<ID3D11DepthStencilState> depth_read_only_state;

    // Post-processing / bloom pyramid pipeline
    ComPtr<ID3D11VertexShader> fs_vs;
    ComPtr<ID3D11PixelShader> bloom_bright_ps;
    ComPtr<ID3D11PixelShader> bloom_blur_ps;
    ComPtr<ID3D11PixelShader> default_post_ps;
    ComPtr<ID3D11PixelShader> custom_post_ps;
    ComPtr<ID3D11Buffer> post_cb;
    ComPtr<ID3D11Buffer> blur_cb;

    // HUD bitmap text & UI rect pipeline
    ComPtr<ID3D11VertexShader> hud_vs;
    ComPtr<ID3D11PixelShader> hud_ps;
    ComPtr<ID3D11InputLayout> hud_layout;
    ComPtr<ID3D11Buffer> hud_cb;
    ComPtr<ID3D11Buffer> hud_vb;
    usize hud_vb_cap = 0;
    std::vector<TextVertex> hud_verts;

    // Shared pipeline states
    ComPtr<ID3D11BlendState> alpha_blend_state;
    ComPtr<ID3D11BlendState> additive_blend_state;
    ComPtr<ID3D11BlendState> opaque_blend_state;
    ComPtr<ID3D11DepthStencilState> depth_disabled_state;
    ComPtr<ID3D11DepthStencilState> depth_enabled_state;
    ComPtr<ID3D11RasterizerState> rast_no_cull;
    ComPtr<ID3D11RasterizerState> rast_cull_back;
    ComPtr<ID3D11RasterizerState> rast_cull_front;
    ComPtr<ID3D11RasterizerState> rast_wireframe;
    ComPtr<ID3D11RasterizerState> rast_shadow;

    // GPU frame timer queries (3-frame ring buffer)
    static constexpr u32 kGpuTimerRingSize = 3u;
    ComPtr<ID3D11Query> query_disjoint[kGpuTimerRingSize];
    ComPtr<ID3D11Query> query_ts_begin[kGpuTimerRingSize];
    ComPtr<ID3D11Query> query_ts_end[kGpuTimerRingSize];
    bool gpu_timer_supported = false;
    bool gpu_timer_active = false;
    u32 gpu_timer_active_slot = 0u;
    u64 query_frame_count = 0u;

    // Inline texture & state lookup helpers
    bool is_texture_valid(u32 tex_id) const noexcept {
        if (tex_id == 0u) {
            return false;
        }
        const usize idx = static_cast<usize>(tex_id - 1u);
        return idx < textures.size() && textures[idx].alive && textures[idx].srv != nullptr;
    }

    ID3D11ShaderResourceView* resolve_texture_srv(u32 tex_id) const noexcept {
        if (is_texture_valid(tex_id)) {
            return textures[static_cast<usize>(tex_id - 1u)].srv.Get();
        }
        return white_srv.Get();
    }

    ID3D11SamplerState* resolve_texture_sampler(u32 tex_id) const noexcept {
        if (is_texture_valid(tex_id)) {
            const usize idx = static_cast<usize>(tex_id - 1u);
            return textures[idx].pixel_art ? sampler_point_clamp.Get() : sampler_linear_clamp.Get();
        }
        return sampler_linear_clamp.Get();
    }

    ID3D11SamplerState* resolve_texture_sampler_wrap(u32 tex_id) const noexcept {
        if (is_texture_valid(tex_id)) {
            const usize idx = static_cast<usize>(tex_id - 1u);
            return textures[idx].pixel_art ? sampler_point_wrap.Get() : sampler_aniso_wrap.Get();
        }
        return sampler_aniso_wrap.Get();
    }

    ID3D11RasterizerState* resolve_3d_rasterizer(const Material3D& material) const noexcept {
        if (wireframe_3d || debug_view_mode == DebugViewMode::Wireframe) {
            return rast_wireframe.Get();
        }
        return material.double_sided ? rast_no_cull.Get() : rast_cull_back.Get();
    }

    void populate_sky_ibl(MeshCB& cb) const noexcept {
        if (skybox_3d.enabled) {
            cb.sky_zenith_r = skybox_3d.zenith_r;
            cb.sky_zenith_g = skybox_3d.zenith_g;
            cb.sky_zenith_b = skybox_3d.zenith_b;
            cb.sky_horizon_r = skybox_3d.horizon_r;
            cb.sky_horizon_g = skybox_3d.horizon_g;
            cb.sky_horizon_b = skybox_3d.horizon_b;
            cb.sky_ground_r = skybox_3d.ground_r;
            cb.sky_ground_g = skybox_3d.ground_g;
            cb.sky_ground_b = skybox_3d.ground_b;
        } else {
            cb.sky_zenith_r = 0.16f;
            cb.sky_zenith_g = 0.24f;
            cb.sky_zenith_b = 0.38f;
            cb.sky_horizon_r = 0.35f;
            cb.sky_horizon_g = 0.40f;
            cb.sky_horizon_b = 0.48f;
            cb.sky_ground_r = 0.10f;
            cb.sky_ground_g = 0.10f;
            cb.sky_ground_b = 0.12f;
        }
    }

    void populate_shadow_cb(MeshCB& cb) const noexcept {
        cb.light_view_proj = shadow_vp_cascades[0];
        cb.shadow_vp_c1 = shadow_vp_cascades[1];
        cb.shadow_vp_c2 = shadow_vp_cascades[2];
        cb.shadow_enabled = shadow_map_valid ? 1.0f : 0.0f;
        cb.shadow_bias = shadow_cfg.bias;
        cb.shadow_strength = shadow_cfg.strength;
        cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowCascadeSize);
        cb.active_cascades = static_cast<f32>(active_shadow_cascades);
        cb.inv_shadow_atlas_w = 1.0f / static_cast<f32>(kShadowAtlasWidth);
        cb.shadow_half_c0 = shadow_cascade_half_sizes[0];
        cb.shadow_half_c1 = shadow_cascade_half_sizes[1];
    }

    void record_last_3d_camera(const Camera3D& cam, const Mat4& view_proj) noexcept {
        last_cam_near_z = std::max(cam.near_z, 0.001f);
        last_cam_far_z = std::max(cam.far_z, last_cam_near_z + 0.1f);
        last_cam_view_proj = view_proj;
        last_cam_pos = cam.pos;
        has_last_3d_cam = true;
    }

    void unbind_ps_srvs() {
        ID3D11ShaderResourceView* nulls[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        context->PSSetShaderResources(0u, 5u, nulls);
    }

    // Defined in dx11_renderer.cpp (device/target lifecycle)
    void release_size_dependent_targets();
    bool create_hdr_target(u32 w,
                           u32 h,
                           ComPtr<ID3D11Texture2D>& out_tex,
                           ComPtr<ID3D11RenderTargetView>& out_rtv,
                           ComPtr<ID3D11ShaderResourceView>& out_srv,
                           std::string& out_error,
                           const char* label);
    bool create_size_dependent_targets(u32 w, u32 h, std::string& out_error);
    void reset();

    // Defined in dx11_renderer_2d.cpp (2D & HUD passes)
    void bind_quad_texture(u32 texture_id);
    void draw_pending_hud();

    // Defined in dx11_renderer_3d.cpp (3D PBR, shadows & debug lines)
    void draw_3d_lines_internal(const Camera3D& cam, const DebugVertex3D* verts, u32 vert_count);
    u32 upload_and_bind_spot_lights_ps();
    void draw_3d_mesh_instanced_internal(const Camera3D& cam,
                                         const MeshVertex3D* verts,
                                         u32 vert_count,
                                         const u32* indices,
                                         u32 index_count,
                                         const MeshInstance3D* instances,
                                         u32 instance_count,
                                         const Material3D& material,
                                         Vec3 light_dir,
                                         const PointLight3D* lights,
                                         u32 light_count,
                                         bool depth_write,
                                         bool clamp_albedo_sampler = false);
#endif  // GEAI_PLATFORM_WINDOWS
};

}  // namespace geai::gpu
