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
    #include <objbase.h>
    #include <wincodec.h>
    #include <wrl/client.h>

    #pragma comment(lib, "d3d11.lib")
    #pragma comment(lib, "dxgi.lib")
    #pragma comment(lib, "d3dcompiler.lib")
    #pragma comment(lib, "ole32.lib")
    #pragma comment(lib, "windowscodecs.lib")
#endif

namespace geai::gpu {

namespace {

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
inline constexpr u32 kShadowMapSize = 2048u;

// ============================================================================
// Left-handed vector / matrix helpers for 3D pass & OBJ loader
// ============================================================================

Vec3 vec3_sub(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

f32 vec3_dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 vec3_cross(Vec3 a, Vec3 b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

Vec3 vec3_normalize(Vec3 v) noexcept {
    const f32 len_sq = vec3_dot(v, v);
    if (len_sq <= 1e-12f) {
        return {0.0f, 1.0f, 0.0f};
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    return {v.x * inv_len, v.y * inv_len, v.z * inv_len};
}

Vec3 safe_right_axis(Vec3 up, Vec3 z_axis) noexcept {
    Vec3 raw_x = vec3_cross(up, z_axis);
    if (vec3_dot(raw_x, raw_x) <= 1e-10f) {
        const Vec3 alt_up = (std::fabs(z_axis.y) > 0.98f)
                                ? Vec3{0.0f, 0.0f, 1.0f}
                                : Vec3{0.0f, 1.0f, 0.0f};
        raw_x = vec3_cross(alt_up, z_axis);
    }
    return vec3_normalize(raw_x);
}

Mat4 mat4_look_at_lh(Vec3 eye, Vec3 target, Vec3 up) noexcept {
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

Mat4 mat4_perspective_fov_lh(f32 fov_deg, f32 aspect, f32 near_z, f32 far_z) noexcept {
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

Mat4 mat4_ortho_lh(f32 width, f32 height, f32 near_z, f32 far_z) noexcept {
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
    f32 pbr_pad2 = 0.0f;
    GpuPointLight3D point_lights[kMaxPointLights3D]{};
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
    f32 emissive = 0.0f;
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

    // params3: chromatic_aberration, film_grain, pad0, pad1
    f32 chromatic_aberration = 0.0f;
    f32 film_grain = 0.0f;
    f32 pad0 = 0.0f;
    f32 pad1 = 0.0f;
};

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

std::string blob_to_string(ID3DBlob* blob) {
    if (!blob || !blob->GetBufferPointer() || blob->GetBufferSize() == 0) {
        return {};
    }
    return std::string(static_cast<const char*>(blob->GetBufferPointer()), blob->GetBufferSize());
}

bool compile_hlsl_blob(const std::string& source,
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

std::string hr_message(const char* prefix, HRESULT hr) {
    return std::string(prefix) + " (HRESULT=" + std::to_string(static_cast<long>(hr)) + ")";
}

bool ensure_dynamic_buffer(ID3D11Device* device,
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

class ComInitGuard {
public:
    ComInitGuard() : hr_(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) {}
    ~ComInitGuard() {
        if (SUCCEEDED(hr_)) {
            CoUninitialize();
        }
    }
    ComInitGuard(const ComInitGuard&) = delete;
    ComInitGuard& operator=(const ComInitGuard&) = delete;
    bool ok() const noexcept { return SUCCEEDED(hr_) || hr_ == RPC_E_CHANGED_MODE; }

private:
    HRESULT hr_;
};

bool decode_image_memory_wic_rgba8(const u8* data,
                                   usize size,
                                   u32& out_width,
                                   u32& out_height,
                                   std::vector<u8>& out_rgba) {
    out_width = 0u;
    out_height = 0u;
    out_rgba.clear();
    if (data == nullptr || size == 0u || size > static_cast<usize>(kMaxTextureBytes)) {
        return false;
    }

    const ComInitGuard com;
    if (!com.ok()) {
        return false;
    }

    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICStream> stream;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICFormatConverter> converter;
    UINT w = 0u;
    UINT h = 0u;

    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.GetAddressOf()))) ||
        FAILED(factory->CreateStream(stream.GetAddressOf())) ||
        FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(data), static_cast<DWORD>(size))) ||
        FAILED(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand, decoder.GetAddressOf())) ||
        FAILED(decoder->GetFrame(0u, frame.GetAddressOf())) ||
        FAILED(frame->GetSize(&w, &h)) ||
        w == 0u || h == 0u || w > kMaxRenderTargetDim || h > kMaxRenderTargetDim) {
        return false;
    }

    const u64 total_bytes = static_cast<u64>(w) * static_cast<u64>(h) * 4ULL;
    if (total_bytes > kMaxTextureBytes || total_bytes > static_cast<u64>(std::numeric_limits<UINT>::max())) {
        return false;
    }

    if (FAILED(factory->CreateFormatConverter(converter.GetAddressOf())) ||
        FAILED(converter->Initialize(frame.Get(),
                                     GUID_WICPixelFormat32bppRGBA,
                                     WICBitmapDitherTypeNone,
                                     nullptr,
                                     0.0,
                                     WICBitmapPaletteTypeCustom))) {
        return false;
    }

    out_rgba.resize(static_cast<usize>(total_bytes));
    if (FAILED(converter->CopyPixels(nullptr, w * 4u, static_cast<UINT>(total_bytes), out_rgba.data()))) {
        out_rgba.clear();
        return false;
    }
    out_width = static_cast<u32>(w);
    out_height = static_cast<u32>(h);
    return true;
}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace

// ============================================================================
// Dx11Renderer::Impl
// ============================================================================

struct Dx11Renderer::Impl {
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
    GpuFrameStats stats{};
    PostProcessConfig post_cfg{};
    Fog3D fog_3d{};
    Skybox3D skybox_3d{};
    ShadowConfig3D shadow_cfg{};
    DebugViewMode debug_view_mode = DebugViewMode::Lit;
    bool wireframe_3d = false;
    Mat4 light_view_proj = Mat4::identity();
    bool shadow_map_valid = false;
    std::vector<SpotLight3D> spot_lights_3d;
    std::vector<TextDraw> pending_texts;
    std::vector<UiRectDraw> pending_ui_rects;

#if GEAI_PLATFORM_WINDOWS
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<IDXGISwapChain> swap_chain;

    // Size-dependent render targets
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

    // Built-in textures & samplers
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

    // 3D lit mesh pipeline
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

    // 3D Procedural Skybox & 3D Billboard Particles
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

    // Post-processing / bloom pipeline
    ComPtr<ID3D11VertexShader> fs_vs;
    ComPtr<ID3D11PixelShader> bloom_bright_ps;
    ComPtr<ID3D11PixelShader> bloom_blur_ps;
    ComPtr<ID3D11PixelShader> default_post_ps;
    ComPtr<ID3D11PixelShader> custom_post_ps;
    ComPtr<ID3D11Buffer> post_cb;
    ComPtr<ID3D11Buffer> blur_cb;

    // HUD bitmap text pipeline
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
    ComPtr<ID3D11RasterizerState> rast_wireframe;

    // GPU frame timer queries (3-frame ring buffer)
    static constexpr u32 kGpuTimerRingSize = 3u;
    ComPtr<ID3D11Query> query_disjoint[kGpuTimerRingSize];
    ComPtr<ID3D11Query> query_ts_begin[kGpuTimerRingSize];
    ComPtr<ID3D11Query> query_ts_end[kGpuTimerRingSize];
    bool gpu_timer_supported = false;
    bool gpu_timer_active = false;
    u32 gpu_timer_active_slot = 0u;
    u64 query_frame_count = 0u;

    void release_size_dependent_targets() {
        staging_tex.Reset();
        depth_srv.Reset();
        dsv.Reset();
        depth_tex.Reset();
        bloom_q_b_srv.Reset();
        bloom_q_b_rtv.Reset();
        bloom_q_b_tex.Reset();
        bloom_q_a_srv.Reset();
        bloom_q_a_rtv.Reset();
        bloom_q_a_tex.Reset();
        bloom_b_srv.Reset();
        bloom_b_rtv.Reset();
        bloom_b_tex.Reset();
        bloom_a_srv.Reset();
        bloom_a_rtv.Reset();
        bloom_a_tex.Reset();
        hdr_srv.Reset();
        hdr_rtv.Reset();
        hdr_tex.Reset();
        rtv.Reset();
        rt_tex.Reset();
    }

    bool create_hdr_target(u32 w,
                           u32 h,
                           ComPtr<ID3D11Texture2D>& out_tex,
                           ComPtr<ID3D11RenderTargetView>& out_rtv,
                           ComPtr<ID3D11ShaderResourceView>& out_srv,
                           std::string& out_error,
                           const char* label) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = w;
        desc.Height = h;
        desc.MipLevels = 1u;
        desc.ArraySize = 1u;
        desc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        desc.SampleDesc.Count = 1u;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

        HRESULT hr = device->CreateTexture2D(&desc, nullptr, out_tex.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message(label, hr);
            return false;
        }
        hr = device->CreateRenderTargetView(out_tex.Get(), nullptr, out_rtv.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message(label, hr);
            return false;
        }
        hr = device->CreateShaderResourceView(out_tex.Get(), nullptr, out_srv.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message(label, hr);
            return false;
        }
        return true;
    }

    bool create_size_dependent_targets(u32 w, u32 h, std::string& out_error) {
        HRESULT hr = E_FAIL;
        if (!headless && swap_chain) {
            hr = swap_chain->GetBuffer(0u,
                                       __uuidof(ID3D11Texture2D),
                                       reinterpret_cast<void**>(rt_tex.GetAddressOf()));
            if (FAILED(hr)) {
                out_error = hr_message("Failed to acquire swap chain backbuffer", hr);
                return false;
            }
        } else {
            D3D11_TEXTURE2D_DESC rt_desc{};
            rt_desc.Width = w;
            rt_desc.Height = h;
            rt_desc.MipLevels = 1u;
            rt_desc.ArraySize = 1u;
            rt_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            rt_desc.SampleDesc.Count = 1u;
            rt_desc.Usage = D3D11_USAGE_DEFAULT;
            rt_desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

            hr = device->CreateTexture2D(&rt_desc, nullptr, rt_tex.GetAddressOf());
            if (FAILED(hr)) {
                out_error = hr_message("Failed to create offscreen render target", hr);
                return false;
            }
        }

        hr = device->CreateRenderTargetView(rt_tex.Get(), nullptr, rtv.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message("Failed to create render target view", hr);
            return false;
        }

        // Offscreen HDR scene target
        if (!create_hdr_target(w, h, hdr_tex, hdr_rtv, hdr_srv, out_error, "Failed to create HDR render target")) {
            return false;
        }

        // Half-resolution bloom ping-pong targets
        const u32 bw = std::max(1u, w / 2u);
        const u32 bh = std::max(1u, h / 2u);
        if (!create_hdr_target(bw, bh, bloom_a_tex, bloom_a_rtv, bloom_a_srv, out_error, "Failed to create bloom A target") ||
            !create_hdr_target(bw, bh, bloom_b_tex, bloom_b_rtv, bloom_b_srv, out_error, "Failed to create bloom B target")) {
            return false;
        }

        // Quarter-resolution bloom ping-pong targets (wide cinematic halo)
        const u32 bqw = std::max(1u, bw / 2u);
        const u32 bqh = std::max(1u, bh / 2u);
        if (!create_hdr_target(bqw, bqh, bloom_q_a_tex, bloom_q_a_rtv, bloom_q_a_srv, out_error, "Failed to create bloom Q-A target") ||
            !create_hdr_target(bqw, bqh, bloom_q_b_tex, bloom_q_b_rtv, bloom_q_b_srv, out_error, "Failed to create bloom Q-B target")) {
            return false;
        }

        // Depth stencil texture (R24G8_TYPELESS) with DSV + SRV for depth-based SSAO
        D3D11_TEXTURE2D_DESC ds_desc{};
        ds_desc.Width = w;
        ds_desc.Height = h;
        ds_desc.MipLevels = 1u;
        ds_desc.ArraySize = 1u;
        ds_desc.Format = DXGI_FORMAT_R24G8_TYPELESS;
        ds_desc.SampleDesc.Count = 1u;
        ds_desc.Usage = D3D11_USAGE_DEFAULT;
        ds_desc.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;

        hr = device->CreateTexture2D(&ds_desc, nullptr, depth_tex.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message("Failed to create depth stencil texture", hr);
            return false;
        }
        D3D11_DEPTH_STENCIL_VIEW_DESC dsv_desc{};
        dsv_desc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        dsv_desc.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        hr = device->CreateDepthStencilView(depth_tex.Get(), &dsv_desc, dsv.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message("Failed to create depth stencil view", hr);
            return false;
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC dsrv_desc{};
        dsrv_desc.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        dsrv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        dsrv_desc.Texture2D.MipLevels = 1u;
        hr = device->CreateShaderResourceView(depth_tex.Get(), &dsrv_desc, depth_srv.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message("Failed to create depth shader resource view", hr);
            return false;
        }

        // CPU-readable staging texture for readback_rgb24
        D3D11_TEXTURE2D_DESC st_desc{};
        st_desc.Width = w;
        st_desc.Height = h;
        st_desc.MipLevels = 1u;
        st_desc.ArraySize = 1u;
        st_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        st_desc.SampleDesc.Count = 1u;
        st_desc.Usage = D3D11_USAGE_STAGING;
        st_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;

        hr = device->CreateTexture2D(&st_desc, nullptr, staging_tex.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message("Failed to create staging readback texture", hr);
            return false;
        }

        width = w;
        height = h;
        vp_x = 0u;
        vp_y = 0u;
        vp_width = w;
        vp_height = h;
        bloom_width = bw;
        bloom_height = bh;
        bloom_q_width = bqw;
        bloom_q_height = bqh;
        return true;
    }

    ID3D11RasterizerState* resolve_3d_rasterizer(const Material3D& material) const noexcept {
        if (wireframe_3d || debug_view_mode == DebugViewMode::Wireframe) {
            return rast_wireframe.Get();
        }
        return material.double_sided ? rast_no_cull.Get() : rast_cull_back.Get();
    }

    void draw_3d_lines_internal(const Camera3D& cam, const DebugVertex3D* verts, u32 vert_count) {
        if (!initialized || verts == nullptr || vert_count < 2u) {
            return;
        }
        const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(DebugVertex3D);
        if (!ensure_dynamic_buffer(device.Get(), debug3d_vb, debug3d_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER)) {
            return;
        }

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context->Map(debug3d_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            return;
        }
        std::memcpy(mapped.pData, verts, vb_bytes);
        context->Unmap(debug3d_vb.Get(), 0u);

        const f32 aspect = static_cast<f32>(std::max(vp_width, 1u)) / static_cast<f32>(std::max(vp_height, 1u));
        const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
        const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);

        MeshCB cb{};
        cb.model = Mat4::identity();
        cb.view_proj = Mat4::multiply(view, proj);
        if (FAILED(context->Map(mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            return;
        }
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        context->Unmap(mesh_cb.Get(), 0u);

        ID3D11RenderTargetView* target_rtv = hdr_rtv.Get();
        context->OMSetRenderTargets(1u, &target_rtv, dsv.Get());

        const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        context->OMSetBlendState(alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
        context->OMSetDepthStencilState(depth_enabled_state.Get(), 0u);
        context->RSSetState(rast_no_cull.Get());

        const UINT stride = sizeof(DebugVertex3D);
        const UINT offset = 0u;
        ID3D11Buffer* vbs[1] = {debug3d_vb.Get()};
        ID3D11Buffer* cbs[1] = {mesh_cb.Get()};

        context->IASetInputLayout(debug3d_layout.Get());
        context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
        context->VSSetConstantBuffers(0u, 1u, cbs);
        context->VSSetShader(debug3d_vs.Get(), nullptr, 0u);
        context->PSSetShader(debug_ps.Get(), nullptr, 0u);
        context->Draw(static_cast<UINT>(vert_count), 0u);

        frame_finalized = false;
    }

    bool is_texture_valid(u32 tex_id) const noexcept {
        if (tex_id == 0u) {
            return false;
        }
        const usize idx = static_cast<usize>(tex_id - 1u);
        return idx < textures.size() && textures[idx].alive && textures[idx].srv != nullptr;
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

    void bind_quad_texture(u32 texture_id) {
        ID3D11ShaderResourceView* srv = white_srv.Get();
        ID3D11SamplerState* samp = sampler_point_clamp.Get();
        if (texture_id != 0u) {
            const usize idx = static_cast<usize>(texture_id - 1u);
            if (idx < textures.size() && textures[idx].alive && textures[idx].srv) {
                srv = textures[idx].srv.Get();
                samp = textures[idx].pixel_art ? sampler_point_clamp.Get() : sampler_linear_clamp.Get();
            }
        }
        context->PSSetShaderResources(0u, 1u, &srv);
        context->PSSetSamplers(0u, 1u, &samp);
    }

    u32 upload_and_bind_spot_lights_ps() {
        if (!spot_lights_cb) {
            return 0u;
        }
        const u32 active_sl = std::min(static_cast<u32>(spot_lights_3d.size()), kMaxSpotLights3D);
        SpotLightsCB scb{};
        scb.spot_count = static_cast<f32>(active_sl);
        for (u32 i = 0u; i < active_sl; ++i) {
            const SpotLight3D& sl = spot_lights_3d[i];
            const Vec3 ndir = vec3_normalize(sl.dir);
            scb.spot_lights[i].pos_x = sl.pos.x;
            scb.spot_lights[i].pos_y = sl.pos.y;
            scb.spot_lights[i].pos_z = sl.pos.z;
            scb.spot_lights[i].range = sl.range;
            scb.spot_lights[i].dir_x = ndir.x;
            scb.spot_lights[i].dir_y = ndir.y;
            scb.spot_lights[i].dir_z = ndir.z;
            scb.spot_lights[i].inner_cos = sl.inner_cos;
            scb.spot_lights[i].r = sl.r;
            scb.spot_lights[i].g = sl.g;
            scb.spot_lights[i].b = sl.b;
            scb.spot_lights[i].outer_cos = sl.outer_cos;
            scb.spot_lights[i].intensity = sl.intensity;
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(context->Map(spot_lights_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &scb, sizeof(scb));
            context->Unmap(spot_lights_cb.Get(), 0u);
        }
        ID3D11Buffer* ps_spot_cb[1] = {spot_lights_cb.Get()};
        context->PSSetConstantBuffers(3u, 1u, ps_spot_cb);
        return active_sl;
    }

    void unbind_ps_srvs() {
        ID3D11ShaderResourceView* nulls[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        context->PSSetShaderResources(0u, 5u, nulls);
    }

    void draw_pending_ui_rects() {
        if (pending_ui_rects.empty() || !white_srv || !hud_vs || !hud_ps) {
            pending_ui_rects.clear();
            return;
        }

        hud_verts.clear();
        hud_verts.reserve(pending_ui_rects.size() * 6u);
        for (const UiRectDraw& rc : pending_ui_rects) {
            const f32 x0 = rc.x;
            const f32 y0 = rc.y;
            const f32 x1 = rc.x + rc.w;
            const f32 y1 = rc.y + rc.h;

            hud_verts.push_back(TextVertex{x0, y0, 0.0f, 0.0f, rc.r, rc.g, rc.b, rc.a});
            hud_verts.push_back(TextVertex{x1, y0, 1.0f, 0.0f, rc.r, rc.g, rc.b, rc.a});
            hud_verts.push_back(TextVertex{x1, y1, 1.0f, 1.0f, rc.r, rc.g, rc.b, rc.a});

            hud_verts.push_back(TextVertex{x0, y0, 0.0f, 0.0f, rc.r, rc.g, rc.b, rc.a});
            hud_verts.push_back(TextVertex{x1, y1, 1.0f, 1.0f, rc.r, rc.g, rc.b, rc.a});
            hud_verts.push_back(TextVertex{x0, y1, 0.0f, 1.0f, rc.r, rc.g, rc.b, rc.a});
        }
        pending_ui_rects.clear();

        if (hud_verts.empty()) {
            return;
        }

        const usize bytes = hud_verts.size() * sizeof(TextVertex);
        if (!ensure_dynamic_buffer(device.Get(), hud_vb, hud_vb_cap, bytes, D3D11_BIND_VERTEX_BUFFER)) {
            return;
        }

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context->Map(hud_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            return;
        }
        std::memcpy(mapped.pData, hud_verts.data(), bytes);
        context->Unmap(hud_vb.Get(), 0u);

        HudCB hcb{};
        hcb.inv_width = 1.0f / static_cast<f32>(std::max(width, 1u));
        hcb.inv_height = 1.0f / static_cast<f32>(std::max(height, 1u));
        if (FAILED(context->Map(hud_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            return;
        }
        std::memcpy(mapped.pData, &hcb, sizeof(hcb));
        context->Unmap(hud_cb.Get(), 0u);

        const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        context->OMSetBlendState(alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
        context->OMSetDepthStencilState(depth_disabled_state.Get(), 0u);
        context->RSSetState(rast_no_cull.Get());

        const UINT stride = sizeof(TextVertex);
        const UINT offset = 0u;
        ID3D11Buffer* vbs[1] = {hud_vb.Get()};
        ID3D11Buffer* cbs[1] = {hud_cb.Get()};
        ID3D11ShaderResourceView* srvs[1] = {white_srv.Get()};
        ID3D11SamplerState* samps[1] = {sampler_point_clamp.Get()};

        context->IASetInputLayout(hud_layout.Get());
        context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context->VSSetConstantBuffers(0u, 1u, cbs);
        context->VSSetShader(hud_vs.Get(), nullptr, 0u);
        context->PSSetShader(hud_ps.Get(), nullptr, 0u);
        context->PSSetShaderResources(0u, 1u, srvs);
        context->PSSetSamplers(0u, 1u, samps);
        context->Draw(static_cast<UINT>(hud_verts.size()), 0u);
    }

    void draw_pending_hud_text() {
        if (pending_texts.empty() || !font_srv || !hud_vs || !hud_ps) {
            pending_texts.clear();
            return;
        }

        hud_verts.clear();
        const f32 atlas_lh = std::max(font_atlas.line_height, 1.0f);
        const detail::GlyphInfo* space_glyph = font_atlas.find_glyph(static_cast<u32>(' '));

        for (const TextDraw& td : pending_texts) {
            const f32 s = std::max(td.scale, 0.25f);
            const f32 norm_s = s * (static_cast<f32>(detail::kGlyphH) / atlas_lh);
            const f32 line_h = static_cast<f32>(detail::kGlyphH + 2u) * s;
            const f32 tab_adv = (space_glyph && space_glyph->advance > 0.0f)
                                    ? (space_glyph->advance * norm_s * 4.0f)
                                    : (static_cast<f32>(detail::kGlyphW + 1u) * s * 4.0f);

            f32 cur_x = td.x;
            f32 cur_y = td.y;
            usize off = 0u;
            while (off < td.text.size()) {
                const u32 cp = detail::decode_utf8_next(td.text, off);
                if (cp == 0u || cp == static_cast<u32>('\r')) {
                    continue;
                }
                if (cp == static_cast<u32>('\n')) {
                    cur_x = td.x;
                    cur_y += line_h;
                    continue;
                }
                if (cp == static_cast<u32>('\t')) {
                    cur_x += tab_adv;
                    continue;
                }
                if (cp < 32u) {
                    continue;
                }
                const detail::GlyphInfo* g = font_atlas.find_glyph(cp);
                if (!g) {
                    continue;
                }
                if (g->width > 0.0f && g->height > 0.0f) {
                    const f32 x0 = cur_x + g->x_offset * norm_s;
                    const f32 y0 = cur_y + g->y_offset * norm_s;
                    const f32 x1 = x0 + g->width * norm_s;
                    const f32 y1 = y0 + g->height * norm_s;

                    hud_verts.push_back(TextVertex{x0, y0, g->u0, g->v0, td.r, td.g, td.b, td.a});
                    hud_verts.push_back(TextVertex{x1, y0, g->u1, g->v0, td.r, td.g, td.b, td.a});
                    hud_verts.push_back(TextVertex{x1, y1, g->u1, g->v1, td.r, td.g, td.b, td.a});

                    hud_verts.push_back(TextVertex{x0, y0, g->u0, g->v0, td.r, td.g, td.b, td.a});
                    hud_verts.push_back(TextVertex{x1, y1, g->u1, g->v1, td.r, td.g, td.b, td.a});
                    hud_verts.push_back(TextVertex{x0, y1, g->u0, g->v1, td.r, td.g, td.b, td.a});
                }
                cur_x += g->advance * norm_s;
            }
        }
        pending_texts.clear();

        if (hud_verts.empty()) {
            return;
        }

        const usize bytes = hud_verts.size() * sizeof(TextVertex);
        if (!ensure_dynamic_buffer(device.Get(), hud_vb, hud_vb_cap, bytes, D3D11_BIND_VERTEX_BUFFER)) {
            return;
        }

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context->Map(hud_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            return;
        }
        std::memcpy(mapped.pData, hud_verts.data(), bytes);
        context->Unmap(hud_vb.Get(), 0u);

        HudCB hcb{};
        hcb.inv_width = 1.0f / static_cast<f32>(std::max(width, 1u));
        hcb.inv_height = 1.0f / static_cast<f32>(std::max(height, 1u));
        if (FAILED(context->Map(hud_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            return;
        }
        std::memcpy(mapped.pData, &hcb, sizeof(hcb));
        context->Unmap(hud_cb.Get(), 0u);

        const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        context->OMSetBlendState(alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
        context->OMSetDepthStencilState(depth_disabled_state.Get(), 0u);
        context->RSSetState(rast_no_cull.Get());

        const UINT stride = sizeof(TextVertex);
        const UINT offset = 0u;
        ID3D11Buffer* vbs[1] = {hud_vb.Get()};
        ID3D11Buffer* cbs[1] = {hud_cb.Get()};
        ID3D11ShaderResourceView* srvs[1] = {font_srv.Get()};
        ID3D11SamplerState* samps[1] = {sampler_linear_clamp.Get()};

        context->IASetInputLayout(hud_layout.Get());
        context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context->VSSetConstantBuffers(0u, 1u, cbs);
        context->VSSetShader(hud_vs.Get(), nullptr, 0u);
        context->PSSetShader(hud_ps.Get(), nullptr, 0u);
        context->PSSetShaderResources(0u, 1u, srvs);
        context->PSSetSamplers(0u, 1u, samps);
        context->Draw(static_cast<UINT>(hud_verts.size()), 0u);
    }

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
                                         bool depth_write) {
        if (!initialized || verts == nullptr || vert_count == 0u || indices == nullptr || index_count < 3u ||
            instances == nullptr || instance_count == 0u) {
            return;
        }

        const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
        const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
        const usize inst_bytes = static_cast<usize>(instance_count) * sizeof(MeshInstance3D);
        if (!ensure_dynamic_buffer(device.Get(), mesh_vb, mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
            !ensure_dynamic_buffer(device.Get(), mesh_ib, mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER) ||
            !ensure_dynamic_buffer(device.Get(), mesh_inst_vb, mesh_inst_vb_cap, inst_bytes, D3D11_BIND_VERTEX_BUFFER)) {
            return;
        }

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context->Map(mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, verts, vb_bytes);
        context->Unmap(mesh_vb.Get(), 0u);

        if (FAILED(context->Map(mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, indices, ib_bytes);
        context->Unmap(mesh_ib.Get(), 0u);

        if (FAILED(context->Map(mesh_inst_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, instances, inst_bytes);
        context->Unmap(mesh_inst_vb.Get(), 0u);

        const f32 aspect = static_cast<f32>(std::max(vp_width, 1u)) / static_cast<f32>(std::max(vp_height, 1u));
        const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
        const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
        const Vec3 norm_light = vec3_normalize(light_dir);
        const u32 active_pl = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

        auto resolve_srv = [&](u32 tex_id) -> ID3D11ShaderResourceView* {
            if (tex_id != 0u) {
                const usize idx = static_cast<usize>(tex_id - 1u);
                if (idx < textures.size() && textures[idx].alive && textures[idx].srv) {
                    return textures[idx].srv.Get();
                }
            }
            return white_srv.Get();
        };

        MeshCB cb{};
        cb.model = Mat4::identity();
        cb.view_proj = Mat4::multiply(view, proj);
        cb.light_view_proj = light_view_proj;
        cb.light_dir_x = norm_light.x;
        cb.light_dir_y = norm_light.y;
        cb.light_dir_z = norm_light.z;
        cb.ambient = 0.22f;
        cb.point_light_count = static_cast<f32>(active_pl);
        cb.cam_pos_x = cam.pos.x;
        cb.cam_pos_y = cam.pos.y;
        cb.cam_pos_z = cam.pos.z;
        cb.fog_r = fog_3d.r;
        cb.fog_g = fog_3d.g;
        cb.fog_b = fog_3d.b;
        cb.fog_enabled = fog_3d.enabled ? 1.0f : 0.0f;
        cb.fog_start = fog_3d.start;
        cb.fog_end = fog_3d.end;
        cb.pbr_roughness = material.roughness;
        cb.pbr_metallic = material.metallic;
        cb.pbr_emissive = material.emissive;
        cb.pbr_normal_scale = material.normal_scale;
        cb.has_normal_map = is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
        cb.has_orm_map = is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
        cb.shadow_enabled = shadow_map_valid ? 1.0f : 0.0f;
        cb.shadow_bias = shadow_cfg.bias;
        cb.shadow_strength = shadow_cfg.strength;
        cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
        cb.has_emissive_map = is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
        cb.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
        cb.debug_view_mode = static_cast<f32>(static_cast<u32>(debug_view_mode));
        for (u32 i = 0; i < active_pl; ++i) {
            cb.point_lights[i].pos_x = lights[i].pos.x;
            cb.point_lights[i].pos_y = lights[i].pos.y;
            cb.point_lights[i].pos_z = lights[i].pos.z;
            cb.point_lights[i].radius = lights[i].radius;
            cb.point_lights[i].r = lights[i].r;
            cb.point_lights[i].g = lights[i].g;
            cb.point_lights[i].b = lights[i].b;
            cb.point_lights[i].intensity = lights[i].intensity;
        }

        if (FAILED(context->Map(mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        context->Unmap(mesh_cb.Get(), 0u);

        ID3D11RenderTargetView* target_rtv = hdr_rtv.Get();
        context->OMSetRenderTargets(1u, &target_rtv, dsv.Get());

        const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool use_depth_write = depth_write && (material.alpha_mode != AlphaMode3D::Blend);
        context->OMSetBlendState(alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
        context->OMSetDepthStencilState(
            use_depth_write ? depth_enabled_state.Get() : depth_read_only_state.Get(), 0u);
        context->RSSetState(resolve_3d_rasterizer(material));

        const UINT strides[2] = {sizeof(MeshVertex3D), sizeof(MeshInstance3D)};
        const UINT offsets[2] = {0u, 0u};
        ID3D11Buffer* vbs[2] = {mesh_vb.Get(), mesh_inst_vb.Get()};
        ID3D11Buffer* cbs[1] = {mesh_cb.Get()};
        ID3D11ShaderResourceView* srvs[5] = {
            resolve_srv(material.albedo_tex_id),
            resolve_srv(material.normal_tex_id),
            resolve_srv(material.orm_tex_id),
            shadow_srv.Get(),
            resolve_srv(material.emissive_tex_id),
        };
        ID3D11SamplerState* samps[3] = {
            resolve_texture_sampler_wrap(material.albedo_tex_id),
            sampler_shadow_pcf.Get(),
            sampler_aniso_wrap.Get(),
        };

        context->IASetInputLayout(mesh_inst_layout.Get());
        context->IASetVertexBuffers(0u, 2u, vbs, strides, offsets);
        context->IASetIndexBuffer(mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
        context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        context->VSSetConstantBuffers(0u, 1u, cbs);
        context->PSSetConstantBuffers(0u, 1u, cbs);
        const u32 active_sl = upload_and_bind_spot_lights_ps();
        context->VSSetShader(mesh_inst_vs.Get(), nullptr, 0u);
        context->PSSetShader(mesh_ps.Get(), nullptr, 0u);
        context->PSSetShaderResources(0u, 5u, srvs);
        context->PSSetSamplers(0u, 3u, samps);
        context->DrawIndexedInstanced(index_count, instance_count, 0u, 0, 0u);

        stats.triangles_3d += (index_count / 3u) * instance_count;
        stats.lights_active = std::max(stats.lights_active, active_pl + active_sl);
        frame_finalized = false;
    }

    void reset() {
        for (u32 i = 0u; i < kGpuTimerRingSize; ++i) {
            query_ts_end[i].Reset();
            query_ts_begin[i].Reset();
            query_disjoint[i].Reset();
        }
        gpu_timer_supported = false;
        gpu_timer_active = false;
        gpu_timer_active_slot = 0u;
        query_frame_count = 0u;

        rast_wireframe.Reset();
        rast_cull_back.Reset();
        rast_no_cull.Reset();
        depth_enabled_state.Reset();
        depth_disabled_state.Reset();
        opaque_blend_state.Reset();
        additive_blend_state.Reset();
        alpha_blend_state.Reset();

        hud_vb.Reset();
        hud_cb.Reset();
        hud_layout.Reset();
        hud_ps.Reset();
        hud_vs.Reset();
        hud_vb_cap = 0;
        hud_verts.clear();
        pending_texts.clear();
        pending_ui_rects.clear();

        blur_cb.Reset();
        post_cb.Reset();
        custom_post_ps.Reset();
        default_post_ps.Reset();
        bloom_blur_ps.Reset();
        bloom_bright_ps.Reset();
        fs_vs.Reset();

        mesh_ib.Reset();
        mesh_vb.Reset();
        mesh_skinned_vb.Reset();
        mesh_inst_vb.Reset();
        bone_cb.Reset();
        spot_lights_cb.Reset();
        mesh_cb.Reset();
        spot_lights_3d.clear();
        shadow_skinned_layout.Reset();
        mesh_skinned_layout.Reset();
        mesh_inst_layout.Reset();
        mesh_layout.Reset();
        mesh_ps.Reset();
        shadow_skinned_vs.Reset();
        shadow_inst_vs.Reset();
        shadow_vs.Reset();
        mesh_skinned_vs.Reset();
        mesh_inst_vs.Reset();
        mesh_vs.Reset();
        mesh_ib_cap = 0;
        mesh_vb_cap = 0;
        mesh_skinned_vb_cap = 0;
        mesh_inst_vb_cap = 0;

        sampler_shadow_pcf.Reset();
        shadow_srv.Reset();
        shadow_dsv.Reset();
        shadow_tex.Reset();
        shadow_map_valid = false;

        depth_read_only_state.Reset();
        water_cb.Reset();
        water_ps.Reset();
        water_vs.Reset();
        bb_vb.Reset();
        bb_cb.Reset();
        bb_layout.Reset();
        bb_ps.Reset();
        bb_vs.Reset();
        bb_vb_cap = 0;
        sky_cb.Reset();
        skybox_ps.Reset();

        debug3d_vb.Reset();
        debug3d_layout.Reset();
        debug3d_vs.Reset();
        debug3d_vb_cap = 0;

        debug_vb.Reset();
        debug_layout.Reset();
        debug_ps.Reset();
        debug_vs.Reset();
        debug_vb_cap = 0;
        debug_verts.clear();

        quad_vb.Reset();
        scene_cb.Reset();
        quad_layout.Reset();
        custom_quad_ps.Reset();
        default_quad_ps.Reset();
        quad_vs.Reset();
        quad_vb_cap = 0;

        textures.clear();
        sampler_aniso_wrap.Reset();
        sampler_linear_wrap.Reset();
        sampler_point_wrap.Reset();
        sampler_linear_clamp.Reset();
        sampler_point_clamp.Reset();
        font_srv.Reset();
        font_tex.Reset();
        font_atlas = {};
        white_srv.Reset();
        white_tex.Reset();

        release_size_dependent_targets();
        swap_chain.Reset();
        if (context) {
            context->ClearState();
            context->Flush();
        }
        context.Reset();
        device.Reset();

        initialized = false;
        frame_finalized = true;
        width = 0;
        height = 0;
        vp_x = 0;
        vp_y = 0;
        vp_width = 0;
        vp_height = 0;
        bloom_width = 0;
        bloom_height = 0;
        bloom_q_width = 0;
        bloom_q_height = 0;
        debug_view_mode = DebugViewMode::Lit;
        wireframe_3d = false;
        stats = {};
    }
#endif
};

// ============================================================================
// Dx11Renderer Public API
// ============================================================================

Dx11Renderer::Dx11Renderer() : impl_(std::make_unique<Impl>()) {}

Dx11Renderer::~Dx11Renderer() {
    shutdown();
}

Dx11Renderer::Dx11Renderer(Dx11Renderer&& other) noexcept = default;
Dx11Renderer& Dx11Renderer::operator=(Dx11Renderer&& other) noexcept = default;

bool Dx11Renderer::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

u32 Dx11Renderer::width() const noexcept {
    return impl_ ? impl_->width : 0u;
}

u32 Dx11Renderer::height() const noexcept {
    return impl_ ? impl_->height : 0u;
}

const GpuFrameStats& Dx11Renderer::stats() const noexcept {
    static const GpuFrameStats kEmpty{};
    return impl_ ? impl_->stats : kEmpty;
}

f32 Dx11Renderer::last_gpu_frame_ms() const noexcept {
    return impl_ ? impl_->stats.gpu_frame_ms : 0.0f;
}

void Dx11Renderer::set_post_process(const PostProcessConfig& cfg) {
    if (impl_) {
        impl_->post_cfg = cfg;
    }
}

const PostProcessConfig& Dx11Renderer::post_process() const noexcept {
    static const PostProcessConfig kDefault{};
    return impl_ ? impl_->post_cfg : kDefault;
}

void Dx11Renderer::set_fog_3d(const Fog3D& fog) {
    if (impl_) {
        impl_->fog_3d = fog;
    }
}

const Fog3D& Dx11Renderer::fog_3d() const noexcept {
    static const Fog3D kDefault{};
    return impl_ ? impl_->fog_3d : kDefault;
}

void Dx11Renderer::add_spot_light_3d(const SpotLight3D& light) {
    if (!impl_) {
        return;
    }
    if (impl_->spot_lights_3d.size() >= kMaxSpotLights3D) {
        return;
    }
    if (!std::isfinite(light.pos.x) || !std::isfinite(light.pos.y) || !std::isfinite(light.pos.z) ||
        !std::isfinite(light.dir.x) || !std::isfinite(light.dir.y) || !std::isfinite(light.dir.z) ||
        !std::isfinite(light.range) || light.range <= 0.0f ||
        !std::isfinite(light.intensity) || light.intensity <= 0.0f ||
        !std::isfinite(light.inner_cos) || !std::isfinite(light.outer_cos) ||
        !std::isfinite(light.r) || !std::isfinite(light.g) || !std::isfinite(light.b)) {
        return;
    }
    SpotLight3D normalized = light;
    normalized.dir = vec3_normalize(light.dir);
    impl_->spot_lights_3d.push_back(normalized);
}

void Dx11Renderer::set_debug_view_mode(DebugViewMode mode) {
    if (impl_) {
        impl_->debug_view_mode = mode;
    }
}

void Dx11Renderer::set_wireframe_3d(bool enabled) {
    if (impl_) {
        impl_->wireframe_3d = enabled;
    }
}

#if GEAI_PLATFORM_WINDOWS

bool Dx11Renderer::validate_hlsl_source(const std::string& hlsl_source,
                                        const std::string& entry_point,
                                        const std::string& profile,
                                        std::string& out_error) {
    ComPtr<ID3DBlob> bytecode;
    return compile_hlsl_blob(hlsl_source, entry_point.c_str(), profile.c_str(), bytecode, out_error);
}

bool Dx11Renderer::init(const GpuConfig& config, std::string& out_error) {
    shutdown();
    out_error.clear();

    if (config.width == 0u || config.width > kMaxRenderTargetDim ||
        config.height == 0u || config.height > kMaxRenderTargetDim) {
        out_error = "Invalid render target dimensions (must be 1..16384).";
        return false;
    }

    const bool use_window = (!config.headless && config.native_hwnd != nullptr);
    impl_->headless = !use_window;

    const D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1,
        D3D_FEATURE_LEVEL_10_0,
    };

    const UINT base_flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    D3D_FEATURE_LEVEL chosen_level = D3D_FEATURE_LEVEL_11_0;
    HRESULT hr = E_FAIL;

    const D3D_DRIVER_TYPE drivers[2] = {
        config.prefer_warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE,
        config.prefer_warp ? D3D_DRIVER_TYPE_HARDWARE : D3D_DRIVER_TYPE_WARP,
    };

    auto try_create = [&](D3D_DRIVER_TYPE driver, UINT flags) -> HRESULT {
        if (use_window) {
            DXGI_SWAP_CHAIN_DESC sc{};
            sc.BufferCount = 2u;
            sc.BufferDesc.Width = config.width;
            sc.BufferDesc.Height = config.height;
            sc.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            sc.BufferDesc.RefreshRate.Numerator = 60u;
            sc.BufferDesc.RefreshRate.Denominator = 1u;
            sc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            sc.OutputWindow = static_cast<HWND>(config.native_hwnd);
            sc.SampleDesc.Count = 1u;
            sc.Windowed = TRUE;
            sc.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

            return D3D11CreateDeviceAndSwapChain(nullptr,
                                                 driver,
                                                 nullptr,
                                                 flags,
                                                 levels,
                                                 static_cast<UINT>(sizeof(levels) / sizeof(levels[0])),
                                                 D3D11_SDK_VERSION,
                                                 &sc,
                                                 impl_->swap_chain.GetAddressOf(),
                                                 impl_->device.GetAddressOf(),
                                                 &chosen_level,
                                                 impl_->context.GetAddressOf());
        }
        return D3D11CreateDevice(nullptr,
                                 driver,
                                 nullptr,
                                 flags,
                                 levels,
                                 static_cast<UINT>(sizeof(levels) / sizeof(levels[0])),
                                 D3D11_SDK_VERSION,
                                 impl_->device.GetAddressOf(),
                                 &chosen_level,
                                 impl_->context.GetAddressOf());
    };

    for (u32 i = 0; i < 2u; ++i) {
        const D3D_DRIVER_TYPE driver = drivers[i];
#if defined(_DEBUG)
        hr = try_create(driver, base_flags | D3D11_CREATE_DEVICE_DEBUG);
        if (FAILED(hr)) {
            impl_->swap_chain.Reset();
            impl_->context.Reset();
            impl_->device.Reset();
            hr = try_create(driver, base_flags);
        }
#else
        hr = try_create(driver, base_flags);
#endif
        if (SUCCEEDED(hr)) {
            impl_->stats.used_warp = (driver == D3D_DRIVER_TYPE_WARP);
            break;
        }
        impl_->swap_chain.Reset();
        impl_->context.Reset();
        impl_->device.Reset();
    }

    if (FAILED(hr) || !impl_->device || !impl_->context) {
        out_error = hr_message("Failed to create D3D11 device", hr);
        impl_->reset();
        return false;
    }

    if (!impl_->create_size_dependent_targets(config.width, config.height, out_error)) {
        impl_->reset();
        return false;
    }

    // Built-in 1x1 white fallback texture
    {
        const u32 white_pixel = 0xFFFFFFFFu;
        D3D11_TEXTURE2D_DESC td{};
        td.Width = 1u;
        td.Height = 1u;
        td.MipLevels = 1u;
        td.ArraySize = 1u;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1u;
        td.Usage = D3D11_USAGE_IMMUTABLE;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

        D3D11_SUBRESOURCE_DATA init_data{};
        init_data.pSysMem = &white_pixel;
        init_data.SysMemPitch = 4u;

        if (FAILED(impl_->device->CreateTexture2D(&td, &init_data, impl_->white_tex.GetAddressOf())) ||
            FAILED(impl_->device->CreateShaderResourceView(impl_->white_tex.Get(), nullptr, impl_->white_srv.GetAddressOf()))) {
            out_error = "Failed to create built-in white fallback texture.";
            impl_->reset();
            return false;
        }
    }

    // Built-in UTF-8 TrueType/bitmap font atlas texture
    {
        if (!detail::build_default_font_atlas(impl_->font_atlas, 30) ||
            impl_->font_atlas.width == 0u || impl_->font_atlas.height == 0u ||
            impl_->font_atlas.rgba.empty()) {
            out_error = "Failed to build default UTF-8 font atlas.";
            impl_->reset();
            return false;
        }

        D3D11_TEXTURE2D_DESC td{};
        td.Width = impl_->font_atlas.width;
        td.Height = impl_->font_atlas.height;
        td.MipLevels = 1u;
        td.ArraySize = 1u;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1u;
        td.Usage = D3D11_USAGE_IMMUTABLE;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

        D3D11_SUBRESOURCE_DATA init_data{};
        init_data.pSysMem = impl_->font_atlas.rgba.data();
        init_data.SysMemPitch = impl_->font_atlas.width * 4u;

        if (FAILED(impl_->device->CreateTexture2D(&td, &init_data, impl_->font_tex.GetAddressOf())) ||
            FAILED(impl_->device->CreateShaderResourceView(impl_->font_tex.Get(), nullptr, impl_->font_srv.GetAddressOf()))) {
            out_error = "Failed to create UTF-8 font atlas texture.";
            impl_->reset();
            return false;
        }
    }

    // Samplers
    {
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
        sd.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        if (FAILED(impl_->device->CreateSamplerState(&sd, impl_->sampler_point_clamp.GetAddressOf()))) {
            out_error = "Failed to create point clamp sampler.";
            impl_->reset();
            return false;
        }
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        if (FAILED(impl_->device->CreateSamplerState(&sd, impl_->sampler_linear_clamp.GetAddressOf()))) {
            out_error = "Failed to create linear clamp sampler.";
            impl_->reset();
            return false;
        }
        sd.AddressU = D3D11_TEXTURE_ADDRESS_WRAP;
        sd.AddressV = D3D11_TEXTURE_ADDRESS_WRAP;
        sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
        if (FAILED(impl_->device->CreateSamplerState(&sd, impl_->sampler_linear_wrap.GetAddressOf()))) {
            out_error = "Failed to create linear wrap sampler.";
            impl_->reset();
            return false;
        }
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
        if (FAILED(impl_->device->CreateSamplerState(&sd, impl_->sampler_point_wrap.GetAddressOf()))) {
            out_error = "Failed to create point wrap sampler.";
            impl_->reset();
            return false;
        }
        D3D11_SAMPLER_DESC asd{};
        asd.Filter = D3D11_FILTER_ANISOTROPIC;
        asd.MaxAnisotropy = 16u;
        asd.AddressU = D3D11_TEXTURE_ADDRESS_WRAP;
        asd.AddressV = D3D11_TEXTURE_ADDRESS_WRAP;
        asd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
        asd.MinLOD = 0.0f;
        asd.MaxLOD = D3D11_FLOAT32_MAX;
        if (FAILED(impl_->device->CreateSamplerState(&asd, impl_->sampler_aniso_wrap.GetAddressOf()))) {
            out_error = "Failed to create anisotropic wrap sampler.";
            impl_->reset();
            return false;
        }
    }

    // Compile 2D instanced quad shaders
    ComPtr<ID3DBlob> vs_blob;
    ComPtr<ID3DBlob> ps_blob;
    if (!compile_hlsl_blob(shaders::kQuad2DVS, "main", "vs_4_0", vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kQuad2DPS, "main", "ps_4_0", ps_blob, out_error)) {
        impl_->reset();
        return false;
    }
    if (FAILED(impl_->device->CreateVertexShader(vs_blob->GetBufferPointer(),
                                                 vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->quad_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(ps_blob->GetBufferPointer(),
                                                ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->default_quad_ps.GetAddressOf()))) {
        out_error = "Failed to create 2D quad shaders.";
        impl_->reset();
        return false;
    }

    const D3D11_INPUT_ELEMENT_DESC quad_elems[] = {
        {"INST_POS", 0, DXGI_FORMAT_R32G32_FLOAT, 0, static_cast<UINT>(offsetof(Quad2D, x)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_SIZE", 0, DXGI_FORMAT_R32G32_FLOAT, 0, static_cast<UINT>(offsetof(Quad2D, w)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_ROT", 0, DXGI_FORMAT_R32_FLOAT, 0, static_cast<UINT>(offsetof(Quad2D, rotation)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(Quad2D, r)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_EMISSIVE", 0, DXGI_FORMAT_R32_FLOAT, 0, static_cast<UINT>(offsetof(Quad2D, emissive)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_UVRECT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(Quad2D, u0)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
    };
    if (FAILED(impl_->device->CreateInputLayout(quad_elems,
                                                static_cast<UINT>(sizeof(quad_elems) / sizeof(quad_elems[0])),
                                                vs_blob->GetBufferPointer(),
                                                vs_blob->GetBufferSize(),
                                                impl_->quad_layout.GetAddressOf()))) {
        out_error = "Failed to create 2D quad input layout.";
        impl_->reset();
        return false;
    }

    // Compile debug wireframe overlay shaders
    ComPtr<ID3DBlob> dbg_vs_blob;
    ComPtr<ID3DBlob> dbg_ps_blob;
    if (!compile_hlsl_blob(shaders::kDebug2DVS, "main", "vs_4_0", dbg_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kDebug2DPS, "main", "ps_4_0", dbg_ps_blob, out_error)) {
        impl_->reset();
        return false;
    }
    if (FAILED(impl_->device->CreateVertexShader(dbg_vs_blob->GetBufferPointer(),
                                                 dbg_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->debug_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(dbg_ps_blob->GetBufferPointer(),
                                                dbg_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->debug_ps.GetAddressOf()))) {
        out_error = "Failed to create debug overlay shaders.";
        impl_->reset();
        return false;
    }
    const D3D11_INPUT_ELEMENT_DESC dbg_elems[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(impl_->device->CreateInputLayout(dbg_elems,
                                                static_cast<UINT>(sizeof(dbg_elems) / sizeof(dbg_elems[0])),
                                                dbg_vs_blob->GetBufferPointer(),
                                                dbg_vs_blob->GetBufferSize(),
                                                impl_->debug_layout.GetAddressOf()))) {
        out_error = "Failed to create debug overlay input layout.";
        impl_->reset();
        return false;
    }

    // Compile 3D mesh, instanced mesh, shadow, skybox, and billboard shaders
    ComPtr<ID3DBlob> m_vs_blob;
    ComPtr<ID3DBlob> m_inst_vs_blob;
    ComPtr<ID3DBlob> m_skin_vs_blob;
    ComPtr<ID3DBlob> sh_vs_blob;
    ComPtr<ID3DBlob> sh_inst_vs_blob;
    ComPtr<ID3DBlob> sh_skin_vs_blob;
    ComPtr<ID3DBlob> m_ps_blob;
    ComPtr<ID3DBlob> sky_ps_blob;
    ComPtr<ID3DBlob> bb_vs_blob;
    ComPtr<ID3DBlob> bb_ps_blob;
    ComPtr<ID3DBlob> water_vs_blob;
    ComPtr<ID3DBlob> water_ps_blob;
    if (!compile_hlsl_blob(shaders::kMesh3DVS, "main", "vs_4_0", m_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kMesh3DInstancedVS, "main", "vs_4_0", m_inst_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kMesh3DSkinnedVS, "main", "vs_4_0", m_skin_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kShadowVS, "main", "vs_4_0", sh_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kShadowInstancedVS, "main", "vs_4_0", sh_inst_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kShadowSkinnedVS, "main", "vs_4_0", sh_skin_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kMesh3DPS, "main", "ps_4_0", m_ps_blob, out_error) ||
        !compile_hlsl_blob(shaders::kSkyboxPS, "main", "ps_4_0", sky_ps_blob, out_error) ||
        !compile_hlsl_blob(shaders::kBillboard3DVS, "main", "vs_4_0", bb_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kBillboard3DPS, "main", "ps_4_0", bb_ps_blob, out_error) ||
        !compile_hlsl_blob(shaders::kWaterVS, "main", "vs_4_0", water_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kWaterPS, "main", "ps_4_0", water_ps_blob, out_error)) {
        impl_->reset();
        return false;
    }
    if (FAILED(impl_->device->CreateVertexShader(m_vs_blob->GetBufferPointer(),
                                                 m_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->mesh_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreateVertexShader(m_inst_vs_blob->GetBufferPointer(),
                                                 m_inst_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->mesh_inst_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreateVertexShader(m_skin_vs_blob->GetBufferPointer(),
                                                 m_skin_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->mesh_skinned_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreateVertexShader(sh_vs_blob->GetBufferPointer(),
                                                 sh_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->shadow_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreateVertexShader(sh_inst_vs_blob->GetBufferPointer(),
                                                 sh_inst_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->shadow_inst_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreateVertexShader(sh_skin_vs_blob->GetBufferPointer(),
                                                 sh_skin_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->shadow_skinned_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(m_ps_blob->GetBufferPointer(),
                                                m_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->mesh_ps.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(sky_ps_blob->GetBufferPointer(),
                                                sky_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->skybox_ps.GetAddressOf())) ||
        FAILED(impl_->device->CreateVertexShader(bb_vs_blob->GetBufferPointer(),
                                                 bb_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->bb_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(bb_ps_blob->GetBufferPointer(),
                                                bb_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->bb_ps.GetAddressOf())) ||
        FAILED(impl_->device->CreateVertexShader(water_vs_blob->GetBufferPointer(),
                                                 water_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->water_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(water_ps_blob->GetBufferPointer(),
                                                water_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->water_ps.GetAddressOf()))) {
        out_error = "Failed to create 3D mesh/shadow/skybox/billboard shaders.";
        impl_->reset();
        return false;
    }
    const D3D11_INPUT_ELEMENT_DESC mesh_elems[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, px)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, nx)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, r)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, u)), D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(impl_->device->CreateInputLayout(mesh_elems,
                                                static_cast<UINT>(sizeof(mesh_elems) / sizeof(mesh_elems[0])),
                                                m_vs_blob->GetBufferPointer(),
                                                m_vs_blob->GetBufferSize(),
                                                impl_->mesh_layout.GetAddressOf()))) {
        out_error = "Failed to create 3D mesh input layout.";
        impl_->reset();
        return false;
    }
    const D3D11_INPUT_ELEMENT_DESC mesh_inst_elems[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, px)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, nx)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, r)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, u)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"INST_M", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 0u, D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_M", 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 16u, D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_M", 2, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 32u, D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_M", 3, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 48u, D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, static_cast<UINT>(offsetof(MeshInstance3D, r)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
    };
    if (FAILED(impl_->device->CreateInputLayout(mesh_inst_elems,
                                                static_cast<UINT>(sizeof(mesh_inst_elems) / sizeof(mesh_inst_elems[0])),
                                                m_inst_vs_blob->GetBufferPointer(),
                                                m_inst_vs_blob->GetBufferSize(),
                                                impl_->mesh_inst_layout.GetAddressOf()))) {
        out_error = "Failed to create 3D instanced mesh input layout.";
        impl_->reset();
        return false;
    }
    const D3D11_INPUT_ELEMENT_DESC mesh_skin_elems[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(SkinnedVertex3D, px)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(SkinnedVertex3D, nx)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(SkinnedVertex3D, r)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, static_cast<UINT>(offsetof(SkinnedVertex3D, u)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"BLENDINDICES", 0, DXGI_FORMAT_R32G32B32A32_UINT, 0, static_cast<UINT>(offsetof(SkinnedVertex3D, bone_idx)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"BLENDWEIGHT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(SkinnedVertex3D, bone_weight)), D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(impl_->device->CreateInputLayout(mesh_skin_elems,
                                                static_cast<UINT>(sizeof(mesh_skin_elems) / sizeof(mesh_skin_elems[0])),
                                                m_skin_vs_blob->GetBufferPointer(),
                                                m_skin_vs_blob->GetBufferSize(),
                                                impl_->mesh_skinned_layout.GetAddressOf()))) {
        out_error = "Failed to create 3D skinned mesh input layout.";
        impl_->reset();
        return false;
    }
    if (FAILED(impl_->device->CreateInputLayout(mesh_skin_elems,
                                                static_cast<UINT>(sizeof(mesh_skin_elems) / sizeof(mesh_skin_elems[0])),
                                                sh_skin_vs_blob->GetBufferPointer(),
                                                sh_skin_vs_blob->GetBufferSize(),
                                                impl_->shadow_skinned_layout.GetAddressOf()))) {
        out_error = "Failed to create 3D skinned shadow input layout.";
        impl_->reset();
        return false;
    }
    const D3D11_INPUT_ELEMENT_DESC bb_elems[] = {
        {"INST_POS", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(GpuBillboard3D, x)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(GpuBillboard3D, r)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_EMISSIVE", 0, DXGI_FORMAT_R32_FLOAT, 0, static_cast<UINT>(offsetof(GpuBillboard3D, emissive)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
    };
    if (FAILED(impl_->device->CreateInputLayout(bb_elems,
                                                static_cast<UINT>(sizeof(bb_elems) / sizeof(bb_elems[0])),
                                                bb_vs_blob->GetBufferPointer(),
                                                bb_vs_blob->GetBufferSize(),
                                                impl_->bb_layout.GetAddressOf()))) {
        out_error = "Failed to create 3D billboard input layout.";
        impl_->reset();
        return false;
    }

    // 2048x2048 D32_FLOAT directional shadow map + PCF comparison sampler
    {
        D3D11_TEXTURE2D_DESC smd{};
        smd.Width = kShadowMapSize;
        smd.Height = kShadowMapSize;
        smd.MipLevels = 1u;
        smd.ArraySize = 1u;
        smd.Format = DXGI_FORMAT_R32_TYPELESS;
        smd.SampleDesc.Count = 1u;
        smd.Usage = D3D11_USAGE_DEFAULT;
        smd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;

        D3D11_DEPTH_STENCIL_VIEW_DESC dsvd{};
        dsvd.Format = DXGI_FORMAT_D32_FLOAT;
        dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;

        D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
        srvd.Format = DXGI_FORMAT_R32_FLOAT;
        srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        srvd.Texture2D.MipLevels = 1u;

        D3D11_SAMPLER_DESC pcf{};
        pcf.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
        pcf.AddressU = D3D11_TEXTURE_ADDRESS_BORDER;
        pcf.AddressV = D3D11_TEXTURE_ADDRESS_BORDER;
        pcf.AddressW = D3D11_TEXTURE_ADDRESS_BORDER;
        pcf.BorderColor[0] = 1.0f;
        pcf.BorderColor[1] = 1.0f;
        pcf.BorderColor[2] = 1.0f;
        pcf.BorderColor[3] = 1.0f;
        pcf.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL;
        pcf.MaxLOD = D3D11_FLOAT32_MAX;

        if (FAILED(impl_->device->CreateTexture2D(&smd, nullptr, impl_->shadow_tex.GetAddressOf())) ||
            FAILED(impl_->device->CreateDepthStencilView(impl_->shadow_tex.Get(), &dsvd, impl_->shadow_dsv.GetAddressOf())) ||
            FAILED(impl_->device->CreateShaderResourceView(impl_->shadow_tex.Get(), &srvd, impl_->shadow_srv.GetAddressOf())) ||
            FAILED(impl_->device->CreateSamplerState(&pcf, impl_->sampler_shadow_pcf.GetAddressOf()))) {
            out_error = "Failed to create 3D directional shadow map resources.";
            impl_->reset();
            return false;
        }
    }

    // Compile 3D debug wireframe vertex shader (shares debug_ps)
    ComPtr<ID3DBlob> dbg3d_vs_blob;
    if (!compile_hlsl_blob(shaders::kDebug3DVS, "main", "vs_4_0", dbg3d_vs_blob, out_error)) {
        impl_->reset();
        return false;
    }
    if (FAILED(impl_->device->CreateVertexShader(dbg3d_vs_blob->GetBufferPointer(),
                                                 dbg3d_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->debug3d_vs.GetAddressOf()))) {
        out_error = "Failed to create 3D debug vertex shader.";
        impl_->reset();
        return false;
    }
    const D3D11_INPUT_ELEMENT_DESC dbg3d_elems[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(impl_->device->CreateInputLayout(dbg3d_elems,
                                                static_cast<UINT>(sizeof(dbg3d_elems) / sizeof(dbg3d_elems[0])),
                                                dbg3d_vs_blob->GetBufferPointer(),
                                                dbg3d_vs_blob->GetBufferSize(),
                                                impl_->debug3d_layout.GetAddressOf()))) {
        out_error = "Failed to create 3D debug input layout.";
        impl_->reset();
        return false;
    }

    // Compile post-processing & bloom shaders (vs_4_0 / ps_4_0 for FL 10_0+ compatibility)
    ComPtr<ID3DBlob> fs_vs_blob;
    ComPtr<ID3DBlob> bright_ps_blob;
    ComPtr<ID3DBlob> blur_ps_blob;
    ComPtr<ID3DBlob> post_ps_blob;
    if (!compile_hlsl_blob(shaders::kFullscreenVS, "main", "vs_4_0", fs_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kBloomBrightPS, "main", "ps_4_0", bright_ps_blob, out_error) ||
        !compile_hlsl_blob(shaders::kBloomBlurPS, "main", "ps_4_0", blur_ps_blob, out_error) ||
        !compile_hlsl_blob(shaders::kPostCompositePS, "main", "ps_4_0", post_ps_blob, out_error)) {
        impl_->reset();
        return false;
    }
    if (FAILED(impl_->device->CreateVertexShader(fs_vs_blob->GetBufferPointer(),
                                                 fs_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->fs_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(bright_ps_blob->GetBufferPointer(),
                                                bright_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->bloom_bright_ps.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(blur_ps_blob->GetBufferPointer(),
                                                blur_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->bloom_blur_ps.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(post_ps_blob->GetBufferPointer(),
                                                post_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->default_post_ps.GetAddressOf()))) {
        out_error = "Failed to create post-process/bloom shaders.";
        impl_->reset();
        return false;
    }

    // Compile HUD bitmap text shaders
    ComPtr<ID3DBlob> hud_vs_blob;
    ComPtr<ID3DBlob> hud_ps_blob;
    if (!compile_hlsl_blob(shaders::kHudTextVS, "main", "vs_4_0", hud_vs_blob, out_error) ||
        !compile_hlsl_blob(shaders::kHudTextPS, "main", "ps_4_0", hud_ps_blob, out_error)) {
        impl_->reset();
        return false;
    }
    if (FAILED(impl_->device->CreateVertexShader(hud_vs_blob->GetBufferPointer(),
                                                 hud_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->hud_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(hud_ps_blob->GetBufferPointer(),
                                                hud_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->hud_ps.GetAddressOf()))) {
        out_error = "Failed to create HUD text shaders.";
        impl_->reset();
        return false;
    }
    const D3D11_INPUT_ELEMENT_DESC hud_elems[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, static_cast<UINT>(offsetof(TextVertex, x)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, static_cast<UINT>(offsetof(TextVertex, u)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(TextVertex, r)), D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(impl_->device->CreateInputLayout(hud_elems,
                                                static_cast<UINT>(sizeof(hud_elems) / sizeof(hud_elems[0])),
                                                hud_vs_blob->GetBufferPointer(),
                                                hud_vs_blob->GetBufferSize(),
                                                impl_->hud_layout.GetAddressOf()))) {
        out_error = "Failed to create HUD text input layout.";
        impl_->reset();
        return false;
    }

    // Constant buffers
    D3D11_BUFFER_DESC cb_desc{};
    cb_desc.Usage = D3D11_USAGE_DYNAMIC;
    cb_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cb_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

    cb_desc.ByteWidth = static_cast<UINT>((sizeof(SceneCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->scene_cb.GetAddressOf()))) {
        out_error = "Failed to create 2D scene constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(MeshCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->mesh_cb.GetAddressOf()))) {
        out_error = "Failed to create 3D mesh constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(SpotLightsCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->spot_lights_cb.GetAddressOf()))) {
        out_error = "Failed to create 3D spot lights constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(BonePaletteCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->bone_cb.GetAddressOf()))) {
        out_error = "Failed to create bone palette constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(PostCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->post_cb.GetAddressOf()))) {
        out_error = "Failed to create post-process constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(BlurCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->blur_cb.GetAddressOf()))) {
        out_error = "Failed to create blur constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(HudCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->hud_cb.GetAddressOf()))) {
        out_error = "Failed to create HUD constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(SkyCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->sky_cb.GetAddressOf()))) {
        out_error = "Failed to create skybox constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(BillboardCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->bb_cb.GetAddressOf()))) {
        out_error = "Failed to create billboard constant buffer.";
        impl_->reset();
        return false;
    }
    cb_desc.ByteWidth = static_cast<UINT>((sizeof(WaterCB) + 15u) & ~usize{15u});
    if (FAILED(impl_->device->CreateBuffer(&cb_desc, nullptr, impl_->water_cb.GetAddressOf()))) {
        out_error = "Failed to create water constant buffer.";
        impl_->reset();
        return false;
    }

    // Blend states
    D3D11_BLEND_DESC blend{};
    blend.RenderTarget[0].BlendEnable = TRUE;
    blend.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    blend.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    blend.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    blend.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    blend.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    blend.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    blend.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    if (FAILED(impl_->device->CreateBlendState(&blend, impl_->alpha_blend_state.GetAddressOf()))) {
        out_error = "Failed to create alpha blend state.";
        impl_->reset();
        return false;
    }

    D3D11_BLEND_DESC add_blend{};
    add_blend.RenderTarget[0].BlendEnable = TRUE;
    add_blend.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    add_blend.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
    add_blend.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    add_blend.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    add_blend.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
    add_blend.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    add_blend.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    if (FAILED(impl_->device->CreateBlendState(&add_blend, impl_->additive_blend_state.GetAddressOf()))) {
        out_error = "Failed to create additive blend state.";
        impl_->reset();
        return false;
    }

    D3D11_BLEND_DESC opaque{};
    opaque.RenderTarget[0].BlendEnable = FALSE;
    opaque.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    if (FAILED(impl_->device->CreateBlendState(&opaque, impl_->opaque_blend_state.GetAddressOf()))) {
        out_error = "Failed to create opaque blend state.";
        impl_->reset();
        return false;
    }

    // Depth stencil states
    D3D11_DEPTH_STENCIL_DESC ds_off{};
    ds_off.DepthEnable = FALSE;
    ds_off.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    ds_off.DepthFunc = D3D11_COMPARISON_ALWAYS;
    if (FAILED(impl_->device->CreateDepthStencilState(&ds_off, impl_->depth_disabled_state.GetAddressOf()))) {
        out_error = "Failed to create depth-disabled state.";
        impl_->reset();
        return false;
    }

    D3D11_DEPTH_STENCIL_DESC ds_on{};
    ds_on.DepthEnable = TRUE;
    ds_on.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    ds_on.DepthFunc = D3D11_COMPARISON_LESS;
    if (FAILED(impl_->device->CreateDepthStencilState(&ds_on, impl_->depth_enabled_state.GetAddressOf()))) {
        out_error = "Failed to create depth-enabled state.";
        impl_->reset();
        return false;
    }

    D3D11_DEPTH_STENCIL_DESC ds_ro{};
    ds_ro.DepthEnable = TRUE;
    ds_ro.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    ds_ro.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    if (FAILED(impl_->device->CreateDepthStencilState(&ds_ro, impl_->depth_read_only_state.GetAddressOf()))) {
        out_error = "Failed to create depth-read-only state.";
        impl_->reset();
        return false;
    }

    // Rasterizer states
    D3D11_RASTERIZER_DESC rast{};
    rast.FillMode = D3D11_FILL_SOLID;
    rast.CullMode = D3D11_CULL_NONE;
    rast.DepthClipEnable = TRUE;
    if (FAILED(impl_->device->CreateRasterizerState(&rast, impl_->rast_no_cull.GetAddressOf()))) {
        out_error = "Failed to create no-cull rasterizer state.";
        impl_->reset();
        return false;
    }

    rast.CullMode = D3D11_CULL_BACK;
    rast.FrontCounterClockwise = FALSE;
    if (FAILED(impl_->device->CreateRasterizerState(&rast, impl_->rast_cull_back.GetAddressOf()))) {
        out_error = "Failed to create back-cull rasterizer state.";
        impl_->reset();
        return false;
    }

    D3D11_RASTERIZER_DESC rast_wire{};
    rast_wire.FillMode = D3D11_FILL_WIREFRAME;
    rast_wire.CullMode = D3D11_CULL_NONE;
    rast_wire.DepthClipEnable = TRUE;
    if (FAILED(impl_->device->CreateRasterizerState(&rast_wire, impl_->rast_wireframe.GetAddressOf()))) {
        out_error = "Failed to create wireframe rasterizer state.";
        impl_->reset();
        return false;
    }

    // Optional GPU timestamp queries (3-frame ring buffer, clean fallback if unsupported)
    {
        bool all_ok = true;
        for (u32 i = 0u; i < Impl::kGpuTimerRingSize; ++i) {
            D3D11_QUERY_DESC qd{};
            qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
            (void)impl_->device->CreateQuery(&qd, impl_->query_disjoint[i].GetAddressOf());
            qd.Query = D3D11_QUERY_TIMESTAMP;
            (void)impl_->device->CreateQuery(&qd, impl_->query_ts_begin[i].GetAddressOf());
            (void)impl_->device->CreateQuery(&qd, impl_->query_ts_end[i].GetAddressOf());
            if (!impl_->query_disjoint[i] || !impl_->query_ts_begin[i] || !impl_->query_ts_end[i]) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) {
            for (u32 i = 0u; i < Impl::kGpuTimerRingSize; ++i) {
                impl_->query_disjoint[i].Reset();
                impl_->query_ts_begin[i].Reset();
                impl_->query_ts_end[i].Reset();
            }
        }
        impl_->gpu_timer_supported = all_ok;
        impl_->gpu_timer_active = false;
        impl_->gpu_timer_active_slot = 0u;
        impl_->query_frame_count = 0u;
    }

    impl_->initialized = true;
    impl_->frame_finalized = true;
    return true;
}

bool Dx11Renderer::resize(u32 new_width, u32 new_height, std::string& out_error) {
    out_error.clear();
    if (!is_initialized()) {
        out_error = "Renderer is not initialized.";
        return false;
    }
    if (new_width == 0u || new_width > kMaxRenderTargetDim ||
        new_height == 0u || new_height > kMaxRenderTargetDim) {
        out_error = "Invalid resize dimensions (must be 1..16384).";
        return false;
    }

    impl_->unbind_ps_srvs();
    impl_->context->OMSetRenderTargets(0u, nullptr, nullptr);
    impl_->release_size_dependent_targets();
    impl_->context->Flush();

    if (!impl_->headless && impl_->swap_chain) {
        const HRESULT hr = impl_->swap_chain->ResizeBuffers(0u,
                                                            new_width,
                                                            new_height,
                                                            DXGI_FORMAT_UNKNOWN,
                                                            0u);
        if (FAILED(hr)) {
            impl_->release_size_dependent_targets();
            impl_->initialized = false;
            impl_->width = 0u;
            impl_->height = 0u;
            impl_->bloom_width = 0u;
            impl_->bloom_height = 0u;
            impl_->bloom_q_width = 0u;
            impl_->bloom_q_height = 0u;
            impl_->frame_finalized = true;
            out_error = hr_message("IDXGISwapChain::ResizeBuffers failed", hr);
            return false;
        }
    }

    if (!impl_->create_size_dependent_targets(new_width, new_height, out_error)) {
        impl_->release_size_dependent_targets();
        impl_->initialized = false;
        impl_->width = 0u;
        impl_->height = 0u;
        impl_->bloom_width = 0u;
        impl_->bloom_height = 0u;
        impl_->bloom_q_width = 0u;
        impl_->bloom_q_height = 0u;
        impl_->frame_finalized = true;
        return false;
    }

    impl_->frame_finalized = true;
    return true;
}

void Dx11Renderer::shutdown() {
    if (impl_) {
        impl_->reset();
    }
}

bool Dx11Renderer::compile_custom_2d_shader(const std::string& hlsl_source,
                                            std::string& out_compiler_error) {
    if (!is_initialized()) {
        out_compiler_error = "Renderer is not initialized.";
        return false;
    }
    ComPtr<ID3DBlob> ps_blob;
    if (!compile_hlsl_blob(hlsl_source, "main", "ps_4_0", ps_blob, out_compiler_error)) {
        return false;
    }
    ComPtr<ID3D11PixelShader> new_ps;
    const HRESULT hr = impl_->device->CreatePixelShader(ps_blob->GetBufferPointer(),
                                                        ps_blob->GetBufferSize(),
                                                        nullptr,
                                                        new_ps.GetAddressOf());
    if (FAILED(hr)) {
        out_compiler_error = hr_message("CreatePixelShader failed", hr);
        return false;
    }
    impl_->custom_quad_ps = std::move(new_ps);
    out_compiler_error.clear();
    return true;
}

void Dx11Renderer::reset_default_2d_shader() {
    if (impl_) {
        impl_->custom_quad_ps.Reset();
    }
}

bool Dx11Renderer::compile_custom_post_shader(const std::string& hlsl_source,
                                              std::string& out_compiler_error) {
    if (!is_initialized()) {
        out_compiler_error = "Renderer is not initialized.";
        return false;
    }
    ComPtr<ID3DBlob> ps_blob;
    if (!compile_hlsl_blob(hlsl_source, "main", "ps_5_0", ps_blob, out_compiler_error)) {
        return false;
    }
    ComPtr<ID3D11PixelShader> new_ps;
    const HRESULT hr = impl_->device->CreatePixelShader(ps_blob->GetBufferPointer(),
                                                        ps_blob->GetBufferSize(),
                                                        nullptr,
                                                        new_ps.GetAddressOf());
    if (FAILED(hr)) {
        out_compiler_error = hr_message("CreatePixelShader (post ps_5_0) failed", hr);
        return false;
    }
    impl_->custom_post_ps = std::move(new_ps);
    out_compiler_error.clear();
    return true;
}

void Dx11Renderer::reset_default_post_shader() {
    if (impl_) {
        impl_->custom_post_ps.Reset();
    }
}

u32 Dx11Renderer::create_texture_rgba8(u32 tex_w, u32 tex_h, const u8* rgba_pixels, bool pixel_art) {
    if (!is_initialized() ||
        tex_w == 0u || tex_w > kMaxRenderTargetDim ||
        tex_h == 0u || tex_h > kMaxRenderTargetDim ||
        rgba_pixels == nullptr) {
        return 0u;
    }
    const u64 total_bytes = static_cast<u64>(tex_w) * static_cast<u64>(tex_h) * 4ULL;
    if (total_bytes > kMaxTextureBytes) {
        return 0u;
    }
    const usize pitch_64 = static_cast<usize>(tex_w) * 4u;
    if (pitch_64 > static_cast<usize>(std::numeric_limits<UINT>::max())) {
        return 0u;
    }

    const bool generate_mips = (!pixel_art && tex_w >= 4u && tex_h >= 4u);

    D3D11_TEXTURE2D_DESC td{};
    td.Width = tex_w;
    td.Height = tex_h;
    td.MipLevels = generate_mips ? 0u : 1u;
    td.ArraySize = 1u;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1u;
    td.Usage = generate_mips ? D3D11_USAGE_DEFAULT : D3D11_USAGE_IMMUTABLE;
    td.BindFlags = generate_mips
        ? (D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET)
        : D3D11_BIND_SHADER_RESOURCE;
    td.MiscFlags = generate_mips ? D3D11_RESOURCE_MISC_GENERATE_MIPS : 0u;

    TextureEntry entry{};
    entry.pixel_art = pixel_art;
    if (generate_mips) {
        if (FAILED(impl_->device->CreateTexture2D(&td, nullptr, entry.tex.GetAddressOf()))) {
            return 0u;
        }
        impl_->context->UpdateSubresource(entry.tex.Get(),
                                          0u,
                                          nullptr,
                                          rgba_pixels,
                                          static_cast<UINT>(pitch_64),
                                          0u);
        D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
        srv_desc.Format = td.Format;
        srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        srv_desc.Texture2D.MostDetailedMip = 0u;
        srv_desc.Texture2D.MipLevels = ~0u;
        if (FAILED(impl_->device->CreateShaderResourceView(entry.tex.Get(), &srv_desc, entry.srv.GetAddressOf()))) {
            return 0u;
        }
        impl_->context->GenerateMips(entry.srv.Get());
    } else {
        D3D11_SUBRESOURCE_DATA init_data{};
        init_data.pSysMem = rgba_pixels;
        init_data.SysMemPitch = static_cast<UINT>(pitch_64);
        if (FAILED(impl_->device->CreateTexture2D(&td, &init_data, entry.tex.GetAddressOf()))) {
            return 0u;
        }
        if (FAILED(impl_->device->CreateShaderResourceView(entry.tex.Get(), nullptr, entry.srv.GetAddressOf()))) {
            return 0u;
        }
    }
    entry.alive = true;

    for (usize i = 0; i < impl_->textures.size(); ++i) {
        if (!impl_->textures[i].alive) {
            impl_->textures[i] = std::move(entry);
            return static_cast<u32>(i + 1u);
        }
    }
    impl_->textures.push_back(std::move(entry));
    return static_cast<u32>(impl_->textures.size());
}

u32 Dx11Renderer::create_texture_from_png_file(const std::string& path_utf8, bool pixel_art) {
    if (!is_initialized() || path_utf8.empty()) {
        return 0u;
    }
    u32 tex_w = 0u;
    u32 tex_h = 0u;
    std::vector<u8> rgba;
    if (!detail::decode_image_file_wic_rgba8(path_utf8, tex_w, tex_h, rgba)) {
        return 0u;
    }
    return create_texture_rgba8(tex_w, tex_h, rgba.data(), pixel_art);
}

u32 Dx11Renderer::create_texture_from_png_memory(const u8* data, usize size, bool pixel_art) {
    if (!is_initialized() || data == nullptr || size == 0u) {
        return 0u;
    }
    u32 tex_w = 0u;
    u32 tex_h = 0u;
    std::vector<u8> rgba;
    if (!decode_image_memory_wic_rgba8(data, size, tex_w, tex_h, rgba)) {
        return 0u;
    }
    return create_texture_rgba8(tex_w, tex_h, rgba.data(), pixel_art);
}

void Dx11Renderer::destroy_texture(u32 texture_id) {
    if (!impl_ || texture_id == 0u) {
        return;
    }
    const usize idx = static_cast<usize>(texture_id - 1u);
    if (idx >= impl_->textures.size()) {
        return;
    }
    impl_->textures[idx].srv.Reset();
    impl_->textures[idx].tex.Reset();
    impl_->textures[idx].alive = false;
}

void Dx11Renderer::begin_frame(f32 clear_r, f32 clear_g, f32 clear_b) {
    if (!is_initialized()) {
        return;
    }
    impl_->unbind_ps_srvs();
    impl_->spot_lights_3d.clear();
    impl_->pending_texts.clear();
    impl_->pending_ui_rects.clear();

    if (impl_->gpu_timer_active && impl_->gpu_timer_supported) {
        const u32 prev_slot = impl_->gpu_timer_active_slot;
        impl_->context->End(impl_->query_ts_end[prev_slot].Get());
        impl_->context->End(impl_->query_disjoint[prev_slot].Get());
        impl_->gpu_timer_active = false;
        ++impl_->query_frame_count;
    }
    if (impl_->gpu_timer_supported) {
        const u32 slot = static_cast<u32>(impl_->query_frame_count % Impl::kGpuTimerRingSize);
        impl_->context->Begin(impl_->query_disjoint[slot].Get());
        impl_->context->End(impl_->query_ts_begin[slot].Get());
        impl_->gpu_timer_active = true;
        impl_->gpu_timer_active_slot = slot;
    }

    const f32 clear_color[4] = {clear_r, clear_g, clear_b, 1.0f};
    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());
    impl_->context->ClearRenderTargetView(hdr_rtv, clear_color);
    impl_->context->ClearDepthStencilView(impl_->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0u);

    impl_->vp_x = 0u;
    impl_->vp_y = 0u;
    impl_->vp_width = impl_->width;
    impl_->vp_height = impl_->height;
    D3D11_VIEWPORT vp{};
    vp.Width = static_cast<f32>(impl_->width);
    vp.Height = static_cast<f32>(impl_->height);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    impl_->context->RSSetViewports(1u, &vp);

    impl_->stats.quads_drawn = 0u;
    impl_->stats.lights_active = 0u;
    impl_->stats.triangles_3d = 0u;
    impl_->shadow_map_valid = false;
    impl_->frame_finalized = false;
}

void Dx11Renderer::set_viewport(u32 x, u32 y, u32 w, u32 h) {
    if (!is_initialized() || w == 0u || h == 0u) {
        return;
    }
    impl_->vp_x = x;
    impl_->vp_y = y;
    impl_->vp_width = w;
    impl_->vp_height = h;
    D3D11_VIEWPORT vp{};
    vp.TopLeftX = static_cast<f32>(x);
    vp.TopLeftY = static_cast<f32>(y);
    vp.Width = static_cast<f32>(w);
    vp.Height = static_cast<f32>(h);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    impl_->context->RSSetViewports(1u, &vp);
}

void Dx11Renderer::reset_viewport() {
    if (!is_initialized()) {
        return;
    }
    impl_->vp_x = 0u;
    impl_->vp_y = 0u;
    impl_->vp_width = impl_->width;
    impl_->vp_height = impl_->height;
    D3D11_VIEWPORT vp{};
    vp.TopLeftX = 0.0f;
    vp.TopLeftY = 0.0f;
    vp.Width = static_cast<f32>(impl_->width);
    vp.Height = static_cast<f32>(impl_->height);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    impl_->context->RSSetViewports(1u, &vp);
}

void Dx11Renderer::draw_2d_scene(const Camera2D& cam,
                                 const Quad2D* quads,
                                 u32 quad_count,
                                 const PointLight2D* lights,
                                 u32 light_count,
                                 f32 ambient_intensity,
                                 const DebugBox2D* debug_boxes,
                                 u32 debug_count,
                                 const Occluder2D* occluders,
                                 u32 occluder_count) {
    if (!is_initialized()) {
        return;
    }

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const u32 active_lights = (lights != nullptr) ? std::min(light_count, kMaxPointLights) : 0u;
    const u32 active_occluders = (occluders != nullptr) ? std::min(occluder_count, kMaxOccluders2D) : 0u;

    SceneCB cb{};
    cb.cam_center_x = cam.center_x;
    cb.cam_center_y = cam.center_y;
    cb.cam_view_w = cam.view_width;
    cb.cam_view_h = cam.view_height;
    cb.ambient_intensity = ambient_intensity;
    cb.light_count = static_cast<f32>(active_lights);
    cb.inv_width = 1.0f / static_cast<f32>(std::max(impl_->width, 1u));
    cb.inv_height = 1.0f / static_cast<f32>(std::max(impl_->height, 1u));

    for (u32 i = 0; i < active_lights; ++i) {
        cb.lights[i].pos_x = lights[i].x;
        cb.lights[i].pos_y = lights[i].y;
        cb.lights[i].radius = lights[i].radius;
        cb.lights[i].intensity = lights[i].intensity;
        cb.lights[i].r = lights[i].r;
        cb.lights[i].g = lights[i].g;
        cb.lights[i].b = lights[i].b;
        cb.lights[i].pad = 0.0f;
    }

    cb.occluder_count = static_cast<f32>(active_occluders);
    for (u32 i = 0; i < active_occluders; ++i) {
        cb.occluders[i].min_x = occluders[i].min_x;
        cb.occluders[i].min_y = occluders[i].min_y;
        cb.occluders[i].max_x = occluders[i].max_x;
        cb.occluders[i].max_y = occluders[i].max_y;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->scene_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->scene_cb.Get(), 0u);

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_disabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    ID3D11Buffer* cbs[1] = {impl_->scene_cb.Get()};
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);

    // Draw instanced 2D quads batched by (texture_id, blend) runs.
    if (quads != nullptr && quad_count > 0u) {
        const usize bytes = static_cast<usize>(quad_count) * sizeof(Quad2D);
        if (ensure_dynamic_buffer(impl_->device.Get(),
                                  impl_->quad_vb,
                                  impl_->quad_vb_cap,
                                  bytes,
                                  D3D11_BIND_VERTEX_BUFFER)) {
            if (SUCCEEDED(impl_->context->Map(impl_->quad_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
                std::memcpy(mapped.pData, quads, bytes);
                impl_->context->Unmap(impl_->quad_vb.Get(), 0u);

                const UINT stride = sizeof(Quad2D);
                const UINT offset = 0u;
                ID3D11Buffer* vbs[1] = {impl_->quad_vb.Get()};
                impl_->context->IASetInputLayout(impl_->quad_layout.Get());
                impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
                impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                impl_->context->VSSetShader(impl_->quad_vs.Get(), nullptr, 0u);
                impl_->context->PSSetShader(
                    impl_->custom_quad_ps ? impl_->custom_quad_ps.Get() : impl_->default_quad_ps.Get(),
                    nullptr,
                    0u);

                u32 run_start = 0u;
                while (run_start < quad_count) {
                    const u32 tex_id = quads[run_start].texture_id;
                    const BlendMode mode = quads[run_start].blend;
                    u32 run_end = run_start + 1u;
                    while (run_end < quad_count &&
                           quads[run_end].texture_id == tex_id &&
                           quads[run_end].blend == mode) {
                        ++run_end;
                    }
                    ID3D11BlendState* bs = (mode == BlendMode::Additive)
                                               ? impl_->additive_blend_state.Get()
                                               : impl_->alpha_blend_state.Get();
                    impl_->context->OMSetBlendState(bs, blend_factor, 0xFFFFFFFFu);
                    impl_->bind_quad_texture(tex_id);
                    impl_->context->DrawInstanced(4u, run_end - run_start, 0u, run_start);
                    run_start = run_end;
                }
                impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);

                impl_->stats.quads_drawn += quad_count;
                impl_->stats.lights_active = active_lights;
            }
        }
    }

    // Draw debug wireframe boxes reusing persistent vector capacity.
    if (debug_boxes != nullptr && debug_count > 0u) {
        impl_->debug_verts.clear();
        const usize needed_verts = static_cast<usize>(debug_count) * 8u;
        if (impl_->debug_verts.capacity() < needed_verts) {
            impl_->debug_verts.reserve(needed_verts);
        }
        for (u32 i = 0; i < debug_count; ++i) {
            const DebugBox2D& b = debug_boxes[i];
            const DebugVertex bl{b.min_x, b.min_y, b.r, b.g, b.b};
            const DebugVertex br{b.max_x, b.min_y, b.r, b.g, b.b};
            const DebugVertex tr{b.max_x, b.max_y, b.r, b.g, b.b};
            const DebugVertex tl{b.min_x, b.max_y, b.r, b.g, b.b};
            impl_->debug_verts.push_back(bl);
            impl_->debug_verts.push_back(br);
            impl_->debug_verts.push_back(br);
            impl_->debug_verts.push_back(tr);
            impl_->debug_verts.push_back(tr);
            impl_->debug_verts.push_back(tl);
            impl_->debug_verts.push_back(tl);
            impl_->debug_verts.push_back(bl);
        }

        const usize bytes = impl_->debug_verts.size() * sizeof(DebugVertex);
        if (ensure_dynamic_buffer(impl_->device.Get(),
                                  impl_->debug_vb,
                                  impl_->debug_vb_cap,
                                  bytes,
                                  D3D11_BIND_VERTEX_BUFFER)) {
            if (SUCCEEDED(impl_->context->Map(impl_->debug_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
                std::memcpy(mapped.pData, impl_->debug_verts.data(), bytes);
                impl_->context->Unmap(impl_->debug_vb.Get(), 0u);

                const UINT stride = sizeof(DebugVertex);
                const UINT offset = 0u;
                ID3D11Buffer* vbs[1] = {impl_->debug_vb.Get()};
                impl_->context->IASetInputLayout(impl_->debug_layout.Get());
                impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
                impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
                impl_->context->VSSetShader(impl_->debug_vs.Get(), nullptr, 0u);
                impl_->context->PSSetShader(impl_->debug_ps.Get(), nullptr, 0u);
                impl_->context->Draw(static_cast<UINT>(impl_->debug_verts.size()), 0u);
            }
        }
    }

    impl_->frame_finalized = false;
}

void Dx11Renderer::set_skybox_3d(const Skybox3D& sky) {
    if (impl_) {
        impl_->skybox_3d = sky;
    }
}

const Skybox3D& Dx11Renderer::skybox_3d() const noexcept {
    static const Skybox3D kEmpty{};
    return impl_ ? impl_->skybox_3d : kEmpty;
}

void Dx11Renderer::draw_skybox_3d(const Camera3D& cam) {
    if (!is_initialized() || !impl_->skybox_3d.enabled || !impl_->skybox_ps) {
        return;
    }

    const Vec3 fwd = vec3_normalize(vec3_sub(cam.target, cam.pos));
    const Vec3 right = safe_right_axis(cam.up, fwd);
    const Vec3 up = vec3_cross(fwd, right);
    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    const f32 tan_half = std::tan(cam.fov_deg * (kPi / 360.0f));
    const Vec3 sun = vec3_normalize(impl_->skybox_3d.sun_dir);
    const bool has_env = impl_->is_texture_valid(impl_->skybox_3d.env_tex_id);

    SkyCB scb{};
    scb.cam_fwd_x = fwd.x; scb.cam_fwd_y = fwd.y; scb.cam_fwd_z = fwd.z; scb.tan_half_fov = tan_half;
    scb.cam_right_x = right.x; scb.cam_right_y = right.y; scb.cam_right_z = right.z; scb.aspect = aspect;
    scb.cam_up_x = up.x; scb.cam_up_y = up.y; scb.cam_up_z = up.z; scb.pad0 = has_env ? 1.0f : 0.0f;
    scb.zenith_r = impl_->skybox_3d.zenith_r; scb.zenith_g = impl_->skybox_3d.zenith_g; scb.zenith_b = impl_->skybox_3d.zenith_b;
    scb.horizon_r = impl_->skybox_3d.horizon_r; scb.horizon_g = impl_->skybox_3d.horizon_g; scb.horizon_b = impl_->skybox_3d.horizon_b;
    scb.ground_r = impl_->skybox_3d.ground_r; scb.ground_g = impl_->skybox_3d.ground_g; scb.ground_b = impl_->skybox_3d.ground_b;
    scb.sun_dir_x = sun.x; scb.sun_dir_y = sun.y; scb.sun_dir_z = sun.z; scb.sun_intensity = impl_->skybox_3d.sun_intensity;
    scb.sun_r = impl_->skybox_3d.sun_r; scb.sun_g = impl_->skybox_3d.sun_g; scb.sun_b = impl_->skybox_3d.sun_b;

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->sky_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, &scb, sizeof(scb));
    impl_->context->Unmap(impl_->sky_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, nullptr);
    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->opaque_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_disabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    ID3D11ShaderResourceView* env_srv = has_env
        ? impl_->textures[static_cast<usize>(impl_->skybox_3d.env_tex_id - 1u)].srv.Get()
        : impl_->white_srv.Get();
    ID3D11SamplerState* env_samp = impl_->sampler_linear_wrap.Get();

    impl_->context->IASetInputLayout(nullptr);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetShader(impl_->fs_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->skybox_ps.Get(), nullptr, 0u);
    ID3D11Buffer* cbs[1] = {impl_->sky_cb.Get()};
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetShaderResources(0u, 1u, &env_srv);
    impl_->context->PSSetSamplers(0u, 1u, &env_samp);
    impl_->context->Draw(3u, 0u);
    impl_->frame_finalized = false;
}

void Dx11Renderer::begin_shadow_pass(const ShadowConfig3D& cfg) {
    if (!is_initialized() || !impl_->shadow_dsv) {
        return;
    }
    impl_->unbind_ps_srvs();
    impl_->shadow_cfg = cfg;
    if (!cfg.enabled) {
        impl_->shadow_map_valid = false;
        return;
    }

    const Vec3 ldir = vec3_normalize(cfg.light_dir);
    const f32 dist = std::max(cfg.ortho_half_size * 1.6f, 20.0f);
    const Vec3 light_pos{
        cfg.focus_pos.x + ldir.x * dist,
        cfg.focus_pos.y + ldir.y * dist,
        cfg.focus_pos.z + ldir.z * dist,
    };
    const Vec3 up = (std::fabs(ldir.y) > 0.98f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    const Mat4 lview = mat4_look_at_lh(light_pos, cfg.focus_pos, up);
    const Mat4 lproj = mat4_ortho_lh(cfg.ortho_half_size * 2.0f, cfg.ortho_half_size * 2.0f, cfg.near_z, cfg.far_z);
    impl_->light_view_proj = Mat4::multiply(lview, lproj);
    impl_->shadow_map_valid = true;

    impl_->context->OMSetRenderTargets(0u, nullptr, impl_->shadow_dsv.Get());
    impl_->context->ClearDepthStencilView(impl_->shadow_dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0u);

    D3D11_VIEWPORT svp{};
    svp.Width = static_cast<f32>(kShadowMapSize);
    svp.Height = static_cast<f32>(kShadowMapSize);
    svp.MinDepth = 0.0f;
    svp.MaxDepth = 1.0f;
    impl_->context->RSSetViewports(1u, &svp);
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());
}

void Dx11Renderer::draw_shadow_caster(const MeshVertex3D* verts,
                                      u32 vert_count,
                                      const u32* indices,
                                      u32 index_count,
                                      const Mat4* model_matrix) {
    if (!is_initialized() || !impl_->shadow_map_valid || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.light_view_proj = impl_->light_view_proj;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->shadow_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(nullptr, nullptr, 0u);
    impl_->context->DrawIndexed(index_count, 0u, 0);
}

void Dx11Renderer::draw_shadow_caster_instanced(const MeshVertex3D* verts,
                                                u32 vert_count,
                                                const u32* indices,
                                                u32 index_count,
                                                const MeshInstance3D* instances,
                                                u32 instance_count) {
    if (!is_initialized() || !impl_->shadow_map_valid || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u || instances == nullptr || instance_count == 0u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    const usize inst_bytes = static_cast<usize>(instance_count) * sizeof(MeshInstance3D);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_inst_vb, impl_->mesh_inst_vb_cap, inst_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_inst_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, instances, inst_bytes);
    impl_->context->Unmap(impl_->mesh_inst_vb.Get(), 0u);

    MeshCB cb{};
    cb.model = Mat4::identity();
    cb.light_view_proj = impl_->light_view_proj;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    const UINT strides[2] = {sizeof(MeshVertex3D), sizeof(MeshInstance3D)};
    const UINT offsets[2] = {0u, 0u};
    ID3D11Buffer* vbs[2] = {impl_->mesh_vb.Get(), impl_->mesh_inst_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    impl_->context->IASetInputLayout(impl_->mesh_inst_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 2u, vbs, strides, offsets);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->shadow_inst_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(nullptr, nullptr, 0u);
    impl_->context->DrawIndexedInstanced(index_count, instance_count, 0u, 0, 0u);
}

void Dx11Renderer::draw_shadow_caster_skinned(const SkinnedVertex3D* verts,
                                              u32 vert_count,
                                              const u32* indices,
                                              u32 index_count,
                                              const Mat4* bone_matrices,
                                              u32 bone_count,
                                              const Mat4* model_matrix) {
    if (!is_initialized() || !impl_->shadow_map_valid || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(SkinnedVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_skinned_vb, impl_->mesh_skinned_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_skinned_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_skinned_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    BonePaletteCB bcb{};
    const u32 active_bones = (bone_matrices != nullptr) ? std::min(bone_count, kMaxBones) : 0u;
    for (u32 i = 0u; i < kMaxBones; ++i) {
        bcb.bones[i] = (i < active_bones) ? bone_matrices[i] : Mat4::identity();
    }
    if (FAILED(impl_->context->Map(impl_->bone_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &bcb, sizeof(bcb));
    impl_->context->Unmap(impl_->bone_cb.Get(), 0u);

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.light_view_proj = impl_->light_view_proj;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    const UINT stride = sizeof(SkinnedVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_skinned_vb.Get()};
    ID3D11Buffer* vs_cbs[2] = {impl_->mesh_cb.Get(), impl_->bone_cb.Get()};
    impl_->context->IASetInputLayout(impl_->shadow_skinned_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 2u, vs_cbs);
    impl_->context->VSSetShader(impl_->shadow_skinned_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(nullptr, nullptr, 0u);
    impl_->context->DrawIndexed(index_count, 0u, 0);
}

void Dx11Renderer::end_shadow_pass() {
    if (!is_initialized()) {
        return;
    }
    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    D3D11_VIEWPORT vp{};
    vp.TopLeftX = static_cast<f32>(impl_->vp_x);
    vp.TopLeftY = static_cast<f32>(impl_->vp_y);
    vp.Width = static_cast<f32>(std::max(impl_->vp_width, 1u));
    vp.Height = static_cast<f32>(std::max(impl_->vp_height, 1u));
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    impl_->context->RSSetViewports(1u, &vp);
}

void Dx11Renderer::draw_3d_mesh(const Camera3D& cam,
                                const MeshVertex3D* verts,
                                u32 vert_count,
                                const u32* indices,
                                u32 index_count,
                                Vec3 light_dir,
                                const PointLight3D* lights,
                                u32 light_count,
                                const Mat4* model_matrix,
                                u32 texture_id) {
    Material3D mat{};
    mat.albedo_tex_id = texture_id;
    draw_3d_mesh_pbr(cam, verts, vert_count, indices, index_count, mat, light_dir, lights, light_count, model_matrix);
}

void Dx11Renderer::draw_3d_mesh_pbr(const Camera3D& cam,
                                    const MeshVertex3D* verts,
                                    u32 vert_count,
                                    const u32* indices,
                                    u32 index_count,
                                    const Material3D& material,
                                    Vec3 light_dir,
                                    const PointLight3D* lights,
                                    u32 light_count,
                                    const Mat4* model_matrix) {
    if (!is_initialized() || verts == nullptr || vert_count == 0u || indices == nullptr || index_count < 3u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 norm_light = vec3_normalize(light_dir);
    const u32 active_pl = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

    auto resolve_srv = [&](u32 tex_id) -> ID3D11ShaderResourceView* {
        if (tex_id != 0u) {
            const usize idx = static_cast<usize>(tex_id - 1u);
            if (idx < impl_->textures.size() && impl_->textures[idx].alive && impl_->textures[idx].srv) {
                return impl_->textures[idx].srv.Get();
            }
        }
        return impl_->white_srv.Get();
    };

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.view_proj = Mat4::multiply(view, proj);
    cb.light_view_proj = impl_->light_view_proj;
    cb.light_dir_x = norm_light.x;
    cb.light_dir_y = norm_light.y;
    cb.light_dir_z = norm_light.z;
    cb.ambient = 0.22f;
    cb.point_light_count = static_cast<f32>(active_pl);
    cb.cam_pos_x = cam.pos.x;
    cb.cam_pos_y = cam.pos.y;
    cb.cam_pos_z = cam.pos.z;
    cb.fog_r = impl_->fog_3d.r;
    cb.fog_g = impl_->fog_3d.g;
    cb.fog_b = impl_->fog_3d.b;
    cb.fog_enabled = impl_->fog_3d.enabled ? 1.0f : 0.0f;
    cb.fog_start = impl_->fog_3d.start;
    cb.fog_end = impl_->fog_3d.end;
    cb.pbr_roughness = material.roughness;
    cb.pbr_metallic = material.metallic;
    cb.pbr_emissive = material.emissive;
    cb.pbr_normal_scale = material.normal_scale;
    cb.has_normal_map = impl_->is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
    cb.has_orm_map = impl_->is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
    cb.shadow_enabled = impl_->shadow_map_valid ? 1.0f : 0.0f;
    cb.shadow_bias = impl_->shadow_cfg.bias;
    cb.shadow_strength = impl_->shadow_cfg.strength;
    cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
    cb.has_emissive_map = impl_->is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
    cb.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
    cb.debug_view_mode = static_cast<f32>(static_cast<u32>(impl_->debug_view_mode));
    for (u32 i = 0; i < active_pl; ++i) {
        cb.point_lights[i].pos_x = lights[i].pos.x;
        cb.point_lights[i].pos_y = lights[i].pos.y;
        cb.point_lights[i].pos_z = lights[i].pos.z;
        cb.point_lights[i].radius = lights[i].radius;
        cb.point_lights[i].r = lights[i].r;
        cb.point_lights[i].g = lights[i].g;
        cb.point_lights[i].b = lights[i].b;
        cb.point_lights[i].intensity = lights[i].intensity;
    }

    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool use_depth_write = (material.alpha_mode != AlphaMode3D::Blend);
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(
        use_depth_write ? impl_->depth_enabled_state.Get() : impl_->depth_read_only_state.Get(), 0u);
    impl_->context->RSSetState(impl_->resolve_3d_rasterizer(material));

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[5] = {
        resolve_srv(material.albedo_tex_id),
        resolve_srv(material.normal_tex_id),
        resolve_srv(material.orm_tex_id),
        impl_->shadow_srv.Get(),
        resolve_srv(material.emissive_tex_id),
    };
    ID3D11SamplerState* samps[3] = {
        impl_->resolve_texture_sampler_wrap(material.albedo_tex_id),
        impl_->sampler_shadow_pcf.Get(),
        impl_->sampler_aniso_wrap.Get(),
    };

    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    const u32 active_sl = impl_->upload_and_bind_spot_lights_ps();
    impl_->context->VSSetShader(impl_->mesh_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->PSSetShaderResources(0u, 5u, srvs);
    impl_->context->PSSetSamplers(0u, 3u, samps);
    impl_->context->DrawIndexed(index_count, 0u, 0);

    impl_->stats.triangles_3d += index_count / 3u;
    impl_->stats.lights_active = std::max(impl_->stats.lights_active, active_pl + active_sl);
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_3d_mesh_instanced(const Camera3D& cam,
                                          const MeshVertex3D* verts,
                                          u32 vert_count,
                                          const u32* indices,
                                          u32 index_count,
                                          const MeshInstance3D* instances,
                                          u32 instance_count,
                                          const Material3D& material,
                                          Vec3 light_dir,
                                          const PointLight3D* lights,
                                          u32 light_count) {
    if (!is_initialized()) {
        return;
    }
    impl_->draw_3d_mesh_instanced_internal(cam,
                                           verts,
                                           vert_count,
                                           indices,
                                           index_count,
                                           instances,
                                           instance_count,
                                           material,
                                           light_dir,
                                           lights,
                                           light_count,
                                           true);
}

void Dx11Renderer::draw_3d_mesh_skinned(const Camera3D& cam,
                                        const SkinnedVertex3D* verts,
                                        u32 vert_count,
                                        const u32* indices,
                                        u32 index_count,
                                        const Mat4* bone_matrices,
                                        u32 bone_count,
                                        const Material3D& material,
                                        Vec3 light_dir,
                                        const PointLight3D* lights,
                                        u32 light_count,
                                        const Mat4* model_matrix) {
    if (!is_initialized() || verts == nullptr || vert_count == 0u || indices == nullptr || index_count < 3u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(SkinnedVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_skinned_vb, impl_->mesh_skinned_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_skinned_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_skinned_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    BonePaletteCB bcb{};
    const u32 active_bones = (bone_matrices != nullptr) ? std::min(bone_count, kMaxBones) : 0u;
    for (u32 i = 0u; i < kMaxBones; ++i) {
        bcb.bones[i] = (i < active_bones) ? bone_matrices[i] : Mat4::identity();
    }
    if (FAILED(impl_->context->Map(impl_->bone_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &bcb, sizeof(bcb));
    impl_->context->Unmap(impl_->bone_cb.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 norm_light = vec3_normalize(light_dir);
    const u32 active_pl = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

    auto resolve_srv = [&](u32 tex_id) -> ID3D11ShaderResourceView* {
        if (impl_->is_texture_valid(tex_id)) {
            return impl_->textures[static_cast<usize>(tex_id - 1u)].srv.Get();
        }
        return impl_->white_srv.Get();
    };

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.view_proj = Mat4::multiply(view, proj);
    cb.light_view_proj = impl_->light_view_proj;
    cb.light_dir_x = norm_light.x; cb.light_dir_y = norm_light.y; cb.light_dir_z = norm_light.z;
    cb.ambient = 0.22f;
    cb.point_light_count = static_cast<f32>(active_pl);
    cb.cam_pos_x = cam.pos.x; cb.cam_pos_y = cam.pos.y; cb.cam_pos_z = cam.pos.z;
    cb.fog_r = impl_->fog_3d.r; cb.fog_g = impl_->fog_3d.g; cb.fog_b = impl_->fog_3d.b;
    cb.fog_enabled = impl_->fog_3d.enabled ? 1.0f : 0.0f;
    cb.fog_start = impl_->fog_3d.start; cb.fog_end = impl_->fog_3d.end;
    cb.pbr_roughness = material.roughness;
    cb.pbr_metallic = material.metallic;
    cb.pbr_emissive = material.emissive;
    cb.pbr_normal_scale = material.normal_scale;
    cb.has_normal_map = impl_->is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
    cb.has_orm_map = impl_->is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
    cb.shadow_enabled = impl_->shadow_map_valid ? 1.0f : 0.0f;
    cb.shadow_bias = impl_->shadow_cfg.bias;
    cb.shadow_strength = impl_->shadow_cfg.strength;
    cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
    cb.has_emissive_map = impl_->is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
    cb.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
    cb.debug_view_mode = static_cast<f32>(static_cast<u32>(impl_->debug_view_mode));
    for (u32 i = 0; i < active_pl; ++i) {
        cb.point_lights[i].pos_x = lights[i].pos.x; cb.point_lights[i].pos_y = lights[i].pos.y; cb.point_lights[i].pos_z = lights[i].pos.z;
        cb.point_lights[i].radius = lights[i].radius;
        cb.point_lights[i].r = lights[i].r; cb.point_lights[i].g = lights[i].g; cb.point_lights[i].b = lights[i].b;
        cb.point_lights[i].intensity = lights[i].intensity;
    }

    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool use_depth_write = (material.alpha_mode != AlphaMode3D::Blend);
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(
        use_depth_write ? impl_->depth_enabled_state.Get() : impl_->depth_read_only_state.Get(), 0u);
    impl_->context->RSSetState(impl_->resolve_3d_rasterizer(material));

    const UINT stride = sizeof(SkinnedVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_skinned_vb.Get()};
    ID3D11Buffer* vs_cbs[2] = {impl_->mesh_cb.Get(), impl_->bone_cb.Get()};
    ID3D11Buffer* ps_cbs[1] = {impl_->mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[5] = {
        resolve_srv(material.albedo_tex_id),
        resolve_srv(material.normal_tex_id),
        resolve_srv(material.orm_tex_id),
        impl_->shadow_srv.Get(),
        resolve_srv(material.emissive_tex_id),
    };
    ID3D11SamplerState* samps[3] = {
        impl_->resolve_texture_sampler_wrap(material.albedo_tex_id),
        impl_->sampler_shadow_pcf.Get(),
        impl_->sampler_aniso_wrap.Get(),
    };

    impl_->context->IASetInputLayout(impl_->mesh_skinned_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 2u, vs_cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, ps_cbs);
    const u32 active_sl = impl_->upload_and_bind_spot_lights_ps();
    impl_->context->VSSetShader(impl_->mesh_skinned_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->PSSetShaderResources(0u, 5u, srvs);
    impl_->context->PSSetSamplers(0u, 3u, samps);
    impl_->context->DrawIndexed(index_count, 0u, 0);

    impl_->stats.triangles_3d += index_count / 3u;
    impl_->stats.lights_active = std::max(impl_->stats.lights_active, active_pl + active_sl);
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_3d_billboards(const Camera3D& cam,
                                      const Billboard3D* billboards,
                                      u32 count) {
    if (!is_initialized() || billboards == nullptr || count == 0u) {
        return;
    }

    std::vector<u32> order(count);
    for (u32 i = 0u; i < count; ++i) {
        order[i] = i;
    }
    auto dist_sq_from_cam = [&](u32 idx) -> f32 {
        const Vec3 d = vec3_sub(billboards[idx].pos, cam.pos);
        return vec3_dot(d, d);
    };
    const auto alpha_end = std::stable_partition(order.begin(), order.end(), [&](u32 idx) {
        return billboards[idx].blend == BlendMode::Alpha;
    });
    std::stable_sort(order.begin(), alpha_end, [&](u32 a, u32 b) {
        return dist_sq_from_cam(a) > dist_sq_from_cam(b);
    });

    std::vector<GpuBillboard3D> gpu_bbs(count);
    for (u32 i = 0u; i < count; ++i) {
        const Billboard3D& bb = billboards[order[i]];
        gpu_bbs[i] = GpuBillboard3D{
            bb.pos.x, bb.pos.y, bb.pos.z, bb.size,
            bb.r, bb.g, bb.b, bb.a,
            bb.emissive,
        };
    }

    const usize vb_bytes = gpu_bbs.size() * sizeof(GpuBillboard3D);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->bb_vb, impl_->bb_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->bb_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, gpu_bbs.data(), vb_bytes);
    impl_->context->Unmap(impl_->bb_vb.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 fwd = vec3_normalize(vec3_sub(cam.target, cam.pos));
    const Vec3 right = safe_right_axis(cam.up, fwd);
    const Vec3 up = vec3_cross(fwd, right);

    BillboardCB bcb{};
    bcb.view_proj = Mat4::multiply(view, proj);
    bcb.cam_right_x = right.x; bcb.cam_right_y = right.y; bcb.cam_right_z = right.z;
    bcb.cam_up_x = up.x; bcb.cam_up_y = up.y; bcb.cam_up_z = up.z;
    bcb.has_texture = impl_->is_texture_valid(billboards[order[0]].texture_id) ? 1.0f : 0.0f;
    if (FAILED(impl_->context->Map(impl_->bb_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &bcb, sizeof(bcb));
    impl_->context->Unmap(impl_->bb_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());
    impl_->context->OMSetDepthStencilState(impl_->depth_read_only_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    const UINT stride = sizeof(GpuBillboard3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->bb_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->bb_cb.Get()};
    impl_->context->IASetInputLayout(impl_->bb_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->bb_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->bb_ps.Get(), nullptr, 0u);

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 run_start = 0u;
    while (run_start < count) {
        const u32 tex_id = billboards[order[run_start]].texture_id;
        const BlendMode mode = billboards[order[run_start]].blend;
        u32 run_end = run_start + 1u;
        while (run_end < count &&
               billboards[order[run_end]].texture_id == tex_id &&
               billboards[order[run_end]].blend == mode) {
            ++run_end;
        }
        const f32 run_has_tex = impl_->is_texture_valid(tex_id) ? 1.0f : 0.0f;
        if (run_has_tex != bcb.has_texture) {
            bcb.has_texture = run_has_tex;
            if (SUCCEEDED(impl_->context->Map(impl_->bb_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
                std::memcpy(mapped.pData, &bcb, sizeof(bcb));
                impl_->context->Unmap(impl_->bb_cb.Get(), 0u);
            }
        }
        ID3D11BlendState* bs = (mode == BlendMode::Additive) ? impl_->additive_blend_state.Get() : impl_->alpha_blend_state.Get();
        impl_->context->OMSetBlendState(bs, blend_factor, 0xFFFFFFFFu);
        impl_->bind_quad_texture(tex_id);
        impl_->context->DrawInstanced(4u, run_end - run_start, 0u, run_start);
        run_start = run_end;
    }
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());
    impl_->stats.quads_drawn += count;
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_3d_decals(const Camera3D& cam,
                                  const Decal3D* decals,
                                  u32 count,
                                  const Vec3& light_dir,
                                  const PointLight3D* point_lights,
                                  u32 point_light_count) {
    if (!is_initialized() || decals == nullptr || count == 0u) {
        return;
    }
    std::vector<MeshVertex3D> quad_v;
    std::vector<u32> quad_i;
    build_plane_mesh(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, quad_v, quad_i);

    std::vector<MeshInstance3D> insts(count);
    for (u32 i = 0u; i < count; ++i) {
        const auto& d = decals[i];
        const Mat4 s = Mat4::scale(std::max(d.width, 0.05f), 1.0f, std::max(d.depth, 0.05f));
        const Mat4 r = Mat4::rotation_y(d.rotation_y);
        const Mat4 t = Mat4::translation(d.pos.x, d.pos.y + 0.025f, d.pos.z);
        insts[i].model = Mat4::multiply(Mat4::multiply(s, r), t);
        insts[i].r = d.r;
        insts[i].g = d.g;
        insts[i].b = d.b;
        insts[i].a = d.a;
    }
    u32 run_start = 0u;
    while (run_start < count) {
        const u32 tex_id = decals[run_start].texture_id;
        u32 run_end = run_start + 1u;
        while (run_end < count && decals[run_end].texture_id == tex_id) {
            ++run_end;
        }
        Material3D mat{};
        mat.roughness = 0.85f;
        mat.metallic = 0.0f;
        mat.albedo_tex_id = tex_id;
        impl_->draw_3d_mesh_instanced_internal(cam,
                                               quad_v.data(),
                                               static_cast<u32>(quad_v.size()),
                                               quad_i.data(),
                                               static_cast<u32>(quad_i.size()),
                                               insts.data() + run_start,
                                               run_end - run_start,
                                               mat,
                                               light_dir,
                                               point_lights,
                                               point_light_count,
                                               false);
        run_start = run_end;
    }
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
}

void Dx11Renderer::draw_3d_water(const Camera3D& cam,
                                 const WaterPlane3D& water,
                                 Vec3 light_dir) {
    if (!is_initialized() || !impl_->water_vs || !impl_->water_ps) {
        return;
    }
    constexpr u32 kGrid = 24u;
    std::vector<MeshVertex3D> verts;
    std::vector<u32> indices;
    verts.reserve((kGrid + 1u) * (kGrid + 1u));
    indices.reserve(kGrid * kGrid * 6u);
    const f32 half_w = std::max(water.width, 1.0f) * 0.5f;
    const f32 half_d = std::max(water.depth, 1.0f) * 0.5f;
    for (u32 z = 0u; z <= kGrid; ++z) {
        const f32 tz = static_cast<f32>(z) / static_cast<f32>(kGrid);
        for (u32 x = 0u; x <= kGrid; ++x) {
            const f32 tx = static_cast<f32>(x) / static_cast<f32>(kGrid);
            MeshVertex3D v{};
            v.px = water.center.x + (tx * 2.0f - 1.0f) * half_w;
            v.py = water.center.y;
            v.pz = water.center.z + (tz * 2.0f - 1.0f) * half_d;
            v.ny = 1.0f;
            v.u = tx;
            v.v = tz;
            verts.push_back(v);
        }
    }
    for (u32 z = 0u; z < kGrid; ++z) {
        for (u32 x = 0u; x < kGrid; ++x) {
            const u32 i0 = z * (kGrid + 1u) + x;
            const u32 i1 = i0 + 1u;
            const u32 i2 = i0 + (kGrid + 1u);
            const u32 i3 = i2 + 1u;
            indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
            indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
        }
    }

    const usize vb_bytes = verts.size() * sizeof(MeshVertex3D);
    const usize ib_bytes = indices.size() * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts.data(), vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices.data(), ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 norm_light = vec3_normalize(light_dir);

    WaterCB wcb{};
    wcb.view_proj = Mat4::multiply(view, proj);
    wcb.cam_pos_x = cam.pos.x; wcb.cam_pos_y = cam.pos.y; wcb.cam_pos_z = cam.pos.z;
    wcb.time_sec = water.time_sec;
    wcb.wave_amp = water.wave_amp; wcb.wave_freq = water.wave_freq; wcb.alpha = water.alpha;
    wcb.shallow_r = water.shallow_r; wcb.shallow_g = water.shallow_g; wcb.shallow_b = water.shallow_b;
    wcb.deep_r = water.deep_r; wcb.deep_g = water.deep_g; wcb.deep_b = water.deep_b;
    wcb.sun_dir_x = norm_light.x; wcb.sun_dir_y = norm_light.y; wcb.sun_dir_z = norm_light.z;
    if (FAILED(impl_->context->Map(impl_->water_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &wcb, sizeof(wcb));
    impl_->context->Unmap(impl_->water_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());
    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_read_only_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->water_cb.Get()};
    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->water_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->water_ps.Get(), nullptr, 0u);
    impl_->context->DrawIndexed(static_cast<UINT>(indices.size()), 0u, 0);

    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());
    impl_->stats.triangles_3d += static_cast<u32>(indices.size() / 3u);
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_3d_debug_box(const Camera3D& cam,
                                     Vec3 min_p,
                                     Vec3 max_p,
                                     f32 r,
                                     f32 g,
                                     f32 b) {
    if (!is_initialized()) {
        return;
    }

    const DebugVertex3D c000{min_p.x, min_p.y, min_p.z, r, g, b};
    const DebugVertex3D c100{max_p.x, min_p.y, min_p.z, r, g, b};
    const DebugVertex3D c110{max_p.x, max_p.y, min_p.z, r, g, b};
    const DebugVertex3D c010{min_p.x, max_p.y, min_p.z, r, g, b};
    const DebugVertex3D c001{min_p.x, min_p.y, max_p.z, r, g, b};
    const DebugVertex3D c101{max_p.x, min_p.y, max_p.z, r, g, b};
    const DebugVertex3D c111{max_p.x, max_p.y, max_p.z, r, g, b};
    const DebugVertex3D c011{min_p.x, max_p.y, max_p.z, r, g, b};

    const DebugVertex3D verts[24] = {
        // Bottom face
        c000, c100, c100, c101, c101, c001, c001, c000,
        // Top face
        c010, c110, c110, c111, c111, c011, c011, c010,
        // Vertical pillars
        c000, c010, c100, c110, c101, c111, c001, c011,
    };

    impl_->draw_3d_lines_internal(cam, verts, 24u);
}

void Dx11Renderer::draw_3d_line(const Camera3D& cam,
                                Vec3 a,
                                Vec3 b,
                                f32 r,
                                f32 g,
                                f32 b_col) {
    if (!is_initialized() ||
        !std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
        !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b_col)) {
        return;
    }
    const DebugVertex3D verts[2] = {
        {a.x, a.y, a.z, r, g, b_col},
        {b.x, b.y, b.z, r, g, b_col},
    };
    impl_->draw_3d_lines_internal(cam, verts, 2u);
}

void Dx11Renderer::draw_3d_sphere_wire(const Camera3D& cam,
                                       Vec3 center,
                                       f32 radius,
                                       f32 r,
                                       f32 g,
                                       f32 b_col,
                                       u32 segments) {
    if (!is_initialized() ||
        !std::isfinite(center.x) || !std::isfinite(center.y) || !std::isfinite(center.z) ||
        !std::isfinite(radius) || radius <= 0.0f ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b_col)) {
        return;
    }
    const u32 segs = std::clamp(segments, 4u, 128u);
    std::vector<DebugVertex3D> verts;
    verts.reserve(static_cast<usize>(segs) * 6u);
    const f32 step = (2.0f * kPi) / static_cast<f32>(segs);
    for (u32 i = 0u; i < segs; ++i) {
        const f32 a0 = static_cast<f32>(i) * step;
        const f32 a1 = static_cast<f32>(i + 1u) * step;
        const f32 c0 = std::cos(a0) * radius;
        const f32 s0 = std::sin(a0) * radius;
        const f32 c1 = std::cos(a1) * radius;
        const f32 s1 = std::sin(a1) * radius;

        // XY circle
        verts.push_back({center.x + c0, center.y + s0, center.z, r, g, b_col});
        verts.push_back({center.x + c1, center.y + s1, center.z, r, g, b_col});
        // XZ circle
        verts.push_back({center.x + c0, center.y, center.z + s0, r, g, b_col});
        verts.push_back({center.x + c1, center.y, center.z + s1, r, g, b_col});
        // YZ circle
        verts.push_back({center.x, center.y + c0, center.z + s0, r, g, b_col});
        verts.push_back({center.x, center.y + c1, center.z + s1, r, g, b_col});
    }
    impl_->draw_3d_lines_internal(cam, verts.data(), static_cast<u32>(verts.size()));
}

void Dx11Renderer::draw_2d_line(const Camera2D& cam,
                                f32 x0,
                                f32 y0,
                                f32 x1,
                                f32 y1,
                                f32 r,
                                f32 g,
                                f32 b_col) {
    if (!is_initialized() ||
        !std::isfinite(x0) || !std::isfinite(y0) ||
        !std::isfinite(x1) || !std::isfinite(y1) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b_col)) {
        return;
    }

    SceneCB cb{};
    cb.cam_center_x = cam.center_x;
    cb.cam_center_y = cam.center_y;
    cb.cam_view_w = cam.view_width;
    cb.cam_view_h = cam.view_height;
    cb.inv_width = 1.0f / static_cast<f32>(std::max(impl_->width, 1u));
    cb.inv_height = 1.0f / static_cast<f32>(std::max(impl_->height, 1u));

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->scene_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->scene_cb.Get(), 0u);

    const DebugVertex verts[2] = {
        {x0, y0, r, g, b_col},
        {x1, y1, r, g, b_col},
    };
    const usize bytes = sizeof(verts);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->debug_vb, impl_->debug_vb_cap, bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }
    if (FAILED(impl_->context->Map(impl_->debug_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, verts, bytes);
    impl_->context->Unmap(impl_->debug_vb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_disabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    const UINT stride = sizeof(DebugVertex);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->debug_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->scene_cb.Get()};
    impl_->context->IASetInputLayout(impl_->debug_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->debug_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->debug_ps.Get(), nullptr, 0u);
    impl_->context->Draw(2u, 0u);

    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_ui_rect_screen(f32 x_px,
                                       f32 y_px,
                                       f32 w_px,
                                       f32 h_px,
                                       f32 r,
                                       f32 g,
                                       f32 b,
                                       f32 a) {
    if (!is_initialized() ||
        !std::isfinite(x_px) || !std::isfinite(y_px) ||
        !std::isfinite(w_px) || !std::isfinite(h_px) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a) ||
        w_px <= 0.0f || h_px <= 0.0f) {
        return;
    }
    impl_->pending_ui_rects.push_back(UiRectDraw{x_px, y_px, w_px, h_px, r, g, b, a});
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_text_screen(f32 x_px,
                                    f32 y_px,
                                    f32 scale,
                                    f32 r,
                                    f32 g,
                                    f32 b,
                                    f32 a,
                                    std::string_view text) {
    if (!is_initialized() || text.empty() ||
        !std::isfinite(x_px) || !std::isfinite(y_px) || !std::isfinite(scale) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a)) {
        return;
    }
    TextDraw td{};
    td.x = x_px;
    td.y = y_px;
    td.scale = scale;
    td.r = r;
    td.g = g;
    td.b = b;
    td.a = a;
    td.text.assign(text.data(), text.size());
    impl_->pending_texts.push_back(std::move(td));
    impl_->frame_finalized = false;
}

void Dx11Renderer::end_frame() {
    if (!is_initialized() || impl_->frame_finalized) {
        return;
    }

    auto* ctx = impl_->context.Get();
    impl_->unbind_ps_srvs();

    const bool debug_bypass = (impl_->debug_view_mode == DebugViewMode::Depth ||
                               impl_->debug_view_mode == DebugViewMode::WorldNormal);

    // Update PostCB
    PostCB pcb{};
    pcb.time_sec = impl_->post_cfg.time_sec;
    pcb.exposure = impl_->post_cfg.exposure;
    pcb.bloom_intensity = impl_->post_cfg.bloom_intensity;
    pcb.vignette = impl_->post_cfg.vignette;
    pcb.inv_width = 1.0f / static_cast<f32>(std::max(impl_->width, 1u));
    pcb.inv_height = 1.0f / static_cast<f32>(std::max(impl_->height, 1u));
    pcb.bloom_threshold = impl_->post_cfg.bloom_threshold;
    pcb.enable_bloom = (impl_->post_cfg.enable_bloom && !debug_bypass) ? 1.0f : 0.0f;
    pcb.ssao_strength = impl_->post_cfg.ssao_strength;
    pcb.saturation = impl_->post_cfg.saturation;
    pcb.contrast = impl_->post_cfg.contrast;
    pcb.temperature = impl_->post_cfg.temperature;
    pcb.chromatic_aberration = impl_->post_cfg.chromatic_aberration;
    pcb.film_grain = impl_->post_cfg.film_grain;
    pcb.pad0 = debug_bypass ? 1.0f : 0.0f;

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(ctx->Map(impl_->post_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        std::memcpy(mapped.pData, &pcb, sizeof(pcb));
        ctx->Unmap(impl_->post_cb.Get(), 0u);
    }

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ctx->OMSetBlendState(impl_->opaque_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    ctx->OMSetDepthStencilState(impl_->depth_disabled_state.Get(), 0u);
    ctx->RSSetState(impl_->rast_no_cull.Get());

    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(impl_->fs_vs.Get(), nullptr, 0u);

    ID3D11Buffer* post_cbs[1] = {impl_->post_cb.Get()};
    ID3D11SamplerState* linear_samps[1] = {impl_->sampler_linear_clamp.Get()};
    ctx->PSSetConstantBuffers(0u, 1u, post_cbs);
    ctx->PSSetSamplers(0u, 1u, linear_samps);

    // Passes 1–3: Half-resolution Bloom (Bright-Pass + Horizontal & Vertical 9-tap Gaussian Blur)
    if (impl_->post_cfg.enable_bloom && !debug_bypass) {
        D3D11_VIEWPORT bvp{};
        bvp.Width = static_cast<f32>(impl_->bloom_width);
        bvp.Height = static_cast<f32>(impl_->bloom_height);
        bvp.MinDepth = 0.0f;
        bvp.MaxDepth = 1.0f;
        ctx->RSSetViewports(1u, &bvp);

        // Pass 1: Bright-pass (hdr_srv -> bloom_a_rtv)
        ID3D11RenderTargetView* bloom_a_rtv = impl_->bloom_a_rtv.Get();
        ctx->OMSetRenderTargets(1u, &bloom_a_rtv, nullptr);
        ID3D11ShaderResourceView* hdr_srv = impl_->hdr_srv.Get();
        ctx->PSSetShaderResources(0u, 1u, &hdr_srv);
        ctx->PSSetShader(impl_->bloom_bright_ps.Get(), nullptr, 0u);
        ctx->Draw(3u, 0u);
        impl_->unbind_ps_srvs();

        // Pass 2: Horizontal blur (bloom_a_srv -> bloom_b_rtv)
        BlurCB bcb{};
        bcb.dir_x = 1.0f;
        bcb.dir_y = 0.0f;
        bcb.inv_bloom_w = 1.0f / static_cast<f32>(std::max(impl_->bloom_width, 1u));
        bcb.inv_bloom_h = 1.0f / static_cast<f32>(std::max(impl_->bloom_height, 1u));
        if (SUCCEEDED(ctx->Map(impl_->blur_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &bcb, sizeof(bcb));
            ctx->Unmap(impl_->blur_cb.Get(), 0u);
        }
        ID3D11Buffer* blur_cbs[1] = {impl_->blur_cb.Get()};
        ctx->PSSetConstantBuffers(1u, 1u, blur_cbs);
        ctx->PSSetShader(impl_->bloom_blur_ps.Get(), nullptr, 0u);

        ID3D11RenderTargetView* bloom_b_rtv = impl_->bloom_b_rtv.Get();
        ctx->OMSetRenderTargets(1u, &bloom_b_rtv, nullptr);
        ID3D11ShaderResourceView* bloom_a_srv = impl_->bloom_a_srv.Get();
        ctx->PSSetShaderResources(0u, 1u, &bloom_a_srv);
        ctx->Draw(3u, 0u);
        impl_->unbind_ps_srvs();

        // Pass 3: Vertical blur (bloom_b_srv -> bloom_a_rtv)
        bcb.dir_x = 0.0f;
        bcb.dir_y = 1.0f;
        if (SUCCEEDED(ctx->Map(impl_->blur_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &bcb, sizeof(bcb));
            ctx->Unmap(impl_->blur_cb.Get(), 0u);
        }
        ctx->OMSetRenderTargets(1u, &bloom_a_rtv, nullptr);
        ID3D11ShaderResourceView* bloom_b_srv = impl_->bloom_b_srv.Get();
        ctx->PSSetShaderResources(0u, 1u, &bloom_b_srv);
        ctx->Draw(3u, 0u);
        impl_->unbind_ps_srvs();

        // Passes 3b–3c: Quarter-resolution Bloom (downsample half -> quarter + H/V 9-tap Gaussian blur)
        D3D11_VIEWPORT bqvp{};
        bqvp.Width = static_cast<f32>(impl_->bloom_q_width);
        bqvp.Height = static_cast<f32>(impl_->bloom_q_height);
        bqvp.MinDepth = 0.0f;
        bqvp.MaxDepth = 1.0f;
        ctx->RSSetViewports(1u, &bqvp);

        // Pass 3b: Downsample + Horizontal blur (bloom_a_srv -> bloom_q_b_rtv)
        bcb.dir_x = 1.0f;
        bcb.dir_y = 0.0f;
        bcb.inv_bloom_w = 1.0f / static_cast<f32>(std::max(impl_->bloom_q_width, 1u));
        bcb.inv_bloom_h = 1.0f / static_cast<f32>(std::max(impl_->bloom_q_height, 1u));
        if (SUCCEEDED(ctx->Map(impl_->blur_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &bcb, sizeof(bcb));
            ctx->Unmap(impl_->blur_cb.Get(), 0u);
        }
        ID3D11RenderTargetView* bloom_q_b_rtv = impl_->bloom_q_b_rtv.Get();
        ctx->OMSetRenderTargets(1u, &bloom_q_b_rtv, nullptr);
        ctx->PSSetShaderResources(0u, 1u, &bloom_a_srv);
        ctx->Draw(3u, 0u);
        impl_->unbind_ps_srvs();

        // Pass 3c: Vertical blur (bloom_q_b_srv -> bloom_q_a_rtv)
        bcb.dir_x = 0.0f;
        bcb.dir_y = 1.0f;
        if (SUCCEEDED(ctx->Map(impl_->blur_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &bcb, sizeof(bcb));
            ctx->Unmap(impl_->blur_cb.Get(), 0u);
        }
        ID3D11RenderTargetView* bloom_q_a_rtv = impl_->bloom_q_a_rtv.Get();
        ctx->OMSetRenderTargets(1u, &bloom_q_a_rtv, nullptr);
        ID3D11ShaderResourceView* bloom_q_b_srv = impl_->bloom_q_b_srv.Get();
        ctx->PSSetShaderResources(0u, 1u, &bloom_q_b_srv);
        ctx->Draw(3u, 0u);
        impl_->unbind_ps_srvs();
    } else {
        const f32 black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        if (impl_->bloom_a_rtv) {
            ctx->ClearRenderTargetView(impl_->bloom_a_rtv.Get(), black);
        }
        if (impl_->bloom_q_a_rtv) {
            ctx->ClearRenderTargetView(impl_->bloom_q_a_rtv.Get(), black);
        }
    }

    // Pass 4: Post-Process Composite -> Final R8G8B8A8_UNORM RT
    D3D11_VIEWPORT vp{};
    vp.Width = static_cast<f32>(impl_->width);
    vp.Height = static_cast<f32>(impl_->height);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    ctx->RSSetViewports(1u, &vp);

    ID3D11RenderTargetView* rtv = impl_->rtv.Get();
    ctx->OMSetRenderTargets(1u, &rtv, nullptr);
    ID3D11ShaderResourceView* comp_srvs[4] = {
        impl_->hdr_srv.Get(),
        impl_->bloom_a_srv.Get(),
        impl_->depth_srv.Get(),
        impl_->bloom_q_a_srv.Get(),
    };
    ctx->PSSetShaderResources(0u, 4u, comp_srvs);
    ctx->PSSetShader(
        (impl_->custom_post_ps && !debug_bypass) ? impl_->custom_post_ps.Get() : impl_->default_post_ps.Get(),
        nullptr,
        0u);
    ctx->Draw(3u, 0u);
    impl_->unbind_ps_srvs();

    // Pass 5: Crisp HUD UI rects + bitmap text overlay after tonemapping & bloom
    impl_->draw_pending_ui_rects();
    impl_->draw_pending_hud_text();
    impl_->unbind_ps_srvs();

    if (impl_->gpu_timer_active && impl_->gpu_timer_supported) {
        const u32 slot = impl_->gpu_timer_active_slot;
        ctx->End(impl_->query_ts_end[slot].Get());
        ctx->End(impl_->query_disjoint[slot].Get());
        impl_->gpu_timer_active = false;

        if (impl_->query_frame_count >= 2u) {
            const u32 read_slot = static_cast<u32>((impl_->query_frame_count + 1u) % Impl::kGpuTimerRingSize);
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint_data{};
            UINT64 ts_begin = 0u;
            UINT64 ts_end = 0u;
            if (ctx->GetData(impl_->query_disjoint[read_slot].Get(), &disjoint_data, sizeof(disjoint_data), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                !disjoint_data.Disjoint &&
                disjoint_data.Frequency > 0u &&
                ctx->GetData(impl_->query_ts_begin[read_slot].Get(), &ts_begin, sizeof(ts_begin), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                ctx->GetData(impl_->query_ts_end[read_slot].Get(), &ts_end, sizeof(ts_end), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
                ts_end >= ts_begin) {
                const f64 delta_ms = (static_cast<f64>(ts_end - ts_begin) * 1000.0) / static_cast<f64>(disjoint_data.Frequency);
                impl_->stats.gpu_frame_ms = static_cast<f32>(delta_ms);
            }
        }
        ++impl_->query_frame_count;
    }

    impl_->frame_finalized = true;
}

bool Dx11Renderer::present(bool vsync) {
    if (!is_initialized() || !impl_->swap_chain) {
        return false;
    }
    if (!impl_->frame_finalized) {
        end_frame();
    }
    const HRESULT hr = impl_->swap_chain->Present(vsync ? 1u : 0u, 0u);
    return SUCCEEDED(hr);
}

bool Dx11Renderer::readback_rgb24(std::vector<u8>& out_rgb24) {
    if (!is_initialized() || !impl_->rt_tex || !impl_->staging_tex) {
        return false;
    }
    if (!impl_->frame_finalized) {
        end_frame();
    }

    impl_->context->CopyResource(impl_->staging_tex.Get(), impl_->rt_tex.Get());

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->staging_tex.Get(), 0u, D3D11_MAP_READ, 0u, &mapped))) {
        return false;
    }

    const u32 w = impl_->width;
    const u32 h = impl_->height;
    out_rgb24.resize(static_cast<usize>(w) * static_cast<usize>(h) * 3u);

    const u8* src_rows = static_cast<const u8*>(mapped.pData);
    for (u32 y = 0; y < h; ++y) {
        const u8* src = src_rows + static_cast<usize>(y) * mapped.RowPitch;
        u8* dst = out_rgb24.data() + static_cast<usize>(y) * static_cast<usize>(w) * 3u;
        for (u32 x = 0; x < w; ++x) {
            dst[x * 3u + 0u] = src[x * 4u + 0u];
            dst[x * 3u + 1u] = src[x * 4u + 1u];
            dst[x * 3u + 2u] = src[x * 4u + 2u];
        }
    }

    impl_->context->Unmap(impl_->staging_tex.Get(), 0u);
    return true;
}

bool Dx11Renderer::save_png(const std::string& path_utf8) {
    std::vector<u8> rgb24;
    if (!readback_rgb24(rgb24)) {
        return false;
    }
    return geai::observer::write_png(path_utf8.c_str(), rgb24.data(), impl_->width, impl_->height);
}

#else  // !GEAI_PLATFORM_WINDOWS

bool Dx11Renderer::validate_hlsl_source(const std::string& /*hlsl_source*/,
                                        const std::string& /*entry_point*/,
                                        const std::string& /*profile*/,
                                        std::string& out_error) {
    out_error = "DirectX 11 HLSL compiler is only available on Windows.";
    return false;
}

bool Dx11Renderer::init(const GpuConfig& /*config*/, std::string& out_error) {
    out_error = "DirectX 11 renderer is only available on Windows.";
    return false;
}

bool Dx11Renderer::resize(u32 /*new_width*/, u32 /*new_height*/, std::string& out_error) {
    out_error = "DirectX 11 renderer is only available on Windows.";
    return false;
}

void Dx11Renderer::shutdown() {}

bool Dx11Renderer::compile_custom_2d_shader(const std::string& /*hlsl_source*/,
                                            std::string& out_compiler_error) {
    out_compiler_error = "DirectX 11 renderer is only available on Windows.";
    return false;
}

void Dx11Renderer::reset_default_2d_shader() {}

bool Dx11Renderer::compile_custom_post_shader(const std::string& /*hlsl_source*/,
                                              std::string& out_compiler_error) {
    out_compiler_error = "DirectX 11 renderer is only available on Windows.";
    return false;
}

void Dx11Renderer::reset_default_post_shader() {}

u32 Dx11Renderer::create_texture_rgba8(u32 /*width*/, u32 /*height*/, const u8* /*rgba_pixels*/, bool /*pixel_art*/) {
    return 0u;
}

u32 Dx11Renderer::create_texture_from_png_file(const std::string& /*path_utf8*/, bool /*pixel_art*/) {
    return 0u;
}

u32 Dx11Renderer::create_texture_from_png_memory(const u8* /*data*/, usize /*size*/, bool /*pixel_art*/) {
    return 0u;
}

void Dx11Renderer::destroy_texture(u32 /*texture_id*/) {}

void Dx11Renderer::begin_frame(f32 /*clear_r*/, f32 /*clear_g*/, f32 /*clear_b*/) {}
void Dx11Renderer::set_viewport(u32 /*x*/, u32 /*y*/, u32 /*w*/, u32 /*h*/) {}
void Dx11Renderer::reset_viewport() {}

void Dx11Renderer::draw_2d_scene(const Camera2D& /*cam*/,
                                 const Quad2D* /*quads*/,
                                 u32 /*quad_count*/,
                                 const PointLight2D* /*lights*/,
                                 u32 /*light_count*/,
                                 f32 /*ambient_intensity*/,
                                 const DebugBox2D* /*debug_boxes*/,
                                 u32 /*debug_count*/,
                                 const Occluder2D* /*occluders*/,
                                 u32 /*occluder_count*/) {}

void Dx11Renderer::draw_3d_mesh(const Camera3D& /*cam*/,
                                const MeshVertex3D* /*verts*/,
                                u32 /*vert_count*/,
                                const u32* /*indices*/,
                                u32 /*index_count*/,
                                Vec3 /*light_dir*/,
                                const PointLight3D* /*lights*/,
                                u32 /*light_count*/,
                                const Mat4* /*model_matrix*/,
                                u32 /*texture_id*/) {}

void Dx11Renderer::draw_3d_debug_box(const Camera3D& /*cam*/,
                                     Vec3 /*min_p*/,
                                     Vec3 /*max_p*/,
                                     f32 /*r*/,
                                     f32 /*g*/,
                                     f32 /*b*/) {}

void Dx11Renderer::draw_3d_line(const Camera3D& /*cam*/,
                                Vec3 /*a*/,
                                Vec3 /*b*/,
                                f32 /*r*/,
                                f32 /*g*/,
                                f32 /*b_col*/) {}

void Dx11Renderer::draw_3d_sphere_wire(const Camera3D& /*cam*/,
                                       Vec3 /*center*/,
                                       f32 /*radius*/,
                                       f32 /*r*/,
                                       f32 /*g*/,
                                       f32 /*b_col*/,
                                       u32 /*segments*/) {}

void Dx11Renderer::draw_2d_line(const Camera2D& /*cam*/,
                                f32 /*x0*/,
                                f32 /*y0*/,
                                f32 /*x1*/,
                                f32 /*y1*/,
                                f32 /*r*/,
                                f32 /*g*/,
                                f32 /*b_col*/) {}

void Dx11Renderer::set_skybox_3d(const Skybox3D& sky) {
    if (impl_) {
        impl_->skybox_3d = sky;
    }
}

const Skybox3D& Dx11Renderer::skybox_3d() const noexcept {
    static const Skybox3D kEmpty{};
    return impl_ ? impl_->skybox_3d : kEmpty;
}

void Dx11Renderer::draw_skybox_3d(const Camera3D& /*cam*/) {}
void Dx11Renderer::begin_shadow_pass(const ShadowConfig3D& /*cfg*/) {}
void Dx11Renderer::draw_shadow_caster(const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_shadow_caster_instanced(const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const MeshInstance3D* /*instances*/, u32 /*instance_count*/) {}
void Dx11Renderer::draw_shadow_caster_skinned(const SkinnedVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Mat4* /*bone_matrices*/, u32 /*bone_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::end_shadow_pass() {}
void Dx11Renderer::draw_3d_mesh_pbr(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_3d_mesh_instanced(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const MeshInstance3D* /*instances*/, u32 /*instance_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/) {}
void Dx11Renderer::draw_3d_mesh_skinned(const Camera3D& /*cam*/, const SkinnedVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Mat4* /*bone_matrices*/, u32 /*bone_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_3d_billboards(const Camera3D& /*cam*/, const Billboard3D* /*billboards*/, u32 /*count*/) {}
void Dx11Renderer::draw_3d_decals(const Camera3D& /*cam*/, const Decal3D* /*decals*/, u32 /*count*/, const Vec3& /*light_dir*/, const PointLight3D* /*point_lights*/, u32 /*point_light_count*/) {}
void Dx11Renderer::draw_3d_water(const Camera3D& /*cam*/, const WaterPlane3D& /*water*/, Vec3 /*light_dir*/) {}

void Dx11Renderer::add_spot_light_3d(const SpotLight3D& /*light*/) {}

void Dx11Renderer::draw_ui_rect_screen(f32 /*x_px*/,
                                       f32 /*y_px*/,
                                       f32 /*w_px*/,
                                       f32 /*h_px*/,
                                       f32 /*r*/,
                                       f32 /*g*/,
                                       f32 /*b*/,
                                       f32 /*a*/) {}

void Dx11Renderer::draw_text_screen(f32 /*x_px*/,
                                    f32 /*y_px*/,
                                    f32 /*scale*/,
                                    f32 /*r*/,
                                    f32 /*g*/,
                                    f32 /*b*/,
                                    f32 /*a*/,
                                    std::string_view /*text*/) {}

void Dx11Renderer::end_frame() {}

bool Dx11Renderer::present(bool /*vsync*/) {
    return false;
}

bool Dx11Renderer::readback_rgb24(std::vector<u8>& /*out_rgb24*/) {
    return false;
}

bool Dx11Renderer::save_png(const std::string& /*path_utf8*/) {
    return false;
}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace geai::gpu
