#include "geai/gpu_renderer.hpp"

#include "geai/image.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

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

namespace {

static_assert(sizeof(Quad2D) == 40, "Quad2D layout must match vertex input layout");
static_assert(offsetof(Quad2D, x) == 0, "Quad2D::x offset");
static_assert(offsetof(Quad2D, w) == 8, "Quad2D::w offset");
static_assert(offsetof(Quad2D, rotation) == 16, "Quad2D::rotation offset");
static_assert(offsetof(Quad2D, r) == 20, "Quad2D::r offset");
static_assert(offsetof(Quad2D, emissive) == 36, "Quad2D::emissive offset");

static_assert(sizeof(MeshVertex3D) == 40, "MeshVertex3D layout must match vertex input layout");
static_assert(offsetof(MeshVertex3D, px) == 0, "MeshVertex3D::px offset");
static_assert(offsetof(MeshVertex3D, nx) == 12, "MeshVertex3D::nx offset");
static_assert(offsetof(MeshVertex3D, r) == 24, "MeshVertex3D::r offset");

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr u32 kStripDividerPx = 2u;

// ============================================================================
// Left-handed vector / matrix helpers for 3D pass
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

struct Mat4 {
    f32 m[4][4]{};
};

Mat4 mat4_mul(const Mat4& a, const Mat4& b) noexcept {
    Mat4 out{};
    for (u32 r = 0; r < 4; ++r) {
        for (u32 c = 0; c < 4; ++c) {
            f32 sum = 0.0f;
            for (u32 k = 0; k < 4; ++k) {
                sum += a.m[r][k] * b.m[k][c];
            }
            out.m[r][c] = sum;
        }
    }
    return out;
}

Mat4 mat4_look_at_lh(Vec3 eye, Vec3 target, Vec3 up) noexcept {
    const Vec3 z_axis = vec3_normalize(vec3_sub(target, eye));
    const Vec3 x_axis = vec3_normalize(vec3_cross(up, z_axis));
    const Vec3 y_axis = vec3_cross(z_axis, x_axis);

    Mat4 out{};
    out.m[0][0] = x_axis.x;
    out.m[1][0] = x_axis.y;
    out.m[2][0] = x_axis.z;
    out.m[3][0] = -vec3_dot(x_axis, eye);

    out.m[0][1] = y_axis.x;
    out.m[1][1] = y_axis.y;
    out.m[2][1] = y_axis.z;
    out.m[3][1] = -vec3_dot(y_axis, eye);

    out.m[0][2] = z_axis.x;
    out.m[1][2] = z_axis.y;
    out.m[2][2] = z_axis.z;
    out.m[3][2] = -vec3_dot(z_axis, eye);

    out.m[3][3] = 1.0f;
    return out;
}

Mat4 mat4_perspective_fov_lh(f32 fov_deg, f32 aspect, f32 near_z, f32 far_z) noexcept {
    const f32 fov_rad = fov_deg * (kPi / 180.0f);
    const f32 y_scale = 1.0f / std::tan(fov_rad * 0.5f);
    const f32 x_scale = y_scale / (aspect > 1e-5f ? aspect : 1.0f);
    const f32 span = far_z - near_z;
    const f32 q = span > 1e-5f ? (far_z / span) : 1.0f;

    Mat4 out{};
    out.m[0][0] = x_scale;
    out.m[1][1] = y_scale;
    out.m[2][2] = q;
    out.m[2][3] = 1.0f;
    out.m[3][2] = -q * near_z;
    return out;
}

#if GEAI_PLATFORM_WINDOWS

using Microsoft::WRL::ComPtr;

// ============================================================================
// GPU Constant Buffers & Debug Vertex Types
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
};

struct DebugVertex {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 r = 0.0f;
    f32 g = 1.0f;
    f32 b = 0.0f;
};

struct alignas(16) MeshCB {
    Mat4 view_proj{};
    f32 light_dir_x = 0.4f;
    f32 light_dir_y = 0.8f;
    f32 light_dir_z = -0.4f;
    f32 ambient = 0.22f;
};

// ============================================================================
// Built-in HLSL Shaders
// ============================================================================

constexpr const char* kQuad2DVS = R"HLSL(
cbuffer SceneCB : register(b0) {
    float4 cam_params;    // xy = center, zw = view_width, view_height
    float4 light_params;  // x = ambient_intensity, y = light_count, z = inv_width, w = inv_height
    struct {
        float4 pos_radius_int;
        float4 color;
    } lights[64];
};

struct VSIn {
    float2 pos      : INST_POS;
    float2 size_wh  : INST_SIZE;
    float  rotation : INST_ROT;
    float4 color    : INST_COLOR;
    float  emissive : INST_EMISSIVE;
    uint   vid      : SV_VertexID;
};

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float2 world_pos : TEXCOORD0;
    float2 uv        : TEXCOORD1;
    float4 color     : COLOR0;
    float  emissive  : TEXCOORD2;
};

PSIn main(VSIn input) {
    static const float2 kCorners[4] = {
        float2(-0.5f, -0.5f),
        float2(-0.5f,  0.5f),
        float2( 0.5f, -0.5f),
        float2( 0.5f,  0.5f),
    };
    static const float2 kUvs[4] = {
        float2(0.0f, 1.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 1.0f),
        float2(1.0f, 0.0f),
    };

    float2 local = kCorners[input.vid] * input.size_wh;
    float s = sin(input.rotation);
    float c = cos(input.rotation);
    float2 rotated = float2(local.x * c - local.y * s, local.x * s + local.y * c);
    float2 world = input.pos + rotated;

    float2 half_view = max(cam_params.zw * 0.5f, float2(0.0001f, 0.0001f));
    float2 ndc = (world - cam_params.xy) / half_view;

    PSIn o;
    o.sv_pos = float4(ndc.x, ndc.y, 0.5f, 1.0f);
    o.world_pos = world;
    o.uv = kUvs[input.vid];
    o.color = input.color;
    o.emissive = input.emissive;
    return o;
}
)HLSL";

constexpr const char* kQuad2DPS = R"HLSL(
cbuffer SceneCB : register(b0) {
    float4 cam_params;    // xy = center, zw = view_width, view_height
    float4 light_params;  // x = ambient_intensity, y = light_count, z = inv_width, w = inv_height
    struct {
        float4 pos_radius_int;
        float4 color;
    } lights[64];
};

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float2 world_pos : TEXCOORD0;
    float2 uv        : TEXCOORD1;
    float4 color     : COLOR0;
    float  emissive  : TEXCOORD2;
};

float4 main(PSIn input) : SV_TARGET {
    float3 accum = float3(light_params.x, light_params.x, light_params.x);
    uint count = (uint)light_params.y;
    for (uint i = 0u; i < 64u; ++i) {
        if (i >= count) {
            break;
        }
        float2 delta = input.world_pos - lights[i].pos_radius_int.xy;
        float dist = length(delta);
        float radius = max(lights[i].pos_radius_int.z, 0.0001f);
        float att = 1.0f - smoothstep(0.0f, radius, dist);
        att = att * att;
        accum += lights[i].color.rgb * (lights[i].pos_radius_int.w * att);
    }

    float3 lit = input.color.rgb * accum + input.color.rgb * input.emissive;

    // Subtle radial vignette around the screen center
    float2 screen_uv = input.sv_pos.xy * light_params.zw;
    float2 centered = screen_uv - float2(0.5f, 0.5f);
    float vig = 1.0f - saturate(dot(centered, centered) * 0.45f);
    lit *= vig;

    return float4(saturate(lit), input.color.a);
}
)HLSL";

constexpr const char* kDebug2DVS = R"HLSL(
cbuffer SceneCB : register(b0) {
    float4 cam_params;
    float4 light_params;
    struct {
        float4 pos_radius_int;
        float4 color;
    } lights[64];
};

struct VSIn {
    float2 pos   : POSITION;
    float3 color : COLOR0;
};

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float3 color  : COLOR0;
};

PSIn main(VSIn input) {
    float2 half_view = max(cam_params.zw * 0.5f, float2(0.0001f, 0.0001f));
    float2 ndc = (input.pos - cam_params.xy) / half_view;
    PSIn o;
    o.sv_pos = float4(ndc.x, ndc.y, 0.1f, 1.0f);
    o.color = input.color;
    return o;
}
)HLSL";

constexpr const char* kDebug2DPS = R"HLSL(
struct PSIn {
    float4 sv_pos : SV_POSITION;
    float3 color  : COLOR0;
};

float4 main(PSIn input) : SV_TARGET {
    return float4(saturate(input.color), 1.0f);
}
)HLSL";

constexpr const char* kMesh3DVS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 view_proj;
    float4 light_dir; // xyz = normalized dir toward light, w = ambient
};

struct VSIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float4 color  : COLOR0;
};

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float3 normal : NORMAL;
    float4 color  : COLOR0;
};

PSIn main(VSIn input) {
    PSIn o;
    o.sv_pos = mul(float4(input.pos, 1.0f), view_proj);
    o.normal = input.normal;
    o.color = input.color;
    return o;
}
)HLSL";

constexpr const char* kMesh3DPS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 view_proj;
    float4 light_dir; // xyz = normalized dir toward light, w = ambient
};

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float3 normal : NORMAL;
    float4 color  : COLOR0;
};

float4 main(PSIn input) : SV_TARGET {
    float3 n = normalize(input.normal);
    float3 l = normalize(light_dir.xyz);
    float ndl = max(dot(n, l), 0.0f);
    float hemi = 0.22f + 0.10f * n.y;
    float3 lit = input.color.rgb * (hemi + ndl * 0.90f);
    return float4(saturate(lit), input.color.a);
}
)HLSL";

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
    if (buf && capacity_bytes >= required_bytes) {
        return true;
    }
    const usize new_cap = std::max(required_bytes, capacity_bytes * 2u);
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

}  // namespace

// ============================================================================
// Procedural 3D Mesh Helpers (cross-platform)
// ============================================================================

void build_cube_mesh(f32 size,
                     f32 r,
                     f32 g,
                     f32 b,
                     std::vector<MeshVertex3D>& out_v,
                     std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();
    out_v.reserve(24u);
    out_i.reserve(36u);

    const f32 h = size * 0.5f;
    struct Face {
        Vec3 n;
        Vec3 v[4];
    };
    // Clockwise winding when viewed from outside in left-handed coordinates.
    const Face faces[6] = {
        // Front (-Z)
        {{0.0f, 0.0f, -1.0f}, {{-h, -h, -h}, {-h, h, -h}, {h, h, -h}, {h, -h, -h}}},
        // Back (+Z)
        {{0.0f, 0.0f, 1.0f}, {{h, -h, h}, {h, h, h}, {-h, h, h}, {-h, -h, h}}},
        // Left (-X)
        {{-1.0f, 0.0f, 0.0f}, {{-h, -h, h}, {-h, h, h}, {-h, h, -h}, {-h, -h, -h}}},
        // Right (+X)
        {{1.0f, 0.0f, 0.0f}, {{h, -h, -h}, {h, h, -h}, {h, h, h}, {h, -h, h}}},
        // Top (+Y)
        {{0.0f, 1.0f, 0.0f}, {{-h, h, -h}, {-h, h, h}, {h, h, h}, {h, h, -h}}},
        // Bottom (-Y)
        {{0.0f, -1.0f, 0.0f}, {{-h, -h, h}, {-h, -h, -h}, {h, -h, -h}, {h, -h, h}}},
    };

    for (u32 f = 0; f < 6u; ++f) {
        const u32 base = static_cast<u32>(out_v.size());
        const Face& face = faces[f];
        for (u32 k = 0; k < 4u; ++k) {
            out_v.push_back(MeshVertex3D{
                face.v[k].x,
                face.v[k].y,
                face.v[k].z,
                face.n.x,
                face.n.y,
                face.n.z,
                r,
                g,
                b,
                1.0f,
            });
        }
        out_i.push_back(base + 0u);
        out_i.push_back(base + 1u);
        out_i.push_back(base + 2u);
        out_i.push_back(base + 0u);
        out_i.push_back(base + 2u);
        out_i.push_back(base + 3u);
    }
}

void build_plane_mesh(f32 width,
                      f32 depth,
                      f32 r,
                      f32 g,
                      f32 b,
                      std::vector<MeshVertex3D>& out_v,
                      std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();
    out_v.reserve(4u);
    out_i.reserve(6u);

    const f32 hw = width * 0.5f;
    const f32 hd = depth * 0.5f;
    out_v.push_back(MeshVertex3D{-hw, 0.0f, -hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f});
    out_v.push_back(MeshVertex3D{-hw, 0.0f, hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f});
    out_v.push_back(MeshVertex3D{hw, 0.0f, hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f});
    out_v.push_back(MeshVertex3D{hw, 0.0f, -hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f});

    out_i.push_back(0u);
    out_i.push_back(1u);
    out_i.push_back(2u);
    out_i.push_back(0u);
    out_i.push_back(2u);
    out_i.push_back(3u);
}

// ============================================================================
// Dx11Renderer::Impl
// ============================================================================

struct Dx11Renderer::Impl {
    bool initialized = false;
    bool headless = true;
    u32 width = 0;
    u32 height = 0;
    GpuFrameStats stats{};

#if GEAI_PLATFORM_WINDOWS
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<IDXGISwapChain> swap_chain;
    ComPtr<ID3D11Texture2D> rt_tex;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11Texture2D> depth_tex;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11Texture2D> staging_tex;

    // 2D instanced quad pipeline
    ComPtr<ID3D11VertexShader> quad_vs;
    ComPtr<ID3D11PixelShader> default_quad_ps;
    ComPtr<ID3D11PixelShader> custom_quad_ps;
    ComPtr<ID3D11InputLayout> quad_layout;
    ComPtr<ID3D11Buffer> scene_cb;
    ComPtr<ID3D11Buffer> quad_vb;
    usize quad_vb_cap = 0;

    // 2D debug line pipeline
    ComPtr<ID3D11VertexShader> debug_vs;
    ComPtr<ID3D11PixelShader> debug_ps;
    ComPtr<ID3D11InputLayout> debug_layout;
    ComPtr<ID3D11Buffer> debug_vb;
    usize debug_vb_cap = 0;

    // 3D lit mesh pipeline
    ComPtr<ID3D11VertexShader> mesh_vs;
    ComPtr<ID3D11PixelShader> mesh_ps;
    ComPtr<ID3D11InputLayout> mesh_layout;
    ComPtr<ID3D11Buffer> mesh_cb;
    ComPtr<ID3D11Buffer> mesh_vb;
    usize mesh_vb_cap = 0;
    ComPtr<ID3D11Buffer> mesh_ib;
    usize mesh_ib_cap = 0;

    // Shared pipeline states
    ComPtr<ID3D11BlendState> alpha_blend_state;
    ComPtr<ID3D11DepthStencilState> depth_disabled_state;
    ComPtr<ID3D11DepthStencilState> depth_enabled_state;
    ComPtr<ID3D11RasterizerState> rast_no_cull;
    ComPtr<ID3D11RasterizerState> rast_cull_back;

    void reset() {
        rast_cull_back.Reset();
        rast_no_cull.Reset();
        depth_enabled_state.Reset();
        depth_disabled_state.Reset();
        alpha_blend_state.Reset();

        mesh_ib.Reset();
        mesh_vb.Reset();
        mesh_cb.Reset();
        mesh_layout.Reset();
        mesh_ps.Reset();
        mesh_vs.Reset();
        mesh_ib_cap = 0;
        mesh_vb_cap = 0;

        debug_vb.Reset();
        debug_layout.Reset();
        debug_ps.Reset();
        debug_vs.Reset();
        debug_vb_cap = 0;

        quad_vb.Reset();
        scene_cb.Reset();
        quad_layout.Reset();
        custom_quad_ps.Reset();
        default_quad_ps.Reset();
        quad_vs.Reset();
        quad_vb_cap = 0;

        staging_tex.Reset();
        dsv.Reset();
        depth_tex.Reset();
        rtv.Reset();
        rt_tex.Reset();
        swap_chain.Reset();
        if (context) {
            context->ClearState();
            context->Flush();
        }
        context.Reset();
        device.Reset();

        initialized = false;
        width = 0;
        height = 0;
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

    if (config.width == 0u || config.height == 0u) {
        out_error = "Invalid render target dimensions (must be > 0).";
        return false;
    }

    const bool use_window = (!config.headless && config.native_hwnd != nullptr);
    impl_->headless = !use_window;
    impl_->width = config.width;
    impl_->height = config.height;

    const D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1,
        D3D_FEATURE_LEVEL_10_0,
    };

    const UINT create_flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    D3D_FEATURE_LEVEL chosen_level = D3D_FEATURE_LEVEL_11_0;
    HRESULT hr = E_FAIL;

    const D3D_DRIVER_TYPE drivers[2] = {
        config.prefer_warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE,
        config.prefer_warp ? D3D_DRIVER_TYPE_HARDWARE : D3D_DRIVER_TYPE_WARP,
    };

    for (u32 i = 0; i < 2u; ++i) {
        const D3D_DRIVER_TYPE driver = drivers[i];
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

            hr = D3D11CreateDeviceAndSwapChain(nullptr,
                                               driver,
                                               nullptr,
                                               create_flags,
                                               levels,
                                               static_cast<UINT>(sizeof(levels) / sizeof(levels[0])),
                                               D3D11_SDK_VERSION,
                                               &sc,
                                               impl_->swap_chain.GetAddressOf(),
                                               impl_->device.GetAddressOf(),
                                               &chosen_level,
                                               impl_->context.GetAddressOf());
        } else {
            hr = D3D11CreateDevice(nullptr,
                                   driver,
                                   nullptr,
                                   create_flags,
                                   levels,
                                   static_cast<UINT>(sizeof(levels) / sizeof(levels[0])),
                                   D3D11_SDK_VERSION,
                                   impl_->device.GetAddressOf(),
                                   &chosen_level,
                                   impl_->context.GetAddressOf());
        }
        if (SUCCEEDED(hr)) {
            impl_->stats.used_warp = (driver == D3D_DRIVER_TYPE_WARP);
            break;
        }
        // Reset partial state before retrying fallback driver.
        impl_->swap_chain.Reset();
        impl_->context.Reset();
        impl_->device.Reset();
    }

    if (FAILED(hr) || !impl_->device || !impl_->context) {
        out_error = hr_message("Failed to create D3D11 device", hr);
        impl_->reset();
        return false;
    }

    // Render target texture & view
    if (use_window) {
        hr = impl_->swap_chain->GetBuffer(0u,
                                          __uuidof(ID3D11Texture2D),
                                          reinterpret_cast<void**>(impl_->rt_tex.GetAddressOf()));
        if (FAILED(hr)) {
            out_error = hr_message("Failed to acquire swap chain backbuffer", hr);
            impl_->reset();
            return false;
        }
    } else {
        D3D11_TEXTURE2D_DESC rt_desc{};
        rt_desc.Width = config.width;
        rt_desc.Height = config.height;
        rt_desc.MipLevels = 1u;
        rt_desc.ArraySize = 1u;
        rt_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        rt_desc.SampleDesc.Count = 1u;
        rt_desc.Usage = D3D11_USAGE_DEFAULT;
        rt_desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

        hr = impl_->device->CreateTexture2D(&rt_desc, nullptr, impl_->rt_tex.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message("Failed to create offscreen render target", hr);
            impl_->reset();
            return false;
        }
    }

    hr = impl_->device->CreateRenderTargetView(impl_->rt_tex.Get(), nullptr, impl_->rtv.GetAddressOf());
    if (FAILED(hr)) {
        out_error = hr_message("Failed to create render target view", hr);
        impl_->reset();
        return false;
    }

    // Depth stencil texture & view
    D3D11_TEXTURE2D_DESC ds_desc{};
    ds_desc.Width = config.width;
    ds_desc.Height = config.height;
    ds_desc.MipLevels = 1u;
    ds_desc.ArraySize = 1u;
    ds_desc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    ds_desc.SampleDesc.Count = 1u;
    ds_desc.Usage = D3D11_USAGE_DEFAULT;
    ds_desc.BindFlags = D3D11_BIND_DEPTH_STENCIL;

    hr = impl_->device->CreateTexture2D(&ds_desc, nullptr, impl_->depth_tex.GetAddressOf());
    if (FAILED(hr)) {
        out_error = hr_message("Failed to create depth stencil texture", hr);
        impl_->reset();
        return false;
    }
    hr = impl_->device->CreateDepthStencilView(impl_->depth_tex.Get(), nullptr, impl_->dsv.GetAddressOf());
    if (FAILED(hr)) {
        out_error = hr_message("Failed to create depth stencil view", hr);
        impl_->reset();
        return false;
    }

    // CPU-readable staging texture for readback_rgb24
    D3D11_TEXTURE2D_DESC st_desc{};
    st_desc.Width = config.width;
    st_desc.Height = config.height;
    st_desc.MipLevels = 1u;
    st_desc.ArraySize = 1u;
    st_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    st_desc.SampleDesc.Count = 1u;
    st_desc.Usage = D3D11_USAGE_STAGING;
    st_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;

    hr = impl_->device->CreateTexture2D(&st_desc, nullptr, impl_->staging_tex.GetAddressOf());
    if (FAILED(hr)) {
        out_error = hr_message("Failed to create staging readback texture", hr);
        impl_->reset();
        return false;
    }

    // Compile 2D instanced quad shaders
    ComPtr<ID3DBlob> vs_blob;
    ComPtr<ID3DBlob> ps_blob;
    if (!compile_hlsl_blob(kQuad2DVS, "main", "vs_4_0", vs_blob, out_error) ||
        !compile_hlsl_blob(kQuad2DPS, "main", "ps_4_0", ps_blob, out_error)) {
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
    if (!compile_hlsl_blob(kDebug2DVS, "main", "vs_4_0", dbg_vs_blob, out_error) ||
        !compile_hlsl_blob(kDebug2DPS, "main", "ps_4_0", dbg_ps_blob, out_error)) {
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

    // Compile 3D mesh shaders
    ComPtr<ID3DBlob> m_vs_blob;
    ComPtr<ID3DBlob> m_ps_blob;
    if (!compile_hlsl_blob(kMesh3DVS, "main", "vs_4_0", m_vs_blob, out_error) ||
        !compile_hlsl_blob(kMesh3DPS, "main", "ps_4_0", m_ps_blob, out_error)) {
        impl_->reset();
        return false;
    }
    if (FAILED(impl_->device->CreateVertexShader(m_vs_blob->GetBufferPointer(),
                                                 m_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->mesh_vs.GetAddressOf())) ||
        FAILED(impl_->device->CreatePixelShader(m_ps_blob->GetBufferPointer(),
                                                m_ps_blob->GetBufferSize(),
                                                nullptr,
                                                impl_->mesh_ps.GetAddressOf()))) {
        out_error = "Failed to create 3D mesh shaders.";
        impl_->reset();
        return false;
    }
    const D3D11_INPUT_ELEMENT_DESC mesh_elems[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, px)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, nx)), D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(MeshVertex3D, r)), D3D11_INPUT_PER_VERTEX_DATA, 0},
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

    // Blend state (standard alpha blending)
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
        out_error = "Failed to create blend state.";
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

    impl_->initialized = true;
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

void Dx11Renderer::begin_frame(f32 clear_r, f32 clear_g, f32 clear_b) {
    if (!is_initialized()) {
        return;
    }
    const f32 clear_color[4] = {clear_r, clear_g, clear_b, 1.0f};
    ID3D11RenderTargetView* rtv = impl_->rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &rtv, impl_->dsv.Get());
    impl_->context->ClearRenderTargetView(rtv, clear_color);
    impl_->context->ClearDepthStencilView(impl_->dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0u);

    D3D11_VIEWPORT vp{};
    vp.Width = static_cast<f32>(impl_->width);
    vp.Height = static_cast<f32>(impl_->height);
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    impl_->context->RSSetViewports(1u, &vp);

    impl_->stats.quads_drawn = 0u;
    impl_->stats.lights_active = 0u;
    impl_->stats.triangles_3d = 0u;
}

void Dx11Renderer::draw_2d_scene(const Camera2D& cam,
                                 const Quad2D* quads,
                                 u32 quad_count,
                                 const PointLight2D* lights,
                                 u32 light_count,
                                 f32 ambient_intensity,
                                 const DebugBox2D* debug_boxes,
                                 u32 debug_count) {
    if (!is_initialized()) {
        return;
    }

    const u32 active_lights = (lights != nullptr) ? std::min(light_count, kMaxPointLights) : 0u;

    // Upload SceneCB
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

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(impl_->context->Map(impl_->scene_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->context->Unmap(impl_->scene_cb.Get(), 0u);
    }

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_disabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    ID3D11Buffer* cbs[1] = {impl_->scene_cb.Get()};
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);

    // Draw instanced 2D quads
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
            }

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
            impl_->context->DrawInstanced(4u, quad_count, 0u, 0u);

            impl_->stats.quads_drawn += quad_count;
            impl_->stats.lights_active = active_lights;
        }
    }

    // Draw debug wireframe boxes
    if (debug_boxes != nullptr && debug_count > 0u) {
        std::vector<DebugVertex> verts;
        verts.reserve(static_cast<usize>(debug_count) * 8u);
        for (u32 i = 0; i < debug_count; ++i) {
            const DebugBox2D& b = debug_boxes[i];
            const DebugVertex bl{b.min_x, b.min_y, b.r, b.g, b.b};
            const DebugVertex br{b.max_x, b.min_y, b.r, b.g, b.b};
            const DebugVertex tr{b.max_x, b.max_y, b.r, b.g, b.b};
            const DebugVertex tl{b.min_x, b.max_y, b.r, b.g, b.b};
            verts.push_back(bl);
            verts.push_back(br);
            verts.push_back(br);
            verts.push_back(tr);
            verts.push_back(tr);
            verts.push_back(tl);
            verts.push_back(tl);
            verts.push_back(bl);
        }

        const usize bytes = verts.size() * sizeof(DebugVertex);
        if (ensure_dynamic_buffer(impl_->device.Get(),
                                  impl_->debug_vb,
                                  impl_->debug_vb_cap,
                                  bytes,
                                  D3D11_BIND_VERTEX_BUFFER)) {
            if (SUCCEEDED(impl_->context->Map(impl_->debug_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
                std::memcpy(mapped.pData, verts.data(), bytes);
                impl_->context->Unmap(impl_->debug_vb.Get(), 0u);
            }

            const UINT stride = sizeof(DebugVertex);
            const UINT offset = 0u;
            ID3D11Buffer* vbs[1] = {impl_->debug_vb.Get()};
            impl_->context->IASetInputLayout(impl_->debug_layout.Get());
            impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
            impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
            impl_->context->VSSetShader(impl_->debug_vs.Get(), nullptr, 0u);
            impl_->context->PSSetShader(impl_->debug_ps.Get(), nullptr, 0u);
            impl_->context->Draw(static_cast<UINT>(verts.size()), 0u);
        }
    }
}

void Dx11Renderer::draw_3d_mesh(const Camera3D& cam,
                                const MeshVertex3D* verts,
                                u32 vert_count,
                                const u32* indices,
                                u32 index_count,
                                Vec3 light_dir) {
    if (!is_initialized() || verts == nullptr || vert_count == 0u || indices == nullptr || index_count < 3u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(),
                               impl_->mesh_vb,
                               impl_->mesh_vb_cap,
                               vb_bytes,
                               D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(),
                               impl_->mesh_ib,
                               impl_->mesh_ib_cap,
                               ib_bytes,
                               D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        std::memcpy(mapped.pData, verts, vb_bytes);
        impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);
    }
    if (SUCCEEDED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        std::memcpy(mapped.pData, indices, ib_bytes);
        impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);
    }

    const f32 aspect = static_cast<f32>(impl_->width) / static_cast<f32>(std::max(impl_->height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 norm_light = vec3_normalize(light_dir);

    MeshCB cb{};
    cb.view_proj = mat4_mul(view, proj);
    cb.light_dir_x = norm_light.x;
    cb.light_dir_y = norm_light.y;
    cb.light_dir_z = norm_light.z;
    cb.ambient = 0.22f;

    if (SUCCEEDED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
    }

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};

    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->mesh_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->DrawIndexed(index_count, 0u, 0);

    impl_->stats.triangles_3d += index_count / 3u;
}

void Dx11Renderer::present(bool vsync) {
    if (!is_initialized() || !impl_->swap_chain) {
        return;
    }
    impl_->swap_chain->Present(vsync ? 1u : 0u, 0u);
}

bool Dx11Renderer::readback_rgb24(std::vector<u8>& out_rgb24) {
    if (!is_initialized() || !impl_->rt_tex || !impl_->staging_tex) {
        return false;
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

void Dx11Renderer::shutdown() {}

bool Dx11Renderer::compile_custom_2d_shader(const std::string& /*hlsl_source*/,
                                            std::string& out_compiler_error) {
    out_compiler_error = "DirectX 11 renderer is only available on Windows.";
    return false;
}

void Dx11Renderer::reset_default_2d_shader() {}

void Dx11Renderer::begin_frame(f32 /*clear_r*/, f32 /*clear_g*/, f32 /*clear_b*/) {}

void Dx11Renderer::draw_2d_scene(const Camera2D& /*cam*/,
                                 const Quad2D* /*quads*/,
                                 u32 /*quad_count*/,
                                 const PointLight2D* /*lights*/,
                                 u32 /*light_count*/,
                                 f32 /*ambient_intensity*/,
                                 const DebugBox2D* /*debug_boxes*/,
                                 u32 /*debug_count*/) {}

void Dx11Renderer::draw_3d_mesh(const Camera3D& /*cam*/,
                                const MeshVertex3D* /*verts*/,
                                u32 /*vert_count*/,
                                const u32* /*indices*/,
                                u32 /*index_count*/,
                                Vec3 /*light_dir*/) {}

void Dx11Renderer::present(bool /*vsync*/) {}

bool Dx11Renderer::readback_rgb24(std::vector<u8>& /*out_rgb24*/) {
    return false;
}

bool Dx11Renderer::save_png(const std::string& /*path_utf8*/) {
    return false;
}

#endif  // GEAI_PLATFORM_WINDOWS

// ============================================================================
// KeyframeStrip (cross-platform)
// ============================================================================

void KeyframeStrip::init(u32 frame_w, u32 frame_h, u32 max_frames) {
    frame_w_ = frame_w;
    frame_h_ = frame_h;
    max_frames_ = max_frames;
    frame_count_ = 0u;
    pixels_.clear();
    if (frame_w > 0u && frame_h > 0u && max_frames > 0u) {
        const usize frame_bytes = static_cast<usize>(frame_w) * static_cast<usize>(frame_h) * 3u;
        pixels_.reserve(frame_bytes * static_cast<usize>(max_frames));
    }
}

void KeyframeStrip::push_frame(const u8* rgb24) {
    if (rgb24 == nullptr || frame_w_ == 0u || frame_h_ == 0u || frame_count_ >= max_frames_) {
        return;
    }
    const usize frame_bytes = static_cast<usize>(frame_w_) * static_cast<usize>(frame_h_) * 3u;
    const usize old_size = pixels_.size();
    pixels_.resize(old_size + frame_bytes);
    std::memcpy(pixels_.data() + old_size, rgb24, frame_bytes);
    ++frame_count_;
}

void KeyframeStrip::clear() noexcept {
    frame_count_ = 0u;
    pixels_.clear();
}

bool KeyframeStrip::save_png(const std::string& path_utf8) const {
    if (frame_count_ == 0u || frame_w_ == 0u || frame_h_ == 0u) {
        return false;
    }

    const u32 divider_total = (frame_count_ > 1u) ? (frame_count_ - 1u) * kStripDividerPx : 0u;
    const u32 strip_w = frame_count_ * frame_w_ + divider_total;
    const u32 strip_h = frame_h_;
    const usize row_bytes = static_cast<usize>(strip_w) * 3u;
    const usize frame_row_bytes = static_cast<usize>(frame_w_) * 3u;
    const usize frame_bytes = frame_row_bytes * static_cast<usize>(frame_h_);

    std::vector<u8> stitched(row_bytes * static_cast<usize>(strip_h), 0u);
    // Fill dark divider background (RGB 16, 18, 24).
    for (usize i = 0; i + 2u < stitched.size(); i += 3u) {
        stitched[i + 0u] = 16u;
        stitched[i + 1u] = 18u;
        stitched[i + 2u] = 24u;
    }

    for (u32 f = 0; f < frame_count_; ++f) {
        const u32 dst_x = f * (frame_w_ + kStripDividerPx);
        const u8* src_frame = pixels_.data() + static_cast<usize>(f) * frame_bytes;
        for (u32 y = 0; y < frame_h_; ++y) {
            const u8* src_row = src_frame + static_cast<usize>(y) * frame_row_bytes;
            u8* dst_row = stitched.data() + static_cast<usize>(y) * row_bytes + static_cast<usize>(dst_x) * 3u;
            std::memcpy(dst_row, src_row, frame_row_bytes);
        }
    }

    return geai::observer::write_png(path_utf8.c_str(), stitched.data(), strip_w, strip_h);
}

}  // namespace geai::gpu
