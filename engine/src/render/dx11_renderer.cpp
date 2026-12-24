#include "geai/gpu_renderer.hpp"

#include "../observer/font.hpp"
#include "geai/image.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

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

static_assert(sizeof(Quad2D) == 60, "Quad2D layout must match vertex input layout");
static_assert(offsetof(Quad2D, x) == 0, "Quad2D::x offset");
static_assert(offsetof(Quad2D, w) == 8, "Quad2D::w offset");
static_assert(offsetof(Quad2D, rotation) == 16, "Quad2D::rotation offset");
static_assert(offsetof(Quad2D, r) == 20, "Quad2D::r offset");
static_assert(offsetof(Quad2D, emissive) == 36, "Quad2D::emissive offset");
static_assert(offsetof(Quad2D, texture_id) == 40, "Quad2D::texture_id offset");
static_assert(offsetof(Quad2D, u0) == 44, "Quad2D::u0 offset");

static_assert(sizeof(MeshVertex3D) == 40, "MeshVertex3D layout must match vertex input layout");
static_assert(offsetof(MeshVertex3D, px) == 0, "MeshVertex3D::px offset");
static_assert(offsetof(MeshVertex3D, nx) == 12, "MeshVertex3D::nx offset");
static_assert(offsetof(MeshVertex3D, r) == 24, "MeshVertex3D::r offset");

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr u32 kStripDividerPx = 2u;

// Font atlas layout: 96 glyphs (ASCII 32..127) in a 16x6 grid of 6x10 pixel cells.
inline constexpr u32 kFontCols = 16u;
inline constexpr u32 kFontRows = 6u;
inline constexpr u32 kGlyphW = 5u;
inline constexpr u32 kGlyphH = 9u;
inline constexpr u32 kFontCellW = 6u;
inline constexpr u32 kFontCellH = 10u;
inline constexpr u32 kFontAtlasW = kFontCols * kFontCellW;  // 96
inline constexpr u32 kFontAtlasH = kFontRows * kFontCellH;  // 60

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

bool parse_obj_index(const std::string& token,
                     usize vert_count,
                     usize norm_count,
                     i32& out_v,
                     i32& out_vn) {
    out_v = -1;
    out_vn = -1;
    if (token.empty()) {
        return false;
    }

    const usize slash1 = token.find('/');
    const std::string v_str = (slash1 == std::string::npos) ? token : token.substr(0, slash1);
    if (v_str.empty()) {
        return false;
    }

    char* end_ptr = nullptr;
    const long v_idx = std::strtol(v_str.c_str(), &end_ptr, 10);
    if (end_ptr == v_str.c_str() || v_idx == 0) {
        return false;
    }
    const i64 resolved_v = (v_idx > 0) ? (static_cast<i64>(v_idx) - 1)
                                       : (static_cast<i64>(vert_count) + static_cast<i64>(v_idx));
    if (resolved_v < 0 || static_cast<usize>(resolved_v) >= vert_count) {
        return false;
    }
    out_v = static_cast<i32>(resolved_v);

    if (slash1 != std::string::npos) {
        const usize slash2 = token.find('/', slash1 + 1);
        if (slash2 != std::string::npos) {
            const std::string vn_str = token.substr(slash2 + 1);
            if (!vn_str.empty()) {
                end_ptr = nullptr;
                const long vn_idx = std::strtol(vn_str.c_str(), &end_ptr, 10);
                if (end_ptr != vn_str.c_str() && vn_idx != 0) {
                    const i64 resolved_vn = (vn_idx > 0)
                                                ? (static_cast<i64>(vn_idx) - 1)
                                                : (static_cast<i64>(norm_count) + static_cast<i64>(vn_idx));
                    if (resolved_vn >= 0 && static_cast<usize>(resolved_vn) < norm_count) {
                        out_vn = static_cast<i32>(resolved_vn);
                    }
                }
            }
        }
    }
    return true;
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
    Mat4 view_proj{};
    f32 light_dir_x = 0.4f;
    f32 light_dir_y = 0.8f;
    f32 light_dir_z = -0.4f;
    f32 ambient = 0.22f;
    f32 point_light_count = 0.0f;
    f32 pad0 = 0.0f;
    f32 pad1 = 0.0f;
    f32 pad2 = 0.0f;
    GpuPointLight3D point_lights[kMaxPointLights3D]{};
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
    float4 uv_rect  : INST_UVRECT;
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
    o.uv = float2(lerp(input.uv_rect.x, input.uv_rect.z, kUvs[input.vid].x),
                  lerp(input.uv_rect.y, input.uv_rect.w, kUvs[input.vid].y));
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

Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float2 world_pos : TEXCOORD0;
    float2 uv        : TEXCOORD1;
    float4 color     : COLOR0;
    float  emissive  : TEXCOORD2;
};

float4 main(PSIn input) : SV_TARGET {
    float4 tex_sample = g_tex.Sample(g_samp, input.uv);
    float4 base = tex_sample * input.color;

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

    // Output HDR radiance without clamping so emissive surfaces bloom cleanly.
    float3 lit = base.rgb * accum + base.rgb * (input.emissive * 2.5f);
    return float4(max(lit, 0.0f), base.a);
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
    return float4(max(input.color, 0.0f), 1.0f);
}
)HLSL";

constexpr const char* kMesh3DVS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 view_proj;
    float4 light_dir; // xyz = normalized dir toward light, w = ambient
    float4 point_meta; // x = point_light_count
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[8];
};

struct VSIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float4 color  : COLOR0;
};

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float3 world_pos : TEXCOORD0;
    float3 normal    : NORMAL;
    float4 color     : COLOR0;
};

PSIn main(VSIn input) {
    PSIn o;
    o.sv_pos = mul(float4(input.pos, 1.0f), view_proj);
    o.world_pos = input.pos;
    o.normal = input.normal;
    o.color = input.color;
    return o;
}
)HLSL";

constexpr const char* kMesh3DPS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 view_proj;
    float4 light_dir; // xyz = normalized dir toward light, w = ambient
    float4 point_meta; // x = point_light_count
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[8];
};

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float3 world_pos : TEXCOORD0;
    float3 normal    : NORMAL;
    float4 color     : COLOR0;
};

float4 main(PSIn input) : SV_TARGET {
    float3 n = normalize(input.normal);
    float3 l = normalize(light_dir.xyz);
    float ndl = max(dot(n, l), 0.0f);
    float ambient = max(light_dir.w, 0.0f);
    float hemi = ambient + (ambient * 0.45f) * n.y;
    float3 light_accum = float3(hemi + ndl * 0.90f, hemi + ndl * 0.90f, hemi + ndl * 0.90f);

    uint count = (uint)point_meta.x;
    for (uint i = 0u; i < 8u; ++i) {
        if (i >= count) {
            break;
        }
        float3 to_light = point_lights[i].pos_radius.xyz - input.world_pos;
        float dist = length(to_light);
        float radius = max(point_lights[i].pos_radius.w, 0.0001f);
        float att = 1.0f - smoothstep(0.0f, radius, dist);
        att = att * att;
        float3 pl_dir = (dist > 0.0001f) ? (to_light / dist) : float3(0.0f, 1.0f, 0.0f);
        float pl_ndl = max(dot(n, pl_dir), 0.0f);
        light_accum += point_lights[i].color_int.rgb * (point_lights[i].color_int.w * att * (0.25f + 0.75f * pl_ndl));
    }

    float3 lit = input.color.rgb * light_accum;
    return float4(max(lit, 0.0f), input.color.a);
}
)HLSL";

constexpr const char* kFullscreenVS = R"HLSL(
struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
};

PSIn main(uint vid : SV_VertexID) {
    PSIn o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.sv_pos = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
    return o;
}
)HLSL";

constexpr const char* kBloomBrightPS = R"HLSL(
cbuffer PostCB : register(b0) {
    float4 params0; // time_sec, exposure, bloom_intensity, vignette
    float4 params1; // inv_width, inv_height, bloom_threshold, enable_bloom
};

Texture2D g_scene_tex : register(t0);
SamplerState g_linear_clamp : register(s0);

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
};

float4 main(PSIn input) : SV_TARGET {
    float3 hdr = g_scene_tex.Sample(g_linear_clamp, input.uv).rgb;
    float luma = dot(hdr, float3(0.2126f, 0.7152f, 0.0722f));
    float peak = max(max(hdr.r, hdr.g), hdr.b);
    float bright_metric = max(luma, peak * 0.85f);
    float threshold = max(params1.z, 0.0f);
    float knee = max(threshold * 0.25f, 0.05f);
    float soft = clamp(bright_metric - threshold + knee, 0.0f, 2.0f * knee);
    soft = (soft * soft) / (4.0f * knee + 0.0001f);
    float contrib = max(soft, bright_metric - threshold) / max(bright_metric, 0.0001f);
    float3 out_col = hdr * max(contrib, 0.0f);
    return float4(out_col, 1.0f);
}
)HLSL";

constexpr const char* kBloomBlurPS = R"HLSL(
cbuffer BlurCB : register(b1) {
    float4 blur_params; // xy = dir, zw = inv_bloom_size
};

Texture2D g_src_tex : register(t0);
SamplerState g_linear_clamp : register(s0);

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
};

float4 main(PSIn input) : SV_TARGET {
    static const float kWeights[5] = {
        0.2270270270f,
        0.1945945946f,
        0.1216216216f,
        0.0540540541f,
        0.0162162162f,
    };

    float2 step_uv = blur_params.xy * blur_params.zw;
    float3 sum = g_src_tex.Sample(g_linear_clamp, input.uv).rgb * kWeights[0];
    [unroll]
    for (int i = 1; i < 5; ++i) {
        float2 offs = step_uv * (float)i * 1.5f;
        sum += g_src_tex.Sample(g_linear_clamp, input.uv + offs).rgb * kWeights[i];
        sum += g_src_tex.Sample(g_linear_clamp, input.uv - offs).rgb * kWeights[i];
    }
    return float4(sum, 1.0f);
}
)HLSL";

constexpr const char* kPostCompositePS = R"HLSL(
cbuffer PostCB : register(b0) {
    float4 params0; // time_sec, exposure, bloom_intensity, vignette
    float4 params1; // inv_width, inv_height, bloom_threshold, enable_bloom
};

Texture2D g_scene_tex : register(t0);
Texture2D g_bloom_tex : register(t1);
SamplerState g_linear_clamp : register(s0);

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
};

float3 tonemap_aces(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float4 main(PSIn input) : SV_TARGET {
    float3 hdr = g_scene_tex.Sample(g_linear_clamp, input.uv).rgb;
    float3 bloom = g_bloom_tex.Sample(g_linear_clamp, input.uv).rgb;
    float3 color = hdr + bloom * (params0.z * params1.w);
    color *= max(params0.y, 0.001f);

    float2 centered = input.uv - float2(0.5f, 0.5f);
    float vig = 1.0f - saturate(dot(centered, centered) * params0.w * 1.8f);
    color *= vig;

    color = tonemap_aces(max(color, 0.0f));
    color = pow(max(color, 0.0f), float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));
    return float4(saturate(color), 1.0f);
}
)HLSL";

constexpr const char* kHudTextVS = R"HLSL(
cbuffer HudCB : register(b0) {
    float4 screen_info; // xy = inv_width, inv_height
};

struct VSIn {
    float2 pos   : POSITION;
    float2 uv    : TEXCOORD0;
    float4 color : COLOR0;
};

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
    float4 color  : COLOR0;
};

PSIn main(VSIn input) {
    float2 ndc;
    ndc.x = input.pos.x * screen_info.x * 2.0f - 1.0f;
    ndc.y = 1.0f - input.pos.y * screen_info.y * 2.0f;
    PSIn o;
    o.sv_pos = float4(ndc.x, ndc.y, 0.0f, 1.0f);
    o.uv = input.uv;
    o.color = input.color;
    return o;
}
)HLSL";

constexpr const char* kHudTextPS = R"HLSL(
Texture2D g_font_tex : register(t0);
SamplerState g_point_clamp : register(s0);

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
    float4 color  : COLOR0;
};

float4 main(PSIn input) : SV_TARGET {
    float4 s = g_font_tex.Sample(g_point_clamp, input.uv);
    return float4(input.color.rgb * s.rgb, input.color.a * s.a);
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

void build_font_atlas_rgba8(std::vector<u8>& out_rgba) {
    out_rgba.assign(static_cast<usize>(kFontAtlasW) * static_cast<usize>(kFontAtlasH) * 4u, 0u);
    for (u32 glyph_idx = 0; glyph_idx < 96u; ++glyph_idx) {
        const u32 col = glyph_idx % kFontCols;
        const u32 row = glyph_idx / kFontCols;
        const u32 base_x = col * kFontCellW;
        const u32 base_y = row * kFontCellH;
        const geai::observer::font::Glyph& g = geai::observer::font::kGlyphs[glyph_idx];
        for (u32 gy = 0; gy < kGlyphH; ++gy) {
            const u8 bits = g.rows[gy];
            for (u32 gx = 0; gx < kGlyphW; ++gx) {
                if ((bits & (1u << (4u - gx))) != 0u) {
                    const usize px = (static_cast<usize>(base_y + gy) * kFontAtlasW + (base_x + gx)) * 4u;
                    out_rgba[px + 0u] = 255u;
                    out_rgba[px + 1u] = 255u;
                    out_rgba[px + 2u] = 255u;
                    out_rgba[px + 3u] = 255u;
                }
            }
        }
    }
}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace

// ============================================================================
// Procedural 3D Mesh Helpers & OBJ Loader (cross-platform)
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

bool load_obj_mesh(const std::string& obj_text,
                   f32 r,
                   f32 g,
                   f32 b,
                   std::vector<MeshVertex3D>& out_v,
                   std::vector<u32>& out_i,
                   std::string& out_error) {
    out_v.clear();
    out_i.clear();
    out_error.clear();

    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<std::pair<i32, i32>> face_refs;
    face_refs.reserve(8u);

    std::istringstream stream(obj_text);
    std::string line;
    u32 line_num = 0u;

    while (std::getline(stream, line)) {
        ++line_num;
        // Strip leading whitespace and ignore comments/empty lines.
        const usize first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }
        std::istringstream ls(line.substr(first));
        std::string tag;
        ls >> tag;

        if (tag == "v") {
            Vec3 p{};
            if (!(ls >> p.x >> p.y >> p.z)) {
                out_error = "Invalid vertex on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }
            positions.push_back(p);
        } else if (tag == "vn") {
            Vec3 n{};
            if (!(ls >> n.x >> n.y >> n.z)) {
                out_error = "Invalid normal on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }
            normals.push_back(vec3_normalize(n));
        } else if (tag == "f") {
            face_refs.clear();
            std::string tok;
            while (ls >> tok) {
                i32 v_idx = -1;
                i32 vn_idx = -1;
                if (!parse_obj_index(tok, positions.size(), normals.size(), v_idx, vn_idx)) {
                    out_error = "Invalid face index '" + tok + "' on OBJ line " + std::to_string(line_num);
                    out_v.clear();
                    out_i.clear();
                    return false;
                }
                face_refs.emplace_back(v_idx, vn_idx);
            }
            if (face_refs.size() < 3u) {
                out_error = "Face has fewer than 3 vertices on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }

            // Fan-triangulate (handles triangles, quads, and convex n-gons).
            for (usize k = 1u; k + 1u < face_refs.size(); ++k) {
                const auto& r0 = face_refs[0u];
                const auto& r1 = face_refs[k];
                const auto& r2 = face_refs[k + 1u];

                const Vec3 p0 = positions[static_cast<usize>(r0.first)];
                const Vec3 p1 = positions[static_cast<usize>(r1.first)];
                const Vec3 p2 = positions[static_cast<usize>(r2.first)];

                const Vec3 flat_n = vec3_normalize(vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0)));
                const Vec3 n0 = (r0.second >= 0) ? normals[static_cast<usize>(r0.second)] : flat_n;
                const Vec3 n1 = (r1.second >= 0) ? normals[static_cast<usize>(r1.second)] : flat_n;
                const Vec3 n2 = (r2.second >= 0) ? normals[static_cast<usize>(r2.second)] : flat_n;

                const u32 base = static_cast<u32>(out_v.size());
                out_v.push_back(MeshVertex3D{p0.x, p0.y, p0.z, n0.x, n0.y, n0.z, r, g, b, 1.0f});
                out_v.push_back(MeshVertex3D{p1.x, p1.y, p1.z, n1.x, n1.y, n1.z, r, g, b, 1.0f});
                out_v.push_back(MeshVertex3D{p2.x, p2.y, p2.z, n2.x, n2.y, n2.z, r, g, b, 1.0f});
                out_i.push_back(base + 0u);
                out_i.push_back(base + 1u);
                out_i.push_back(base + 2u);
            }
        }
    }

    if (out_i.empty()) {
        out_error = "OBJ mesh contains no valid faces.";
        return false;
    }
    return true;
}

// ============================================================================
// Dx11Renderer::Impl
// ============================================================================

struct Dx11Renderer::Impl {
    bool initialized = false;
    bool headless = true;
    bool frame_finalized = true;
    u32 width = 0;
    u32 height = 0;
    u32 bloom_width = 0;
    u32 bloom_height = 0;
    GpuFrameStats stats{};
    PostProcessConfig post_cfg{};
    std::vector<TextDraw> pending_texts;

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
    ComPtr<ID3D11Texture2D> depth_tex;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11Texture2D> staging_tex;

    // Built-in textures & samplers
    ComPtr<ID3D11Texture2D> white_tex;
    ComPtr<ID3D11ShaderResourceView> white_srv;
    ComPtr<ID3D11Texture2D> font_tex;
    ComPtr<ID3D11ShaderResourceView> font_srv;
    ComPtr<ID3D11SamplerState> sampler_point_clamp;
    ComPtr<ID3D11SamplerState> sampler_linear_clamp;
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

    // 3D lit mesh pipeline
    ComPtr<ID3D11VertexShader> mesh_vs;
    ComPtr<ID3D11PixelShader> mesh_ps;
    ComPtr<ID3D11InputLayout> mesh_layout;
    ComPtr<ID3D11Buffer> mesh_cb;
    ComPtr<ID3D11Buffer> mesh_vb;
    usize mesh_vb_cap = 0;
    ComPtr<ID3D11Buffer> mesh_ib;
    usize mesh_ib_cap = 0;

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
    ComPtr<ID3D11BlendState> opaque_blend_state;
    ComPtr<ID3D11DepthStencilState> depth_disabled_state;
    ComPtr<ID3D11DepthStencilState> depth_enabled_state;
    ComPtr<ID3D11RasterizerState> rast_no_cull;
    ComPtr<ID3D11RasterizerState> rast_cull_back;

    void release_size_dependent_targets() {
        staging_tex.Reset();
        dsv.Reset();
        depth_tex.Reset();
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

        // Depth stencil texture & view
        D3D11_TEXTURE2D_DESC ds_desc{};
        ds_desc.Width = w;
        ds_desc.Height = h;
        ds_desc.MipLevels = 1u;
        ds_desc.ArraySize = 1u;
        ds_desc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        ds_desc.SampleDesc.Count = 1u;
        ds_desc.Usage = D3D11_USAGE_DEFAULT;
        ds_desc.BindFlags = D3D11_BIND_DEPTH_STENCIL;

        hr = device->CreateTexture2D(&ds_desc, nullptr, depth_tex.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message("Failed to create depth stencil texture", hr);
            return false;
        }
        hr = device->CreateDepthStencilView(depth_tex.Get(), nullptr, dsv.GetAddressOf());
        if (FAILED(hr)) {
            out_error = hr_message("Failed to create depth stencil view", hr);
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
        bloom_width = bw;
        bloom_height = bh;
        return true;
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

    void unbind_ps_srvs() {
        ID3D11ShaderResourceView* nulls[2] = {nullptr, nullptr};
        context->PSSetShaderResources(0u, 2u, nulls);
    }

    void draw_pending_hud_text() {
        if (pending_texts.empty() || !font_srv || !hud_vs || !hud_ps) {
            pending_texts.clear();
            return;
        }

        hud_verts.clear();
        for (const TextDraw& td : pending_texts) {
            const f32 s = std::max(td.scale, 0.25f);
            const f32 char_w = static_cast<f32>(kGlyphW) * s;
            const f32 char_h = static_cast<f32>(kGlyphH) * s;
            const f32 adv_x = static_cast<f32>(kGlyphW + 1u) * s;
            const f32 line_h = static_cast<f32>(kGlyphH + 2u) * s;

            f32 cur_x = td.x;
            f32 cur_y = td.y;
            for (char ch : td.text) {
                if (ch == '\n') {
                    cur_x = td.x;
                    cur_y += line_h;
                    continue;
                }
                const unsigned char uch = static_cast<unsigned char>(ch);
                const u32 glyph_idx = (uch >= 32u && uch <= 127u) ? static_cast<u32>(uch - 32u) : 95u;
                const u32 col = glyph_idx % kFontCols;
                const u32 row = glyph_idx / kFontCols;

                const f32 px0 = static_cast<f32>(col * kFontCellW);
                const f32 py0 = static_cast<f32>(row * kFontCellH);
                const f32 u0 = px0 / static_cast<f32>(kFontAtlasW);
                const f32 v0 = py0 / static_cast<f32>(kFontAtlasH);
                const f32 u1 = (px0 + static_cast<f32>(kGlyphW)) / static_cast<f32>(kFontAtlasW);
                const f32 v1 = (py0 + static_cast<f32>(kGlyphH)) / static_cast<f32>(kFontAtlasH);

                const f32 x0 = cur_x;
                const f32 y0 = cur_y;
                const f32 x1 = cur_x + char_w;
                const f32 y1 = cur_y + char_h;

                hud_verts.push_back(TextVertex{x0, y0, u0, v0, td.r, td.g, td.b, td.a});
                hud_verts.push_back(TextVertex{x1, y0, u1, v0, td.r, td.g, td.b, td.a});
                hud_verts.push_back(TextVertex{x1, y1, u1, v1, td.r, td.g, td.b, td.a});

                hud_verts.push_back(TextVertex{x0, y0, u0, v0, td.r, td.g, td.b, td.a});
                hud_verts.push_back(TextVertex{x1, y1, u1, v1, td.r, td.g, td.b, td.a});
                hud_verts.push_back(TextVertex{x0, y1, u0, v1, td.r, td.g, td.b, td.a});

                cur_x += adv_x;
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

    void reset() {
        rast_cull_back.Reset();
        rast_no_cull.Reset();
        depth_enabled_state.Reset();
        depth_disabled_state.Reset();
        opaque_blend_state.Reset();
        alpha_blend_state.Reset();

        hud_vb.Reset();
        hud_cb.Reset();
        hud_layout.Reset();
        hud_ps.Reset();
        hud_vs.Reset();
        hud_vb_cap = 0;
        hud_verts.clear();
        pending_texts.clear();

        blur_cb.Reset();
        post_cb.Reset();
        custom_post_ps.Reset();
        default_post_ps.Reset();
        bloom_blur_ps.Reset();
        bloom_bright_ps.Reset();
        fs_vs.Reset();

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
        debug_verts.clear();

        quad_vb.Reset();
        scene_cb.Reset();
        quad_layout.Reset();
        custom_quad_ps.Reset();
        default_quad_ps.Reset();
        quad_vs.Reset();
        quad_vb_cap = 0;

        textures.clear();
        sampler_linear_clamp.Reset();
        sampler_point_clamp.Reset();
        font_srv.Reset();
        font_tex.Reset();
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
        bloom_width = 0;
        bloom_height = 0;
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

void Dx11Renderer::set_post_process(const PostProcessConfig& cfg) {
    if (impl_) {
        impl_->post_cfg = cfg;
    }
}

const PostProcessConfig& Dx11Renderer::post_process() const noexcept {
    static const PostProcessConfig kDefault{};
    return impl_ ? impl_->post_cfg : kDefault;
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

    // Built-in 5x9 bitmap font atlas texture
    {
        std::vector<u8> font_rgba;
        build_font_atlas_rgba8(font_rgba);

        D3D11_TEXTURE2D_DESC td{};
        td.Width = kFontAtlasW;
        td.Height = kFontAtlasH;
        td.MipLevels = 1u;
        td.ArraySize = 1u;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1u;
        td.Usage = D3D11_USAGE_IMMUTABLE;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

        D3D11_SUBRESOURCE_DATA init_data{};
        init_data.pSysMem = font_rgba.data();
        init_data.SysMemPitch = kFontAtlasW * 4u;

        if (FAILED(impl_->device->CreateTexture2D(&td, &init_data, impl_->font_tex.GetAddressOf())) ||
            FAILED(impl_->device->CreateShaderResourceView(impl_->font_tex.Get(), nullptr, impl_->font_srv.GetAddressOf()))) {
            out_error = "Failed to create bitmap font atlas texture.";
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

    // Compile post-processing & bloom shaders (ps_5_0)
    ComPtr<ID3DBlob> fs_vs_blob;
    ComPtr<ID3DBlob> bright_ps_blob;
    ComPtr<ID3DBlob> blur_ps_blob;
    ComPtr<ID3DBlob> post_ps_blob;
    if (!compile_hlsl_blob(kFullscreenVS, "main", "vs_5_0", fs_vs_blob, out_error) ||
        !compile_hlsl_blob(kBloomBrightPS, "main", "ps_5_0", bright_ps_blob, out_error) ||
        !compile_hlsl_blob(kBloomBlurPS, "main", "ps_5_0", blur_ps_blob, out_error) ||
        !compile_hlsl_blob(kPostCompositePS, "main", "ps_5_0", post_ps_blob, out_error)) {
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
    if (!compile_hlsl_blob(kHudTextVS, "main", "vs_4_0", hud_vs_blob, out_error) ||
        !compile_hlsl_blob(kHudTextPS, "main", "ps_4_0", hud_ps_blob, out_error)) {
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
    impl_->frame_finalized = true;
    return true;
}

bool Dx11Renderer::resize(u32 new_width, u32 new_height, std::string& out_error) {
    out_error.clear();
    if (!is_initialized()) {
        out_error = "Renderer is not initialized.";
        return false;
    }
    if (new_width == 0u || new_height == 0u) {
        out_error = "Invalid resize dimensions (must be > 0).";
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
            out_error = hr_message("IDXGISwapChain::ResizeBuffers failed", hr);
            return false;
        }
    }

    if (!impl_->create_size_dependent_targets(new_width, new_height, out_error)) {
        return false;
    }

    impl_->frame_finalized = false;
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
    if (!is_initialized() || tex_w == 0u || tex_h == 0u || rgba_pixels == nullptr) {
        return 0u;
    }
    const usize pitch_64 = static_cast<usize>(tex_w) * 4u;
    if (pitch_64 > static_cast<usize>(std::numeric_limits<UINT>::max())) {
        return 0u;
    }

    D3D11_TEXTURE2D_DESC td{};
    td.Width = tex_w;
    td.Height = tex_h;
    td.MipLevels = 1u;
    td.ArraySize = 1u;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1u;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    D3D11_SUBRESOURCE_DATA init_data{};
    init_data.pSysMem = rgba_pixels;
    init_data.SysMemPitch = static_cast<UINT>(pitch_64);

    TextureEntry entry{};
    entry.pixel_art = pixel_art;
    if (FAILED(impl_->device->CreateTexture2D(&td, &init_data, entry.tex.GetAddressOf()))) {
        return 0u;
    }
    if (FAILED(impl_->device->CreateShaderResourceView(entry.tex.Get(), nullptr, entry.srv.GetAddressOf()))) {
        return 0u;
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
    impl_->pending_texts.clear();

    const f32 clear_color[4] = {clear_r, clear_g, clear_b, 1.0f};
    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());
    impl_->context->ClearRenderTargetView(hdr_rtv, clear_color);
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
    impl_->frame_finalized = false;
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

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const u32 active_lights = (lights != nullptr) ? std::min(light_count, kMaxPointLights) : 0u;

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

    // Draw instanced 2D quads batched by texture_id runs.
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
                    u32 run_end = run_start + 1u;
                    while (run_end < quad_count && quads[run_end].texture_id == tex_id) {
                        ++run_end;
                    }
                    impl_->bind_quad_texture(tex_id);
                    impl_->context->DrawInstanced(4u, run_end - run_start, 0u, run_start);
                    run_start = run_end;
                }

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

void Dx11Renderer::draw_3d_mesh(const Camera3D& cam,
                                const MeshVertex3D* verts,
                                u32 vert_count,
                                const u32* indices,
                                u32 index_count,
                                Vec3 light_dir,
                                const PointLight3D* lights,
                                u32 light_count) {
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
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    const f32 aspect = static_cast<f32>(impl_->width) / static_cast<f32>(std::max(impl_->height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 norm_light = vec3_normalize(light_dir);

    const u32 active_pl = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;
    MeshCB cb{};
    cb.view_proj = mat4_mul(view, proj);
    cb.light_dir_x = norm_light.x;
    cb.light_dir_y = norm_light.y;
    cb.light_dir_z = norm_light.z;
    cb.ambient = 0.22f;
    cb.point_light_count = static_cast<f32>(active_pl);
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

    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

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
    if (!is_initialized() || text.empty()) {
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

    // Update PostCB
    PostCB pcb{};
    pcb.time_sec = impl_->post_cfg.time_sec;
    pcb.exposure = impl_->post_cfg.exposure;
    pcb.bloom_intensity = impl_->post_cfg.bloom_intensity;
    pcb.vignette = impl_->post_cfg.vignette;
    pcb.inv_width = 1.0f / static_cast<f32>(std::max(impl_->width, 1u));
    pcb.inv_height = 1.0f / static_cast<f32>(std::max(impl_->height, 1u));
    pcb.bloom_threshold = impl_->post_cfg.bloom_threshold;
    pcb.enable_bloom = impl_->post_cfg.enable_bloom ? 1.0f : 0.0f;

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
    if (impl_->post_cfg.enable_bloom) {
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
    ID3D11ShaderResourceView* comp_srvs[2] = {impl_->hdr_srv.Get(), impl_->bloom_a_srv.Get()};
    ctx->PSSetShaderResources(0u, 2u, comp_srvs);
    ctx->PSSetShader(
        impl_->custom_post_ps ? impl_->custom_post_ps.Get() : impl_->default_post_ps.Get(),
        nullptr,
        0u);
    ctx->Draw(3u, 0u);
    impl_->unbind_ps_srvs();

    // Pass 5: Crisp HUD bitmap text overlay after tonemapping & bloom
    impl_->draw_pending_hud_text();
    impl_->unbind_ps_srvs();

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

void Dx11Renderer::destroy_texture(u32 /*texture_id*/) {}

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
                                Vec3 /*light_dir*/,
                                const PointLight3D* /*lights*/,
                                u32 /*light_count*/) {}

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
