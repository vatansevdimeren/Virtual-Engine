#include "geai/gpu_renderer.hpp"

#include "../observer/font.hpp"
#include "geai/image.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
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
inline constexpr u32 kStripDividerPx = 2u;
inline constexpr u32 kMaxRenderTargetDim = 16384u;
inline constexpr u64 kMaxTextureBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr u32 kMaxStripFrameDim = 8192u;
inline constexpr u32 kMaxStripFrames = 256u;
inline constexpr u64 kMaxStripWidth = 32768ULL;
inline constexpr u32 kMaxProceduralSubdiv = 512u;
inline constexpr usize kMaxObjVertices = 2'000'000u;
inline constexpr u32 kShadowMapSize = 1024u;

// Font atlas layout: 96 glyphs (ASCII 32..127) in a 16x6 grid of HD 24x40 TrueType cells
// (logical character box stays 5x9 * scale so all HUD layouts remain pixel-aligned).
inline constexpr u32 kFontCols = 16u;
inline constexpr u32 kFontRows = 6u;
inline constexpr u32 kGlyphW = 5u;
inline constexpr u32 kGlyphH = 9u;
inline constexpr u32 kGlyphAtlasW = 20u;
inline constexpr u32 kGlyphAtlasH = 36u;
inline constexpr u32 kFontCellW = 24u;
inline constexpr u32 kFontCellH = 40u;
inline constexpr u32 kFontAtlasW = kFontCols * kFontCellW;  // 384
inline constexpr u32 kFontAtlasH = kFontRows * kFontCellH;  // 240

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

Mat4 mat4_look_at_lh(Vec3 eye, Vec3 target, Vec3 up) noexcept {
    const Vec3 z_axis = vec3_normalize(vec3_sub(target, eye));
    const Vec3 x_axis = vec3_normalize(vec3_cross(up, z_axis));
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

bool parse_single_obj_index(const std::string& str, usize count, i32& out_idx) noexcept {
    if (str.empty()) {
        return false;
    }
    errno = 0;
    char* end_ptr = nullptr;
    const long idx = std::strtol(str.c_str(), &end_ptr, 10);
    if (errno == ERANGE || end_ptr == str.c_str() || *end_ptr != '\0' || idx == 0) {
        return false;
    }
    const i64 resolved = (idx > 0) ? (static_cast<i64>(idx) - 1)
                                   : (static_cast<i64>(count) + static_cast<i64>(idx));
    if (resolved < 0 || static_cast<usize>(resolved) >= count ||
        resolved > static_cast<i64>((std::numeric_limits<i32>::max)())) {
        return false;
    }
    out_idx = static_cast<i32>(resolved);
    return true;
}

bool parse_obj_index(const std::string& token,
                     usize vert_count,
                     usize uv_count,
                     usize norm_count,
                     i32& out_v,
                     i32& out_vt,
                     i32& out_vn) {
    out_v = -1;
    out_vt = -1;
    out_vn = -1;
    if (token.empty()) {
        return false;
    }

    const usize slash1 = token.find('/');
    const std::string v_str = (slash1 == std::string::npos) ? token : token.substr(0, slash1);
    if (!parse_single_obj_index(v_str, vert_count, out_v)) {
        return false;
    }

    if (slash1 != std::string::npos) {
        const usize slash2 = token.find('/', slash1 + 1);
        const std::string vt_str = (slash2 == std::string::npos)
                                       ? token.substr(slash1 + 1)
                                       : token.substr(slash1 + 1, slash2 - slash1 - 1);
        if (!vt_str.empty()) {
            if (!parse_single_obj_index(vt_str, uv_count, out_vt)) {
                return false;
            }
        }
        if (slash2 != std::string::npos) {
            const std::string vn_str = token.substr(slash2 + 1);
            if (!vn_str.empty()) {
                if (!parse_single_obj_index(vn_str, norm_count, out_vn)) {
                    return false;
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
    GpuPointLight3D point_lights[kMaxPointLights3D]{};
};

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
    f32 cam_right_x = 1.0f, cam_right_y = 0.0f, cam_right_z = 0.0f, pad0 = 0.0f;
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
    float4 occluder_params; // x = occluder_count
    float4 occluders[32];   // xy = min_xy, zw = max_xy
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

bool segment_hits_aabb(float2 p0, float2 p1, float4 box) {
    float2 bmin = box.xy;
    float2 bmax = box.zw;
    if (p0.x >= bmin.x && p0.x <= bmax.x && p0.y >= bmin.y && p0.y <= bmax.y) {
        return false;
    }
    float2 d = p1 - p0;
    float tmin = 0.0f;
    float tmax = 1.0f;

    if (abs(d.x) < 1e-6f) {
        if (p0.x < bmin.x || p0.x > bmax.x) {
            return false;
        }
    } else {
        float inv_dx = 1.0f / d.x;
        float tx1 = (bmin.x - p0.x) * inv_dx;
        float tx2 = (bmax.x - p0.x) * inv_dx;
        tmin = max(tmin, min(tx1, tx2));
        tmax = min(tmax, max(tx1, tx2));
    }

    if (abs(d.y) < 1e-6f) {
        if (p0.y < bmin.y || p0.y > bmax.y) {
            return false;
        }
    } else {
        float inv_dy = 1.0f / d.y;
        float ty1 = (bmin.y - p0.y) * inv_dy;
        float ty2 = (bmax.y - p0.y) * inv_dy;
        tmin = max(tmin, min(ty1, ty2));
        tmax = min(tmax, max(ty1, ty2));
    }

    return (tmax >= tmin) && (tmax > 0.001f) && (tmin < 0.999f);
}

float4 main(PSIn input) : SV_TARGET {
    float4 tex_sample = g_tex.Sample(g_samp, input.uv);
    float4 base = tex_sample * input.color;

    float3 accum = float3(light_params.x, light_params.x, light_params.x);
    uint count = (uint)light_params.y;
    uint occ_count = (uint)occluder_params.x;
    for (uint i = 0u; i < 64u; ++i) {
        if (i >= count) {
            break;
        }
        float2 light_pos = lights[i].pos_radius_int.xy;
        float2 delta = input.world_pos - light_pos;
        float dist = length(delta);
        float radius = max(lights[i].pos_radius_int.z, 0.0001f);
        if (dist >= radius) {
            continue;
        }
        float att = 1.0f - smoothstep(0.0f, radius, dist);
        att = att * att;

        float shadow = 1.0f;
        for (uint j = 0u; j < 32u; ++j) {
            if (j >= occ_count) {
                break;
            }
            if (segment_hits_aabb(input.world_pos, light_pos, occluders[j])) {
                shadow = 0.12f;
                break;
            }
        }

        accum += lights[i].color.rgb * (lights[i].pos_radius_int.w * att * shadow);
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

constexpr const char* kDebug3DVS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 model;
    row_major float4x4 view_proj;
};

struct VSIn {
    float3 pos   : POSITION;
    float3 color : COLOR0;
};

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float3 color  : COLOR0;
};

PSIn main(VSIn input) {
    PSIn o;
    o.sv_pos = mul(float4(input.pos, 1.0f), view_proj);
    o.color = input.color;
    return o;
}
)HLSL";

constexpr const char* kMesh3DVS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 model;
    row_major float4x4 view_proj;
    row_major float4x4 light_view_proj;
    float4 light_dir;        // xyz = normalized dir toward light, w = ambient
    float4 point_meta;       // x = point_light_count, yzw = cam_pos
    float4 fog_color_enable; // xyz = fog_rgb, w = fog_enabled
    float4 fog_range_pbr;    // x = fog_start, y = fog_end, z = roughness, w = metallic
    float4 pbr_extra;        // x = emissive, y = normal_scale, z = has_normal_map, w = has_orm_map
    float4 shadow_params;    // x = shadow_enabled, y = bias, z = strength, w = inv_shadow_res
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[8];
};

struct VSIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float4 color  : COLOR0;
    float2 uv     : TEXCOORD0;
};

struct PSIn {
    float4 sv_pos     : SV_POSITION;
    float3 world_pos  : TEXCOORD0;
    float3 normal     : NORMAL;
    float4 color      : COLOR0;
    float2 uv         : TEXCOORD1;
    float4 shadow_pos : TEXCOORD2;
};

PSIn main(VSIn input) {
    PSIn o;
    float4 world = mul(float4(input.pos, 1.0f), model);
    o.sv_pos = mul(world, view_proj);
    o.world_pos = world.xyz;
    float3 wn = mul(float4(input.normal, 0.0f), model).xyz;
    float wn_len = length(wn);
    o.normal = (wn_len > 1e-5f) ? (wn / wn_len) : float3(0.0f, 1.0f, 0.0f);
    o.color = input.color;
    o.uv = input.uv;
    o.shadow_pos = mul(world, light_view_proj);
    return o;
}
)HLSL";

constexpr const char* kMesh3DInstancedVS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 model;
    row_major float4x4 view_proj;
    row_major float4x4 light_view_proj;
    float4 light_dir;
    float4 point_meta;
    float4 fog_color_enable;
    float4 fog_range_pbr;
    float4 pbr_extra;
    float4 shadow_params;
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[8];
};

struct VSIn {
    float3 pos        : POSITION;
    float3 normal     : NORMAL;
    float4 color      : COLOR0;
    float2 uv         : TEXCOORD0;
    float4 inst_m0    : INST_M0;
    float4 inst_m1    : INST_M1;
    float4 inst_m2    : INST_M2;
    float4 inst_m3    : INST_M3;
    float4 inst_color : INST_COLOR;
};

struct PSIn {
    float4 sv_pos     : SV_POSITION;
    float3 world_pos  : TEXCOORD0;
    float3 normal     : NORMAL;
    float4 color      : COLOR0;
    float2 uv         : TEXCOORD1;
    float4 shadow_pos : TEXCOORD2;
};

PSIn main(VSIn input) {
    PSIn o;
    float4x4 inst_mat = float4x4(input.inst_m0, input.inst_m1, input.inst_m2, input.inst_m3);
    float4 world = mul(float4(input.pos, 1.0f), inst_mat);
    o.sv_pos = mul(world, view_proj);
    o.world_pos = world.xyz;
    float3 wn = mul(float4(input.normal, 0.0f), inst_mat).xyz;
    float wn_len = length(wn);
    o.normal = (wn_len > 1e-5f) ? (wn / wn_len) : float3(0.0f, 1.0f, 0.0f);
    o.color = input.color * input.inst_color;
    o.uv = input.uv;
    o.shadow_pos = mul(world, light_view_proj);
    return o;
}
)HLSL";

constexpr const char* kShadowVS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 model;
    row_major float4x4 view_proj;
    row_major float4x4 light_view_proj;
};

struct VSIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float4 color  : COLOR0;
    float2 uv     : TEXCOORD0;
};

float4 main(VSIn input) : SV_POSITION {
    float4 world = mul(float4(input.pos, 1.0f), model);
    return mul(world, light_view_proj);
}
)HLSL";

constexpr const char* kMesh3DPS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 model;
    row_major float4x4 view_proj;
    row_major float4x4 light_view_proj;
    float4 light_dir;        // xyz = normalized dir toward light, w = ambient
    float4 point_meta;       // x = point_light_count, yzw = cam_pos
    float4 fog_color_enable; // xyz = fog_rgb, w = fog_enabled
    float4 fog_range_pbr;    // x = fog_start, y = fog_end, z = roughness, w = metallic
    float4 pbr_extra;        // x = emissive, y = normal_scale, z = has_normal_map, w = has_orm_map
    float4 shadow_params;    // x = shadow_enabled, y = bias, z = strength, w = inv_shadow_res
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[8];
};

Texture2D g_mesh_tex   : register(t0);
Texture2D g_normal_tex : register(t1);
Texture2D g_orm_tex    : register(t2);
Texture2D g_shadow_tex : register(t3);
SamplerState g_mesh_samp : register(s0);
SamplerComparisonState g_shadow_samp : register(s1);

struct PSIn {
    float4 sv_pos     : SV_POSITION;
    float3 world_pos  : TEXCOORD0;
    float3 normal     : NORMAL;
    float4 color      : COLOR0;
    float2 uv         : TEXCOORD1;
    float4 shadow_pos : TEXCOORD2;
};

float3 perturb_normal(float3 n, float3 world_pos, float2 uv, float normal_scale) {
    float3 map_n = g_normal_tex.Sample(g_mesh_samp, uv).xyz * 2.0f - 1.0f;
    map_n.xy *= normal_scale;
    float3 dp1 = ddx(world_pos);
    float3 dp2 = ddy(world_pos);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);
    float3 dp2perp = cross(dp2, n);
    float3 dp1perp = cross(n, dp1);
    float3 t = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 b = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = rsqrt(max(dot(t, t), dot(b, b)) + 1e-8f);
    float3x3 tbn = float3x3(t * invmax, b * invmax, n);
    return normalize(mul(map_n, tbn));
}

float sample_shadow_pcf(float4 shadow_pos, float bias, float strength, float inv_res) {
    float3 proj = shadow_pos.xyz / max(shadow_pos.w, 0.0001f);
    float2 uv = float2(proj.x * 0.5f + 0.5f, -proj.y * 0.5f + 0.5f);
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f || proj.z < 0.0f || proj.z > 1.0f) {
        return 1.0f;
    }
    float depth = proj.z - bias;
    float vis = 0.0f;
    [unroll]
    for (int y = -1; y <= 1; ++y) {
        [unroll]
        for (int x = -1; x <= 1; ++x) {
            vis += g_shadow_tex.SampleCmpLevelZero(g_shadow_samp, uv + float2(x, y) * inv_res, depth);
        }
    }
    vis /= 9.0f;
    return lerp(1.0f - strength, 1.0f, vis);
}

float ggx_spec(float3 n, float3 v, float3 l, float roughness, float3 f0) {
    float3 h = normalize(l + v);
    float ndh = max(dot(n, h), 0.0f);
    float ndv = max(dot(n, v), 0.001f);
    float ndl = max(dot(n, l), 0.001f);
    float vdh = max(dot(v, h), 0.0f);

    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (ndh * ndh * (a2 - 1.0f) + 1.0f);
    float d = a2 / max(3.14159265f * denom * denom, 0.0001f);

    float k = (roughness + 1.0f);
    k = (k * k) * 0.125f;
    float gv = ndv / (ndv * (1.0f - k) + k);
    float gl = ndl / (ndl * (1.0f - k) + k);
    float g = gv * gl;

    float fres = pow(1.0f - vdh, 5.0f);
    float3 f = f0 + (1.0f - f0) * fres;
    float3 spec = (d * g * f) / max(4.0f * ndv * ndl, 0.001f);
    return max(max(spec.r, spec.g), spec.b);
}

float4 main(PSIn input) : SV_TARGET {
    float4 tex_sample = g_mesh_tex.Sample(g_mesh_samp, input.uv);
    float4 base = tex_sample * input.color;

    float3 n = normalize(input.normal);
    if (pbr_extra.z > 0.5f) {
        n = perturb_normal(n, input.world_pos, input.uv, pbr_extra.y);
    }

    float roughness = clamp(fog_range_pbr.z, 0.08f, 0.98f);
    float metallic  = clamp(fog_range_pbr.w, 0.0f, 1.0f);
    float tex_ao    = 1.0f;
    if (pbr_extra.w > 0.5f) {
        float3 orm = g_orm_tex.Sample(g_mesh_samp, input.uv).rgb;
        tex_ao    = orm.r;
        roughness = clamp(orm.g * roughness, 0.08f, 0.98f);
        metallic  = clamp(orm.b * metallic,  0.0f, 1.0f);
    }

    float3 l = normalize(light_dir.xyz);
    float3 view_dir = normalize(point_meta.yzw - input.world_pos);
    float ndl = max(dot(n, l), 0.0f);
    float ambient = max(light_dir.w, 0.0f);

    float shadow = 1.0f;
    if (shadow_params.x > 0.5f) {
        float slope_bias = shadow_params.y * (1.0f + (1.0f - ndl) * 2.0f);
        shadow = sample_shadow_pcf(input.shadow_pos, slope_bias, shadow_params.z, shadow_params.w);
    }

    // Sky-to-ground hemisphere ambient + ground contact occlusion
    float sky_t = saturate(n.y * 0.5f + 0.5f);
    float3 ground_amb = float3(ambient * 0.65f, ambient * 0.62f, ambient * 0.72f);
    float3 sky_amb    = float3(ambient * 1.15f, ambient * 1.25f, ambient * 1.48f);
    float contact_ao  = saturate(0.76f + 0.24f * saturate(input.world_pos.y * 0.5f)) * tex_ao;
    float diffuse_scale = lerp(1.0f, 0.22f, metallic);
    float3 light_accum = lerp(ground_amb, sky_amb, sky_t) * contact_ao +
                         float3(ndl, ndl, ndl) * (0.92f * diffuse_scale * shadow);

    // Cook-Torrance GGX key specular + Schlick Fresnel rim highlight
    float3 f0 = lerp(float3(0.04f, 0.04f, 0.04f), base.rgb, max(metallic, 0.25f));
    float spec_key = ggx_spec(n, view_dir, l, roughness, f0) * ndl * (0.45f + metallic * 0.45f) * shadow;
    float fresnel = pow(1.0f - saturate(dot(n, view_dir)), 3.2f) * (0.24f + metallic * 0.20f);
    float3 spec_accum = float3(spec_key, spec_key, spec_key) + (base.rgb + sky_amb) * fresnel;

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
        float pl_spec = ggx_spec(n, view_dir, pl_dir, roughness, f0) * 0.45f;
        light_accum += point_lights[i].color_int.rgb * (point_lights[i].color_int.w * att * (0.22f + 0.78f * pl_ndl) * diffuse_scale);
        spec_accum += point_lights[i].color_int.rgb * (point_lights[i].color_int.w * att * pl_spec);
    }

    float3 lit = base.rgb * light_accum + spec_accum + base.rgb * (pbr_extra.x * 2.2f);

    if (fog_color_enable.w > 0.5f) {
        float cam_dist = length(input.world_pos - point_meta.yzw);
        float fog_span = max(fog_range_pbr.y - fog_range_pbr.x, 0.001f);
        float fog_t = saturate((cam_dist - fog_range_pbr.x) / fog_span);
        float sky_blend = saturate(n.y * 0.5f + 0.5f);
        float3 horizon_color = lerp(fog_color_enable.rgb,
                                    fog_color_enable.rgb * 1.15f + float3(0.01f, 0.02f, 0.03f),
                                    sky_blend);
        lit = lerp(lit, horizon_color, fog_t);
    }

    return float4(max(lit, 0.0f), base.a);
}
)HLSL";

constexpr const char* kSkyboxPS = R"HLSL(
cbuffer SkyCB : register(b0) {
    float4 cam_fwd_fov;    // xyz = forward, w = tan(fov/2)
    float4 cam_right_asp;  // xyz = right, w = aspect
    float4 cam_up_pad;     // xyz = up
    float4 zenith_col;     // rgb
    float4 horizon_col;    // rgb
    float4 ground_col;     // rgb
    float4 sun_dir_int;    // xyz = dir toward sun, w = intensity
    float4 sun_col;        // rgb
};

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
};

float4 main(PSIn input) : SV_TARGET {
    float2 ndc = float2(input.uv.x * 2.0f - 1.0f, 1.0f - input.uv.y * 2.0f);
    float3 ray = normalize(cam_fwd_fov.xyz +
                           cam_right_asp.xyz * (ndc.x * cam_right_asp.w * cam_fwd_fov.w) +
                           cam_up_pad.xyz * (ndc.y * cam_fwd_fov.w));

    float h = ray.y;
    float3 sky;
    if (h >= 0.0f) {
        float t = pow(saturate(h), 0.52f);
        sky = lerp(horizon_col.rgb, zenith_col.rgb, t);
    } else {
        float t = pow(saturate(-h), 0.45f);
        sky = lerp(horizon_col.rgb * 0.72f, ground_col.rgb, t);
    }

    float3 sdir = normalize(sun_dir_int.xyz);
    float sdot = max(dot(ray, sdir), 0.0f);
    float sun_disc = smoothstep(0.9965f, 0.9992f, sdot);
    float sun_halo = pow(sdot, 24.0f) * 0.42f + pow(sdot, 5.0f) * 0.14f;
    sky += sun_col.rgb * (sun_disc * sun_dir_int.w + sun_halo * sun_dir_int.w * 0.45f);

    return float4(max(sky, 0.0f), 1.0f);
}
)HLSL";

constexpr const char* kBillboard3DVS = R"HLSL(
cbuffer BillboardCB : register(b0) {
    row_major float4x4 view_proj;
    float4 cam_right;
    float4 cam_up;
};

struct VSIn {
    float4 pos_size : INST_POS;
    float4 color    : INST_COLOR;
    float  emissive : INST_EMISSIVE;
    uint   vid      : SV_VertexID;
};

struct PSIn {
    float4 sv_pos   : SV_POSITION;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
    float  emissive : TEXCOORD1;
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
    float2 c = kCorners[input.vid] * input.pos_size.w;
    float3 world = input.pos_size.xyz + cam_right.xyz * c.x + cam_up.xyz * c.y;
    PSIn o;
    o.sv_pos = mul(float4(world, 1.0f), view_proj);
    o.uv = kUvs[input.vid];
    o.color = input.color;
    o.emissive = input.emissive;
    return o;
}
)HLSL";

constexpr const char* kBillboard3DPS = R"HLSL(
Texture2D g_bb_tex : register(t0);
SamplerState g_bb_samp : register(s0);

struct PSIn {
    float4 sv_pos   : SV_POSITION;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
    float  emissive : TEXCOORD1;
};

float4 main(PSIn input) : SV_TARGET {
    float4 tex = g_bb_tex.Sample(g_bb_samp, input.uv);
    float2 centered = input.uv * 2.0f - 1.0f;
    float radial = saturate(1.0f - dot(centered, centered));
    float alpha = tex.a * input.color.a * radial;
    if (alpha < 0.01f) {
        discard;
    }
    float3 rgb = tex.rgb * input.color.rgb * (1.0f + input.emissive * 2.2f);
    return float4(max(rgb, 0.0f), alpha);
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

float3 sample_scene_fxaa(float2 uv, float2 inv_res) {
    float3 rgb_m  = g_scene_tex.Sample(g_linear_clamp, uv).rgb;
    float3 rgb_nw = g_scene_tex.Sample(g_linear_clamp, uv + float2(-inv_res.x, -inv_res.y)).rgb;
    float3 rgb_ne = g_scene_tex.Sample(g_linear_clamp, uv + float2( inv_res.x, -inv_res.y)).rgb;
    float3 rgb_sw = g_scene_tex.Sample(g_linear_clamp, uv + float2(-inv_res.x,  inv_res.y)).rgb;
    float3 rgb_se = g_scene_tex.Sample(g_linear_clamp, uv + float2( inv_res.x,  inv_res.y)).rgb;

    const float3 luma_w = float3(0.299f, 0.587f, 0.114f);
    float luma_m  = dot(rgb_m,  luma_w);
    float luma_nw = dot(rgb_nw, luma_w);
    float luma_ne = dot(rgb_ne, luma_w);
    float luma_sw = dot(rgb_sw, luma_w);
    float luma_se = dot(rgb_se, luma_w);

    float luma_min = min(luma_m, min(min(luma_nw, luma_ne), min(luma_sw, luma_se)));
    float luma_max = max(luma_m, max(max(luma_nw, luma_ne), max(luma_sw, luma_se)));
    if ((luma_max - luma_min) < max(0.0312f, luma_max * 0.125f)) {
        return rgb_m;
    }

    float2 dir;
    dir.x = -((luma_nw + luma_ne) - (luma_sw + luma_se));
    dir.y =  ((luma_nw + luma_sw) - (luma_ne + luma_se));
    float dir_reduce = max((luma_nw + luma_ne + luma_sw + luma_se) * 0.03125f, 1.0f / 128.0f);
    float rcp_dir_min = 1.0f / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
    dir = clamp(dir * rcp_dir_min, float2(-4.0f, -4.0f), float2(4.0f, 4.0f)) * inv_res;

    float3 rgb_a = 0.5f * (
        g_scene_tex.Sample(g_linear_clamp, uv + dir * (1.0f / 3.0f - 0.5f)).rgb +
        g_scene_tex.Sample(g_linear_clamp, uv + dir * (2.0f / 3.0f - 0.5f)).rgb);
    float3 rgb_b = rgb_a * 0.5f + 0.25f * (
        g_scene_tex.Sample(g_linear_clamp, uv + dir * -0.5f).rgb +
        g_scene_tex.Sample(g_linear_clamp, uv + dir *  0.5f).rgb);

    float luma_b = dot(rgb_b, luma_w);
    return (luma_b < luma_min || luma_b > luma_max) ? rgb_a : rgb_b;
}

float4 main(PSIn input) : SV_TARGET {
    float3 hdr = sample_scene_fxaa(input.uv, params1.xy);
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

    // Primary path: Windows GDI TrueType anti-aliased Consolas atlas (zero third-party deps)
    bool gdi_ok = false;
    HDC mem_dc = CreateCompatibleDC(nullptr);
    if (mem_dc) {
        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = static_cast<LONG>(kFontAtlasW);
        bmi.bmiHeader.biHeight = -static_cast<LONG>(kFontAtlasH);  // top-down
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;

        void* dib_bits = nullptr;
        HBITMAP dib = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &dib_bits, nullptr, 0);
        if (dib && dib_bits) {
            HGDIOBJ old_bmp = SelectObject(mem_dc, dib);
            HFONT font = CreateFontW(
                -30, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                ANSI_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
            if (font) {
                HGDIOBJ old_font = SelectObject(mem_dc, font);
                std::memset(dib_bits, 0, static_cast<usize>(kFontAtlasW) * static_cast<usize>(kFontAtlasH) * 4u);
                SetBkMode(mem_dc, TRANSPARENT);
                SetTextColor(mem_dc, RGB(255, 255, 255));

                for (u32 glyph_idx = 0u; glyph_idx < 96u; ++glyph_idx) {
                    const u32 col = glyph_idx % kFontCols;
                    const u32 row = glyph_idx / kFontCols;
                    RECT rc{};
                    rc.left = static_cast<LONG>(col * kFontCellW);
                    rc.top = static_cast<LONG>(row * kFontCellH);
                    rc.right = rc.left + static_cast<LONG>(kGlyphAtlasW);
                    rc.bottom = rc.top + static_cast<LONG>(kGlyphAtlasH);
                    wchar_t ch = static_cast<wchar_t>(32u + glyph_idx);
                    DrawTextW(mem_dc, &ch, 1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                }

                GdiFlush();
                const auto* src = static_cast<const u8*>(dib_bits);
                const usize px_count = static_cast<usize>(kFontAtlasW) * static_cast<usize>(kFontAtlasH);
                for (usize i = 0u; i < px_count; ++i) {
                    const u8 cov = std::max({src[i * 4u + 0u], src[i * 4u + 1u], src[i * 4u + 2u]});
                    if (cov > 0u) {
                        out_rgba[i * 4u + 0u] = 255u;
                        out_rgba[i * 4u + 1u] = 255u;
                        out_rgba[i * 4u + 2u] = 255u;
                        out_rgba[i * 4u + 3u] = cov;
                    }
                }
                gdi_ok = true;
                SelectObject(mem_dc, old_font);
                DeleteObject(font);
            }
            SelectObject(mem_dc, old_bmp);
            DeleteObject(dib);
        }
        DeleteDC(mem_dc);
    }

    if (gdi_ok) {
        return;
    }

    // Fallback: 4x upscaled built-in 5x9 bitmap font
    for (u32 glyph_idx = 0u; glyph_idx < 96u; ++glyph_idx) {
        const u32 col = glyph_idx % kFontCols;
        const u32 row = glyph_idx / kFontCols;
        const u32 base_x = col * kFontCellW;
        const u32 base_y = row * kFontCellH;
        const geai::observer::font::Glyph& g = geai::observer::font::kGlyphs[glyph_idx];
        for (u32 gy = 0u; gy < kGlyphH; ++gy) {
            const u8 bits = g.rows[gy];
            for (u32 gx = 0u; gx < kGlyphW; ++gx) {
                if ((bits & (1u << (4u - gx))) != 0u) {
                    for (u32 sy = 0u; sy < 4u; ++sy) {
                        for (u32 sx = 0u; sx < 4u; ++sx) {
                            const usize px = (static_cast<usize>(base_y + gy * 4u + sy) * kFontAtlasW +
                                              (base_x + gx * 4u + sx)) * 4u;
                            out_rgba[px + 0u] = 255u;
                            out_rgba[px + 1u] = 255u;
                            out_rgba[px + 2u] = 255u;
                            out_rgba[px + 3u] = 255u;
                        }
                    }
                }
            }
        }
    }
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

bool decode_image_file_wic_rgba8(const std::string& path_utf8,
                                 u32& out_width,
                                 u32& out_height,
                                 std::vector<u8>& out_rgba) {
    out_width = 0u;
    out_height = 0u;
    out_rgba.clear();
    if (path_utf8.empty()) {
        return false;
    }

    const int bytes = static_cast<int>(path_utf8.size());
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8.data(), bytes, nullptr, 0);
    if (n <= 0) {
        return false;
    }
    std::wstring wpath(static_cast<usize>(n), L'\0');
    (void)MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8.data(), bytes, wpath.data(), n);
    if (wpath.find(L'\0') != std::wstring::npos) {
        return false;
    }

    const ComInitGuard com;
    if (!com.ok()) {
        return false;
    }

    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICFormatConverter> converter;
    UINT w = 0u;
    UINT h = 0u;

    constexpr UINT kMaxDim = 4096u;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.GetAddressOf()))) ||
        FAILED(factory->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.GetAddressOf())) ||
        FAILED(decoder->GetFrame(0u, frame.GetAddressOf())) ||
        FAILED(frame->GetSize(&w, &h)) ||
        w == 0u || h == 0u || w > kMaxDim || h > kMaxDim ||
        FAILED(factory->CreateFormatConverter(converter.GetAddressOf())) ||
        FAILED(converter->Initialize(frame.Get(),
                                     GUID_WICPixelFormat32bppRGBA,
                                     WICBitmapDitherTypeNone,
                                     nullptr,
                                     0.0,
                                     WICBitmapPaletteTypeCustom))) {
        return false;
    }

    const usize total_bytes = static_cast<usize>(w) * static_cast<usize>(h) * 4u;
    out_rgba.resize(total_bytes);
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
// Mat4 (row-major 4x4, cross-platform)
// ============================================================================

Mat4 Mat4::identity() noexcept {
    Mat4 out{};
    out.m[0] = 1.0f;
    out.m[5] = 1.0f;
    out.m[10] = 1.0f;
    out.m[15] = 1.0f;
    return out;
}

Mat4 Mat4::translation(f32 x, f32 y, f32 z) noexcept {
    Mat4 out = identity();
    out.m[12] = x;
    out.m[13] = y;
    out.m[14] = z;
    return out;
}

Mat4 Mat4::scale(f32 x, f32 y, f32 z) noexcept {
    Mat4 out{};
    out.m[0] = x;
    out.m[5] = y;
    out.m[10] = z;
    out.m[15] = 1.0f;
    return out;
}

Mat4 Mat4::rotation_x(f32 rad) noexcept {
    const f32 c = std::cos(rad);
    const f32 s = std::sin(rad);
    Mat4 out = identity();
    out.m[5] = c;
    out.m[6] = s;
    out.m[9] = -s;
    out.m[10] = c;
    return out;
}

Mat4 Mat4::rotation_y(f32 rad) noexcept {
    const f32 c = std::cos(rad);
    const f32 s = std::sin(rad);
    Mat4 out = identity();
    out.m[0] = c;
    out.m[2] = -s;
    out.m[8] = s;
    out.m[10] = c;
    return out;
}

Mat4 Mat4::rotation_z(f32 rad) noexcept {
    const f32 c = std::cos(rad);
    const f32 s = std::sin(rad);
    Mat4 out = identity();
    out.m[0] = c;
    out.m[1] = s;
    out.m[4] = -s;
    out.m[5] = c;
    return out;
}

Mat4 Mat4::multiply(const Mat4& a, const Mat4& b) noexcept {
    Mat4 out{};
    for (u32 r = 0u; r < 4u; ++r) {
        for (u32 c = 0u; c < 4u; ++c) {
            f32 sum = 0.0f;
            for (u32 k = 0u; k < 4u; ++k) {
                sum += a.m[r * 4u + k] * b.m[k * 4u + c];
            }
            out.m[r * 4u + c] = sum;
        }
    }
    return out;
}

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

    static constexpr f32 kFaceU[4] = {0.0f, 0.0f, 1.0f, 1.0f};
    static constexpr f32 kFaceV[4] = {1.0f, 0.0f, 0.0f, 1.0f};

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
                kFaceU[k],
                kFaceV[k],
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
    out_v.push_back(MeshVertex3D{-hw, 0.0f, -hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 0.0f, 1.0f});
    out_v.push_back(MeshVertex3D{-hw, 0.0f, hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 0.0f, 0.0f});
    out_v.push_back(MeshVertex3D{hw, 0.0f, hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 1.0f, 0.0f});
    out_v.push_back(MeshVertex3D{hw, 0.0f, -hd, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 1.0f, 1.0f});

    out_i.push_back(0u);
    out_i.push_back(1u);
    out_i.push_back(2u);
    out_i.push_back(0u);
    out_i.push_back(2u);
    out_i.push_back(3u);
}

void build_sphere_mesh(f32 radius,
                       u32 rings,
                       u32 sectors,
                       f32 r,
                       f32 g,
                       f32 b,
                       std::vector<MeshVertex3D>& out_v,
                       std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();

    const u32 n_rings = std::clamp(rings, 3u, kMaxProceduralSubdiv);
    const u32 n_sectors = std::clamp(sectors, 3u, kMaxProceduralSubdiv);
    const f32 rad = std::max(radius, 1e-4f);

    out_v.reserve(static_cast<usize>(n_rings + 1u) * static_cast<usize>(n_sectors + 1u));
    out_i.reserve(static_cast<usize>(n_rings) * static_cast<usize>(n_sectors) * 6u);

    for (u32 ri = 0u; ri <= n_rings; ++ri) {
        const f32 v = static_cast<f32>(ri) / static_cast<f32>(n_rings);
        const f32 phi = kPi * v;
        const f32 sin_phi = std::sin(phi);
        const f32 cos_phi = std::cos(phi);

        for (u32 si = 0u; si <= n_sectors; ++si) {
            const f32 u = static_cast<f32>(si) / static_cast<f32>(n_sectors);
            const f32 theta = 2.0f * kPi * u;
            const f32 nx = sin_phi * std::cos(theta);
            const f32 ny = cos_phi;
            const f32 nz = sin_phi * std::sin(theta);

            out_v.push_back(MeshVertex3D{
                nx * rad,
                ny * rad,
                nz * rad,
                nx,
                ny,
                nz,
                r,
                g,
                b,
                1.0f,
                u,
                v,
            });
        }
    }

    const u32 stride = n_sectors + 1u;
    for (u32 ri = 0u; ri < n_rings; ++ri) {
        for (u32 si = 0u; si < n_sectors; ++si) {
            const u32 a = ri * stride + si;
            const u32 b_idx = a + 1u;
            const u32 c = (ri + 1u) * stride + si + 1u;
            const u32 d = (ri + 1u) * stride + si;

            out_i.push_back(a);
            out_i.push_back(b_idx);
            out_i.push_back(c);

            out_i.push_back(a);
            out_i.push_back(c);
            out_i.push_back(d);
        }
    }
}

void build_cylinder_mesh(f32 radius,
                         f32 height,
                         u32 segments,
                         f32 r,
                         f32 g,
                         f32 b,
                         std::vector<MeshVertex3D>& out_v,
                         std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();

    const u32 segs = std::clamp(segments, 3u, kMaxProceduralSubdiv);
    const f32 rad = std::max(radius, 1e-4f);
    const f32 hh = std::max(height, 1e-4f) * 0.5f;

    // Side wall: 2 rows of (segs + 1) vertices
    const u32 side_base = 0u;
    for (u32 s = 0u; s <= segs; ++s) {
        const f32 u = static_cast<f32>(s) / static_cast<f32>(segs);
        const f32 theta = 2.0f * kPi * u;
        const f32 nx = std::cos(theta);
        const f32 nz = std::sin(theta);
        out_v.push_back(MeshVertex3D{nx * rad, hh, nz * rad, nx, 0.0f, nz, r, g, b, 1.0f, u, 0.0f});
        out_v.push_back(MeshVertex3D{nx * rad, -hh, nz * rad, nx, 0.0f, nz, r, g, b, 1.0f, u, 1.0f});
    }
    for (u32 s = 0u; s < segs; ++s) {
        const u32 top0 = side_base + s * 2u;
        const u32 bot0 = top0 + 1u;
        const u32 top1 = top0 + 2u;
        const u32 bot1 = top0 + 3u;
        out_i.push_back(top0);
        out_i.push_back(top1);
        out_i.push_back(bot1);
        out_i.push_back(top0);
        out_i.push_back(bot1);
        out_i.push_back(bot0);
    }

    // Top cap (+Y)
    const u32 top_center = static_cast<u32>(out_v.size());
    out_v.push_back(MeshVertex3D{0.0f, hh, 0.0f, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 0.5f, 0.5f});
    for (u32 s = 0u; s <= segs; ++s) {
        const f32 theta = 2.0f * kPi * (static_cast<f32>(s) / static_cast<f32>(segs));
        const f32 cx = std::cos(theta);
        const f32 cz = std::sin(theta);
        out_v.push_back(MeshVertex3D{cx * rad, hh, cz * rad, 0.0f, 1.0f, 0.0f, r, g, b, 1.0f, 0.5f + 0.5f * cx, 0.5f + 0.5f * cz});
    }
    for (u32 s = 0u; s < segs; ++s) {
        out_i.push_back(top_center);
        out_i.push_back(top_center + 1u + s + 1u);
        out_i.push_back(top_center + 1u + s);
    }

    // Bottom cap (-Y)
    const u32 bot_center = static_cast<u32>(out_v.size());
    out_v.push_back(MeshVertex3D{0.0f, -hh, 0.0f, 0.0f, -1.0f, 0.0f, r, g, b, 1.0f, 0.5f, 0.5f});
    for (u32 s = 0u; s <= segs; ++s) {
        const f32 theta = 2.0f * kPi * (static_cast<f32>(s) / static_cast<f32>(segs));
        const f32 cx = std::cos(theta);
        const f32 cz = std::sin(theta);
        out_v.push_back(MeshVertex3D{cx * rad, -hh, cz * rad, 0.0f, -1.0f, 0.0f, r, g, b, 1.0f, 0.5f + 0.5f * cx, 0.5f - 0.5f * cz});
    }
    for (u32 s = 0u; s < segs; ++s) {
        out_i.push_back(bot_center);
        out_i.push_back(bot_center + 1u + s);
        out_i.push_back(bot_center + 1u + s + 1u);
    }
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

    struct FaceRef {
        i32 v = -1;
        i32 vt = -1;
        i32 vn = -1;
    };

    std::vector<Vec3> positions;
    std::vector<std::pair<f32, f32>> texcoords;
    std::vector<Vec3> normals;
    std::vector<FaceRef> face_refs;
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
            if (!(ls >> p.x >> p.y >> p.z) ||
                !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                out_error = "Invalid vertex on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }
            positions.push_back(p);
        } else if (tag == "vt") {
            f32 u = 0.0f;
            f32 v = 0.0f;
            if (!(ls >> u >> v) || !std::isfinite(u) || !std::isfinite(v)) {
                out_error = "Invalid texcoord on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }
            texcoords.emplace_back(u, v);
        } else if (tag == "vn") {
            Vec3 n{};
            if (!(ls >> n.x >> n.y >> n.z) ||
                !std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z)) {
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
                i32 vt_idx = -1;
                i32 vn_idx = -1;
                if (!parse_obj_index(tok, positions.size(), texcoords.size(), normals.size(), v_idx, vt_idx, vn_idx)) {
                    out_error = "Invalid face index '" + tok + "' on OBJ line " + std::to_string(line_num);
                    out_v.clear();
                    out_i.clear();
                    return false;
                }
                face_refs.push_back(FaceRef{v_idx, vt_idx, vn_idx});
            }
            if (face_refs.size() < 3u) {
                out_error = "Face has fewer than 3 vertices on OBJ line " + std::to_string(line_num);
                out_v.clear();
                out_i.clear();
                return false;
            }

            // Fan-triangulate (handles triangles, quads, and convex n-gons).
            for (usize k = 1u; k + 1u < face_refs.size(); ++k) {
                if (out_v.size() + 3u > kMaxObjVertices) {
                    out_error = "OBJ mesh exceeds maximum vertex count (2000000).";
                    out_v.clear();
                    out_i.clear();
                    return false;
                }
                const FaceRef& r0 = face_refs[0u];
                const FaceRef& r1 = face_refs[k];
                const FaceRef& r2 = face_refs[k + 1u];

                const Vec3 p0 = positions[static_cast<usize>(r0.v)];
                const Vec3 p1 = positions[static_cast<usize>(r1.v)];
                const Vec3 p2 = positions[static_cast<usize>(r2.v)];

                const Vec3 flat_n = vec3_normalize(vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0)));
                const Vec3 n0 = (r0.vn >= 0) ? normals[static_cast<usize>(r0.vn)] : flat_n;
                const Vec3 n1 = (r1.vn >= 0) ? normals[static_cast<usize>(r1.vn)] : flat_n;
                const Vec3 n2 = (r2.vn >= 0) ? normals[static_cast<usize>(r2.vn)] : flat_n;

                const auto uv0 = (r0.vt >= 0) ? texcoords[static_cast<usize>(r0.vt)] : std::pair<f32, f32>{0.0f, 0.0f};
                const auto uv1 = (r1.vt >= 0) ? texcoords[static_cast<usize>(r1.vt)] : std::pair<f32, f32>{0.0f, 0.0f};
                const auto uv2 = (r2.vt >= 0) ? texcoords[static_cast<usize>(r2.vt)] : std::pair<f32, f32>{0.0f, 0.0f};

                const u32 base = static_cast<u32>(out_v.size());
                out_v.push_back(MeshVertex3D{p0.x, p0.y, p0.z, n0.x, n0.y, n0.z, r, g, b, 1.0f, uv0.first, uv0.second});
                out_v.push_back(MeshVertex3D{p1.x, p1.y, p1.z, n1.x, n1.y, n1.z, r, g, b, 1.0f, uv1.first, uv1.second});
                out_v.push_back(MeshVertex3D{p2.x, p2.y, p2.z, n2.x, n2.y, n2.z, r, g, b, 1.0f, uv2.first, uv2.second});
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
    Fog3D fog_3d{};
    Skybox3D skybox_3d{};
    ShadowConfig3D shadow_cfg{};
    Mat4 light_view_proj = Mat4::identity();
    bool shadow_map_valid = false;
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

    // 3D debug line pipeline
    ComPtr<ID3D11VertexShader> debug3d_vs;
    ComPtr<ID3D11InputLayout> debug3d_layout;
    ComPtr<ID3D11Buffer> debug3d_vb;
    usize debug3d_vb_cap = 0;

    // 3D lit mesh pipeline
    ComPtr<ID3D11VertexShader> mesh_vs;
    ComPtr<ID3D11VertexShader> mesh_inst_vs;
    ComPtr<ID3D11VertexShader> shadow_vs;
    ComPtr<ID3D11PixelShader> mesh_ps;
    ComPtr<ID3D11InputLayout> mesh_layout;
    ComPtr<ID3D11InputLayout> mesh_inst_layout;
    ComPtr<ID3D11Buffer> mesh_cb;
    ComPtr<ID3D11Buffer> mesh_vb;
    usize mesh_vb_cap = 0;
    ComPtr<ID3D11Buffer> mesh_ib;
    usize mesh_ib_cap = 0;
    ComPtr<ID3D11Buffer> mesh_inst_vb;
    usize mesh_inst_vb_cap = 0;

    // 3D Shadow Map (1024x1024 D32_FLOAT + PCF comparison sampler)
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

    // GPU frame timer queries
    ComPtr<ID3D11Query> query_disjoint;
    ComPtr<ID3D11Query> query_ts_begin;
    ComPtr<ID3D11Query> query_ts_end;
    bool gpu_timer_active = false;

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
        ID3D11ShaderResourceView* nulls[4] = {nullptr, nullptr, nullptr, nullptr};
        context->PSSetShaderResources(0u, 4u, nulls);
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
        for (const TextDraw& td : pending_texts) {
            const f32 s = std::max(td.scale, 0.25f);
            const f32 char_w = static_cast<f32>(kGlyphW) * s;
            const f32 char_h = static_cast<f32>(kGlyphH) * s;
            const f32 adv_x = static_cast<f32>(kGlyphW + 1u) * s;
            const f32 line_h = static_cast<f32>(kGlyphH + 2u) * s;

            f32 cur_x = td.x;
            f32 cur_y = td.y;
            for (char ch : td.text) {
                if (ch == '\r') {
                    continue;
                }
                if (ch == '\n') {
                    cur_x = td.x;
                    cur_y += line_h;
                    continue;
                }
                if (ch == '\t') {
                    cur_x += adv_x * 4.0f;
                    continue;
                }
                const unsigned char uch = static_cast<unsigned char>(ch);
                if (uch < 32u) {
                    continue;
                }
                const u32 glyph_idx = (uch <= 127u) ? static_cast<u32>(uch - 32u) : 95u;
                const u32 col = glyph_idx % kFontCols;
                const u32 row = glyph_idx / kFontCols;

                const f32 px0 = static_cast<f32>(col * kFontCellW);
                const f32 py0 = static_cast<f32>(row * kFontCellH);
                const f32 u0 = px0 / static_cast<f32>(kFontAtlasW);
                const f32 v0 = py0 / static_cast<f32>(kFontAtlasH);
                const f32 u1 = (px0 + static_cast<f32>(kGlyphAtlasW)) / static_cast<f32>(kFontAtlasW);
                const f32 v1 = (py0 + static_cast<f32>(kGlyphAtlasH)) / static_cast<f32>(kFontAtlasH);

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

    void reset() {
        query_ts_end.Reset();
        query_ts_begin.Reset();
        query_disjoint.Reset();
        gpu_timer_active = false;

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
        mesh_inst_vb.Reset();
        mesh_cb.Reset();
        mesh_inst_layout.Reset();
        mesh_layout.Reset();
        mesh_ps.Reset();
        shadow_vs.Reset();
        mesh_inst_vs.Reset();
        mesh_vs.Reset();
        mesh_ib_cap = 0;
        mesh_vb_cap = 0;
        mesh_inst_vb_cap = 0;

        sampler_shadow_pcf.Reset();
        shadow_srv.Reset();
        shadow_dsv.Reset();
        shadow_tex.Reset();
        shadow_map_valid = false;

        depth_read_only_state.Reset();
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

void Dx11Renderer::set_fog_3d(const Fog3D& fog) {
    if (impl_) {
        impl_->fog_3d = fog;
    }
}

const Fog3D& Dx11Renderer::fog_3d() const noexcept {
    static const Fog3D kDefault{};
    return impl_ ? impl_->fog_3d : kDefault;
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

    // Compile 3D mesh, instanced mesh, shadow, skybox, and billboard shaders
    ComPtr<ID3DBlob> m_vs_blob;
    ComPtr<ID3DBlob> m_inst_vs_blob;
    ComPtr<ID3DBlob> sh_vs_blob;
    ComPtr<ID3DBlob> m_ps_blob;
    ComPtr<ID3DBlob> sky_ps_blob;
    ComPtr<ID3DBlob> bb_vs_blob;
    ComPtr<ID3DBlob> bb_ps_blob;
    if (!compile_hlsl_blob(kMesh3DVS, "main", "vs_4_0", m_vs_blob, out_error) ||
        !compile_hlsl_blob(kMesh3DInstancedVS, "main", "vs_4_0", m_inst_vs_blob, out_error) ||
        !compile_hlsl_blob(kShadowVS, "main", "vs_4_0", sh_vs_blob, out_error) ||
        !compile_hlsl_blob(kMesh3DPS, "main", "ps_4_0", m_ps_blob, out_error) ||
        !compile_hlsl_blob(kSkyboxPS, "main", "ps_5_0", sky_ps_blob, out_error) ||
        !compile_hlsl_blob(kBillboard3DVS, "main", "vs_4_0", bb_vs_blob, out_error) ||
        !compile_hlsl_blob(kBillboard3DPS, "main", "ps_4_0", bb_ps_blob, out_error)) {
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
        FAILED(impl_->device->CreateVertexShader(sh_vs_blob->GetBufferPointer(),
                                                 sh_vs_blob->GetBufferSize(),
                                                 nullptr,
                                                 impl_->shadow_vs.GetAddressOf())) ||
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
                                                impl_->bb_ps.GetAddressOf()))) {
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

    // 1024x1024 D32_FLOAT directional shadow map + PCF comparison sampler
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
    if (!compile_hlsl_blob(kDebug3DVS, "main", "vs_4_0", dbg3d_vs_blob, out_error)) {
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

    // Optional GPU timestamp queries (clean fallback if unsupported)
    {
        D3D11_QUERY_DESC qd{};
        qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
        (void)impl_->device->CreateQuery(&qd, impl_->query_disjoint.GetAddressOf());
        qd.Query = D3D11_QUERY_TIMESTAMP;
        (void)impl_->device->CreateQuery(&qd, impl_->query_ts_begin.GetAddressOf());
        (void)impl_->device->CreateQuery(&qd, impl_->query_ts_end.GetAddressOf());
        if (!impl_->query_disjoint || !impl_->query_ts_begin || !impl_->query_ts_end) {
            impl_->query_disjoint.Reset();
            impl_->query_ts_begin.Reset();
            impl_->query_ts_end.Reset();
        }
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
        impl_->frame_finalized = true;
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

u32 Dx11Renderer::create_texture_from_png_file(const std::string& path_utf8, bool pixel_art) {
    if (!is_initialized() || path_utf8.empty()) {
        return 0u;
    }
    u32 tex_w = 0u;
    u32 tex_h = 0u;
    std::vector<u8> rgba;
    if (!decode_image_file_wic_rgba8(path_utf8, tex_w, tex_h, rgba)) {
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
    impl_->pending_texts.clear();
    impl_->pending_ui_rects.clear();

    if (impl_->gpu_timer_active && impl_->query_disjoint && impl_->query_ts_end) {
        impl_->context->End(impl_->query_ts_end.Get());
        impl_->context->End(impl_->query_disjoint.Get());
        impl_->gpu_timer_active = false;
    }
    if (impl_->query_disjoint && impl_->query_ts_begin && impl_->query_ts_end) {
        impl_->context->Begin(impl_->query_disjoint.Get());
        impl_->context->End(impl_->query_ts_begin.Get());
        impl_->gpu_timer_active = true;
    }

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
    impl_->shadow_map_valid = false;
    impl_->frame_finalized = false;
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
    const Vec3 right = vec3_normalize(vec3_cross(cam.up, fwd));
    const Vec3 up = vec3_cross(fwd, right);
    const f32 aspect = static_cast<f32>(impl_->width) / static_cast<f32>(std::max(impl_->height, 1u));
    const f32 tan_half = std::tan(cam.fov_deg * (kPi / 360.0f));
    const Vec3 sun = vec3_normalize(impl_->skybox_3d.sun_dir);

    SkyCB scb{};
    scb.cam_fwd_x = fwd.x; scb.cam_fwd_y = fwd.y; scb.cam_fwd_z = fwd.z; scb.tan_half_fov = tan_half;
    scb.cam_right_x = right.x; scb.cam_right_y = right.y; scb.cam_right_z = right.z; scb.aspect = aspect;
    scb.cam_up_x = up.x; scb.cam_up_y = up.y; scb.cam_up_z = up.z;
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

    impl_->context->IASetInputLayout(nullptr);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetShader(impl_->fs_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->skybox_ps.Get(), nullptr, 0u);
    ID3D11Buffer* cbs[1] = {impl_->sky_cb.Get()};
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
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

void Dx11Renderer::end_shadow_pass() {
    if (!is_initialized()) {
        return;
    }
    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    D3D11_VIEWPORT vp{};
    vp.Width = static_cast<f32>(impl_->width);
    vp.Height = static_cast<f32>(impl_->height);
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

    const f32 aspect = static_cast<f32>(impl_->width) / static_cast<f32>(std::max(impl_->height, 1u));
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
    cb.has_normal_map = (material.normal_tex_id != 0u) ? 1.0f : 0.0f;
    cb.has_orm_map = (material.orm_tex_id != 0u) ? 1.0f : 0.0f;
    cb.shadow_enabled = impl_->shadow_map_valid ? 1.0f : 0.0f;
    cb.shadow_bias = impl_->shadow_cfg.bias;
    cb.shadow_strength = impl_->shadow_cfg.strength;
    cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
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
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[4] = {
        resolve_srv(material.albedo_tex_id),
        resolve_srv(material.normal_tex_id),
        resolve_srv(material.orm_tex_id),
        impl_->shadow_srv.Get(),
    };
    ID3D11SamplerState* samps[2] = {
        impl_->sampler_linear_clamp.Get(),
        impl_->sampler_shadow_pcf.Get(),
    };

    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->mesh_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->PSSetShaderResources(0u, 4u, srvs);
    impl_->context->PSSetSamplers(0u, 2u, samps);
    impl_->context->DrawIndexed(index_count, 0u, 0);

    impl_->stats.triangles_3d += index_count / 3u;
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
    if (!is_initialized() || verts == nullptr || vert_count == 0u || indices == nullptr || index_count < 3u ||
        instances == nullptr || instance_count == 0u) {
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

    const f32 aspect = static_cast<f32>(impl_->width) / static_cast<f32>(std::max(impl_->height, 1u));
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
    cb.model = Mat4::identity();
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
    cb.has_normal_map = (material.normal_tex_id != 0u) ? 1.0f : 0.0f;
    cb.has_orm_map = (material.orm_tex_id != 0u) ? 1.0f : 0.0f;
    cb.shadow_enabled = impl_->shadow_map_valid ? 1.0f : 0.0f;
    cb.shadow_bias = impl_->shadow_cfg.bias;
    cb.shadow_strength = impl_->shadow_cfg.strength;
    cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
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
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());

    const UINT strides[2] = {sizeof(MeshVertex3D), sizeof(MeshInstance3D)};
    const UINT offsets[2] = {0u, 0u};
    ID3D11Buffer* vbs[2] = {impl_->mesh_vb.Get(), impl_->mesh_inst_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[4] = {
        resolve_srv(material.albedo_tex_id),
        resolve_srv(material.normal_tex_id),
        resolve_srv(material.orm_tex_id),
        impl_->shadow_srv.Get(),
    };
    ID3D11SamplerState* samps[2] = {
        impl_->sampler_linear_clamp.Get(),
        impl_->sampler_shadow_pcf.Get(),
    };

    impl_->context->IASetInputLayout(impl_->mesh_inst_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 2u, vbs, strides, offsets);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->mesh_inst_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->PSSetShaderResources(0u, 4u, srvs);
    impl_->context->PSSetSamplers(0u, 2u, samps);
    impl_->context->DrawIndexedInstanced(index_count, instance_count, 0u, 0, 0u);

    impl_->stats.triangles_3d += (index_count / 3u) * instance_count;
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_3d_billboards(const Camera3D& cam,
                                      const Billboard3D* billboards,
                                      u32 count) {
    if (!is_initialized() || billboards == nullptr || count == 0u) {
        return;
    }

    std::vector<GpuBillboard3D> gpu_bbs(count);
    for (u32 i = 0u; i < count; ++i) {
        gpu_bbs[i] = GpuBillboard3D{
            billboards[i].pos.x, billboards[i].pos.y, billboards[i].pos.z, billboards[i].size,
            billboards[i].r, billboards[i].g, billboards[i].b, billboards[i].a,
            billboards[i].emissive,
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

    const f32 aspect = static_cast<f32>(impl_->width) / static_cast<f32>(std::max(impl_->height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 fwd = vec3_normalize(vec3_sub(cam.target, cam.pos));
    const Vec3 right = vec3_normalize(vec3_cross(cam.up, fwd));
    const Vec3 up = vec3_cross(fwd, right);

    BillboardCB bcb{};
    bcb.view_proj = Mat4::multiply(view, proj);
    bcb.cam_right_x = right.x; bcb.cam_right_y = right.y; bcb.cam_right_z = right.z;
    bcb.cam_up_x = up.x; bcb.cam_up_y = up.y; bcb.cam_up_z = up.z;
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
    impl_->context->VSSetShader(impl_->bb_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->bb_ps.Get(), nullptr, 0u);

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 run_start = 0u;
    while (run_start < count) {
        const u32 tex_id = billboards[run_start].texture_id;
        const BlendMode mode = billboards[run_start].blend;
        u32 run_end = run_start + 1u;
        while (run_end < count && billboards[run_end].texture_id == tex_id && billboards[run_end].blend == mode) {
            ++run_end;
        }
        ID3D11BlendState* bs = (mode == BlendMode::Additive) ? impl_->additive_blend_state.Get() : impl_->alpha_blend_state.Get();
        impl_->context->OMSetBlendState(bs, blend_factor, 0xFFFFFFFFu);
        impl_->bind_quad_texture(tex_id);
        impl_->context->DrawInstanced(4u, run_end - run_start, 0u, run_start);
        run_start = run_end;
    }
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->stats.quads_drawn += count;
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

    const usize vb_bytes = sizeof(verts);
    if (!ensure_dynamic_buffer(impl_->device.Get(),
                               impl_->debug3d_vb,
                               impl_->debug3d_vb_cap,
                               vb_bytes,
                               D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->debug3d_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->debug3d_vb.Get(), 0u);

    const f32 aspect = static_cast<f32>(impl_->width) / static_cast<f32>(std::max(impl_->height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);

    MeshCB cb{};
    cb.model = Mat4::identity();
    cb.view_proj = Mat4::multiply(view, proj);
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
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    const UINT stride = sizeof(DebugVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->debug3d_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};

    impl_->context->IASetInputLayout(impl_->debug3d_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->debug3d_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->debug_ps.Get(), nullptr, 0u);
    impl_->context->Draw(24u, 0u);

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

    // Pass 5: Crisp HUD UI rects + bitmap text overlay after tonemapping & bloom
    impl_->draw_pending_ui_rects();
    impl_->draw_pending_hud_text();
    impl_->unbind_ps_srvs();

    if (impl_->gpu_timer_active && impl_->query_disjoint && impl_->query_ts_begin && impl_->query_ts_end) {
        ctx->End(impl_->query_ts_end.Get());
        ctx->End(impl_->query_disjoint.Get());
        impl_->gpu_timer_active = false;

        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint_data{};
        UINT64 ts_begin = 0u;
        UINT64 ts_end = 0u;
        if (ctx->GetData(impl_->query_disjoint.Get(), &disjoint_data, sizeof(disjoint_data), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
            !disjoint_data.Disjoint &&
            disjoint_data.Frequency > 0u &&
            ctx->GetData(impl_->query_ts_begin.Get(), &ts_begin, sizeof(ts_begin), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
            ctx->GetData(impl_->query_ts_end.Get(), &ts_end, sizeof(ts_end), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
            ts_end >= ts_begin) {
            const f64 delta_ms = (static_cast<f64>(ts_end - ts_begin) * 1000.0) / static_cast<f64>(disjoint_data.Frequency);
            impl_->stats.gpu_frame_ms = static_cast<f32>(delta_ms);
        }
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

void Dx11Renderer::destroy_texture(u32 /*texture_id*/) {}

void Dx11Renderer::begin_frame(f32 /*clear_r*/, f32 /*clear_g*/, f32 /*clear_b*/) {}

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
void Dx11Renderer::end_shadow_pass() {}
void Dx11Renderer::draw_3d_mesh_pbr(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_3d_mesh_instanced(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const MeshInstance3D* /*instances*/, u32 /*instance_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/) {}
void Dx11Renderer::draw_3d_billboards(const Camera3D& /*cam*/, const Billboard3D* /*billboards*/, u32 /*count*/) {}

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

// ============================================================================
// KeyframeStrip (cross-platform)
// ============================================================================

void KeyframeStrip::init(u32 frame_w, u32 frame_h, u32 max_frames) {
    frame_w_ = 0u;
    frame_h_ = 0u;
    max_frames_ = 0u;
    frame_count_ = 0u;
    pixels_.clear();

    if (frame_w == 0u || frame_w > kMaxStripFrameDim ||
        frame_h == 0u || frame_h > kMaxStripFrameDim ||
        max_frames == 0u || max_frames > kMaxStripFrames) {
        return;
    }

    const u64 frame_pixels = static_cast<u64>(frame_w) * static_cast<u64>(frame_h);
    if (frame_pixels > ((std::numeric_limits<u64>::max)() / 3ULL)) {
        return;
    }
    const u64 frame_bytes = frame_pixels * 3ULL;
    if (frame_bytes > ((std::numeric_limits<u64>::max)() / static_cast<u64>(max_frames))) {
        return;
    }
    const u64 total_bytes = frame_bytes * static_cast<u64>(max_frames);
    if (total_bytes > static_cast<u64>((std::numeric_limits<usize>::max)())) {
        return;
    }

    const u64 divider_total = (max_frames > 1u)
                                  ? static_cast<u64>(max_frames - 1u) * static_cast<u64>(kStripDividerPx)
                                  : 0ULL;
    const u64 strip_w = static_cast<u64>(max_frames) * static_cast<u64>(frame_w) + divider_total;
    if (strip_w == 0ULL || strip_w > kMaxStripWidth) {
        return;
    }

    frame_w_ = frame_w;
    frame_h_ = frame_h;
    max_frames_ = max_frames;
    pixels_.reserve(static_cast<usize>(total_bytes));
}

void KeyframeStrip::push_frame(const u8* rgb24) {
    if (rgb24 == nullptr ||
        frame_w_ == 0u || frame_w_ > kMaxStripFrameDim ||
        frame_h_ == 0u || frame_h_ > kMaxStripFrameDim ||
        max_frames_ == 0u || max_frames_ > kMaxStripFrames ||
        frame_count_ >= max_frames_) {
        return;
    }

    const u64 frame_bytes_64 = static_cast<u64>(frame_w_) * static_cast<u64>(frame_h_) * 3ULL;
    if (frame_bytes_64 == 0ULL || frame_bytes_64 > static_cast<u64>((std::numeric_limits<usize>::max)())) {
        return;
    }
    const usize frame_bytes = static_cast<usize>(frame_bytes_64);
    const usize old_size = pixels_.size();
    if (old_size > (std::numeric_limits<usize>::max)() - frame_bytes) {
        return;
    }

    pixels_.resize(old_size + frame_bytes);
    std::memcpy(pixels_.data() + old_size, rgb24, frame_bytes);
    ++frame_count_;
}

void KeyframeStrip::clear() noexcept {
    frame_count_ = 0u;
    pixels_.clear();
}

bool KeyframeStrip::save_png(const std::string& path_utf8) const {
    if (frame_count_ == 0u || frame_count_ > kMaxStripFrames ||
        frame_w_ == 0u || frame_w_ > kMaxStripFrameDim ||
        frame_h_ == 0u || frame_h_ > kMaxStripFrameDim) {
        return false;
    }

    const u64 divider_total = (frame_count_ > 1u)
                                  ? static_cast<u64>(frame_count_ - 1u) * static_cast<u64>(kStripDividerPx)
                                  : 0ULL;
    const u64 strip_w_64 = static_cast<u64>(frame_count_) * static_cast<u64>(frame_w_) + divider_total;
    if (strip_w_64 == 0ULL || strip_w_64 > kMaxStripWidth) {
        return false;
    }

    const u64 row_bytes_64 = strip_w_64 * 3ULL;
    const u64 stitched_bytes_64 = row_bytes_64 * static_cast<u64>(frame_h_);
    const u64 frame_row_bytes_64 = static_cast<u64>(frame_w_) * 3ULL;
    const u64 frame_bytes_64 = frame_row_bytes_64 * static_cast<u64>(frame_h_);
    const u64 expected_pixels_64 = frame_bytes_64 * static_cast<u64>(frame_count_);
    if (stitched_bytes_64 > static_cast<u64>((std::numeric_limits<usize>::max)()) ||
        expected_pixels_64 > static_cast<u64>(pixels_.size())) {
        return false;
    }

    const u32 strip_w = static_cast<u32>(strip_w_64);
    const u32 strip_h = frame_h_;
    const usize row_bytes = static_cast<usize>(row_bytes_64);
    const usize frame_row_bytes = static_cast<usize>(frame_row_bytes_64);
    const usize frame_bytes = static_cast<usize>(frame_bytes_64);

    std::vector<u8> stitched(static_cast<usize>(stitched_bytes_64), 0u);
    for (usize i = 0; i + 2u < stitched.size(); i += 3u) {
        stitched[i + 0u] = 16u;
        stitched[i + 1u] = 18u;
        stitched[i + 2u] = 24u;
    }

    for (u32 f = 0; f < frame_count_; ++f) {
        const usize dst_x = static_cast<usize>(f) * (static_cast<usize>(frame_w_) + static_cast<usize>(kStripDividerPx));
        const u8* src_frame = pixels_.data() + static_cast<usize>(f) * frame_bytes;
        for (u32 y = 0; y < frame_h_; ++y) {
            const u8* src_row = src_frame + static_cast<usize>(y) * frame_row_bytes;
            u8* dst_row = stitched.data() + static_cast<usize>(y) * row_bytes + dst_x * 3u;
            std::memcpy(dst_row, src_row, frame_row_bytes);
        }
    }

    return geai::observer::write_png(path_utf8.c_str(), stitched.data(), strip_w, strip_h);
}

}  // namespace geai::gpu
