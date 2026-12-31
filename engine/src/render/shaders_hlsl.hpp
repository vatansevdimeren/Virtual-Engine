#pragma once

// Built-in HLSL shaders for DirectX 11 2D/3D/Post-Process/HUD passes.
// Extracted from dx11_renderer.cpp (pure SRP refactor, zero behavior change).

namespace geai::gpu::shaders {

inline constexpr const char* kQuad2DVS = R"HLSL(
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

inline constexpr const char* kQuad2DPS = R"HLSL(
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

float3 srgb_to_linear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, 1e-6f), float3(2.4f, 2.4f, 2.4f));
    return lerp(lo, hi, step(0.04045f, c));
}

float4 main(PSIn input) : SV_TARGET {
    float4 tex_sample = g_tex.Sample(g_samp, input.uv);
    float4 base = float4(srgb_to_linear(tex_sample.rgb), tex_sample.a) * input.color;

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

inline constexpr const char* kDebug2DVS = R"HLSL(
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

inline constexpr const char* kDebug2DPS = R"HLSL(
struct PSIn {
    float4 sv_pos : SV_POSITION;
    float3 color  : COLOR0;
};

float4 main(PSIn input) : SV_TARGET {
    return float4(max(input.color, 0.0f), 1.0f);
}
)HLSL";

inline constexpr const char* kDebug3DVS = R"HLSL(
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

inline constexpr const char* kMesh3DVS = R"HLSL(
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
    float4 pbr_extra2;       // x = has_emissive_map, yzw = pad
    float4 uv_xform;         // xy = uv_scale, zw = uv_offset
    float4 shading_params;   // x = shading_mode (0=Pbr, 1=Toon, 2=Unlit, 3=Foliage, 4=TerrainSplat), y = outline_width, zw = pad
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[64];
};

cbuffer V105Extra3DVS : register(b4) {
    float4 toon_outline_color;     // rgb = custom toon ink color, w = pad
    row_major float4x4 spot_shadow_vp;
    float4 spot_shadow_params;     // x = enabled (0/1), y = inv_res, z = bias, w = pad
    float4 env_anim_params;        // x = env_time_sec, y = wind_strength, z = wind_dir_x, w = wind_dir_z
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

float3x3 adjugate_transpose_3x3(float3x3 m) {
    float3 c0 = cross(m[1], m[2]);
    float3 c1 = cross(m[2], m[0]);
    float3 c2 = cross(m[0], m[1]);
    return float3x3(c0, c1, c2);
}

PSIn main(VSIn input) {
    PSIn o;
    float4 world = mul(float4(input.pos, 1.0f), model);
    float3 wn = mul(input.normal, adjugate_transpose_3x3((float3x3)model));
    float wn_len = length(wn);
    o.normal = (wn_len > 1e-5f) ? (wn / wn_len) : float3(0.0f, 1.0f, 0.0f);
    if (shading_params.z > 0.0f) {
        world.xyz += o.normal * shading_params.z;
    } else if (shading_params.x > 2.5f && shading_params.x < 3.5f) {
        // Multi-frequency foliage/grass wind sway anchored at local y <= 0.
        float height_w = saturate(input.pos.y);
        float sway_w = height_w * height_w;
        float t = env_anim_params.x;
        float strength = max(env_anim_params.y, 0.0f);
        float2 wdir = env_anim_params.zw;
        float wlen = length(wdir);
        wdir = (wlen > 1e-4f) ? (wdir / wlen) : float2(1.0f, 0.0f);
        float2 wperp = float2(-wdir.y, wdir.x);
        float phase = world.x * 0.73f + world.z * 0.61f;
        float gust = sin(t * 2.1f + phase) * 0.65f +
                     sin(t * 4.3f + phase * 1.7f) * 0.35f;
        float flutter = cos(t * 3.4f + phase * 2.3f + input.pos.y * 1.9f) * 0.22f;
        world.xz += (wdir * gust + wperp * flutter) * (strength * sway_w);
    }
    o.sv_pos = mul(world, view_proj);
    o.world_pos = world.xyz;
    o.color = input.color;
    o.uv = input.uv;
    o.shadow_pos = mul(world, light_view_proj);
    return o;
}
)HLSL";

inline constexpr const char* kMesh3DInstancedVS = R"HLSL(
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
    float4 pbr_extra2;
    float4 uv_xform;
    float4 shading_params;
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[64];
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

float3x3 adjugate_transpose_3x3(float3x3 m) {
    float3 c0 = cross(m[1], m[2]);
    float3 c1 = cross(m[2], m[0]);
    float3 c2 = cross(m[0], m[1]);
    return float3x3(c0, c1, c2);
}

PSIn main(VSIn input) {
    PSIn o;
    float4x4 inst_mat = float4x4(input.inst_m0, input.inst_m1, input.inst_m2, input.inst_m3);
    float4 world = mul(float4(input.pos, 1.0f), inst_mat);
    o.sv_pos = mul(world, view_proj);
    o.world_pos = world.xyz;
    float3 wn = mul(input.normal, adjugate_transpose_3x3((float3x3)inst_mat));
    float wn_len = length(wn);
    o.normal = (wn_len > 1e-5f) ? (wn / wn_len) : float3(0.0f, 1.0f, 0.0f);
    o.color = input.color * input.inst_color;
    o.uv = input.uv;
    o.shadow_pos = mul(world, light_view_proj);
    return o;
}
)HLSL";

inline constexpr const char* kShadowVS = R"HLSL(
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

inline constexpr const char* kShadowInstancedVS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 model;
    row_major float4x4 view_proj;
    row_major float4x4 light_view_proj;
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

float4 main(VSIn input) : SV_POSITION {
    float4x4 inst_mat = float4x4(input.inst_m0, input.inst_m1, input.inst_m2, input.inst_m3);
    float4 world = mul(float4(input.pos, 1.0f), inst_mat);
    return mul(world, light_view_proj);
}
)HLSL";

inline constexpr const char* kShadowSkinnedVS = R"HLSL(
cbuffer MeshCB : register(b0) {
    row_major float4x4 model;
    row_major float4x4 view_proj;
    row_major float4x4 light_view_proj;
};

cbuffer BonePaletteCB : register(b1) {
    row_major float4x4 bones[64];
};

struct VSIn {
    float3 pos       : POSITION;
    float3 normal    : NORMAL;
    float4 color     : COLOR0;
    float2 uv        : TEXCOORD0;
    uint4  bone_idx  : BLENDINDICES0;
    float4 bone_w    : BLENDWEIGHT0;
};

float4 main(VSIn input) : SV_POSITION {
    float4 bw = max(input.bone_w, 0.0f);
    float bw_sum = bw.x + bw.y + bw.z + bw.w;
    uint4 bi = uint4(0u, 0u, 0u, 0u);
    if (bw_sum > 1e-5f) {
        bi = min(input.bone_idx, uint4(63u, 63u, 63u, 63u));
        bw /= bw_sum;
    } else {
        bw = float4(1.0f, 0.0f, 0.0f, 0.0f);
    }
    float4x4 skin = bones[bi.x] * bw.x +
                    bones[bi.y] * bw.y +
                    bones[bi.z] * bw.z +
                    bones[bi.w] * bw.w;
    float4 skinned_pos = mul(float4(input.pos, 1.0f), skin);
    float4 world = mul(skinned_pos, model);
    return mul(world, light_view_proj);
}
)HLSL";

inline constexpr const char* kMesh3DSkinnedVS = R"HLSL(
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
    float4 pbr_extra2;
    float4 uv_xform;
    float4 shading_params;
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[64];
};

cbuffer BonePaletteCB : register(b1) {
    row_major float4x4 bones[64];
};

struct VSIn {
    float3 pos       : POSITION;
    float3 normal    : NORMAL;
    float4 color     : COLOR0;
    float2 uv        : TEXCOORD0;
    uint4  bone_idx  : BLENDINDICES0;
    float4 bone_w    : BLENDWEIGHT0;
};

struct PSIn {
    float4 sv_pos     : SV_POSITION;
    float3 world_pos  : TEXCOORD0;
    float3 normal     : NORMAL;
    float4 color      : COLOR0;
    float2 uv         : TEXCOORD1;
    float4 shadow_pos : TEXCOORD2;
};

float3x3 adjugate_transpose_3x3(float3x3 m) {
    float3 c0 = cross(m[1], m[2]);
    float3 c1 = cross(m[2], m[0]);
    float3 c2 = cross(m[0], m[1]);
    return float3x3(c0, c1, c2);
}

PSIn main(VSIn input) {
    float4 bw = max(input.bone_w, 0.0f);
    float bw_sum = bw.x + bw.y + bw.z + bw.w;
    uint4 bi = uint4(0u, 0u, 0u, 0u);
    if (bw_sum > 1e-5f) {
        bi = min(input.bone_idx, uint4(63u, 63u, 63u, 63u));
        bw /= bw_sum;
    } else {
        bw = float4(1.0f, 0.0f, 0.0f, 0.0f);
    }
    float4x4 skin = bones[bi.x] * bw.x +
                    bones[bi.y] * bw.y +
                    bones[bi.z] * bw.z +
                    bones[bi.w] * bw.w;
    float4 skinned_pos = mul(float4(input.pos, 1.0f), skin);
    float3 skinned_n   = mul(input.normal, adjugate_transpose_3x3((float3x3)skin));
    float sn_len = length(skinned_n);
    skinned_n = (sn_len > 1e-8f) ? (skinned_n / sn_len) : float3(0.0f, 1.0f, 0.0f);

    PSIn o;
    float4 world = mul(skinned_pos, model);
    float3 wn = mul(skinned_n, adjugate_transpose_3x3((float3x3)model));
    float wn_len = length(wn);
    o.normal = (wn_len > 1e-8f) ? (wn / wn_len) : float3(0.0f, 1.0f, 0.0f);
    if (shading_params.z > 0.0f) {
        world.xyz += o.normal * shading_params.z;
    }
    o.sv_pos = mul(world, view_proj);
    o.world_pos = world.xyz;
    o.color = input.color;
    o.uv = input.uv;
    o.shadow_pos = mul(world, light_view_proj);
    return o;
}
)HLSL";

inline constexpr const char* kMesh3DPS = R"HLSL(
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
    float4 pbr_extra2;       // x = has_emissive_map, y = alpha_cutoff (<0 disabled), z = debug_view_mode, w = alpha_mode
    float4 uv_xform;         // xy = uv_scale, zw = uv_offset
    float4 shading_params;   // x = shading_mode (0=Pbr, 1=Toon, 2=Unlit), y = outline_width, z = outline_extrude, w = pad
    struct {
        float4 pos_radius;
        float4 color_int;
    } point_lights[64];
    float4 dir_light_color;  // rgb = directional light color * intensity, w = pad
    float4 sky_zenith_col;   // rgb = sky zenith IBL color, w = pad
    float4 sky_horizon_col;  // rgb = sky horizon IBL color, w = pad
    float4 sky_ground_col;   // rgb = sky ground IBL color, w = pad
    row_major float4x4 shadow_vp_c1;
    row_major float4x4 shadow_vp_c2;
    float4 cascade_meta;     // x = active_cascades (1 or 3), y = inv_atlas_w, z = half_c0, w = half_c1
};

cbuffer SpotLightsCB : register(b3) {
    float4 spot_meta; // x = spot_count, yzw = pad
    struct {
        float4 pos_range;     // xyz = pos, w = range
        float4 dir_inner;     // xyz = normalized dir (light -> scene), w = inner_cos
        float4 color_outer;   // rgb = color, w = outer_cos
        float4 intensity_pad; // x = intensity, yzw = pad
    } spot_lights[16];
};

cbuffer V105Extra3DCB : register(b4) {
    float4 toon_outline_color;     // rgb = custom toon ink color, w = pad
    row_major float4x4 spot_shadow_vp;
    float4 spot_shadow_params;     // x = enabled (0/1), y = inv_res, z = bias, w = pad
    float4 env_anim_params;        // x = env_time_sec, y = wind_strength, z = wind_dir_x, w = wind_dir_z
};

Texture2D g_mesh_tex        : register(t0);
Texture2D g_normal_tex      : register(t1);
Texture2D g_orm_tex         : register(t2);
Texture2D g_shadow_tex      : register(t3);
Texture2D g_emissive_tex    : register(t4);
Texture2D g_spot_shadow_tex : register(t5);
SamplerState g_mesh_samp    : register(s0);
SamplerComparisonState g_shadow_samp : register(s1);
SamplerState g_pbr_samp     : register(s2);

struct PSIn {
    float4 sv_pos     : SV_POSITION;
    float3 world_pos  : TEXCOORD0;
    float3 normal     : NORMAL;
    float4 color      : COLOR0;
    float2 uv         : TEXCOORD1;
    float4 shadow_pos : TEXCOORD2;
};

float3 safe_normalize(float3 v, float3 fallback) {
    float len = length(v);
    return (len > 1e-5f) ? (v / len) : fallback;
}

float3 sample_sky_ibl(float3 dir) {
    float3 lower = lerp(sky_ground_col.rgb, sky_horizon_col.rgb, saturate(dir.y + 1.0f));
    float3 upper = lerp(sky_horizon_col.rgb, sky_zenith_col.rgb, saturate(dir.y));
    return (dir.y >= 0.0f) ? upper : lower;
}

float3 srgb_to_linear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, 1e-6f), float3(2.4f, 2.4f, 2.4f));
    return lerp(lo, hi, step(0.04045f, c));
}

float3 perturb_normal(float3 n, float3 world_pos, float2 uv, float normal_scale) {
    float3 map_n = g_normal_tex.Sample(g_pbr_samp, uv).xyz * 2.0f - 1.0f;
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
    return safe_normalize(mul(map_n, tbn), n);
}

float sample_shadow_pcf(float4 shadow_pos_c0, float3 world_pos, float bias, float strength, float inv_res) {
    float inv_atlas_w = max(cascade_meta.y, 1e-5f);
    bool use_csm = (cascade_meta.x > 1.5f);

    float3 chosen_proj = float3(0.0f, 0.0f, 0.0f);
    float tile_u_min = 0.0f;
    float tile_u_max = 1.0f;
    float bias_scale = 1.0f;
    bool found = false;

    if (!use_csm) {
        chosen_proj = shadow_pos_c0.xyz / max(shadow_pos_c0.w, 0.0001f);
        found = (abs(chosen_proj.x) <= 1.0f && abs(chosen_proj.y) <= 1.0f &&
                 chosen_proj.z >= 0.0f && chosen_proj.z <= 1.0f);
    } else {
        float4 sp1 = mul(float4(world_pos, 1.0f), shadow_vp_c1);
        float4 sp2 = mul(float4(world_pos, 1.0f), shadow_vp_c2);
        float3 p0 = shadow_pos_c0.xyz / max(shadow_pos_c0.w, 0.0001f);
        float3 p1 = sp1.xyz / max(sp1.w, 0.0001f);
        float3 p2 = sp2.xyz / max(sp2.w, 0.0001f);

        if (abs(p0.x) < 0.96f && abs(p0.y) < 0.96f && p0.z > 0.01f && p0.z < 0.99f) {
            chosen_proj = p0;
            tile_u_min = 0.0f;
            tile_u_max = 1.0f / 3.0f;
            bias_scale = 1.0f;
            found = true;
        } else if (abs(p1.x) < 0.96f && abs(p1.y) < 0.96f && p1.z > 0.01f && p1.z < 0.99f) {
            chosen_proj = p1;
            tile_u_min = 1.0f / 3.0f;
            tile_u_max = 2.0f / 3.0f;
            bias_scale = 1.6f;
            found = true;
        } else if (abs(p2.x) < 0.96f && abs(p2.y) < 0.96f && p2.z > 0.01f && p2.z < 0.99f) {
            chosen_proj = p2;
            tile_u_min = 2.0f / 3.0f;
            tile_u_max = 1.0f;
            bias_scale = 2.5f;
            found = true;
        }
    }

    if (!found) {
        return 1.0f;
    }

    float2 local_uv = float2(chosen_proj.x * 0.5f + 0.5f, -chosen_proj.y * 0.5f + 0.5f);
    float2 uv = float2(lerp(tile_u_min, tile_u_max, local_uv.x), local_uv.y);
    float clamp_u_min = tile_u_min + inv_atlas_w * 0.5f;
    float clamp_u_max = tile_u_max - inv_atlas_w * 0.5f;
    float clamp_v_min = inv_res * 0.5f;
    float clamp_v_max = 1.0f - inv_res * 0.5f;

    // Rotated 9-tap Gaussian-weighted PCF kernel (~26.57 deg) clamped strictly inside the cascade tile.
    static const float2 kRotOffsets[9] = {
        float2(-0.447214f, -1.341641f), float2( 0.447214f, -0.894427f), float2( 1.341641f, -0.447214f),
        float2(-0.894427f, -0.447214f), float2( 0.0f,       0.0f     ), float2( 0.894427f,  0.447214f),
        float2(-1.341641f,  0.447214f), float2(-0.447214f,  0.894427f), float2( 0.447214f,  1.341641f)
    };
    static const float kWeights[9] = {
        1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f,
        2.0f / 16.0f, 4.0f / 16.0f, 2.0f / 16.0f,
        1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f
    };
    float depth = chosen_proj.z - (bias * bias_scale);
    float2 spread_uv = float2(inv_atlas_w * 1.35f, inv_res * 1.35f);
    float vis = 0.0f;
    [unroll]
    for (int i = 0; i < 9; ++i) {
        float2 tap = uv + kRotOffsets[i] * spread_uv;
        tap.x = clamp(tap.x, clamp_u_min, clamp_u_max);
        tap.y = clamp(tap.y, clamp_v_min, clamp_v_max);
        vis += g_shadow_tex.SampleCmpLevelZero(g_shadow_samp, tap, depth) * kWeights[i];
    }
    float edge_dist = min(min(local_uv.x, 1.0f - local_uv.x), min(local_uv.y, 1.0f - local_uv.y));
    float edge_fade = smoothstep(0.0f, 0.04f, edge_dist);
    vis = lerp(1.0f, vis, edge_fade);
    return lerp(1.0f - strength, 1.0f, vis);
}

float sample_spot_shadow_pcf(float3 world_pos, float ndl) {
    if (spot_shadow_params.x < 0.5f) {
        return 1.0f;
    }
    float4 sp = mul(float4(world_pos, 1.0f), spot_shadow_vp);
    if (sp.w <= 0.0001f) {
        return 1.0f;
    }
    float3 proj = sp.xyz / sp.w;
    float2 uv = float2(proj.x * 0.5f + 0.5f, -proj.y * 0.5f + 0.5f);
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f ||
        proj.z < 0.0f || proj.z > 1.0f) {
        return 1.0f;
    }
    float inv_res = max(spot_shadow_params.y, 1e-5f);
    float slope_tan = clamp(sqrt(max(1.0f - ndl * ndl, 0.0f)) / max(ndl, 0.18f), 0.0f, 3.5f);
    float depth = proj.z - spot_shadow_params.z * (1.0f + slope_tan * 0.85f);
    float vis = 0.0f;
    [unroll]
    for (int y = -1; y <= 1; ++y) {
        [unroll]
        for (int x = -1; x <= 1; ++x) {
            float2 tap = clamp(uv + float2((float)x, (float)y) * inv_res, inv_res * 0.5f, 1.0f - inv_res * 0.5f);
            vis += g_spot_shadow_tex.SampleCmpLevelZero(g_shadow_samp, tap, depth);
        }
    }
    return vis * (1.0f / 9.0f);
}

float3 ggx_spec(float3 n, float3 v, float3 l, float roughness, float3 f0) {
    float3 hv = l + v;
    float hv_len = length(hv);
    float3 h = (hv_len > 1e-5f) ? (hv / hv_len) : n;
    float ndh = max(dot(n, h), 0.0f);
    float ndv = max(dot(n, v), 0.001f);
    float ndl = max(dot(n, l), 0.001f);
    float vdh = saturate(dot(v, h));

    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (ndh * ndh * (a2 - 1.0f) + 1.0f);
    float d = a2 / max(3.14159265f * denom * denom, 0.0001f);

    float k = (roughness + 1.0f);
    k = (k * k) * 0.125f;
    float gv = ndv / (ndv * (1.0f - k) + k);
    float gl = ndl / (ndl * (1.0f - k) + k);
    float g = gv * gl;

    float omv = 1.0f - vdh;
    float omv2 = omv * omv;
    float fres = omv2 * omv2 * omv;
    float3 f = f0 + (1.0f - f0) * fres;
    return (d * g * f) / max(4.0f * ndv * ndl, 0.001f);
}

float terrain_hash21(float2 p) {
    p = frac(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return frac(p.x * p.y);
}

float terrain_value_noise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = terrain_hash21(i);
    float b = terrain_hash21(i + float2(1.0f, 0.0f));
    float c = terrain_hash21(i + float2(0.0f, 1.0f));
    float d = terrain_hash21(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float terrain_strata_noise(float2 p) {
    float n1 = terrain_value_noise(p * 0.45f);
    float n2 = terrain_value_noise(p * 1.15f + float2(3.7f, 1.9f));
    float bands = 0.5f + 0.5f * sin(p.y * 2.4f + n1 * 4.5f);
    return saturate(n1 * 0.42f + n2 * 0.28f + bands * 0.30f);
}

float4 main(PSIn input) : SV_TARGET {
    float2 uv = input.uv * uv_xform.xy + uv_xform.zw;
    float4 tex_sample = g_mesh_tex.Sample(g_mesh_samp, uv);
    float4 base = float4(srgb_to_linear(tex_sample.rgb), tex_sample.a) * input.color;
    if (pbr_extra2.y >= 0.0f && base.a < pbr_extra2.y) {
        discard;
    }

    float3 n = safe_normalize(input.normal, float3(0.0f, 1.0f, 0.0f));
    if (pbr_extra.z > 0.5f) {
        n = perturb_normal(n, input.world_pos, uv, pbr_extra.y);
    }

    if (pbr_extra2.z > 1.5f && pbr_extra2.z < 2.5f) {
        return float4(n * 0.5f + 0.5f, 1.0f);
    }
    if (pbr_extra2.z > 0.5f && pbr_extra2.z < 1.5f) {
        float d = saturate(length(input.world_pos - point_meta.yzw) / 60.0f);
        return float4(d, d, d, 1.0f);
    }

    float em_factor = max(pbr_extra.x, 0.0f) * 2.2f;
    float3 emissive_rgb = (pbr_extra2.x > 0.5f)
        ? (srgb_to_linear(g_emissive_tex.Sample(g_pbr_samp, uv).rgb) * em_factor)
        : (base.rgb * em_factor);

    float3 lit = float3(0.0f, 0.0f, 0.0f);
)HLSL" R"HLSL(
    if (shading_params.z > 0.0f) {
        // Inverted-hull back-face toon outline pass (custom ink silhouette, fog-aware).
        lit = toon_outline_color.rgb;
    } else if (shading_params.x > 1.5f && shading_params.x < 2.5f) {
        // Unlit shading mode: output linear albedo + emissive directly.
        lit = base.rgb + emissive_rgb;
    } else if (shading_params.x > 0.5f && shading_params.x < 1.5f) {
        // Toon / cel-shading mode: 3 crisp quantized bands + hemisphere ambient + ink silhouette rim.
        float roughness = clamp(fog_range_pbr.z, 0.08f, 0.98f);
        float tex_ao = 1.0f;
        if (pbr_extra.w > 0.5f) {
            float3 orm = g_orm_tex.Sample(g_pbr_samp, uv).rgb;
            tex_ao = orm.r;
            roughness = clamp(orm.g * roughness, 0.08f, 0.98f);
        }

        float3 l = safe_normalize(light_dir.xyz, float3(0.0f, 1.0f, 0.0f));
        float3 view_dir = safe_normalize(point_meta.yzw - input.world_pos, float3(0.0f, 0.0f, -1.0f));
        float ndl = max(dot(n, l), 0.0f);
        float ndv = saturate(dot(n, view_dir));
        float ambient = max(light_dir.w, 0.0f);

        float shadow = 1.0f;
        if (shadow_params.x > 0.5f) {
            float slope_tan = clamp(sqrt(max(1.0f - ndl * ndl, 0.0f)) / max(ndl, 0.18f), 0.0f, 3.5f);
            float base_bias = max(shadow_params.y, shadow_params.w * 0.35f);
            float slope_bias = base_bias * (1.0f + slope_tan * 1.25f);
            shadow = sample_shadow_pcf(input.shadow_pos, input.world_pos, slope_bias, shadow_params.z, shadow_params.w);
        }

        float3 ibl_amb = sample_sky_ibl(n) * (ambient * 2.0f);
        float key_lit = ndl * shadow;
        float toon_band = (key_lit > 0.55f) ? 1.0f : ((key_lit > 0.18f) ? 0.62f : 0.22f);
        float3 toon_accum = ibl_amb * tex_ao +
                            dir_light_color.rgb * (toon_band * 0.90f);

        uint count = (uint)point_meta.x;
        for (uint i = 0u; i < 64u; ++i) {
            if (i >= count) {
                break;
            }
            float3 to_light = point_lights[i].pos_radius.xyz - input.world_pos;
            float radius = max(point_lights[i].pos_radius.w, 0.0001f);
            float dist_sq = dot(to_light, to_light);
            if (dist_sq >= radius * radius) {
                continue;
            }
            float dist = sqrt(dist_sq);
            float att = 1.0f - smoothstep(0.0f, radius, dist);
            att = att * att;
            float3 pl_dir = (dist > 0.0001f) ? (to_light / dist) : float3(0.0f, 1.0f, 0.0f);
            float pl_ndl = max(dot(n, pl_dir), 0.0f);
            float pl_band = (pl_ndl > 0.55f) ? 1.0f : ((pl_ndl > 0.18f) ? 0.62f : 0.22f);
            toon_accum += point_lights[i].color_int.rgb * (point_lights[i].color_int.w * att * pl_band);
        }

        uint spot_count = (uint)spot_meta.x;
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= spot_count) {
                break;
            }
            float3 to_spot = spot_lights[s].pos_range.xyz - input.world_pos;
            float range = max(spot_lights[s].pos_range.w, 0.0001f);
            float dist_sq = dot(to_spot, to_spot);
            if (dist_sq >= range * range) {
                continue;
            }
            float dist = sqrt(dist_sq);
            float att = 1.0f - smoothstep(0.0f, range, dist);
            att = att * att;
            float3 sl_dir = (dist > 0.0001f) ? (to_spot / dist) : float3(0.0f, 1.0f, 0.0f);
            float3 cone_dir = safe_normalize(spot_lights[s].dir_inner.xyz, float3(0.0f, -1.0f, 0.0f));
            float theta = dot(-sl_dir, cone_dir);
            float outer_cos = spot_lights[s].color_outer.w;
            float inner_cos = max(spot_lights[s].dir_inner.w, outer_cos + 0.0001f);
            float cone = smoothstep(outer_cos, inner_cos, theta);
            if (cone <= 0.0001f) {
                continue;
            }
            float sl_ndl = max(dot(n, sl_dir), 0.0f);
            float sl_shadow = (s == 0u && spot_shadow_params.x > 0.5f)
                ? sample_spot_shadow_pcf(input.world_pos, sl_ndl)
                : 1.0f;
            float sl_band = (sl_ndl * sl_shadow > 0.55f) ? 1.0f : ((sl_ndl * sl_shadow > 0.18f) ? 0.62f : 0.22f);
            float contrib = spot_lights[s].intensity_pad.x * att * cone * sl_shadow;
            toon_accum += spot_lights[s].color_outer.rgb * (contrib * sl_band);
        }

        float3 h_vec = safe_normalize(l + view_dir, n);
        float toon_spec = saturate(1.0f - roughness) *
                          smoothstep(0.92f, 0.95f, max(dot(n, h_vec), 0.0f)) *
                          shadow * 0.35f;
        float rim_scale = (shading_params.y > 0.0f) ? shading_params.y : 0.65f;
        float rim = (1.0f - smoothstep(0.18f, 0.34f, ndv)) * saturate(rim_scale);
        float3 ink_color = toon_outline_color.rgb;
        lit = lerp(base.rgb * toon_accum + float3(toon_spec, toon_spec, toon_spec) + emissive_rgb, ink_color, rim);
)HLSL" R"HLSL(
    } else {
        float3 albedo_col = base.rgb;
        float roughness = clamp(fog_range_pbr.z, 0.08f, 0.98f);
        float metallic  = clamp(fog_range_pbr.w, 0.0f, 1.0f);
        float tex_ao    = 1.0f;
        if (pbr_extra.w > 0.5f) {
            float3 orm = g_orm_tex.Sample(g_pbr_samp, uv).rgb;
            tex_ao    = orm.r;
            roughness = clamp(orm.g * roughness, 0.08f, 0.98f);
            metallic  = clamp(orm.b * metallic,  0.0f, 1.0f);
        }

        if (shading_params.x > 3.5f && shading_params.x < 4.5f) {
            // Height & slope triplanar procedural terrain splatting (grass/soil, stratified rock, snow cap).
            float slope = 1.0f - saturate(n.y);
            float height_y = input.world_pos.y;

            float3 tri_w = abs(n);
            tri_w = max(tri_w - 0.2f, 0.0f);
            tri_w /= max(tri_w.x + tri_w.y + tri_w.z, 1e-5f);

            float rock_xy = terrain_strata_noise(input.world_pos.xy);
            float rock_zy = terrain_strata_noise(input.world_pos.zy);
            float rock_xz = terrain_strata_noise(input.world_pos.xz);
            float rock_pattern = rock_xy * tri_w.z + rock_zy * tri_w.x + rock_xz * tri_w.y;

            float3 grass_col = albedo_col * float3(0.42f, 0.68f, 0.28f);
            float3 soil_col  = albedo_col * float3(0.40f, 0.30f, 0.20f);
            float grass_var  = terrain_value_noise(input.world_pos.xz * 0.28f);
            float3 flat_col  = lerp(soil_col, grass_col, smoothstep(0.25f, 0.72f, grass_var));

            float3 rock_dark  = float3(0.20f, 0.19f, 0.18f);
            float3 rock_light = float3(0.46f, 0.43f, 0.39f);
            float3 rock_col   = lerp(rock_dark, rock_light, rock_pattern);

            float rock_mask   = smoothstep(0.22f, 0.55f, slope);
            float3 splat_col  = lerp(flat_col, rock_col, rock_mask);
            float splat_rough = lerp(0.86f, 0.72f, rock_mask);

            float snow_alt    = smoothstep(8.0f, 18.0f, height_y);
            float snow_flat   = 1.0f - smoothstep(0.30f, 0.62f, slope);
            float snow_mask   = saturate(snow_alt * snow_flat);
            float3 snow_col   = float3(0.86f, 0.90f, 0.96f);
            splat_col         = lerp(splat_col, snow_col, snow_mask);
            splat_rough       = lerp(splat_rough, 0.25f, snow_mask);

            albedo_col = splat_col;
            roughness  = clamp(splat_rough, 0.08f, 0.98f);
            metallic   = 0.0f;
        }

        float3 l = safe_normalize(light_dir.xyz, float3(0.0f, 1.0f, 0.0f));
        float3 view_dir = safe_normalize(point_meta.yzw - input.world_pos, float3(0.0f, 0.0f, -1.0f));
        float ndl = max(dot(n, l), 0.0f);
        float ambient = max(light_dir.w, 0.0f);

        float shadow = 1.0f;
        if (shadow_params.x > 0.5f) {
            float slope_tan = clamp(sqrt(max(1.0f - ndl * ndl, 0.0f)) / max(ndl, 0.18f), 0.0f, 3.5f);
            float base_bias = max(shadow_params.y, shadow_params.w * 0.35f);
            float slope_bias = base_bias * (1.0f + slope_tan * 1.25f);
            shadow = sample_shadow_pcf(input.shadow_pos, input.world_pos, slope_bias, shadow_params.z, shadow_params.w);
        }

        // Hemisphere sky/horizon/ground ambient IBL modulated by material AO and energy conservation.
        float3 ibl_diffuse = sample_sky_ibl(n) * (ambient * 2.0f);
        float diffuse_scale = 1.0f - metallic;
        float3 light_accum = ibl_diffuse * (diffuse_scale * tex_ao) +
                             dir_light_color.rgb * (ndl * 0.92f * diffuse_scale * shadow);

        // Cook-Torrance GGX key specular + Fresnel sky/horizon/ground IBL reflection.
        float3 f0 = lerp(float3(0.04f, 0.04f, 0.04f), albedo_col, metallic);
        float3 spec_key = ggx_spec(n, view_dir, l, roughness, f0) *
                          dir_light_color.rgb * (ndl * (0.45f + metallic * 0.45f) * shadow);
        float ndv = saturate(dot(n, view_dir));
        float3 r_vec = reflect(-view_dir, n);
        float smoothness = 1.0f - roughness;
        float spec_gloss = smoothness * smoothness;
        float3 env_sharp = sample_sky_ibl(r_vec);
        float3 env_blur = sample_sky_ibl(n);
        float r_sun = pow(max(dot(r_vec, l), 1e-5f), lerp(64.0f, 4.0f, roughness)) * spec_gloss;
        float3 env_refl = lerp(env_blur, env_sharp, spec_gloss) +
                          dir_light_color.rgb * (r_sun * 0.35f * shadow);
        float omndv = max(1.0f - ndv, 0.0f);
        float omndv2 = omndv * omndv;
        float f_ibl_t = omndv2 * omndv2 * omndv;
        float3 f_ibl = f0 + (max(float3(smoothness, smoothness, smoothness), f0) - f0) * f_ibl_t;
        float3 spec_accum = spec_key + env_refl * f_ibl * spec_gloss * (0.55f + metallic * 0.85f) * tex_ao;

        uint count = (uint)point_meta.x;
        for (uint i = 0u; i < 64u; ++i) {
            if (i >= count) {
                break;
            }
            float3 to_light = point_lights[i].pos_radius.xyz - input.world_pos;
            float radius = max(point_lights[i].pos_radius.w, 0.0001f);
            float dist_sq = dot(to_light, to_light);
            if (dist_sq >= radius * radius) {
                continue;
            }
            float dist = sqrt(dist_sq);
            float att = 1.0f - smoothstep(0.0f, radius, dist);
            att = att * att;
            float3 pl_dir = (dist > 0.0001f) ? (to_light / dist) : float3(0.0f, 1.0f, 0.0f);
            float pl_ndl = max(dot(n, pl_dir), 0.0f);
            float3 pl_spec = ggx_spec(n, view_dir, pl_dir, roughness, f0) * (pl_ndl * 0.45f);
            light_accum += point_lights[i].color_int.rgb * (point_lights[i].color_int.w * att * (0.22f + 0.78f * pl_ndl) * diffuse_scale);
            spec_accum += point_lights[i].color_int.rgb * (point_lights[i].color_int.w * att) * pl_spec;
        }

        uint spot_count = (uint)spot_meta.x;
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= spot_count) {
                break;
            }
            float3 to_spot = spot_lights[s].pos_range.xyz - input.world_pos;
            float range = max(spot_lights[s].pos_range.w, 0.0001f);
            float dist_sq = dot(to_spot, to_spot);
            if (dist_sq >= range * range) {
                continue;
            }
            float dist = sqrt(dist_sq);
            float att = 1.0f - smoothstep(0.0f, range, dist);
            att = att * att;
            float3 sl_dir = (dist > 0.0001f) ? (to_spot / dist) : float3(0.0f, 1.0f, 0.0f);
            float3 cone_dir = safe_normalize(spot_lights[s].dir_inner.xyz, float3(0.0f, -1.0f, 0.0f));
            float theta = dot(-sl_dir, cone_dir);
            float outer_cos = spot_lights[s].color_outer.w;
            float inner_cos = max(spot_lights[s].dir_inner.w, outer_cos + 0.0001f);
            float cone = smoothstep(outer_cos, inner_cos, theta);
            if (cone <= 0.0001f) {
                continue;
            }
            float sl_ndl = max(dot(n, sl_dir), 0.0f);
            float sl_shadow = (s == 0u && spot_shadow_params.x > 0.5f)
                ? sample_spot_shadow_pcf(input.world_pos, sl_ndl)
                : 1.0f;
            float3 sl_spec = ggx_spec(n, view_dir, sl_dir, roughness, f0) * (sl_ndl * 0.55f);
            float contrib = spot_lights[s].intensity_pad.x * att * cone * sl_shadow;
            light_accum += spot_lights[s].color_outer.rgb * (contrib * (0.18f + 0.82f * sl_ndl) * diffuse_scale);
            spec_accum += spot_lights[s].color_outer.rgb * contrib * sl_spec;
        }

        lit = albedo_col * light_accum + spec_accum + emissive_rgb;
        if (shading_params.x > 2.5f && shading_params.x < 3.5f) {
            // Subtle warm sun-backlit subsurface translucency for foliage/grass.
            float sss = pow(saturate(dot(-view_dir, l)), 3.0f);
            lit += albedo_col * dir_light_color.rgb * (sss * 0.35f);
        }
    }

    if (fog_color_enable.w > 0.5f) {
        float3 to_frag = input.world_pos - point_meta.yzw;
        float cam_dist = length(to_frag);
        float fog_span = max(fog_range_pbr.y - fog_range_pbr.x, 0.001f);
        float fog_d = max(cam_dist - fog_range_pbr.x, 0.0f);
        float linear_fog = saturate(fog_d / fog_span);
        // Height-attenuated exponential haze starting at fog.start and reaching 1.0 at fog.end.
        float height_factor = saturate(exp(-max(input.world_pos.y, 0.0f) * 0.045f));
        float exp_haze = 1.0f - exp(-fog_d * (2.5f / fog_span));
        float fog_t = (cam_dist >= fog_range_pbr.y)
            ? 1.0f
            : saturate(lerp(linear_fog, max(linear_fog, exp_haze), height_factor));
        float3 view_ray = (cam_dist > 1e-5f) ? (to_frag / cam_dist) : float3(0.0f, 0.0f, 1.0f);
        float sky_blend = saturate(view_ray.y * 0.5f + 0.5f);
        float3 horizon_color = lerp(fog_color_enable.rgb,
                                    fog_color_enable.rgb * 1.15f + float3(0.01f, 0.02f, 0.03f),
                                    sky_blend);
        lit = lerp(lit, horizon_color, fog_t);
    }

    float out_alpha = (pbr_extra2.w < 0.5f) ? 1.0f : base.a;
    return float4(max(lit, 0.0f), out_alpha);
}
)HLSL";

inline constexpr const char* kSkyboxPS = R"HLSL(
cbuffer SkyCB : register(b0) {
    float4 cam_fwd_fov;    // xyz = forward, w = tan(fov/2)
    float4 cam_right_asp;  // xyz = right, w = aspect
    float4 cam_up_pad;     // xyz = up, w = has_env_tex
    float4 zenith_col;     // rgb
    float4 horizon_col;    // rgb
    float4 ground_col;     // rgb
    float4 sun_dir_int;    // xyz = dir toward sun, w = intensity
    float4 sun_col;        // rgb
};

Texture2D g_env_tex    : register(t0);
SamplerState g_env_samp : register(s0);

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
};

float3 safe_normalize(float3 v, float3 fallback) {
    float len = length(v);
    return (len > 1e-5f) ? (v / len) : fallback;
}

float3 srgb_to_linear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, 1e-6f), float3(2.4f, 2.4f, 2.4f));
    return lerp(lo, hi, step(0.04045f, c));
}

float4 main(PSIn input) : SV_TARGET {
    float2 ndc = float2(input.uv.x * 2.0f - 1.0f, 1.0f - input.uv.y * 2.0f);
    float3 ray = safe_normalize(cam_fwd_fov.xyz +
                                cam_right_asp.xyz * (ndc.x * cam_right_asp.w * cam_fwd_fov.w) +
                                cam_up_pad.xyz * (ndc.y * cam_fwd_fov.w),
                                float3(0.0f, 0.0f, 1.0f));

    if (cam_up_pad.w > 0.5f) {
        float horiz_len_sq = ray.x * ray.x + ray.z * ray.z;
        float env_u = (horiz_len_sq > 1e-8f)
            ? (atan2(ray.z, ray.x) / (2.0f * 3.14159265f) + 0.5f)
            : 0.5f;
        float env_v = clamp(0.5f - asin(clamp(ray.y, -1.0f, 1.0f)) / 3.14159265f, 0.001f, 0.999f);
        float3 env_col = srgb_to_linear(g_env_tex.SampleLevel(g_env_samp, float2(env_u, env_v), 0.0f).rgb);
        return float4(max(env_col, 0.0f), 1.0f);
    }

    float h = ray.y;
    float3 sky;
    if (h >= 0.0f) {
        float t = pow(max(saturate(h), 1e-5f), 0.52f);
        sky = lerp(horizon_col.rgb, zenith_col.rgb, t);
    } else {
        float t = pow(max(saturate(-h), 1e-5f), 0.45f);
        sky = lerp(horizon_col.rgb * 0.72f, ground_col.rgb, t);
    }

    float3 sdir = safe_normalize(sun_dir_int.xyz, float3(0.0f, 1.0f, 0.0f));
    float sdot = max(dot(ray, sdir), 0.0f);
    float sun_disc = smoothstep(0.9965f, 0.9992f, sdot);
    float sun_halo = pow(max(sdot, 1e-5f), 24.0f) * 0.42f + pow(max(sdot, 1e-5f), 5.0f) * 0.14f;
    sky += sun_col.rgb * (sun_disc * sun_dir_int.w + sun_halo * sun_dir_int.w * 0.45f);

    return float4(max(sky, 0.0f), 1.0f);
}
)HLSL";

inline constexpr const char* kBillboard3DVS = R"HLSL(
cbuffer BillboardCB : register(b0) {
    row_major float4x4 view_proj;
    float4 cam_right;
    float4 cam_up;
};

struct VSIn {
    float4 pos_size : INST_POS;
    float4 color    : INST_COLOR;
    float3 params   : INST_PARAMS; // x = emissive, y = rotation, z = soft_fade
    float4 uv_rect  : INST_UVRECT; // u0, v0, u1, v1
    uint   vid      : SV_VertexID;
};

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float2 uv        : TEXCOORD0;
    float4 color     : COLOR0;
    float  emissive  : TEXCOORD1;
    float2 local_uv  : TEXCOORD2;
    float  soft_fade : TEXCOORD3;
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
    float s = sin(input.params.y);
    float cs = cos(input.params.y);
    float2 rc = float2(c.x * cs - c.y * s, c.x * s + c.y * cs);
    float3 world = input.pos_size.xyz + cam_right.xyz * rc.x + cam_up.xyz * rc.y;
    float2 raw_uv = kUvs[input.vid];
    PSIn o;
    o.sv_pos = mul(float4(world, 1.0f), view_proj);
    o.uv = float2(lerp(input.uv_rect.x, input.uv_rect.z, raw_uv.x),
                  lerp(input.uv_rect.y, input.uv_rect.w, raw_uv.y));
    o.color = input.color;
    o.emissive = input.params.x;
    o.local_uv = raw_uv;
    o.soft_fade = input.params.z;
    return o;
}
)HLSL";

inline constexpr const char* kBillboard3DPS = R"HLSL(
cbuffer BillboardCB : register(b0) {
    row_major float4x4 view_proj;
    float4 cam_right; // xyz = right, w = has_texture
    float4 cam_up;
};

Texture2D g_bb_tex : register(t0);
SamplerState g_bb_samp : register(s0);

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float2 uv        : TEXCOORD0;
    float4 color     : COLOR0;
    float  emissive  : TEXCOORD1;
    float2 local_uv  : TEXCOORD2;
    float  soft_fade : TEXCOORD3;
};

float3 srgb_to_linear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, 1e-6f), float3(2.4f, 2.4f, 2.4f));
    return lerp(lo, hi, step(0.04045f, c));
}

float4 main(PSIn input) : SV_TARGET {
    float4 tex = g_bb_tex.Sample(g_bb_samp, input.uv);
    float mask = 1.0f;
    float2 centered = input.local_uv * 2.0f - 1.0f;
    if (cam_right.w < 0.5f) {
        mask = saturate(1.0f - dot(centered, centered));
    }
    if (input.soft_fade > 0.0f) {
        float edge_d = length(centered);
        mask *= 1.0f - smoothstep(saturate(1.0f - input.soft_fade), 1.0f, edge_d);
    }
    float alpha = tex.a * input.color.a * mask;
    if (alpha < 0.01f) {
        discard;
    }
    float3 rgb = srgb_to_linear(tex.rgb) * input.color.rgb * (1.0f + input.emissive * 2.2f);
    return float4(max(rgb, 0.0f), alpha);
}
)HLSL";

inline constexpr const char* kWaterVS = R"HLSL(
cbuffer WaterCB : register(b0) {
    row_major float4x4 view_proj;
    float4 cam_pos_time;     // xyz = cam_pos, w = time_sec
    float4 wave_params;      // x = amp, y = freq, z = alpha, w = pad
    float4 shallow_col;      // rgb
    float4 deep_col;         // rgb
    float4 sun_dir_pad;      // xyz = sun_dir
};

struct VSIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float4 color  : COLOR0;
    float2 uv     : TEXCOORD0;
};

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float3 world_pos : TEXCOORD0;
    float3 normal    : NORMAL;
    float  crest     : TEXCOORD1;
};

PSIn main(VSIn input) {
    float t = cam_pos_time.w;
    float amp = wave_params.x;
    float freq = wave_params.y;

    // True 3-wave directional Gerstner displacement with analytical surface normal.
    static const float2 kDirs[3] = {
        float2( 0.98419f,  0.17715f),
        float2( 0.58235f,  0.81294f),
        float2(-0.34890f,  0.93716f),
    };
    static const float kFreqScale[3] = { 1.0f, 1.38f, 1.92f };
    static const float kAmpScale[3]  = { 0.50f, 0.34f, 0.16f };
    static const float kSpeed[3]     = { 1.90f, -2.35f, 1.55f };
    static const float kSteepness[3] = { 0.52f, 0.44f, 0.36f };

    float3 disp = float3(0.0f, 0.0f, 0.0f);
    float nx = 0.0f;
    float nz = 0.0f;
    float ny_sub = 0.0f;

    [unroll]
    for (int i = 0; i < 3; ++i) {
        float2 dir = kDirs[i];
        float wi = freq * kFreqScale[i];
        float ai = amp * kAmpScale[i];
        // Guard steepness so wave crests never self-intersect at extreme amp/freq settings.
        float qi = kSteepness[i] / max(wi * ai * 2.2f, 1.0f);
        float phase = wi * dot(dir, input.pos.xz) + kSpeed[i] * t;
        float s = sin(phase);
        float c = cos(phase);

        disp.x += qi * ai * dir.x * c;
        disp.y += ai * s;
        disp.z += qi * ai * dir.y * c;

        nx += dir.x * wi * ai * c;
        nz += dir.y * wi * ai * c;
        ny_sub += qi * wi * ai * s;
    }

    float3 wpos = input.pos + disp;
    PSIn o;
    o.sv_pos = mul(float4(wpos, 1.0f), view_proj);
    o.world_pos = wpos;
    o.normal = normalize(float3(-nx, max(1.0f - ny_sub, 0.15f), -nz));
    o.crest = saturate((disp.y / max(amp, 0.001f)) * 0.5f + 0.5f);
    return o;
}
)HLSL";

inline constexpr const char* kWaterPS = R"HLSL(
cbuffer WaterCB : register(b0) {
    row_major float4x4 view_proj;
    float4 cam_pos_time;
    float4 wave_params;
    float4 shallow_col;
    float4 deep_col;
    float4 sun_dir_pad;
};

struct PSIn {
    float4 sv_pos    : SV_POSITION;
    float3 world_pos : TEXCOORD0;
    float3 normal    : NORMAL;
    float  crest     : TEXCOORD1;
};

float3 safe_normalize(float3 v, float3 fallback) {
    float len = length(v);
    return (len > 1e-5f) ? (v / len) : fallback;
}

float4 main(PSIn input) : SV_TARGET {
    float3 n = safe_normalize(input.normal, float3(0.0f, 1.0f, 0.0f));
    float3 v = safe_normalize(cam_pos_time.xyz - input.world_pos, float3(0.0f, 1.0f, 0.0f));
    float3 l = safe_normalize(sun_dir_pad.xyz, float3(0.0f, 1.0f, 0.0f));
    float ndv = saturate(dot(n, v));
    float ndl = max(dot(n, l), 0.0f);

    // Physical water Schlick Fresnel (F0 = 0.02 for IOR 1.333).
    float omndv = max(1.0f - ndv, 0.0f);
    float omndv2 = omndv * omndv;
    float fresnel = 0.02f + 0.98f * (omndv2 * omndv2 * omndv);

    // Depth-tinted base color with subtle backlit subsurface crest glow.
    float3 base_col = lerp(deep_col.rgb, shallow_col.rgb, 0.30f + 0.70f * input.crest);
    float sss = pow(max(saturate(dot(v, -l)), 1e-5f), 4.0f) * input.crest * 0.32f;
    base_col += shallow_col.rgb * sss;

    // Sky reflection along reflect(-V, N) blending horizon to zenith.
    float3 refl = reflect(-v, n);
    float sky_elev = saturate(refl.y * 1.25f);
    float3 horizon_col = float3(0.84f, 0.80f, 0.76f);
    float3 zenith_col  = float3(0.16f, 0.38f, 0.76f);
    float3 sky_refl = lerp(horizon_col, zenith_col, pow(max(sky_elev, 1e-5f), 0.55f));

    // Crisp GGX-inspired sun specular glint + animated capillary wave sparkle.
    float3 h_vec = safe_normalize(l + v, n);
    float ndh = max(dot(n, h_vec), 0.0f);
    float a2 = 0.0018f;
    float ggx_d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    float sun_ggx = (a2 / max(3.14159265f * ggx_d * ggx_d, 0.0005f)) * ndl;
    float spec = min(sun_ggx * 0.14f, 3.2f) + pow(max(ndh, 1e-5f), 96.0f) * 0.55f * ndl;
    float sparkle_wave = sin(input.world_pos.x * 7.3f + cam_pos_time.w * 2.8f) *
                         cos(input.world_pos.z * 6.9f - cam_pos_time.w * 2.1f);
    float sparkle = pow(max(ndh, 1e-5f), 220.0f) * (0.8f + 1.8f * saturate(sparkle_wave) * input.crest) * ndl;

    // Subtle animated wave-crest foam driven by height & slope.
    float slope = 1.0f - saturate(n.y);
    float foam_noise = 0.5f + 0.5f * (sin(input.world_pos.x * 3.7f + input.world_pos.z * 2.9f + cam_pos_time.w * 1.4f) *
                                      cos(input.world_pos.z * 4.3f - input.world_pos.x * 2.1f - cam_pos_time.w * 1.1f));
    float foam_mask = smoothstep(0.68f, 0.94f, input.crest + slope * 0.85f);
    float foam = foam_mask * (0.35f + 0.65f * foam_noise) * 0.52f;

    float3 col = lerp(base_col, sky_refl, saturate(fresnel * 0.88f)) +
                 float3(1.0f, 0.96f, 0.88f) * (spec + sparkle) +
                 float3(0.92f, 0.96f, 1.0f) * foam;
    return float4(max(col, 0.0f), saturate(wave_params.z + fresnel * 0.18f + foam * 0.25f));
}
)HLSL";

inline constexpr const char* kFullscreenVS = R"HLSL(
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

inline constexpr const char* kBloomBrightPS = R"HLSL(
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

inline constexpr const char* kBloomBlurPS = R"HLSL(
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
    // Wide 9-tap separable Gaussian kernel (center + +/-1, +/-2, +/-3, +/-4; sum = 1.0).
    static const float kWeights[5] = {
        0.2270270f,
        0.1945946f,
        0.1216216f,
        0.0540540f,
        0.0162160f,
    };

    float2 step_uv = blur_params.xy * blur_params.zw;
    float3 sum = g_src_tex.Sample(g_linear_clamp, input.uv).rgb * kWeights[0];
    [unroll]
    for (int i = 1; i < 5; ++i) {
        float2 offs = step_uv * (float)i;
        sum += g_src_tex.Sample(g_linear_clamp, input.uv + offs).rgb * kWeights[i];
        sum += g_src_tex.Sample(g_linear_clamp, input.uv - offs).rgb * kWeights[i];
    }
    return float4(sum, 1.0f);
}
)HLSL";

inline constexpr const char* kPostCompositePS = R"HLSL(
cbuffer PostCB : register(b0) {
    float4 params0; // time_sec, exposure, bloom_intensity, vignette
    float4 params1; // inv_width, inv_height, bloom_threshold, enable_bloom
    float4 params2; // ssao_strength, saturation, contrast, temperature
    float4 params3; // chromatic_aberration, film_grain, debug_bypass, sharpen_strength
    float4 params4; // cam_near_z, cam_far_z, pad2, pad3
    float4 params5; // tonemap_mode, dof_focus_dist, dof_aperture, god_rays_intensity
    float4 params6; // sun_screen_x, sun_screen_y, sun_visible, sun_pad
};

cbuffer V105PostCB : register(b2) {
    float4 ssr_params; // x = ssr_intensity, y = ssr_max_distance, z = ssr_thickness, w = ssr_roughness_fade
    float4 ssr_proj;   // x = proj_x_scale, y = proj_y_scale, z = aspect, w = valid_3d_cam
};

Texture2D g_scene_tex   : register(t0);
Texture2D g_bloom_tex   : register(t1);
Texture2D g_depth_tex   : register(t2);
Texture2D g_bloom_q_tex : register(t3);
SamplerState g_linear_clamp : register(s0);
SamplerState g_point_clamp  : register(s1);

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

float3 agx_default_contrast_approx(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return + 15.5f    * x4 * x2
           - 40.14f   * x4 * x
           + 31.96f   * x4
           - 6.868f   * x2 * x
           + 0.4298f  * x2
           + 0.1191f  * x
           - 0.00232f;
}

float3 tonemap_agx(float3 color) {
    // Preserve exact black so clear pixels stay strictly 0.0.
    float is_nonzero = step(1e-6f, max(max(color.r, color.g), color.b));
    if (is_nonzero < 0.5f) {
        return float3(0.0f, 0.0f, 0.0f);
    }

    static const float3x3 kAgxInset = float3x3(
        0.842479062253094f,  0.0423282422610123f, 0.0423756549057051f,
        0.0784335999999992f, 0.878468636469772f,  0.0784336f,
        0.0792237451477643f, 0.0791661274605434f, 0.879142973793104f
    );
    static const float3x3 kAgxOutset = float3x3(
         1.19687900512017f,   -0.0528968517574562f, -0.0529716355144438f,
        -0.0980208811401368f,  1.15190312990417f,   -0.0980434501171241f,
        -0.0990297440797205f, -0.0989611768448433f,  1.15107367264116f
    );

    const float min_ev = -12.47393f;
    const float max_ev = 4.026069f;

    float3 val = mul(kAgxInset, max(color, 1e-6f));
    val = clamp(log2(max(val, 1e-6f)), min_ev, max_ev);
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = mul(kAgxOutset, val);
    val = pow(max(val, 0.0f), float3(2.2f, 2.2f, 2.2f));
    return saturate(val) * is_nonzero;
}

float3 tonemap_neutral(float3 x) {
    float peak = max(max(x.r, x.g), x.b);
    float is_nonzero = step(1e-6f, peak);
    const float start_compression = 0.8f - 0.04f;
    const float desaturation = 0.15f;
    float d = 1.0f - start_compression;
    float new_peak = (peak < start_compression) ? peak : (1.0f - d * d / (peak + d - start_compression));
    float3 c = x * (new_peak / max(peak, 1e-6f));
    float g = 1.0f - 1.0f / (desaturation * max(peak - new_peak, 0.0f) + 1.0f);
    return saturate(lerp(c, float3(new_peak, new_peak, new_peak), g)) * is_nonzero;
}

float linearize_depth(float d, float near_z, float far_z) {
    return (near_z * far_z) / max(far_z - d * (far_z - near_z), 1e-5f);
}

float3 safe_normalize_post(float3 v, float3 fallback) {
    float len = length(v);
    return (len > 1e-5f) ? (v / len) : fallback;
}

float compute_depth_ssao(float2 uv, float2 inv_res, float strength, float near_z, float far_z) {
    float d0 = g_depth_tex.SampleLevel(g_point_clamp, uv, 0.0f).r;
    float lin_d = linearize_depth(d0, near_z, far_z);
    // Compute depth-derived slopes & view-space normal outside non-uniform branches for ps_4_0 safety.
    float ddx_d0 = ddx(d0);
    float ddy_d0 = ddy(d0);
    float3 view_pos = float3((uv * 2.0f - 1.0f) * lin_d, lin_d);
    float3 dp_dx = ddx(view_pos);
    float3 dp_dy = ddy(view_pos);
    float3 view_n = safe_normalize_post(cross(dp_dx, dp_dy), float3(0.0f, 0.0f, 1.0f));

    if (strength <= 0.001f || d0 >= 0.9995f) {
        return 1.0f; // Disabled, sky, or 2D pass (depth cleared to 1.0)
    }

    static const float2 kKernel[12] = {
        float2( 1.0f,  0.0f), float2(-1.0f,  0.0f), float2( 0.0f,  1.0f), float2( 0.0f, -1.0f),
        float2( 0.7f,  0.7f), float2(-0.7f,  0.7f), float2( 0.7f, -0.7f), float2(-0.7f, -0.7f),
        float2( 2.2f,  1.0f), float2(-2.2f, -1.0f), float2( 1.0f, -2.2f), float2(-1.0f,  2.2f),
    };
    float bias = max(0.03f, lin_d * 0.008f) * (1.0f + (1.0f - abs(view_n.z)) * 1.5f);
    float max_range = clamp(lin_d * 0.15f, 0.5f, 4.0f);
    float occ = 0.0f;
    [unroll]
    for (int i = 0; i < 12; ++i) {
        float2 tap_px = kKernel[i] * 3.0f;
        float ds = g_depth_tex.SampleLevel(g_point_clamp, uv + tap_px * inv_res, 0.0f).r;
        if (ds >= 0.9995f) {
            continue;
        }
        // Project sample depth onto the local tangent plane in NDC space (perspective-exact) before linearizing.
        float slope_ndc = clamp(ddx_d0 * tap_px.x + ddy_d0 * tap_px.y, -0.05f, 0.05f);
        float expected_lin_d = linearize_depth(saturate(d0 + slope_ndc), near_z, far_z);
        float sample_lin_d = linearize_depth(ds, near_z, far_z);
        float diff = expected_lin_d - sample_lin_d;
        if (diff > bias && diff < max_range) {
            float range_fade = smoothstep(max_range, max_range * 0.35f, diff);
            occ += saturate((diff - bias) / max(max_range * 0.5f, 0.1f)) * range_fade;
        }
    }
    float ao = 1.0f - saturate((occ / 12.0f) * strength * 1.65f);
    return clamp(ao, 0.35f, 1.0f);
}

float3 compute_ssr(float2 uv, float3 hdr, float near_z, float far_z) {
    // Reconstruct view-space position & screen-space normal outside non-uniform branches for ps_4_0.
    float d0 = g_depth_tex.SampleLevel(g_point_clamp, uv, 0.0f).r;
    float lin_d = linearize_depth(d0, near_z, far_z);
    float px_scale = max(abs(ssr_proj.x), 0.01f);
    float py_scale = max(abs(ssr_proj.y), 0.01f);
    float2 ndc0 = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float3 view_pos = float3(ndc0.x * lin_d / px_scale, ndc0.y * lin_d / py_scale, lin_d);
    float3 dp_dx = ddx(view_pos);
    float3 dp_dy = ddy(view_pos);
    float3 view_n = safe_normalize_post(cross(dp_dx, dp_dy), float3(0.0f, 0.0f, -1.0f));

    if (ssr_params.x <= 0.001f || ssr_proj.w < 0.5f || d0 >= 0.9995f) {
        return hdr;
    }

    float3 view_dir = safe_normalize_post(view_pos, float3(0.0f, 0.0f, 1.0f));
    if (dot(view_n, view_dir) > 0.0f) {
        view_n = -view_n;
    }
    float3 refl_dir = reflect(view_dir, view_n);
    if (refl_dir.z <= -0.95f) {
        return hdr;
    }

    float max_dist = max(ssr_params.y, 0.5f);
    float step_len = max_dist * (1.0f / 16.0f);
    float thickness = max(ssr_params.z, 0.01f);
    float3 march_pos = view_pos + view_n * max(0.04f, lin_d * 0.004f);

    bool hit = false;
    float2 hit_uv = float2(0.0f, 0.0f);
    float hit_frac = 0.0f;
    [loop]
    for (int i = 0; i < 16; ++i) {
        march_pos += refl_dir * step_len;
        if (march_pos.z <= near_z) {
            break;
        }
        float2 ndc_p = float2((march_pos.x * px_scale) / march_pos.z,
                              (march_pos.y * py_scale) / march_pos.z);
        float2 uv_p = float2(ndc_p.x * 0.5f + 0.5f, 0.5f - ndc_p.y * 0.5f);
        if (uv_p.x < 0.0f || uv_p.x > 1.0f || uv_p.y < 0.0f || uv_p.y > 1.0f) {
            break;
        }
        float ds = g_depth_tex.SampleLevel(g_point_clamp, uv_p, 0.0f).r;
        if (ds >= 0.9995f) {
            continue;
        }
        float scene_z = linearize_depth(ds, near_z, far_z);
        float dz = march_pos.z - scene_z;
        if (dz > 0.0f && dz < thickness) {
            hit = true;
            hit_uv = uv_p;
            hit_frac = (float)(i + 1) * (1.0f / 16.0f);
            break;
        }
    }

    if (!hit) {
        return hdr;
    }

    float edge_dist = min(min(hit_uv.x, 1.0f - hit_uv.x), min(hit_uv.y, 1.0f - hit_uv.y));
    float edge_fade = smoothstep(0.0f, 0.08f, edge_dist);
    float ndv = saturate(-dot(view_dir, view_n));
    float omndv = 1.0f - ndv;
    float omndv2 = omndv * omndv;
    float fresnel = 0.04f + 0.96f * (omndv2 * omndv2 * omndv);
    float rough_fade = lerp(1.0f, saturate(1.0f - ndv * 0.45f), saturate(ssr_params.w));
    float dist_fade = 1.0f - hit_frac * 0.5f;
    float weight = saturate(edge_fade * fresnel * rough_fade * dist_fade * ssr_params.x);
    float3 refl_col = g_scene_tex.SampleLevel(g_linear_clamp, hit_uv, 0.0f).rgb;
    return lerp(hdr, refl_col, weight);
}
)HLSL" R"HLSL(
float3 sample_scene_fxaa(float2 uv, float2 inv_res) {
    float3 rgb_m  = g_scene_tex.SampleLevel(g_linear_clamp, uv, 0.0f).rgb;
    float3 rgb_nw = g_scene_tex.SampleLevel(g_linear_clamp, uv + float2(-inv_res.x, -inv_res.y), 0.0f).rgb;
    float3 rgb_ne = g_scene_tex.SampleLevel(g_linear_clamp, uv + float2( inv_res.x, -inv_res.y), 0.0f).rgb;
    float3 rgb_sw = g_scene_tex.SampleLevel(g_linear_clamp, uv + float2(-inv_res.x,  inv_res.y), 0.0f).rgb;
    float3 rgb_se = g_scene_tex.SampleLevel(g_linear_clamp, uv + float2( inv_res.x,  inv_res.y), 0.0f).rgb;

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
        g_scene_tex.SampleLevel(g_linear_clamp, uv + dir * (1.0f / 3.0f - 0.5f), 0.0f).rgb +
        g_scene_tex.SampleLevel(g_linear_clamp, uv + dir * (2.0f / 3.0f - 0.5f), 0.0f).rgb);
    float3 rgb_b = rgb_a * 0.5f + 0.25f * (
        g_scene_tex.SampleLevel(g_linear_clamp, uv + dir * -0.5f, 0.0f).rgb +
        g_scene_tex.SampleLevel(g_linear_clamp, uv + dir *  0.5f, 0.0f).rgb);

    float luma_b = dot(rgb_b, luma_w);
    return (luma_b < luma_min || luma_b > luma_max) ? rgb_a : rgb_b;
}

float3 apply_cas_sharpen(float3 center, float2 uv, float2 inv_res, float strength) {
    if (strength <= 0.001f) {
        return center;
    }
    float3 n = g_scene_tex.SampleLevel(g_linear_clamp, uv + float2(0.0f, -inv_res.y), 0.0f).rgb;
    float3 s = g_scene_tex.SampleLevel(g_linear_clamp, uv + float2(0.0f,  inv_res.y), 0.0f).rgb;
    float3 w = g_scene_tex.SampleLevel(g_linear_clamp, uv + float2(-inv_res.x, 0.0f), 0.0f).rgb;
    float3 e = g_scene_tex.SampleLevel(g_linear_clamp, uv + float2( inv_res.x, 0.0f), 0.0f).rgb;

    float3 mn = min(center, min(min(n, s), min(w, e)));
    float3 mx = max(center, max(max(n, s), max(w, e)));
    float3 amp = saturate(min(mn, max(2.0f - mx, 0.0f)) / max(mx, float3(1e-4f, 1e-4f, 1e-4f)));
    float peak = -1.0f / lerp(8.0f, 5.0f, saturate(strength));
    float3 wt = sqrt(amp) * (peak * saturate(strength));
    float3 out_c = (center + (n + s + w + e) * wt) / max(1.0f + 4.0f * wt, float3(0.001f, 0.001f, 0.001f));
    out_c = clamp(out_c, mn, mx);
    float is_nonzero = step(1e-6f, max(max(center.r, center.g), center.b));
    return max(out_c, 0.0f) * is_nonzero;
}

float4 main(PSIn input) : SV_TARGET {
    if (params3.z > 0.5f) {
        return float4(saturate(g_scene_tex.SampleLevel(g_linear_clamp, input.uv, 0.0f).rgb), 1.0f);
    }

    float3 hdr = sample_scene_fxaa(input.uv, params1.xy);
    hdr = apply_cas_sharpen(hdr, input.uv, params1.xy, params3.w);
    float2 centered = input.uv - float2(0.5f, 0.5f);

    // Optional radial Chromatic Aberration preserving FXAA anti-aliasing across shifted channels
    if (params3.x > 0.001f) {
        float2 ca_off = centered * params3.x * 0.012f;
        hdr.r = sample_scene_fxaa(saturate(input.uv + ca_off), params1.xy).r;
        hdr.b = sample_scene_fxaa(saturate(input.uv - ca_off), params1.xy).b;
    }

    // Depth-reconstructed Screen-Space Ambient Occlusion (active on 3D geometry)
    float near_z = max(params4.x, 0.001f);
    float far_z = max(params4.y, near_z + 0.1f);
    float ssao = compute_depth_ssao(input.uv, params1.xy, params2.x, near_z, far_z);

    // Screen-Space Reflections (HDR pre-tonemap blend)
    hdr = compute_ssr(input.uv, hdr, near_z, far_z);

    // Optional Depth-of-Field (8-tap disc bokeh based on linearized depth vs focus distance)
    if (params5.y > 0.01f && params5.z > 0.001f) {
        float center_d = g_depth_tex.SampleLevel(g_point_clamp, input.uv, 0.0f).r;
        float lin_d = linearize_depth(center_d, near_z, far_z);
        float focus_range = max(params5.y * 0.45f, 1.5f);
        float coc = saturate(abs(lin_d - params5.y) / focus_range) * params5.z;
        if (coc > 0.01f) {
            static const float2 kBokehDisc[8] = {
                float2( 1.0f,    0.0f   ), float2(-1.0f,    0.0f   ),
                float2( 0.0f,    1.0f   ), float2( 0.0f,   -1.0f   ),
                float2( 0.7071f, 0.7071f), float2(-0.7071f, 0.7071f),
                float2( 0.7071f,-0.7071f), float2(-0.7071f,-0.7071f),
            };
            float radius_px = coc * 5.0f;
            float3 blur_accum = hdr;
            [unroll]
            for (int b = 0; b < 8; ++b) {
                float2 tap_uv = saturate(input.uv + kBokehDisc[b] * params1.xy * radius_px);
                blur_accum += g_scene_tex.SampleLevel(g_linear_clamp, tap_uv, 0.0f).rgb;
            }
            hdr = lerp(hdr, blur_accum * (1.0f / 9.0f), saturate(coc * 1.15f));
        }
    }

    hdr *= ssao;

    // Optional radial sun shafts (God-Rays) marching 12 taps toward projected sun position.
    if (params5.w > 0.001f && params6.z > 0.01f) {
        float2 delta_uv = (input.uv - params6.xy) * (0.72f / 12.0f);
        float2 sample_uv = input.uv;
        float illumination_decay = 1.0f;
        float3 shafts = float3(0.0f, 0.0f, 0.0f);
        [unroll]
        for (int r = 0; r < 12; ++r) {
            sample_uv -= delta_uv;
            float2 clamped_uv = saturate(sample_uv);
            float tap_d = g_depth_tex.SampleLevel(g_point_clamp, clamped_uv, 0.0f).r;
            float sky_mask = smoothstep(0.92f, 0.999f, tap_d);
            float3 tap_col = g_scene_tex.SampleLevel(g_linear_clamp, clamped_uv, 0.0f).rgb;
            float tap_luma = dot(tap_col, float3(0.2126f, 0.7152f, 0.0722f));
            float bright = saturate(tap_luma - 0.35f) * sky_mask;
            shafts += tap_col * (bright * illumination_decay);
            illumination_decay *= 0.88f;
        }
        hdr += shafts * float3(1.0f, 0.92f, 0.76f) * (params5.w * params6.z * 0.22f);
    }

    // 2-level multi-mip bloom: half-res crisp core glow + quarter-res wide cinematic halo.
    float3 bloom_half = g_bloom_tex.Sample(g_linear_clamp, input.uv).rgb;
    float3 bloom_quarter = g_bloom_q_tex.Sample(g_linear_clamp, input.uv).rgb;
    float3 bloom = bloom_half * 0.55f + bloom_quarter * 0.45f;
    float3 color = hdr + bloom * (params0.z * params1.w);
    color *= max(params0.y, 0.001f);

    // White-balance Temperature shift
    if (abs(params2.w) > 0.001f) {
        color.r *= (1.0f + params2.w * 0.14f);
        color.b *= (1.0f - params2.w * 0.14f);
    }

    float vig = 1.0f - saturate(dot(centered, centered) * params0.w * 1.8f);
    color *= vig;

    float3 tm_in = max(color, 0.0f);
    if (params5.x > 1.5f) {
        color = tonemap_neutral(tm_in);
    } else if (params5.x > 0.5f) {
        color = tonemap_agx(tm_in);
    } else {
        color = tonemap_aces(tm_in);
    }

    // Saturation & Contrast grading
    float luma = dot(color, float3(0.2126f, 0.7152f, 0.0722f));
    color = lerp(float3(luma, luma, luma), color, max(params2.y, 0.0f));
    color = saturate((color - 0.5f) * max(params2.z, 0.1f) + 0.5f);

    // Optional Film Grain
    if (params3.y > 0.001f) {
        float n = frac(sin(dot(input.uv * 1024.0f + params0.x * 17.0f, float2(12.9898f, 78.233f))) * 43758.5453f);
        color += (n - 0.5f) * params3.y * 0.06f;
    }

    color = step(1e-6f, color) * pow(max(color, 1e-6f), float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));
    return float4(saturate(color), 1.0f);
}
)HLSL";

inline constexpr const char* kHudTextVS = R"HLSL(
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

inline constexpr const char* kHudTextPS = R"HLSL(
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

}  // namespace geai::gpu::shaders
