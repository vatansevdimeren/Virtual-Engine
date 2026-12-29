// Neon Crypt HDR Post-Process Pixel Shader (ps_5_0 / ps_4_0 compatible)
// Matches Dx11Renderer PostCB (v2) / SRV / Sampler / PSIn contract exactly.

cbuffer PostCB : register(b0)
{
    float4 params0; // x = time_sec, y = exposure, z = bloom_intensity, w = vignette
    float4 params1; // x = inv_width, y = inv_height, z = bloom_threshold, w = enable_bloom
    float4 params2; // x = ssao_strength, y = saturation, z = contrast, w = temperature
    float4 params3; // x = chromatic_aberration, y = film_grain, z = debug_bypass, w = pad1
    float4 params4; // x = cam_near_z, y = cam_far_z, z = pad2, w = pad3
};

Texture2D g_scene_tex   : register(t0);
Texture2D g_bloom_tex   : register(t1);
Texture2D g_depth_tex   : register(t2);
Texture2D g_bloom_q_tex : register(t3);
SamplerState g_linear_clamp : register(s0);
SamplerState g_point_clamp  : register(s1);

struct PSIn
{
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
};

float3 tonemap_aces(float3 x)
{
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float linearize_depth(float d, float near_z, float far_z)
{
    return (near_z * far_z) / max(far_z - d * (far_z - near_z), 1e-5f);
}

float3 safe_normalize_post(float3 v, float3 fallback)
{
    float len = length(v);
    return (len > 1e-5f) ? (v / len) : fallback;
}

float compute_depth_ssao(float2 uv, float2 inv_res, float strength, float near_z, float far_z)
{
    float d0 = g_depth_tex.SampleLevel(g_point_clamp, uv, 0.0f).r;
    float lin_d = linearize_depth(d0, near_z, far_z);
    // Keep derivatives outside non-uniform branches for ps_4_0 compatibility.
    float ddx_d0 = ddx(d0);
    float ddy_d0 = ddy(d0);
    float3 view_pos = float3((uv * 2.0f - 1.0f) * lin_d, lin_d);
    float3 dp_dx = ddx(view_pos);
    float3 dp_dy = ddy(view_pos);
    float3 view_n = safe_normalize_post(cross(dp_dx, dp_dy), float3(0.0f, 0.0f, 1.0f));

    if (strength <= 0.001f || d0 >= 0.9995f)
    {
        return 1.0f;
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
    for (int i = 0; i < 12; ++i)
    {
        float2 tap_px = kKernel[i] * 3.0f;
        float ds = g_depth_tex.SampleLevel(g_point_clamp, uv + tap_px * inv_res, 0.0f).r;
        if (ds >= 0.9995f)
        {
            continue;
        }
        float slope_ndc = clamp(ddx_d0 * tap_px.x + ddy_d0 * tap_px.y, -0.05f, 0.05f);
        float expected_lin_d = linearize_depth(saturate(d0 + slope_ndc), near_z, far_z);
        float sample_lin_d = linearize_depth(ds, near_z, far_z);
        float diff = expected_lin_d - sample_lin_d;
        if (diff > bias && diff < max_range)
        {
            float range_fade = smoothstep(max_range, max_range * 0.35f, diff);
            occ += saturate((diff - bias) / max(max_range * 0.5f, 0.1f)) * range_fade;
        }
    }
    float ao = 1.0f - saturate((occ / 12.0f) * strength * 1.65f);
    return clamp(ao, 0.35f, 1.0f);
}

float3 sample_scene_fxaa(float2 uv, float2 inv_res)
{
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
    if ((luma_max - luma_min) < max(0.0312f, luma_max * 0.125f))
    {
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

float4 main(PSIn input) : SV_TARGET
{
    if (params3.z > 0.5f)
    {
        return float4(saturate(g_scene_tex.SampleLevel(g_linear_clamp, input.uv, 0.0f).rgb), 1.0f);
    }

    float2 uv = input.uv;
    float time_sec = params0.x;
    float exposure = max(params0.y, 0.001f);
    float bloom_strength = params0.z * params1.w;
    float vignette_strength = params0.w;

    float2 centered = uv - float2(0.5f, 0.5f);
    float edge_dist = dot(centered, centered);

    // FXAA + arcane CRT chromatic shimmer combined with PostProcessV2 radial chromatic aberration
    float3 hdr = sample_scene_fxaa(uv, params1.xy);
    float2 crt_ca = float2(edge_dist * (0.0022f + 0.0005f * sin(time_sec * 3.1f)), 0.0f);
    float2 v2_ca = centered * (params3.x * 0.012f);
    float2 ca_off = crt_ca + v2_ca;
    if (dot(ca_off, ca_off) > 1e-9f)
    {
        hdr.r = sample_scene_fxaa(saturate(uv + ca_off), params1.xy).r;
        hdr.b = sample_scene_fxaa(saturate(uv - ca_off), params1.xy).b;
    }

    // Depth-reconstructed linearized SSAO (active on 3D geometry)
    float near_z = max(params4.x, 0.001f);
    float far_z = max(params4.y, near_z + 0.1f);
    hdr *= compute_depth_ssao(uv, params1.xy, params2.x, near_z, far_z);

    // 2-level multi-mip bloom pyramid: half-res core + quarter-res wide halo
    float3 bloom_half = g_bloom_tex.Sample(g_linear_clamp, uv).rgb;
    float3 bloom_quarter = g_bloom_q_tex.Sample(g_linear_clamp, uv).rgb;
    float3 bloom = bloom_half * 0.55f + bloom_quarter * 0.45f;
    float3 color = hdr + bloom * bloom_strength;
    color *= exposure;

    // White-balance Temperature shift
    if (abs(params2.w) > 0.001f)
    {
        color.r *= (1.0f + params2.w * 0.14f);
        color.b *= (1.0f - params2.w * 0.14f);
    }

    // Subtle CRT scanline & arcane flicker shimmer
    float scanline = 1.0f - 0.025f * sin(uv.y / max(params1.y, 0.0001f) * 3.14159265f);
    float shimmer = 0.988f + 0.012f * sin(time_sec * 6.5f + uv.y * 18.0f);
    color *= scanline * shimmer;

    // Warm crypt vignette darkening the corners with a subtle amber-crimson bias
    float vig_mask = saturate(edge_dist * vignette_strength * 2.1f);
    float3 vig_tint = lerp(float3(1.0f, 1.0f, 1.0f), float3(0.46f, 0.30f, 0.28f), vig_mask);
    color *= vig_tint * (1.0f - vig_mask * 0.68f);

    // ACES filmic tonemapping + Saturation / Contrast grading
    color = tonemap_aces(max(color, 0.0f));
    float luma = dot(color, float3(0.2126f, 0.7152f, 0.0722f));
    color = lerp(float3(luma, luma, luma), color, max(params2.y, 0.0f));
    color = saturate((color - 0.5f) * max(params2.z, 0.1f) + 0.5f);

    // Optional Film Grain
    if (params3.y > 0.001f)
    {
        float n = frac(sin(dot(uv * 1024.0f + time_sec * 17.0f, float2(12.9898f, 78.233f))) * 43758.5453f);
        color += (n - 0.5f) * params3.y * 0.06f;
    }

    // Single-gamma sRGB encode
    color = step(1e-6f, color) * pow(max(color, 1e-6f), float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));
    return float4(saturate(color), 1.0f);
}
