// Neon Crypt HDR Post-Process Pixel Shader (ps_5_0)
// Matches Dx11Renderer PostCB / SRV / Sampler / PSIn contract exactly.

cbuffer PostCB : register(b0)
{
    float4 params0; // x = time_sec, y = exposure, z = bloom_intensity, w = vignette
    float4 params1; // x = inv_width, y = inv_height, z = bloom_threshold, w = enable_bloom
};

Texture2D g_scene_tex : register(t0);
Texture2D g_bloom_tex : register(t1);
SamplerState g_linear_clamp : register(s0);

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

float4 main(PSIn input) : SV_TARGET
{
    float2 uv = input.uv;
    float time_sec = params0.x;
    float exposure = max(params0.y, 0.001f);
    float bloom_strength = params0.z * params1.w;
    float vignette_strength = params0.w;

    // Subtle arcane CRT chromatic shimmer near the outer edges
    float2 centered = uv - float2(0.5f, 0.5f);
    float edge_dist = dot(centered, centered);
    float ca = edge_dist * (0.0022f + 0.0005f * sin(time_sec * 3.1f));

    float3 hdr;
    hdr.r = g_scene_tex.Sample(g_linear_clamp, uv + float2(ca, 0.0f)).r;
    hdr.g = g_scene_tex.Sample(g_linear_clamp, uv).g;
    hdr.b = g_scene_tex.Sample(g_linear_clamp, uv - float2(ca, 0.0f)).b;

    float3 bloom = g_bloom_tex.Sample(g_linear_clamp, uv).rgb;
    float3 color = hdr + bloom * bloom_strength;
    color *= exposure;

    // Subtle CRT scanline & arcane flicker shimmer
    float scanline = 1.0f - 0.025f * sin(uv.y * 1.0f / max(params1.y, 0.0001f) * 3.14159265f);
    float shimmer = 0.988f + 0.012f * sin(time_sec * 6.5f + uv.y * 18.0f);
    color *= scanline * shimmer;

    // Warm crypt vignette darkening the corners with a subtle amber-crimson bias
    float vig_mask = saturate(edge_dist * vignette_strength * 2.1f);
    float3 vig_tint = lerp(float3(1.0f, 1.0f, 1.0f), float3(0.46f, 0.30f, 0.28f), vig_mask);
    color *= vig_tint * (1.0f - vig_mask * 0.68f);

    // ACES filmic tonemapping + sRGB gamma encode
    color = tonemap_aces(max(color, 0.0f));
    color = pow(max(color, 0.0f), float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));
    return float4(saturate(color), 1.0f);
}
