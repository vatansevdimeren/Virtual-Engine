cbuffer PostCB : register(b0) {
    float4 params0; // time_sec, exposure, bloom_intensity, vignette
    float4 params1; // inv_width, inv_height, bloom_threshold, enable_bloom
    float4 params2; // ssao_strength, saturation, contrast, temperature
    float4 params3; // chromatic_aberration, film_grain, debug_bypass, sharpen_strength
    float4 params4; // cam_near_z, cam_far_z, pad2, pad3
};

Texture2D g_scene_tex   : register(t0);
Texture2D g_bloom_tex   : register(t1);
Texture2D g_depth_tex   : register(t2);
Texture2D g_bloom_q_tex : register(t3);
SamplerState g_linear_clamp : register(s0);

struct PSIn {
    float4 sv_pos : SV_POSITION;
    float2 uv     : TEXCOORD0;
};

float3 tonemap_aces(float3 x) {
    return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}

float4 main(PSIn input) : SV_TARGET {
    float2 inv_res = params1.xy;
    float3 c = g_scene_tex.Sample(g_linear_clamp, input.uv).rgb;
    float3 n = g_scene_tex.Sample(g_linear_clamp, input.uv + float2(0.0f, -inv_res.y)).rgb;
    float3 s = g_scene_tex.Sample(g_linear_clamp, input.uv + float2(0.0f,  inv_res.y)).rgb;
    float3 e = g_scene_tex.Sample(g_linear_clamp, input.uv + float2( inv_res.x, 0.0f)).rgb;
    float3 w = g_scene_tex.Sample(g_linear_clamp, input.uv + float2(-inv_res.x, 0.0f)).rgb;

    // Subtle tactical CAS sharpening
    float3 sharp = c + (c * 4.0f - (n + s + e + w)) * (0.18f * max(params3.w, 0.15f));
    float3 hdr = max(sharp, 0.0f);

    float3 bloom = g_bloom_tex.Sample(g_linear_clamp, input.uv).rgb * 0.55f +
                   g_bloom_q_tex.Sample(g_linear_clamp, input.uv).rgb * 0.45f;
    float3 color = (hdr + bloom * (params0.z * params1.w)) * max(params0.y, 0.001f);

    float2 centered = input.uv - float2(0.5f, 0.5f);
    float vig = 1.0f - saturate(dot(centered, centered) * params0.w * 1.4f);
    color *= vig;

    // Cool steel-amber bastion grade
    color.r *= 1.04f;
    color.b *= 1.06f;

    color = tonemap_aces(max(color, 0.0f));
    color = pow(max(color, 1e-6f), float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));
    return float4(saturate(color), 1.0f);
}
