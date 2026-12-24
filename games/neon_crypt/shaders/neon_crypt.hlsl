// Neon Crypt Custom Post/Surface Pixel Shader (ps_5_0)
// Compiles cleanly with D3DCompile / geai_agent check-shader.

cbuffer CryptParams : register(b0)
{
    float4 g_ambient_color;   // rgb = crypt ambient tint, a = time seconds
    float4 g_viewport_info;   // xy = resolution, zw = inv resolution
    float4 g_light_pos_rad;   // xy = primary light uv, z = radius, w = intensity
    float4 g_light_color;     // rgb = light color, a = bloom strength
};

Texture2D g_scene_tex : register(t0);
SamplerState g_linear_clamp : register(s0);

struct PSInput
{
    float4 position : SV_POSITION;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
};

float3 tonemap_aces_approx(float3 x)
{
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float4 main(PSInput input) : SV_TARGET
{
    float2 uv = input.uv;
    float time = g_ambient_color.a;

    float4 tex_sample = g_scene_tex.Sample(g_linear_clamp, uv) * input.color;

    // Subtle crypt stone vignette
    float2 centered = uv * 2.0f - 1.0f;
    float vignette = saturate(1.0f - dot(centered, centered) * 0.28f);

    // Dynamic point-light attenuation + gentle flicker
    float2 to_light = uv - g_light_pos_rad.xy;
    float dist = length(to_light);
    float radius = max(g_light_pos_rad.z, 0.001f);
    float atten = saturate(1.0f - dist / radius);
    atten = atten * atten;
    float flicker = 0.94f + 0.06f * sin(time * 7.5f + dist * 4.0f);

    float3 ambient = g_ambient_color.rgb * 0.35f;
    float3 point_light = g_light_color.rgb * (atten * g_light_pos_rad.w * flicker);

    // Combine diffuse + lighting + subtle emissive lift
    float luma = dot(tex_sample.rgb, float3(0.299f, 0.587f, 0.114f));
    float emissive_mask = smoothstep(0.65f, 1.0f, luma);
    float3 lit = tex_sample.rgb * (ambient + point_light + 0.65f);
    lit += tex_sample.rgb * (emissive_mask * g_light_color.a * 0.45f);

    lit *= vignette;
    lit = tonemap_aces_approx(lit);

    return float4(lit, tex_sample.a);
}
