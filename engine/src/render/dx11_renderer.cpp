#include "dx11_internal.hpp"

#if GEAI_PLATFORM_WINDOWS
    #include <mutex>
    #include <unordered_map>
#endif

// ============================================================================
// DirectX 11 Hardware Renderer — Frame Pipeline Overview
// ============================================================================
// Conventions:
//   - Left-handed (LH) Y-up world space (+X right, +Y up, +Z forward).
//   - Clockwise (CW) front-face winding (FrontCounterClockwise = FALSE).
//   - Scene rendering targets an offscreen HDR R16G16B16A16_FLOAT surface and
//     composites into the R8G8B8A8_UNORM backbuffer/offscreen output target.
//
// 6-Pass Frame Pipeline:
//   Pass 0 — Shadow Map       : begin_shadow_pass() / draw_shadow_caster*() /
//                               end_shadow_pass() render D32_FLOAT depth from
//                               the texel-snapped directional light ortho view.
//   Pass 1 — Skybox           : draw_skybox_3d() draws a fullscreen procedural
//                               sky/sun dome (or equirectangular env map).
//   Pass 2 — 3D Opaque/PBR    : Static, instanced, and skinned meshes using
//                               Cook-Torrance PBR, Toon shading (with optional
//                               inverted-hull front-culled outline), or Unlit.
//   Pass 3 — 3D Transparent   : Gerstner water, back-to-front alpha billboards,
//                               surface decals, and camera-facing ribbon trails
//                               with depth testing enabled and depth write off.
//   Pass 4 — Post-FX          : end_frame() runs the 2-level HDR Bloom pyramid
//                               (half + quarter res H/V 9-tap Gaussian blur),
//                               depth-based SSAO, CAS sharpening, color grading,
//                               and tonemapping into the final UNORM target.
//   Pass 5 — Screen-Space UI  : draw_pending_hud() flushes HudCmd batches
//                               (rects, rounded shapes, UTF-8 text) strictly in
//                               submission order after tonemapping and bloom.
// ============================================================================

namespace geai::gpu {

// ============================================================================
// Dx11Renderer Lifecycle & Common Accessors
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

void Dx11Renderer::set_skybox_3d(const Skybox3D& sky) {
    if (impl_) {
        impl_->skybox_3d = sky;
    }
}

const Skybox3D& Dx11Renderer::skybox_3d() const noexcept {
    static const Skybox3D kEmpty{};
    return impl_ ? impl_->skybox_3d : kEmpty;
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

// ============================================================================
// Virtual Engine v10.5.0 GPU Extras (Toon Ink, Spot Shadow Map & SSR)
// ============================================================================
// Kept local to the renderer translation units so dx11_internal.hpp stays intact.

namespace detail::v105 {

inline constexpr u32 kSpotShadowMapSize = 1024u;

struct alignas(16) Extra3DCB {
    f32 toon_outline_r = 0.03f;
    f32 toon_outline_g = 0.025f;
    f32 toon_outline_b = 0.035f;
    f32 toon_outline_pad = 0.0f;
    Mat4 spot_shadow_vp = Mat4::identity();
    f32 spot_shadow_enabled = 0.0f;
    f32 spot_shadow_inv_res = 1.0f / static_cast<f32>(kSpotShadowMapSize);
    f32 spot_shadow_bias = 0.0025f;
    f32 spot_shadow_pad = 0.0f;
    f32 env_time_sec = 0.0f;
    f32 wind_strength = 0.35f;
    f32 wind_dir_x = 1.0f;
    f32 wind_dir_z = 0.35f;
};
static_assert(sizeof(Extra3DCB) == 112, "Extra3DCB must be 112 bytes");
static_assert(sizeof(Extra3DCB) % 16 == 0, "Extra3DCB must be 16-byte aligned");

struct alignas(16) PostCB {
    f32 ssr_intensity = 0.0f;
    f32 ssr_max_distance = 18.0f;
    f32 ssr_thickness = 0.08f;
    f32 ssr_roughness_fade = 0.65f;
    f32 proj_x = 1.0f;
    f32 proj_y = 1.73205f;
    f32 proj_aspect = 1.77778f;
    f32 proj_valid = 0.0f;
};
static_assert(sizeof(PostCB) % 16 == 0, "v105::PostCB must be 16-byte aligned");

struct State {
    ComPtr<ID3D11Texture2D> spot_shadow_tex;
    ComPtr<ID3D11DepthStencilView> spot_shadow_dsv;
    ComPtr<ID3D11ShaderResourceView> spot_shadow_srv;
    ComPtr<ID3D11Buffer> extra_3d_cb;
    ComPtr<ID3D11Buffer> extra_post_cb;
    Mat4 spot_shadow_vp = Mat4::identity();
    bool spot_shadow_active = false;
    bool spot_shadow_valid = false;
    f32 proj_x = 1.0f;
    f32 proj_y = 1.73205f;
    f32 proj_aspect = 1.77778f;
    bool proj_valid = false;
};

static std::mutex& state_mutex() {
    static std::mutex mtx;
    return mtx;
}

static std::unordered_map<const Dx11Renderer::Impl*, State>& state_map() {
    static std::unordered_map<const Dx11Renderer::Impl*, State> map;
    return map;
}

bool init_resources(Dx11Renderer::Impl* impl, std::string& out_error) {
    if (!impl || !impl->device) {
        return false;
    }

    State st{};

    D3D11_TEXTURE2D_DESC smd{};
    smd.Width = kSpotShadowMapSize;
    smd.Height = kSpotShadowMapSize;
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

    if (FAILED(impl->device->CreateTexture2D(&smd, nullptr, st.spot_shadow_tex.GetAddressOf())) ||
        FAILED(impl->device->CreateDepthStencilView(st.spot_shadow_tex.Get(), &dsvd, st.spot_shadow_dsv.GetAddressOf())) ||
        FAILED(impl->device->CreateShaderResourceView(st.spot_shadow_tex.Get(), &srvd, st.spot_shadow_srv.GetAddressOf()))) {
        out_error = "Failed to create 1024x1024 primary spotlight shadow map resources.";
        return false;
    }

    D3D11_BUFFER_DESC cb_desc{};
    cb_desc.Usage = D3D11_USAGE_DYNAMIC;
    cb_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cb_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

    cb_desc.ByteWidth = static_cast<UINT>(sizeof(Extra3DCB));
    if (FAILED(impl->device->CreateBuffer(&cb_desc, nullptr, st.extra_3d_cb.GetAddressOf()))) {
        out_error = "Failed to create v10.5 extra 3D constant buffer.";
        return false;
    }

    cb_desc.ByteWidth = static_cast<UINT>(sizeof(PostCB));
    if (FAILED(impl->device->CreateBuffer(&cb_desc, nullptr, st.extra_post_cb.GetAddressOf()))) {
        out_error = "Failed to create v10.5 post-process SSR constant buffer.";
        return false;
    }

    std::lock_guard<std::mutex> lock(state_mutex());
    state_map()[impl] = std::move(st);
    return true;
}

void release(const Dx11Renderer::Impl* impl) {
    if (!impl) {
        return;
    }
    std::lock_guard<std::mutex> lock(state_mutex());
    state_map().erase(impl);
}

void reset_frame(const Dx11Renderer::Impl* impl) {
    std::lock_guard<std::mutex> lock(state_mutex());
    auto it = state_map().find(impl);
    if (it != state_map().end()) {
        it->second.spot_shadow_active = false;
        it->second.spot_shadow_valid = false;
        it->second.proj_valid = false;
    }
}

void record_proj(const Dx11Renderer::Impl* impl, const Mat4& proj, f32 aspect) {
    std::lock_guard<std::mutex> lock(state_mutex());
    auto it = state_map().find(impl);
    if (it != state_map().end()) {
        it->second.proj_x = proj.m[0];
        it->second.proj_y = proj.m[5];
        it->second.proj_aspect = aspect;
        it->second.proj_valid = (std::fabs(proj.m[0]) > 1e-4f && std::fabs(proj.m[5]) > 1e-4f);
    }
}

bool begin_spot_shadow(Dx11Renderer::Impl* impl, const SpotLight3D& spot) {
    if (!impl || !impl->context) {
        return false;
    }
    std::lock_guard<std::mutex> lock(state_mutex());
    auto it = state_map().find(impl);
    if (it == state_map().end() || !it->second.spot_shadow_dsv) {
        return false;
    }
    State& st = it->second;
    const Vec3 dir = vec3_normalize(spot.dir);
    const f32 outer_cos = std::clamp(spot.outer_cos, -0.999f, 0.999f);
    const f32 outer_angle_deg = std::acos(outer_cos) * (180.0f / kPi);
    const f32 fov_deg = std::clamp(2.0f * outer_angle_deg, 10.0f, 150.0f);
    const f32 near_z = 0.15f;
    const f32 far_z = std::max(spot.range, 2.0f);
    const Vec3 target{spot.pos.x + dir.x, spot.pos.y + dir.y, spot.pos.z + dir.z};
    const Vec3 up = (std::fabs(dir.y) > 0.98f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    const Mat4 view = mat4_look_at_lh(spot.pos, target, up);
    const Mat4 proj = mat4_perspective_fov_lh(fov_deg, 1.0f, near_z, far_z);
    st.spot_shadow_vp = Mat4::multiply(view, proj);
    st.spot_shadow_active = true;
    st.spot_shadow_valid = true;

    impl->context->ClearDepthStencilView(st.spot_shadow_dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0u);
    return true;
}

void disable_spot_shadow(const Dx11Renderer::Impl* impl) {
    std::lock_guard<std::mutex> lock(state_mutex());
    auto it = state_map().find(impl);
    if (it != state_map().end()) {
        it->second.spot_shadow_active = false;
        it->second.spot_shadow_valid = false;
    }
}

ID3D11DepthStencilView* get_spot_shadow_dsv(const Dx11Renderer::Impl* impl, Mat4& out_vp) {
    std::lock_guard<std::mutex> lock(state_mutex());
    auto it = state_map().find(impl);
    if (it == state_map().end() || !it->second.spot_shadow_active || !it->second.spot_shadow_dsv) {
        return nullptr;
    }
    out_vp = it->second.spot_shadow_vp;
    return it->second.spot_shadow_dsv.Get();
}

void bind_3d_extras(Dx11Renderer::Impl* impl) {
    if (!impl || !impl->context) {
        return;
    }
    ID3D11Buffer* cb = nullptr;
    ID3D11ShaderResourceView* spot_srv = nullptr;
    Extra3DCB data{};
    data.toon_outline_r = impl->post_cfg.toon_outline_r;
    data.toon_outline_g = impl->post_cfg.toon_outline_g;
    data.toon_outline_b = impl->post_cfg.toon_outline_b;
    data.spot_shadow_inv_res = 1.0f / static_cast<f32>(kSpotShadowMapSize);
    data.spot_shadow_bias = std::max(impl->shadow_cfg.bias, 0.0015f);
    data.env_time_sec = impl->post_cfg.env_time_sec;
    data.wind_strength = impl->post_cfg.wind_strength;
    data.wind_dir_x = impl->post_cfg.wind_dir_x;
    data.wind_dir_z = impl->post_cfg.wind_dir_z;
    {
        std::lock_guard<std::mutex> lock(state_mutex());
        auto it = state_map().find(impl);
        if (it == state_map().end()) {
            return;
        }
        cb = it->second.extra_3d_cb.Get();
        if (it->second.spot_shadow_valid && impl->post_cfg.spot_shadow_enabled && it->second.spot_shadow_srv) {
            data.spot_shadow_vp = it->second.spot_shadow_vp;
            data.spot_shadow_enabled = 1.0f;
            spot_srv = it->second.spot_shadow_srv.Get();
        }
    }
    if (cb) {
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(impl->context->Map(cb, 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &data, sizeof(data));
            impl->context->Unmap(cb, 0u);
        }
        impl->context->VSSetConstantBuffers(4u, 1u, &cb);
        impl->context->PSSetConstantBuffers(4u, 1u, &cb);
    }
    impl->context->PSSetShaderResources(5u, 1u, &spot_srv);
}

void unbind_spot_shadow_srv(Dx11Renderer::Impl* impl) {
    if (!impl || !impl->context) {
        return;
    }
    ID3D11ShaderResourceView* null_srv = nullptr;
    impl->context->PSSetShaderResources(5u, 1u, &null_srv);
}

void bind_post_extras(Dx11Renderer::Impl* impl, bool debug_bypass) {
    if (!impl || !impl->context) {
        return;
    }
    ID3D11Buffer* cb = nullptr;
    PostCB data{};
    data.ssr_intensity = debug_bypass ? 0.0f : std::clamp(impl->post_cfg.ssr_intensity, 0.0f, 1.0f);
    data.ssr_max_distance = std::max(impl->post_cfg.ssr_max_distance, 0.5f);
    data.ssr_thickness = std::max(impl->post_cfg.ssr_thickness, 0.01f);
    data.ssr_roughness_fade = std::clamp(impl->post_cfg.ssr_roughness_fade, 0.0f, 1.0f);
    {
        std::lock_guard<std::mutex> lock(state_mutex());
        auto it = state_map().find(impl);
        if (it == state_map().end()) {
            return;
        }
        cb = it->second.extra_post_cb.Get();
        data.proj_x = it->second.proj_x;
        data.proj_y = it->second.proj_y;
        data.proj_aspect = it->second.proj_aspect;
        data.proj_valid = it->second.proj_valid ? 1.0f : 0.0f;
    }
    if (cb) {
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(impl->context->Map(cb, 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &data, sizeof(data));
            impl->context->Unmap(cb, 0u);
        }
        impl->context->PSSetConstantBuffers(2u, 1u, &cb);
    }
}

}  // namespace detail::v105

// ============================================================================
// Dx11Renderer::Impl — Render Target Management & Teardown
// ============================================================================

void Dx11Renderer::Impl::release_size_dependent_targets() {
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

bool Dx11Renderer::Impl::create_hdr_target(u32 w,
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

bool Dx11Renderer::Impl::create_size_dependent_targets(u32 w, u32 h, std::string& out_error) {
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

void Dx11Renderer::Impl::reset() {
    detail::v105::release(this);
    for (u32 i = 0u; i < kGpuTimerRingSize; ++i) {
        query_ts_end[i].Reset();
        query_ts_begin[i].Reset();
        query_disjoint[i].Reset();
    }
    gpu_timer_supported = false;
    gpu_timer_active = false;
    gpu_timer_active_slot = 0u;
    query_frame_count = 0u;

    rast_shadow.Reset();
    rast_wireframe.Reset();
    rast_cull_front.Reset();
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
    pending_ui_tri_batches.clear();
    pending_ui_tris.clear();
    pending_hud_cmds.clear();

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
    active_shadow_cascades = 1u;
    has_last_3d_cam = false;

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

    if (swap_chain) {
        (void)swap_chain->SetFullscreenState(FALSE, nullptr);
    }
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
    last_cam_near_z = 0.1f;
    last_cam_far_z = 200.0f;
    last_cam_view_proj = Mat4::identity();
    last_cam_pos = {};
    has_last_3d_cam = false;
    debug_view_mode = DebugViewMode::Lit;
    wireframe_3d = false;
    stats = {};
}

// ============================================================================
// Device & Pipeline Initialization
// ============================================================================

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

    if (use_window && impl_->swap_chain) {
        ComPtr<IDXGIDevice> dxgi_device;
        ComPtr<IDXGIAdapter> dxgi_adapter;
        ComPtr<IDXGIFactory> dxgi_factory;
        if (SUCCEEDED(impl_->device.As(&dxgi_device)) &&
            SUCCEEDED(dxgi_device->GetAdapter(dxgi_adapter.GetAddressOf())) &&
            SUCCEEDED(dxgi_adapter->GetParent(__uuidof(IDXGIFactory),
                                              reinterpret_cast<void**>(dxgi_factory.GetAddressOf())))) {
            (void)dxgi_factory->MakeWindowAssociation(static_cast<HWND>(config.native_hwnd),
                                                      DXGI_MWA_NO_ALT_ENTER);
        }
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

    // Compile 3D mesh, instanced mesh, shadow, skybox, billboard, and water shaders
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
        {"INST_PARAMS", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, static_cast<UINT>(offsetof(GpuBillboard3D, emissive)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
        {"INST_UVRECT", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, static_cast<UINT>(offsetof(GpuBillboard3D, u0)), D3D11_INPUT_PER_INSTANCE_DATA, 1},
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

    // 3072x1024 D32_FLOAT 3-cascade directional shadow atlas + PCF comparison sampler
    {
        D3D11_TEXTURE2D_DESC smd{};
        smd.Width = kShadowAtlasWidth;
        smd.Height = kShadowAtlasHeight;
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

    rast.CullMode = D3D11_CULL_FRONT;
    rast.FrontCounterClockwise = FALSE;
    if (FAILED(impl_->device->CreateRasterizerState(&rast, impl_->rast_cull_front.GetAddressOf()))) {
        out_error = "Failed to create front-cull rasterizer state.";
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

    D3D11_RASTERIZER_DESC rast_shadow{};
    rast_shadow.FillMode = D3D11_FILL_SOLID;
    rast_shadow.CullMode = D3D11_CULL_BACK;
    rast_shadow.FrontCounterClockwise = FALSE;
    rast_shadow.DepthBias = 1000;
    rast_shadow.DepthBiasClamp = 0.01f;
    rast_shadow.SlopeScaledDepthBias = 1.5f;
    rast_shadow.DepthClipEnable = TRUE;
    if (FAILED(impl_->device->CreateRasterizerState(&rast_shadow, impl_->rast_shadow.GetAddressOf()))) {
        out_error = "Failed to create shadow rasterizer state.";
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

    if (!detail::v105::init_resources(impl_.get(), out_error)) {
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
    if (new_width == 0u || new_width > kMaxRenderTargetDim ||
        new_height == 0u || new_height > kMaxRenderTargetDim) {
        out_error = "Invalid resize dimensions (must be 1..16384).";
        return false;
    }

    if (impl_->gpu_timer_active && impl_->gpu_timer_supported) {
        const u32 slot = impl_->gpu_timer_active_slot;
        impl_->context->End(impl_->query_ts_end[slot].Get());
        impl_->context->End(impl_->query_disjoint[slot].Get());
        impl_->gpu_timer_active = false;
        ++impl_->query_frame_count;
    }

    auto fail_resize = [&]() {
        impl_->release_size_dependent_targets();
        if (impl_->context) {
            impl_->context->ClearState();
            impl_->context->Flush();
        }
        impl_->pending_texts.clear();
        impl_->pending_ui_rects.clear();
        impl_->pending_ui_tri_batches.clear();
        impl_->pending_ui_tris.clear();
        impl_->pending_hud_cmds.clear();
        impl_->spot_lights_3d.clear();
        impl_->shadow_map_valid = false;
        impl_->gpu_timer_active = false;
        impl_->initialized = false;
        impl_->width = 0u;
        impl_->height = 0u;
        impl_->vp_x = 0u;
        impl_->vp_y = 0u;
        impl_->vp_width = 0u;
        impl_->vp_height = 0u;
        impl_->bloom_width = 0u;
        impl_->bloom_height = 0u;
        impl_->bloom_q_width = 0u;
        impl_->bloom_q_height = 0u;
        impl_->frame_finalized = true;
    };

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
            fail_resize();
            out_error = hr_message("IDXGISwapChain::ResizeBuffers failed", hr);
            return false;
        }
    }

    if (!impl_->create_size_dependent_targets(new_width, new_height, out_error)) {
        fail_resize();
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

// ============================================================================
// Frame Begin, Viewport, Post-FX Bloom Composite & Present
// ============================================================================

void Dx11Renderer::begin_frame(f32 clear_r, f32 clear_g, f32 clear_b) {
    if (!is_initialized()) {
        return;
    }
    impl_->unbind_ps_srvs();
    detail::v105::unbind_spot_shadow_srv(impl_.get());
    detail::v105::reset_frame(impl_.get());
    impl_->spot_lights_3d.clear();
    impl_->pending_texts.clear();
    impl_->pending_ui_rects.clear();
    impl_->pending_ui_tri_batches.clear();
    impl_->pending_ui_tris.clear();
    impl_->pending_hud_cmds.clear();
    impl_->last_cam_near_z = 0.1f;
    impl_->last_cam_far_z = 200.0f;
    impl_->has_last_3d_cam = false;
    impl_->active_shadow_cascades = 1u;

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

void Dx11Renderer::end_frame() {
    if (!is_initialized() || impl_->frame_finalized) {
        return;
    }

    auto* ctx = impl_->context.Get();
    impl_->unbind_ps_srvs();
    detail::v105::unbind_spot_shadow_srv(impl_.get());

    const bool debug_bypass = (impl_->debug_view_mode == DebugViewMode::Depth ||
                               impl_->debug_view_mode == DebugViewMode::WorldNormal);

    // Update PostCB
    PostCB post_cb_data{};
    post_cb_data.time_sec = impl_->post_cfg.time_sec;
    post_cb_data.exposure = impl_->post_cfg.exposure;
    post_cb_data.bloom_intensity = impl_->post_cfg.bloom_intensity;
    post_cb_data.vignette = impl_->post_cfg.vignette;
    post_cb_data.inv_width = 1.0f / static_cast<f32>(std::max(impl_->width, 1u));
    post_cb_data.inv_height = 1.0f / static_cast<f32>(std::max(impl_->height, 1u));
    post_cb_data.bloom_threshold = impl_->post_cfg.bloom_threshold;
    post_cb_data.enable_bloom = (impl_->post_cfg.enable_bloom && !debug_bypass) ? 1.0f : 0.0f;
    post_cb_data.ssao_strength = impl_->post_cfg.ssao_strength;
    post_cb_data.saturation = impl_->post_cfg.saturation;
    post_cb_data.contrast = impl_->post_cfg.contrast;
    post_cb_data.temperature = impl_->post_cfg.temperature;
    post_cb_data.chromatic_aberration = impl_->post_cfg.chromatic_aberration;
    post_cb_data.film_grain = impl_->post_cfg.film_grain;
    post_cb_data.pad0 = debug_bypass ? 1.0f : 0.0f;
    post_cb_data.sharpen_strength = debug_bypass ? 0.0f : std::clamp(impl_->post_cfg.sharpen_strength, 0.0f, 1.0f);
    post_cb_data.cam_near_z = impl_->last_cam_near_z;
    post_cb_data.cam_far_z = impl_->last_cam_far_z;
    post_cb_data.tonemap_mode = debug_bypass
        ? 0.0f
        : static_cast<f32>(static_cast<u32>(impl_->post_cfg.tonemap_mode));
    post_cb_data.dof_focus_dist = debug_bypass ? 0.0f : std::max(impl_->post_cfg.dof_focus_dist, 0.0f);
    post_cb_data.dof_aperture = debug_bypass ? 0.0f : std::clamp(impl_->post_cfg.dof_aperture, 0.0f, 1.0f);
    post_cb_data.god_rays_intensity = debug_bypass ? 0.0f : std::clamp(impl_->post_cfg.god_rays_intensity, 0.0f, 1.0f);

    // Project directional sun vector through the last 3D camera to locate radial god-ray origin.
    if (!debug_bypass && impl_->has_last_3d_cam && (impl_->skybox_3d.enabled || impl_->dir_light_cfg.enabled)) {
        const Vec3 sun_dir = vec3_normalize(impl_->skybox_3d.enabled ? impl_->skybox_3d.sun_dir : impl_->dir_light_cfg.dir);
        const Vec3 sun_world{
            impl_->last_cam_pos.x + sun_dir.x * 500.0f,
            impl_->last_cam_pos.y + sun_dir.y * 500.0f,
            impl_->last_cam_pos.z + sun_dir.z * 500.0f,
        };
        const f32* m = impl_->last_cam_view_proj.m;
        const f32 clip_x = sun_world.x * m[0] + sun_world.y * m[4] + sun_world.z * m[8] + m[12];
        const f32 clip_y = sun_world.x * m[1] + sun_world.y * m[5] + sun_world.z * m[9] + m[13];
        const f32 clip_w = sun_world.x * m[3] + sun_world.y * m[7] + sun_world.z * m[11] + m[15];
        if (clip_w > 0.001f) {
            const f32 ndc_x = clip_x / clip_w;
            const f32 ndc_y = clip_y / clip_w;
            post_cb_data.sun_screen_x = ndc_x * 0.5f + 0.5f;
            post_cb_data.sun_screen_y = 0.5f - ndc_y * 0.5f;
            const f32 off_x = std::max(0.0f, std::fabs(ndc_x) - 1.0f);
            const f32 off_y = std::max(0.0f, std::fabs(ndc_y) - 1.0f);
            post_cb_data.sun_visible = std::clamp(1.0f - (off_x + off_y) * 0.8f, 0.0f, 1.0f);
        }
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(ctx->Map(impl_->post_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        std::memcpy(mapped.pData, &post_cb_data, sizeof(post_cb_data));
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

    // Passes 1-3: Half-resolution Bloom (Bright-Pass + Horizontal & Vertical 9-tap Gaussian Blur)
    if (impl_->post_cfg.enable_bloom && !debug_bypass) {
        D3D11_VIEWPORT bloom_half_vp{};
        bloom_half_vp.Width = static_cast<f32>(impl_->bloom_width);
        bloom_half_vp.Height = static_cast<f32>(impl_->bloom_height);
        bloom_half_vp.MinDepth = 0.0f;
        bloom_half_vp.MaxDepth = 1.0f;
        ctx->RSSetViewports(1u, &bloom_half_vp);

        // Pass 1: Bright-pass (hdr_srv -> bloom_a_rtv)
        ID3D11RenderTargetView* bloom_a_rtv = impl_->bloom_a_rtv.Get();
        ctx->OMSetRenderTargets(1u, &bloom_a_rtv, nullptr);
        ID3D11ShaderResourceView* hdr_srv = impl_->hdr_srv.Get();
        ctx->PSSetShaderResources(0u, 1u, &hdr_srv);
        ctx->PSSetShader(impl_->bloom_bright_ps.Get(), nullptr, 0u);
        ctx->Draw(3u, 0u);
        impl_->unbind_ps_srvs();

        // Pass 2: Horizontal blur (bloom_a_srv -> bloom_b_rtv)
        BlurCB blur_cb_data{};
        blur_cb_data.dir_x = 1.0f;
        blur_cb_data.dir_y = 0.0f;
        blur_cb_data.inv_bloom_w = 1.0f / static_cast<f32>(std::max(impl_->bloom_width, 1u));
        blur_cb_data.inv_bloom_h = 1.0f / static_cast<f32>(std::max(impl_->bloom_height, 1u));
        if (SUCCEEDED(ctx->Map(impl_->blur_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &blur_cb_data, sizeof(blur_cb_data));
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
        blur_cb_data.dir_x = 0.0f;
        blur_cb_data.dir_y = 1.0f;
        if (SUCCEEDED(ctx->Map(impl_->blur_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &blur_cb_data, sizeof(blur_cb_data));
            ctx->Unmap(impl_->blur_cb.Get(), 0u);
        }
        ctx->OMSetRenderTargets(1u, &bloom_a_rtv, nullptr);
        ID3D11ShaderResourceView* bloom_b_srv = impl_->bloom_b_srv.Get();
        ctx->PSSetShaderResources(0u, 1u, &bloom_b_srv);
        ctx->Draw(3u, 0u);
        impl_->unbind_ps_srvs();

        // Passes 3b-3c: Quarter-resolution Bloom (downsample half -> quarter + H/V 9-tap Gaussian blur)
        D3D11_VIEWPORT bloom_quarter_vp{};
        bloom_quarter_vp.Width = static_cast<f32>(impl_->bloom_q_width);
        bloom_quarter_vp.Height = static_cast<f32>(impl_->bloom_q_height);
        bloom_quarter_vp.MinDepth = 0.0f;
        bloom_quarter_vp.MaxDepth = 1.0f;
        ctx->RSSetViewports(1u, &bloom_quarter_vp);

        // Pass 3b: Downsample + Horizontal blur (bloom_a_srv -> bloom_q_b_rtv)
        blur_cb_data.dir_x = 1.0f;
        blur_cb_data.dir_y = 0.0f;
        blur_cb_data.inv_bloom_w = 1.0f / static_cast<f32>(std::max(impl_->bloom_q_width, 1u));
        blur_cb_data.inv_bloom_h = 1.0f / static_cast<f32>(std::max(impl_->bloom_q_height, 1u));
        if (SUCCEEDED(ctx->Map(impl_->blur_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &blur_cb_data, sizeof(blur_cb_data));
            ctx->Unmap(impl_->blur_cb.Get(), 0u);
        }
        ID3D11RenderTargetView* bloom_q_b_rtv = impl_->bloom_q_b_rtv.Get();
        ctx->OMSetRenderTargets(1u, &bloom_q_b_rtv, nullptr);
        ctx->PSSetShaderResources(0u, 1u, &bloom_a_srv);
        ctx->Draw(3u, 0u);
        impl_->unbind_ps_srvs();

        // Pass 3c: Vertical blur (bloom_q_b_srv -> bloom_q_a_rtv)
        blur_cb_data.dir_x = 0.0f;
        blur_cb_data.dir_y = 1.0f;
        if (SUCCEEDED(ctx->Map(impl_->blur_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &blur_cb_data, sizeof(blur_cb_data));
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
    D3D11_VIEWPORT output_vp{};
    output_vp.Width = static_cast<f32>(impl_->width);
    output_vp.Height = static_cast<f32>(impl_->height);
    output_vp.MinDepth = 0.0f;
    output_vp.MaxDepth = 1.0f;
    ctx->RSSetViewports(1u, &output_vp);

    ID3D11RenderTargetView* rtv = impl_->rtv.Get();
    ctx->OMSetRenderTargets(1u, &rtv, nullptr);
    ID3D11ShaderResourceView* comp_srvs[4] = {
        impl_->hdr_srv.Get(),
        impl_->bloom_a_srv.Get(),
        impl_->depth_srv.Get(),
        impl_->bloom_q_a_srv.Get(),
    };
    ID3D11SamplerState* comp_samps[2] = {
        impl_->sampler_linear_clamp.Get(),
        impl_->sampler_point_clamp.Get(),
    };
    ctx->PSSetShaderResources(0u, 4u, comp_srvs);
    ctx->PSSetSamplers(0u, 2u, comp_samps);
    detail::v105::bind_post_extras(impl_.get(), debug_bypass);
    ctx->PSSetShader(
        (impl_->custom_post_ps && !debug_bypass) ? impl_->custom_post_ps.Get() : impl_->default_post_ps.Get(),
        nullptr,
        0u);
    ctx->Draw(3u, 0u);
    impl_->unbind_ps_srvs();

    // Pass 5: Crisp HUD UI rects + bitmap text overlay.
    // Drawn post-tonemap and post-bloom so UI stays sharp and preserves exact
    // HudCmd submission order (consecutive runs of the same kind/texture batch).
    impl_->draw_pending_hud();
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

#else  // !GEAI_PLATFORM_WINDOWS

// ============================================================================
// Non-Windows Lifecycle Stubs
// ============================================================================

bool Dx11Renderer::init(const GpuConfig& /*config*/, std::string& out_error) {
    out_error = "DirectX 11 renderer is only available on Windows.";
    return false;
}

bool Dx11Renderer::resize(u32 /*new_width*/, u32 /*new_height*/, std::string& out_error) {
    out_error = "DirectX 11 renderer is only available on Windows.";
    return false;
}

void Dx11Renderer::shutdown() {}

void Dx11Renderer::begin_frame(f32 /*clear_r*/, f32 /*clear_g*/, f32 /*clear_b*/) {}
void Dx11Renderer::set_viewport(u32 /*x*/, u32 /*y*/, u32 /*w*/, u32 /*h*/) {}
void Dx11Renderer::reset_viewport() {}
void Dx11Renderer::end_frame() {}

bool Dx11Renderer::present(bool /*vsync*/) {
    return false;
}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace geai::gpu
