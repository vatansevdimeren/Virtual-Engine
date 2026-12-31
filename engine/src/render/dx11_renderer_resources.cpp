#include "dx11_internal.hpp"

#if GEAI_PLATFORM_WINDOWS
    #include <objbase.h>
    #include <wincodec.h>

    #pragma comment(lib, "ole32.lib")
    #pragma comment(lib, "windowscodecs.lib")
#endif

namespace geai::gpu {

#if GEAI_PLATFORM_WINDOWS

namespace {

// ============================================================================
// WIC In-Memory Image Decoding Helpers
// ============================================================================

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

}  // namespace

// ============================================================================
// Custom HLSL Shader Compilation
// ============================================================================

bool Dx11Renderer::validate_hlsl_source(const std::string& hlsl_source,
                                        const std::string& entry_point,
                                        const std::string& profile,
                                        std::string& out_error) {
    ComPtr<ID3DBlob> bytecode;
    return compile_hlsl_blob(hlsl_source, entry_point.c_str(), profile.c_str(), bytecode, out_error);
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
    const char* profile =
        (impl_->device->GetFeatureLevel() >= D3D_FEATURE_LEVEL_11_0) ? "ps_5_0" : "ps_4_0";
    if (!compile_hlsl_blob(hlsl_source, "main", profile, ps_blob, out_compiler_error)) {
        return false;
    }
    ComPtr<ID3D11PixelShader> new_ps;
    const HRESULT hr = impl_->device->CreatePixelShader(ps_blob->GetBufferPointer(),
                                                        ps_blob->GetBufferSize(),
                                                        nullptr,
                                                        new_ps.GetAddressOf());
    if (FAILED(hr)) {
        out_compiler_error = hr_message(std::string("CreatePixelShader (post ").append(profile).append(") failed").c_str(), hr);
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

// ============================================================================
// GPU Texture Upload, Mipmap Generation & Destruction
// ============================================================================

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

// ============================================================================
// Headless RGB24 Readback & PNG Screenshot Export
// ============================================================================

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

// ============================================================================
// Non-Windows Shader, Texture & Readback Stubs
// ============================================================================

bool Dx11Renderer::validate_hlsl_source(const std::string& /*hlsl_source*/,
                                        const std::string& /*entry_point*/,
                                        const std::string& /*profile*/,
                                        std::string& out_error) {
    out_error = "DirectX 11 HLSL compiler is only available on Windows.";
    return false;
}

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

bool Dx11Renderer::readback_rgb24(std::vector<u8>& /*out_rgb24*/) {
    return false;
}

bool Dx11Renderer::save_png(const std::string& /*path_utf8*/) {
    return false;
}

#endif  // GEAI_PLATFORM_WINDOWS

// ============================================================================
// Additional Procedural 3D Primitives (cross-platform, CW winding in LH)
// ============================================================================

void build_cone_mesh(f32 radius,
                     f32 height,
                     u32 segments,
                     f32 r,
                     f32 g,
                     f32 b,
                     std::vector<MeshVertex3D>& out_v,
                     std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();

    const u32 segs = std::clamp(segments, 3u, 512u);
    const f32 rad = std::max(radius, 1e-4f);
    const f32 h = std::max(height, 1e-4f);
    const f32 hh = h * 0.5f;
    const f32 slant_len = std::sqrt(rad * rad + h * h);
    const f32 ny = rad / slant_len;
    const f32 nr = h / slant_len;

    // Side surface: apex + base ring pairs for smooth slant normals
    for (u32 s = 0u; s < segs; ++s) {
        const f32 u0 = static_cast<f32>(s) / static_cast<f32>(segs);
        const f32 u1 = static_cast<f32>(s + 1u) / static_cast<f32>(segs);
        const f32 t0 = 2.0f * kPi * u0;
        const f32 t1 = 2.0f * kPi * u1;
        const f32 tm = 0.5f * (t0 + t1);
        const f32 c0 = std::cos(t0), s0 = std::sin(t0);
        const f32 c1 = std::cos(t1), s1 = std::sin(t1);
        const f32 cm = std::cos(tm), sm = std::sin(tm);

        const u32 base = static_cast<u32>(out_v.size());
        out_v.push_back(MeshVertex3D{0.0f, hh, 0.0f, cm * nr, ny, sm * nr, r, g, b, 1.0f, 0.5f * (u0 + u1), 0.0f});
        out_v.push_back(MeshVertex3D{c1 * rad, -hh, s1 * rad, c1 * nr, ny, s1 * nr, r, g, b, 1.0f, u1, 1.0f});
        out_v.push_back(MeshVertex3D{c0 * rad, -hh, s0 * rad, c0 * nr, ny, s0 * nr, r, g, b, 1.0f, u0, 1.0f});
        out_i.push_back(base + 0u);
        out_i.push_back(base + 1u);
        out_i.push_back(base + 2u);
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

void build_capsule_mesh(f32 radius,
                        f32 cylinder_height,
                        u32 rings,
                        u32 segments,
                        f32 r,
                        f32 g,
                        f32 b,
                        std::vector<MeshVertex3D>& out_v,
                        std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();

    const u32 n_rings = std::clamp(rings, 3u, 512u);
    const u32 half_rings = std::max(n_rings / 2u, 2u);
    const u32 n_sectors = std::clamp(segments, 3u, 512u);
    const f32 rad = std::max(radius, 1e-4f);
    const f32 ch = std::max(cylinder_height, 0.0f);
    const f32 half_ch = ch * 0.5f;
    const f32 total_h = std::max(ch + 2.0f * rad, 1e-4f);
    const u32 total_rows = (half_rings + 1u) * 2u;

    out_v.reserve(static_cast<usize>(total_rows) * static_cast<usize>(n_sectors + 1u));
    out_i.reserve(static_cast<usize>(total_rows - 1u) * static_cast<usize>(n_sectors) * 6u);

    auto push_ring = [&](f32 phi, f32 y_center) {
        const f32 sin_phi = std::sin(phi);
        const f32 cos_phi = std::cos(phi);
        const f32 py = y_center + cos_phi * rad;
        const f32 v = std::clamp(0.5f - (py / total_h), 0.0f, 1.0f);
        for (u32 si = 0u; si <= n_sectors; ++si) {
            const f32 u = static_cast<f32>(si) / static_cast<f32>(n_sectors);
            const f32 theta = 2.0f * kPi * u;
            const f32 nx = sin_phi * std::cos(theta);
            const f32 ny = cos_phi;
            const f32 nz = sin_phi * std::sin(theta);
            out_v.push_back(MeshVertex3D{
                nx * rad,
                py,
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
    };

    // Top hemisphere (phi: 0 .. pi/2)
    for (u32 ri = 0u; ri <= half_rings; ++ri) {
        const f32 phi = (kPi * 0.5f) * (static_cast<f32>(ri) / static_cast<f32>(half_rings));
        push_ring(phi, half_ch);
    }
    // Bottom hemisphere (phi: pi/2 .. pi)
    for (u32 ri = 0u; ri <= half_rings; ++ri) {
        const f32 phi = (kPi * 0.5f) + (kPi * 0.5f) * (static_cast<f32>(ri) / static_cast<f32>(half_rings));
        push_ring(phi, -half_ch);
    }

    const u32 stride = n_sectors + 1u;
    for (u32 ri = 0u; ri + 1u < total_rows; ++ri) {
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

void build_torus_mesh(f32 major_radius,
                      f32 minor_radius,
                      u32 major_segments,
                      u32 minor_segments,
                      f32 r,
                      f32 g,
                      f32 b,
                      std::vector<MeshVertex3D>& out_v,
                      std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();

    const u32 maj_s = std::clamp(major_segments, 3u, 512u);
    const u32 min_s = std::clamp(minor_segments, 3u, 512u);
    const f32 R = std::max(major_radius, 1e-4f);
    const f32 mr = std::max(minor_radius, 1e-4f);

    out_v.reserve(static_cast<usize>(maj_s + 1u) * static_cast<usize>(min_s + 1u));
    out_i.reserve(static_cast<usize>(maj_s) * static_cast<usize>(min_s) * 6u);

    for (u32 i = 0u; i <= maj_s; ++i) {
        const f32 u = static_cast<f32>(i) / static_cast<f32>(maj_s);
        const f32 theta = 2.0f * kPi * u;
        const f32 ct = std::cos(theta);
        const f32 st = std::sin(theta);

        for (u32 j = 0u; j <= min_s; ++j) {
            const f32 v = static_cast<f32>(j) / static_cast<f32>(min_s);
            const f32 phi = 2.0f * kPi * v;
            const f32 cp = std::cos(phi);
            const f32 sp = std::sin(phi);

            const f32 ring_r = R + mr * cp;
            out_v.push_back(MeshVertex3D{
                ring_r * ct,
                mr * sp,
                ring_r * st,
                cp * ct,
                sp,
                cp * st,
                r,
                g,
                b,
                1.0f,
                u,
                v,
            });
        }
    }

    const u32 stride = min_s + 1u;
    for (u32 i = 0u; i < maj_s; ++i) {
        for (u32 j = 0u; j < min_s; ++j) {
            const u32 a = i * stride + j;
            const u32 b_idx = (i + 1u) * stride + j;
            const u32 c = (i + 1u) * stride + (j + 1u);
            const u32 d = i * stride + (j + 1u);

            out_i.push_back(a);
            out_i.push_back(d);
            out_i.push_back(c);

            out_i.push_back(a);
            out_i.push_back(c);
            out_i.push_back(b_idx);
        }
    }
}

void build_wedge_mesh(f32 width,
                      f32 height,
                      f32 depth,
                      f32 r,
                      f32 g,
                      f32 b,
                      std::vector<MeshVertex3D>& out_v,
                      std::vector<u32>& out_i) {
    out_v.clear();
    out_i.clear();
    out_v.reserve(18u);
    out_i.reserve(24u);

    const f32 hw = std::max(width, 1e-4f) * 0.5f;
    const f32 hh = std::max(height, 1e-4f) * 0.5f;
    const f32 hd = std::max(depth, 1e-4f) * 0.5f;
    const Vec3 slope_n = vec3_normalize({0.0f, depth, -height});

    auto push_quad = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, Vec3 n) {
        const u32 base = static_cast<u32>(out_v.size());
        out_v.push_back(MeshVertex3D{p0.x, p0.y, p0.z, n.x, n.y, n.z, r, g, b, 1.0f, 0.0f, 1.0f});
        out_v.push_back(MeshVertex3D{p1.x, p1.y, p1.z, n.x, n.y, n.z, r, g, b, 1.0f, 0.0f, 0.0f});
        out_v.push_back(MeshVertex3D{p2.x, p2.y, p2.z, n.x, n.y, n.z, r, g, b, 1.0f, 1.0f, 0.0f});
        out_v.push_back(MeshVertex3D{p3.x, p3.y, p3.z, n.x, n.y, n.z, r, g, b, 1.0f, 1.0f, 1.0f});
        out_i.push_back(base + 0u);
        out_i.push_back(base + 1u);
        out_i.push_back(base + 2u);
        out_i.push_back(base + 0u);
        out_i.push_back(base + 2u);
        out_i.push_back(base + 3u);
    };

    auto push_tri = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 n, f32 u0, f32 v0, f32 u1, f32 v1, f32 u2, f32 v2) {
        const u32 base = static_cast<u32>(out_v.size());
        out_v.push_back(MeshVertex3D{p0.x, p0.y, p0.z, n.x, n.y, n.z, r, g, b, 1.0f, u0, v0});
        out_v.push_back(MeshVertex3D{p1.x, p1.y, p1.z, n.x, n.y, n.z, r, g, b, 1.0f, u1, v1});
        out_v.push_back(MeshVertex3D{p2.x, p2.y, p2.z, n.x, n.y, n.z, r, g, b, 1.0f, u2, v2});
        out_i.push_back(base + 0u);
        out_i.push_back(base + 1u);
        out_i.push_back(base + 2u);
    };

    // Bottom (-Y)
    push_quad({-hw, -hh, hd}, {-hw, -hh, -hd}, {hw, -hh, -hd}, {hw, -hh, hd}, {0.0f, -1.0f, 0.0f});
    // Back vertical (+Z)
    push_quad({hw, -hh, hd}, {hw, hh, hd}, {-hw, hh, hd}, {-hw, -hh, hd}, {0.0f, 0.0f, 1.0f});
    // Top ramp slope (rises from -Z bottom to +Z top)
    push_quad({-hw, -hh, -hd}, {-hw, hh, hd}, {hw, hh, hd}, {hw, -hh, -hd}, slope_n);
    // Left side (-X)
    push_tri({-hw, -hh, hd}, {-hw, hh, hd}, {-hw, -hh, -hd}, {-1.0f, 0.0f, 0.0f}, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    // Right side (+X)
    push_tri({hw, -hh, -hd}, {hw, hh, hd}, {hw, -hh, hd}, {1.0f, 0.0f, 0.0f}, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f);
}

}  // namespace geai::gpu
