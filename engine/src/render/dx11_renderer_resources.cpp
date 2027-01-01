#include "dx11_internal.hpp"

// ============================================================================
// dx11_renderer_resources.cpp — Shaders, Textures, Readback & 3D Primitives
// ============================================================================
// Handles:
//   - WIC in-memory PNG decoding (COM-guarded).
//   - Custom 2D and post-process HLSL compilation/validation.
//   - GPU RGBA8 texture creation, optional mipmap generation, and teardown.
//   - Headless RGB24 staging readback and PNG export.
//   - Cross-platform procedural 3D primitives (cone, capsule, torus, wedge)
//     using left-handed Y-up coordinates and clockwise (CW) front-face winding.
// ============================================================================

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
    if (!is_initialized() || !impl_->rt_tex) {
        return false;
    }
    if (!impl_->staging_tex) {
        D3D11_TEXTURE2D_DESC st_desc{};
        st_desc.Width = impl_->width;
        st_desc.Height = impl_->height;
        st_desc.MipLevels = 1u;
        st_desc.ArraySize = 1u;
        st_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        st_desc.SampleDesc.Count = 1u;
        st_desc.Usage = D3D11_USAGE_STAGING;
        st_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(impl_->device->CreateTexture2D(&st_desc, nullptr, impl_->staging_tex.GetAddressOf()))) {
            return false;
        }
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

    const u32 clamped_segments = std::clamp(segments, 3u, 512u);
    const f32 clamped_radius = std::max(radius, 1e-4f);
    const f32 clamped_height = std::max(height, 1e-4f);
    const f32 half_height = clamped_height * 0.5f;
    const f32 slant_len = std::sqrt(clamped_radius * clamped_radius + clamped_height * clamped_height);
    const f32 normal_y = clamped_radius / slant_len;
    const f32 normal_radial = clamped_height / slant_len;

    // Side surface: apex + base ring pairs for smooth slant normals (CW in LH)
    for (u32 segment_index = 0u; segment_index < clamped_segments; ++segment_index) {
        const f32 u0 = static_cast<f32>(segment_index) / static_cast<f32>(clamped_segments);
        const f32 u1 = static_cast<f32>(segment_index + 1u) / static_cast<f32>(clamped_segments);
        const f32 angle0 = 2.0f * kPi * u0;
        const f32 angle1 = 2.0f * kPi * u1;
        const f32 angle_mid = 0.5f * (angle0 + angle1);
        const f32 cos0 = std::cos(angle0), sin0 = std::sin(angle0);
        const f32 cos1 = std::cos(angle1), sin1 = std::sin(angle1);
        const f32 cos_mid = std::cos(angle_mid), sin_mid = std::sin(angle_mid);

        const u32 base = static_cast<u32>(out_v.size());
        out_v.push_back(MeshVertex3D{0.0f, half_height, 0.0f, cos_mid * normal_radial, normal_y, sin_mid * normal_radial, r, g, b, 1.0f, 0.5f * (u0 + u1), 0.0f});
        out_v.push_back(MeshVertex3D{cos1 * clamped_radius, -half_height, sin1 * clamped_radius, cos1 * normal_radial, normal_y, sin1 * normal_radial, r, g, b, 1.0f, u1, 1.0f});
        out_v.push_back(MeshVertex3D{cos0 * clamped_radius, -half_height, sin0 * clamped_radius, cos0 * normal_radial, normal_y, sin0 * normal_radial, r, g, b, 1.0f, u0, 1.0f});
        out_i.push_back(base + 0u);
        out_i.push_back(base + 1u);
        out_i.push_back(base + 2u);
    }

    // Bottom cap (-Y)
    const u32 bot_center = static_cast<u32>(out_v.size());
    out_v.push_back(MeshVertex3D{0.0f, -half_height, 0.0f, 0.0f, -1.0f, 0.0f, r, g, b, 1.0f, 0.5f, 0.5f});
    for (u32 segment_index = 0u; segment_index <= clamped_segments; ++segment_index) {
        const f32 angle = 2.0f * kPi * (static_cast<f32>(segment_index) / static_cast<f32>(clamped_segments));
        const f32 cos_angle = std::cos(angle);
        const f32 sin_angle = std::sin(angle);
        out_v.push_back(MeshVertex3D{cos_angle * clamped_radius, -half_height, sin_angle * clamped_radius, 0.0f, -1.0f, 0.0f, r, g, b, 1.0f, 0.5f + 0.5f * cos_angle, 0.5f - 0.5f * sin_angle});
    }
    for (u32 segment_index = 0u; segment_index < clamped_segments; ++segment_index) {
        out_i.push_back(bot_center);
        out_i.push_back(bot_center + 1u + segment_index);
        out_i.push_back(bot_center + 1u + segment_index + 1u);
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

    const u32 clamped_rings = std::clamp(rings, 3u, 512u);
    const u32 half_rings = std::max(clamped_rings / 2u, 2u);
    const u32 clamped_segments = std::clamp(segments, 3u, 512u);
    const f32 clamped_radius = std::max(radius, 1e-4f);
    const f32 clamped_cyl_height = std::max(cylinder_height, 0.0f);
    const f32 half_cyl_height = clamped_cyl_height * 0.5f;
    const f32 total_height = std::max(clamped_cyl_height + 2.0f * clamped_radius, 1e-4f);
    const u32 total_rows = (half_rings + 1u) * 2u;

    out_v.reserve(static_cast<usize>(total_rows) * static_cast<usize>(clamped_segments + 1u));
    out_i.reserve(static_cast<usize>(total_rows - 1u) * static_cast<usize>(clamped_segments) * 6u);

    auto push_ring = [&](f32 phi, f32 y_center) {
        const f32 sin_phi = std::sin(phi);
        const f32 cos_phi = std::cos(phi);
        const f32 py = y_center + cos_phi * clamped_radius;
        const f32 v = std::clamp(0.5f - (py / total_height), 0.0f, 1.0f);
        for (u32 segment_index = 0u; segment_index <= clamped_segments; ++segment_index) {
            const f32 u = static_cast<f32>(segment_index) / static_cast<f32>(clamped_segments);
            const f32 theta = 2.0f * kPi * u;
            const f32 nx = sin_phi * std::cos(theta);
            const f32 ny = cos_phi;
            const f32 nz = sin_phi * std::sin(theta);
            out_v.push_back(MeshVertex3D{
                nx * clamped_radius,
                py,
                nz * clamped_radius,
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
    for (u32 ring_index = 0u; ring_index <= half_rings; ++ring_index) {
        const f32 phi = (kPi * 0.5f) * (static_cast<f32>(ring_index) / static_cast<f32>(half_rings));
        push_ring(phi, half_cyl_height);
    }
    // Bottom hemisphere (phi: pi/2 .. pi)
    for (u32 ring_index = 0u; ring_index <= half_rings; ++ring_index) {
        const f32 phi = (kPi * 0.5f) + (kPi * 0.5f) * (static_cast<f32>(ring_index) / static_cast<f32>(half_rings));
        push_ring(phi, -half_cyl_height);
    }

    const u32 stride = clamped_segments + 1u;
    for (u32 ring_index = 0u; ring_index + 1u < total_rows; ++ring_index) {
        for (u32 segment_index = 0u; segment_index < clamped_segments; ++segment_index) {
            const u32 top_left = ring_index * stride + segment_index;
            const u32 top_right = top_left + 1u;
            const u32 bottom_right = (ring_index + 1u) * stride + segment_index + 1u;
            const u32 bottom_left = (ring_index + 1u) * stride + segment_index;

            out_i.push_back(top_left);
            out_i.push_back(top_right);
            out_i.push_back(bottom_right);

            out_i.push_back(top_left);
            out_i.push_back(bottom_right);
            out_i.push_back(bottom_left);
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

    const u32 clamped_major = std::clamp(major_segments, 3u, 512u);
    const u32 clamped_minor = std::clamp(minor_segments, 3u, 512u);
    const f32 clamped_major_radius = std::max(major_radius, 1e-4f);
    const f32 clamped_minor_radius = std::max(minor_radius, 1e-4f);

    out_v.reserve(static_cast<usize>(clamped_major + 1u) * static_cast<usize>(clamped_minor + 1u));
    out_i.reserve(static_cast<usize>(clamped_major) * static_cast<usize>(clamped_minor) * 6u);

    for (u32 major_index = 0u; major_index <= clamped_major; ++major_index) {
        const f32 u = static_cast<f32>(major_index) / static_cast<f32>(clamped_major);
        const f32 theta = 2.0f * kPi * u;
        const f32 cos_theta = std::cos(theta);
        const f32 sin_theta = std::sin(theta);

        for (u32 minor_index = 0u; minor_index <= clamped_minor; ++minor_index) {
            const f32 v = static_cast<f32>(minor_index) / static_cast<f32>(clamped_minor);
            const f32 phi = 2.0f * kPi * v;
            const f32 cos_phi = std::cos(phi);
            const f32 sin_phi = std::sin(phi);

            const f32 ring_radius = clamped_major_radius + clamped_minor_radius * cos_phi;
            out_v.push_back(MeshVertex3D{
                ring_radius * cos_theta,
                clamped_minor_radius * sin_phi,
                ring_radius * sin_theta,
                cos_phi * cos_theta,
                sin_phi,
                cos_phi * sin_theta,
                r,
                g,
                b,
                1.0f,
                u,
                v,
            });
        }
    }

    const u32 stride = clamped_minor + 1u;
    for (u32 major_index = 0u; major_index < clamped_major; ++major_index) {
        for (u32 minor_index = 0u; minor_index < clamped_minor; ++minor_index) {
            const u32 i0 = major_index * stride + minor_index;
            const u32 i1 = (major_index + 1u) * stride + minor_index;
            const u32 i2 = (major_index + 1u) * stride + (minor_index + 1u);
            const u32 i3 = major_index * stride + (minor_index + 1u);

            out_i.push_back(i0);
            out_i.push_back(i3);
            out_i.push_back(i2);

            out_i.push_back(i0);
            out_i.push_back(i2);
            out_i.push_back(i1);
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

    const f32 half_width = std::max(width, 1e-4f) * 0.5f;
    const f32 half_height = std::max(height, 1e-4f) * 0.5f;
    const f32 half_depth = std::max(depth, 1e-4f) * 0.5f;
    const Vec3 slope_normal = vec3_normalize({0.0f, depth, -height});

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
    push_quad({-half_width, -half_height, half_depth}, {-half_width, -half_height, -half_depth}, {half_width, -half_height, -half_depth}, {half_width, -half_height, half_depth}, {0.0f, -1.0f, 0.0f});
    // Back vertical (+Z)
    push_quad({half_width, -half_height, half_depth}, {half_width, half_height, half_depth}, {-half_width, half_height, half_depth}, {-half_width, -half_height, half_depth}, {0.0f, 0.0f, 1.0f});
    // Top ramp slope (rises from -Z bottom to +Z top)
    push_quad({-half_width, -half_height, -half_depth}, {-half_width, half_height, half_depth}, {half_width, half_height, half_depth}, {half_width, -half_height, -half_depth}, slope_normal);
    // Left side (-X)
    push_tri({-half_width, -half_height, half_depth}, {-half_width, half_height, half_depth}, {-half_width, -half_height, -half_depth}, {-1.0f, 0.0f, 0.0f}, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f);
    // Right side (+X)
    push_tri({half_width, -half_height, -half_depth}, {half_width, half_height, half_depth}, {half_width, -half_height, half_depth}, {1.0f, 0.0f, 0.0f}, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f);
}

}  // namespace geai::gpu
