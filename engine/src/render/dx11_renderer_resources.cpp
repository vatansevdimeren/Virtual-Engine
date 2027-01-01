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

}  // namespace geai::gpu
