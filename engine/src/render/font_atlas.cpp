#include "font_atlas.hpp"

#include "../observer/font.hpp"

#include <algorithm>
#include <cstring>

#if GEAI_PLATFORM_WINDOWS
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <objbase.h>
    #include <wincodec.h>
    #include <wrl/client.h>

    #pragma comment(lib, "ole32.lib")
    #pragma comment(lib, "windowscodecs.lib")
#endif

namespace geai::gpu::detail {

#if GEAI_PLATFORM_WINDOWS

using Microsoft::WRL::ComPtr;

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

#else  // !GEAI_PLATFORM_WINDOWS

void build_font_atlas_rgba8(std::vector<u8>& out_rgba) {
    out_rgba.assign(static_cast<usize>(kFontAtlasW) * static_cast<usize>(kFontAtlasH) * 4u, 0u);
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

bool decode_image_file_wic_rgba8(const std::string& path_utf8,
                                 u32& out_width,
                                 u32& out_height,
                                 std::vector<u8>& out_rgba) {
    (void)path_utf8;
    out_width = 0u;
    out_height = 0u;
    out_rgba.clear();
    return false;
}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace geai::gpu::detail
