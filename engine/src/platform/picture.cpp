#include "geai/picture.hpp"

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <objbase.h>
    #include <wincodec.h>
#endif

namespace geai::platform {

#if defined(_WIN32)

namespace {

template <typename T>
class ComPtr {
public:
    ComPtr() = default;
    ~ComPtr() {
        if (p_ != nullptr) {
            p_->Release();
        }
    }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;
    T* get() const noexcept { return p_; }
    T** put() noexcept { return &p_; }
    T* operator->() const noexcept { return p_; }

private:
    T* p_ = nullptr;
};

class ComScope {
public:
    ComScope() : result_(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) {}
    ~ComScope() {
        if (SUCCEEDED(result_)) {
            CoUninitialize();
        }
    }
    ComScope(const ComScope&) = delete;
    ComScope& operator=(const ComScope&) = delete;
    // The thread may already use COM in the other way, which is as good.
    bool ok() const noexcept { return SUCCEEDED(result_) || result_ == RPC_E_CHANGED_MODE; }

private:
    HRESULT result_;
};

std::wstring wide(const std::string& text) {
    const int bytes = static_cast<int>(text.size());
    const int n = text.empty() ? 0 : MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), bytes, nullptr, 0);
    std::wstring out(static_cast<usize>(n), L'\0');
    if (n > 0) {
        (void)MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), bytes, out.data(), n);
    }
    return out;
}

// Phones store a picture as the sensor saw it and note how to turn it (EXIF).
WICBitmapTransformOptions turn_of(IWICBitmapFrameDecode& frame) {
    ComPtr<IWICMetadataQueryReader> reader;
    PROPVARIANT value;
    PropVariantInit(&value);
    USHORT orientation = 1;
    if (SUCCEEDED(frame.GetMetadataQueryReader(reader.put())) &&
        SUCCEEDED(reader->GetMetadataByName(L"/app1/ifd/{ushort=274}", &value)) && value.vt == VT_UI2) {
        orientation = value.uiVal;
    }
    (void)PropVariantClear(&value);
    // WICBitmapTransformOptions applies Flip BEFORE Rotate:
    //   EXIF 5 (transpose):  FlipH then Rotate270 CW => (x,y)->(W-1-x,y)->(y,x)
    //   EXIF 7 (transverse): FlipH then Rotate90  CW => (x,y)->(W-1-x,y)->(H-1-y,W-1-x)
    constexpr int kTurns[] = {WICBitmapTransformRotate0,
                              WICBitmapTransformFlipHorizontal,
                              WICBitmapTransformRotate180,
                              WICBitmapTransformFlipVertical,
                              WICBitmapTransformRotate270 | WICBitmapTransformFlipHorizontal,
                              WICBitmapTransformRotate90,
                              WICBitmapTransformRotate90 | WICBitmapTransformFlipHorizontal,
                              WICBitmapTransformRotate270};
    return static_cast<WICBitmapTransformOptions>(kTurns[orientation >= 1u && orientation <= 8u ? orientation - 1u : 0u]);
}

}  // namespace

bool load_picture(const std::string& path_utf8, Picture& out) {
    const std::wstring path = wide(path_utf8);
    const ComScope com;
    if (path.empty() || path.find(L'\0') != std::wstring::npos || !com.ok()) {
        return false;
    }
    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICBitmap> whole;
    ComPtr<IWICBitmapFlipRotator> turned;
    ComPtr<IWICFormatConverter> converter;
    UINT width = 0;
    UINT height = 0;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(factory.put()))) ||
        FAILED(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, decoder.put())) ||
        FAILED(decoder->GetFrame(0, frame.put())) || FAILED(frame->GetSize(&width, &height)) ||
        width == 0u || height == 0u || width > kMaxPictureSize || height > kMaxPictureSize ||
        // Turning reads the lines in another order, and a JPEG would be decoded again for each of them.
        FAILED(factory->CreateBitmapFromSource(frame.get(), WICBitmapCacheOnLoad, whole.put())) ||
        FAILED(factory->CreateBitmapFlipRotator(turned.put())) ||
        FAILED(turned->Initialize(whole.get(), turn_of(*frame.get()))) || FAILED(turned->GetSize(&width, &height)) ||
        FAILED(factory->CreateFormatConverter(converter.put())) ||
        FAILED(converter->Initialize(turned.get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0,
                                     WICBitmapPaletteTypeCustom))) {
        return false;
    }
    Picture p;
    p.width = width;
    p.height = height;
    p.rgba.resize(static_cast<usize>(width) * height * 4u);
    if (FAILED(converter->CopyPixels(nullptr, width * 4u, static_cast<UINT>(p.rgba.size()), p.rgba.data()))) {
        return false;
    }
    out = std::move(p);
    return true;
}

#else

bool load_picture(const std::string&, Picture&) {
    return false;
}

#endif

}  // namespace geai::platform
