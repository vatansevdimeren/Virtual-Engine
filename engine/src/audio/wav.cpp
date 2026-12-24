#include "geai/audio.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <system_error>

namespace geai::audio {

namespace {

// The path is UTF-8 on every platform; fopen() would read it in the ANSI code page on Windows.
std::FILE* open_for_write(const char* utf8_path) {
    try {
        const std::string_view text(utf8_path);
        const std::filesystem::path path(std::u8string(text.begin(), text.end()));
#if GEAI_PLATFORM_WINDOWS
        return _wfopen(path.c_str(), L"wb");
#else
        return std::fopen(path.c_str(), "wb");
#endif
    } catch (const std::system_error&) {
        return nullptr;  // Not valid UTF-8
    }
}

void put(u8*& p, u32 value, u32 bytes) noexcept {
    for (u32 i = 0; i < bytes; ++i) {
        *p++ = static_cast<u8>(value >> (8u * i));
    }
}

void put(u8*& p, const char (&name)[5]) noexcept {
    p = std::copy_n(name, 4, p);
}

}  // namespace

bool write_wav(const char* path, std::span<const i16> stereo) {
    constexpr u32 kHeader = 44u;
    constexpr u32 kFrame = 4u;  // Bytes
    const usize samples = stereo.size() / 2u * 2u;
    if (path == nullptr || samples > (0xFFFFFFFFu - kHeader) / 2u) {
        return false;  // The format has 32-bit sizes
    }
    std::FILE* file = open_for_write(path);
    if (file == nullptr) {
        return false;
    }
    const u32 data = static_cast<u32>(samples * 2u);
    u8 buffer[4096];
    u8* p = buffer;
    put(p, "RIFF");
    put(p, kHeader - 8u + data, 4u);
    put(p, "WAVE");
    put(p, "fmt ");
    put(p, 16u, 4u);
    put(p, 1u, 2u);  // PCM
    put(p, 2u, 2u);  // Channels
    put(p, kSampleRate, 4u);
    put(p, kSampleRate * kFrame, 4u);
    put(p, kFrame, 2u);
    put(p, 16u, 2u);
    put(p, "data");
    put(p, data, 4u);

    bool ok = std::fwrite(buffer, 1u, kHeader, file) == kHeader;
    for (usize i = 0; ok && i < samples;) {
        const usize count = std::min(samples - i, sizeof(buffer) / 2u);
        p = buffer;
        for (usize k = 0; k < count; ++k) {
            put(p, static_cast<u16>(stereo[i + k]), 2u);
        }
        ok = std::fwrite(buffer, 2u, count, file) == count;
        i += count;
    }
    return (std::fclose(file) == 0) && ok;
}

}  // namespace geai::audio
