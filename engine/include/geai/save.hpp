#pragma once

#include "geai/types.hpp"

#include <cstddef>
#include <cstring>
#include <type_traits>

#if GEAI_PLATFORM_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cstdio>
#endif

namespace geai::save {

// ============================================================================
// Binary Save Format Constants & Header
// ============================================================================

inline constexpr u32 kSaveMagic = 0x56415347u;  // "GSAV" in little-endian
inline constexpr u32 kSaveFormatVersion = 1u;

constexpr u32 make_fourcc(char a, char b, char c, char d) noexcept {
    return static_cast<u32>(static_cast<u8>(a)) |
           (static_cast<u32>(static_cast<u8>(b)) << 8u) |
           (static_cast<u32>(static_cast<u8>(c)) << 16u) |
           (static_cast<u32>(static_cast<u8>(d)) << 24u);
}

struct SaveHeader {
    u32 magic = kSaveMagic;
    u32 format_version = kSaveFormatVersion;
    u32 game_schema_version = 0u;
    u32 flags = 0u;
    u64 tick = 0u;
    u64 state_hash = 0u;
    u64 payload_bytes = 0u;
    u64 checksum_fnv1a = 0u;
};

static_assert(std::is_trivially_copyable_v<SaveHeader>, "SaveHeader must be trivially copyable");
static_assert(sizeof(SaveHeader) == 48u, "SaveHeader must be exactly 48 bytes");

namespace detail {

inline void encode_le16(byte* dst, u16 v) noexcept {
    dst[0] = static_cast<byte>(v & 0xFFu);
    dst[1] = static_cast<byte>((v >> 8u) & 0xFFu);
}

inline void encode_le32(byte* dst, u32 v) noexcept {
    dst[0] = static_cast<byte>(v & 0xFFu);
    dst[1] = static_cast<byte>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<byte>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<byte>((v >> 24u) & 0xFFu);
}

inline void encode_le64(byte* dst, u64 v) noexcept {
    dst[0] = static_cast<byte>(v & 0xFFu);
    dst[1] = static_cast<byte>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<byte>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<byte>((v >> 24u) & 0xFFu);
    dst[4] = static_cast<byte>((v >> 32u) & 0xFFu);
    dst[5] = static_cast<byte>((v >> 40u) & 0xFFu);
    dst[6] = static_cast<byte>((v >> 48u) & 0xFFu);
    dst[7] = static_cast<byte>((v >> 56u) & 0xFFu);
}

inline u16 decode_le16(const byte* src) noexcept {
    return static_cast<u16>(static_cast<u16>(src[0]) |
                            (static_cast<u16>(src[1]) << 8u));
}

inline u32 decode_le32(const byte* src) noexcept {
    return static_cast<u32>(src[0]) |
           (static_cast<u32>(src[1]) << 8u) |
           (static_cast<u32>(src[2]) << 16u) |
           (static_cast<u32>(src[3]) << 24u);
}

inline u64 decode_le64(const byte* src) noexcept {
    return static_cast<u64>(src[0]) |
           (static_cast<u64>(src[1]) << 8u) |
           (static_cast<u64>(src[2]) << 16u) |
           (static_cast<u64>(src[3]) << 24u) |
           (static_cast<u64>(src[4]) << 32u) |
           (static_cast<u64>(src[5]) << 40u) |
           (static_cast<u64>(src[6]) << 48u) |
           (static_cast<u64>(src[7]) << 56u);
}

}  // namespace detail

// ============================================================================
// BinWriter — Zero-Heap Little-Endian Binary Writer with Chunk Framing
// ============================================================================

class BinWriter {
public:
    BinWriter() noexcept = default;

    BinWriter(byte* buffer, usize capacity) noexcept
        : buf_(buffer), cap_(capacity), pos_(0u), ok_(buffer != nullptr || capacity == 0u) {}

    bool ok() const noexcept { return ok_; }
    usize pos() const noexcept { return pos_; }
    usize size() const noexcept { return pos_; }
    usize capacity() const noexcept { return cap_; }
    usize remaining() const noexcept { return (pos_ <= cap_) ? (cap_ - pos_) : 0u; }
    byte* data() noexcept { return buf_; }
    const byte* data() const noexcept { return buf_; }

    // Reserves space for a SaveHeader (48 zeroed bytes) at the current cursor.
    bool reserve_header() noexcept {
        if (!check_space(sizeof(SaveHeader))) {
            return false;
        }
        std::memset(buf_ + pos_, 0, sizeof(SaveHeader));
        pos_ += sizeof(SaveHeader);
        return true;
    }

    void write_u8(u8 v) noexcept {
        if (!check_space(1u)) {
            return;
        }
        buf_[pos_++] = v;
    }

    void write_u16(u16 v) noexcept {
        if (!check_space(2u)) {
            return;
        }
        detail::encode_le16(buf_ + pos_, v);
        pos_ += 2u;
    }

    void write_u32(u32 v) noexcept {
        if (!check_space(4u)) {
            return;
        }
        detail::encode_le32(buf_ + pos_, v);
        pos_ += 4u;
    }

    void write_u64(u64 v) noexcept {
        if (!check_space(8u)) {
            return;
        }
        detail::encode_le64(buf_ + pos_, v);
        pos_ += 8u;
    }

    void write_i32(i32 v) noexcept {
        u32 bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        write_u32(bits);
    }

    void write_i64(i64 v) noexcept {
        u64 bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        write_u64(bits);
    }

    void write_f32(f32 v) noexcept {
        u32 bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        write_u32(bits);
    }

    void write_f64(f64 v) noexcept {
        u64 bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        write_u64(bits);
    }

    void write_bytes(const void* src, usize len) noexcept {
        if (len == 0u) {
            return;
        }
        if (src == nullptr || !check_space(len)) {
            ok_ = false;
            return;
        }
        std::memcpy(buf_ + pos_, src, len);
        pos_ += len;
    }

    void write_string(const char* str, u32 len) noexcept {
        if (len > 0u && str == nullptr) {
            ok_ = false;
            return;
        }
        write_u32(len);
        if (len > 0u) {
            write_bytes(str, static_cast<usize>(len));
        }
    }

    void write_string(const char* str) noexcept {
        if (str == nullptr) {
            write_u32(0u);
            return;
        }
        const usize len = std::strlen(str);
        if (len > 0xFFFFFFFFu) {
            ok_ = false;
            return;
        }
        write_string(str, static_cast<u32>(len));
    }

    // Begins a tagged chunk: [u32 fourcc][u32 payload_size_placeholder].
    // Returns the byte offset of the payload_size field to pass to end_chunk().
    usize begin_chunk(u32 fourcc) noexcept {
        write_u32(fourcc);
        const usize mark = pos_;
        write_u32(0u);
        return mark;
    }

    void end_chunk(usize mark) noexcept {
        if (!ok_) {
            return;
        }
        if (mark > pos_ || (pos_ - mark) < 4u) {
            ok_ = false;
            return;
        }
        const usize payload_len = pos_ - (mark + 4u);
        if (payload_len > 0xFFFFFFFFu) {
            ok_ = false;
            return;
        }
        detail::encode_le32(buf_ + mark, static_cast<u32>(payload_len));
    }

private:
    bool check_space(usize need) noexcept {
        if (!ok_) {
            return false;
        }
        if (buf_ == nullptr || need > cap_ - pos_) {
            ok_ = false;
            return false;
        }
        return true;
    }

    byte* buf_ = nullptr;
    usize cap_ = 0u;
    usize pos_ = 0u;
    bool ok_ = false;
};

// ============================================================================
// BinReader — Zero-Heap Little-Endian Binary Reader with Chunk Skipping
// ============================================================================

class BinReader {
public:
    BinReader() noexcept = default;

    BinReader(const byte* buffer, usize size) noexcept
        : buf_(buffer), size_(size), pos_(0u), ok_(buffer != nullptr || size == 0u) {}

    bool ok() const noexcept { return ok_; }
    usize pos() const noexcept { return pos_; }
    usize size() const noexcept { return size_; }
    usize remaining() const noexcept { return (pos_ <= size_) ? (size_ - pos_) : 0u; }
    bool eof() const noexcept { return pos_ >= size_; }
    const byte* data() const noexcept { return buf_; }

    void seek(usize offset) noexcept {
        if (!ok_ || offset > size_) {
            ok_ = false;
            return;
        }
        pos_ = offset;
    }

    void skip(usize n) noexcept {
        if (!check_avail(n)) {
            return;
        }
        pos_ += n;
    }

    u8 read_u8() noexcept {
        if (!check_avail(1u)) {
            return 0u;
        }
        return buf_[pos_++];
    }

    u16 read_u16() noexcept {
        if (!check_avail(2u)) {
            return 0u;
        }
        const u16 v = detail::decode_le16(buf_ + pos_);
        pos_ += 2u;
        return v;
    }

    u32 read_u32() noexcept {
        if (!check_avail(4u)) {
            return 0u;
        }
        const u32 v = detail::decode_le32(buf_ + pos_);
        pos_ += 4u;
        return v;
    }

    u64 read_u64() noexcept {
        if (!check_avail(8u)) {
            return 0u;
        }
        const u64 v = detail::decode_le64(buf_ + pos_);
        pos_ += 8u;
        return v;
    }

    i32 read_i32() noexcept {
        const u32 bits = read_u32();
        i32 v = 0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    i64 read_i64() noexcept {
        const u64 bits = read_u64();
        i64 v = 0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    f32 read_f32() noexcept {
        const u32 bits = read_u32();
        f32 v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    f64 read_f64() noexcept {
        const u64 bits = read_u64();
        f64 v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    bool read_bytes(void* dst, usize len) noexcept {
        if (len == 0u) {
            return ok_;
        }
        if (dst == nullptr || !check_avail(len)) {
            ok_ = false;
            return false;
        }
        std::memcpy(dst, buf_ + pos_, len);
        pos_ += len;
        return true;
    }

    bool read_string(char* dst, usize dst_capacity, usize* out_len = nullptr) noexcept {
        if (out_len != nullptr) {
            *out_len = 0u;
        }
        if (dst != nullptr && dst_capacity > 0u) {
            dst[0] = '\0';
        }
        const u32 len = read_u32();
        if (!ok_) {
            return false;
        }
        const usize ulen = static_cast<usize>(len);
        if (dst == nullptr || dst_capacity == 0u || ulen >= dst_capacity || !check_avail(ulen)) {
            ok_ = false;
            return false;
        }
        if (ulen > 0u) {
            std::memcpy(dst, buf_ + pos_, ulen);
            pos_ += ulen;
        }
        dst[ulen] = '\0';
        if (out_len != nullptr) {
            *out_len = ulen;
        }
        return true;
    }

    // Scans tagged chunks starting from the current cursor without mutating this reader.
    // Unknown chunks are skipped cleanly via their recorded byte length.
    bool find_chunk(u32 fourcc, BinReader& out_sub) const noexcept {
        out_sub = BinReader{};
        if (!ok_ || buf_ == nullptr || pos_ > size_) {
            return false;
        }
        usize cursor = pos_;
        while (size_ - cursor >= 8u) {
            const u32 tag = detail::decode_le32(buf_ + cursor);
            const u32 chunk_len = detail::decode_le32(buf_ + cursor + 4u);
            cursor += 8u;
            if (static_cast<usize>(chunk_len) > size_ - cursor) {
                return false;
            }
            if (tag == fourcc) {
                out_sub = BinReader(buf_ + cursor, static_cast<usize>(chunk_len));
                return true;
            }
            cursor += static_cast<usize>(chunk_len);
        }
        return false;
    }

private:
    bool check_avail(usize need) noexcept {
        if (!ok_) {
            return false;
        }
        if (buf_ == nullptr || need > size_ - pos_) {
            ok_ = false;
            return false;
        }
        return true;
    }

    const byte* buf_ = nullptr;
    usize size_ = 0u;
    usize pos_ = 0u;
    bool ok_ = false;
};

// ============================================================================
// Save Buffer Finalization & Validation (FNV-1a Integrity)
// ============================================================================

inline bool finalize_save_buffer(byte* buf,
                                 usize total_bytes,
                                 u32 game_schema_version,
                                 u64 tick,
                                 u64 state_hash,
                                 u32 flags = 0u) noexcept {
    if (buf == nullptr || total_bytes < sizeof(SaveHeader)) {
        return false;
    }
    const usize payload_bytes = total_bytes - sizeof(SaveHeader);

    BinWriter hdr_writer(buf, sizeof(SaveHeader));
    hdr_writer.write_u32(kSaveMagic);
    hdr_writer.write_u32(kSaveFormatVersion);
    hdr_writer.write_u32(game_schema_version);
    hdr_writer.write_u32(flags);
    hdr_writer.write_u64(tick);
    hdr_writer.write_u64(state_hash);
    hdr_writer.write_u64(static_cast<u64>(payload_bytes));
    hdr_writer.write_u64(0u);  // checksum field zeroed while hashing header + payload
    if (!hdr_writer.ok() || hdr_writer.pos() != sizeof(SaveHeader)) {
        return false;
    }

    const u64 checksum = fnv1a_64(buf, total_bytes);
    detail::encode_le64(buf + offsetof(SaveHeader, checksum_fnv1a), checksum);
    return true;
}

inline bool validate_save_buffer(const byte* buf, usize total_bytes, SaveHeader& out_header) noexcept {
    out_header = SaveHeader{};
    if (buf == nullptr || total_bytes < sizeof(SaveHeader)) {
        return false;
    }

    BinReader hdr_reader(buf, sizeof(SaveHeader));
    out_header.magic = hdr_reader.read_u32();
    out_header.format_version = hdr_reader.read_u32();
    out_header.game_schema_version = hdr_reader.read_u32();
    out_header.flags = hdr_reader.read_u32();
    out_header.tick = hdr_reader.read_u64();
    out_header.state_hash = hdr_reader.read_u64();
    out_header.payload_bytes = hdr_reader.read_u64();
    out_header.checksum_fnv1a = hdr_reader.read_u64();
    if (!hdr_reader.ok()) {
        return false;
    }

    if (out_header.magic != kSaveMagic) {
        return false;
    }
    if (out_header.format_version != kSaveFormatVersion) {
        return false;
    }
    const usize expected_payload = total_bytes - sizeof(SaveHeader);
    if (out_header.payload_bytes != static_cast<u64>(expected_payload)) {
        return false;
    }

    byte hdr_copy[sizeof(SaveHeader)]{};
    std::memcpy(hdr_copy, buf, sizeof(SaveHeader));
    std::memset(hdr_copy + offsetof(SaveHeader, checksum_fnv1a), 0, sizeof(u64));
    u64 computed = fnv1a_64(hdr_copy, sizeof(SaveHeader));
    computed = fnv1a_64_update(computed, buf + sizeof(SaveHeader), expected_payload);
    return computed == out_header.checksum_fnv1a;
}

// ============================================================================
// Atomic File I/O (Zero Heap)
// ============================================================================

inline bool write_file_atomic(const char* path_utf8, const byte* data, usize size) noexcept {
    if (path_utf8 == nullptr || path_utf8[0] == '\0') {
        return false;
    }
    if (size > 0u && data == nullptr) {
        return false;
    }

#if GEAI_PLATFORM_WINDOWS
    constexpr int kMaxWidePath = 1024;
    wchar_t dst_w[kMaxWidePath]{};
    const int dst_len = MultiByteToWideChar(CP_UTF8, 0, path_utf8, -1, dst_w, kMaxWidePath);
    if (dst_len <= 1 || dst_len + 4 >= kMaxWidePath) {
        return false;
    }

    wchar_t tmp_w[kMaxWidePath]{};
    std::memcpy(tmp_w, dst_w, static_cast<usize>(dst_len - 1) * sizeof(wchar_t));
    tmp_w[dst_len - 1] = L'.';
    tmp_w[dst_len + 0] = L't';
    tmp_w[dst_len + 1] = L'm';
    tmp_w[dst_len + 2] = L'p';
    tmp_w[dst_len + 3] = L'\0';

    HANDLE h = CreateFileW(tmp_w,
                           GENERIC_WRITE,
                           0,
                           nullptr,
                           CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }

    bool write_ok = true;
    usize offset = 0u;
    while (offset < size) {
        const usize remaining = size - offset;
        const DWORD chunk = (remaining > 0x40000000u) ? 0x40000000u : static_cast<DWORD>(remaining);
        DWORD written = 0;
        if (!WriteFile(h, data + offset, chunk, &written, nullptr) || written != chunk) {
            write_ok = false;
            break;
        }
        offset += static_cast<usize>(written);
    }

    if (write_ok && !FlushFileBuffers(h)) {
        write_ok = false;
    }
    if (!CloseHandle(h)) {
        write_ok = false;
    }

    if (!write_ok) {
        (void)DeleteFileW(tmp_w);
        return false;
    }

    if (!MoveFileExW(tmp_w, dst_w, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        (void)DeleteFileW(tmp_w);
        return false;
    }
    return true;
#else
    constexpr usize kMaxPath = 1024u;
    const usize plen = std::strlen(path_utf8);
    if (plen + 5u > kMaxPath) {
        return false;
    }
    char tmp_path[kMaxPath]{};
    std::memcpy(tmp_path, path_utf8, plen);
    std::memcpy(tmp_path + plen, ".tmp", 5u);

    std::FILE* f = std::fopen(tmp_path, "wb");
    if (f == nullptr) {
        return false;
    }
    const bool write_ok = (size == 0u) || (std::fwrite(data, 1u, size, f) == size);
    const bool flush_ok = (std::fflush(f) == 0);
    const bool close_ok = (std::fclose(f) == 0);
    if (!write_ok || !flush_ok || !close_ok) {
        (void)std::remove(tmp_path);
        return false;
    }
    if (std::rename(tmp_path, path_utf8) != 0) {
        (void)std::remove(tmp_path);
        return false;
    }
    return true;
#endif
}

inline bool read_file(const char* path_utf8, byte* dst, usize max_bytes, usize& out_size) noexcept {
    out_size = 0u;
    if (path_utf8 == nullptr || path_utf8[0] == '\0') {
        return false;
    }

#if GEAI_PLATFORM_WINDOWS
    constexpr int kMaxWidePath = 1024;
    wchar_t dst_w[kMaxWidePath]{};
    const int dst_len = MultiByteToWideChar(CP_UTF8, 0, path_utf8, -1, dst_w, kMaxWidePath);
    if (dst_len <= 1) {
        return false;
    }

    HANDLE h = CreateFileW(dst_w,
                           GENERIC_READ,
                           FILE_SHARE_READ,
                           nullptr,
                           OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }

    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(h, &file_size) || file_size.QuadPart < 0) {
        (void)CloseHandle(h);
        return false;
    }

    const u64 ufile_size = static_cast<u64>(file_size.QuadPart);
    if (ufile_size > static_cast<u64>(max_bytes) || (ufile_size > 0u && dst == nullptr)) {
        (void)CloseHandle(h);
        return false;
    }

    const usize total = static_cast<usize>(ufile_size);
    usize offset = 0u;
    bool read_ok = true;
    while (offset < total) {
        const usize remaining = total - offset;
        const DWORD chunk = (remaining > 0x40000000u) ? 0x40000000u : static_cast<DWORD>(remaining);
        DWORD got = 0;
        if (!ReadFile(h, dst + offset, chunk, &got, nullptr) || got == 0) {
            read_ok = false;
            break;
        }
        offset += static_cast<usize>(got);
    }
    (void)CloseHandle(h);

    if (!read_ok || offset != total) {
        return false;
    }
    out_size = total;
    return true;
#else
    std::FILE* f = std::fopen(path_utf8, "rb");
    if (f == nullptr) {
        return false;
    }
    if (std::fseek(f, 0, SEEK_END) != 0) {
        (void)std::fclose(f);
        return false;
    }
    const long fsize = std::ftell(f);
    if (fsize < 0 || static_cast<usize>(fsize) > max_bytes) {
        (void)std::fclose(f);
        return false;
    }
    if (std::fseek(f, 0, SEEK_SET) != 0) {
        (void)std::fclose(f);
        return false;
    }
    const usize total = static_cast<usize>(fsize);
    if (total > 0u && (dst == nullptr || std::fread(dst, 1u, total, f) != total)) {
        (void)std::fclose(f);
        return false;
    }
    (void)std::fclose(f);
    out_size = total;
    return true;
#endif
}

}  // namespace geai::save
