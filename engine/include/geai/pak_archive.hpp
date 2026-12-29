#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace geai::pak {

// ============================================================================
// Format Constants
// ============================================================================

inline constexpr std::array<u8, 4> kPakMagic = {'G', 'P', 'A', 'K'};
inline constexpr u32 kPakVersion = 1u;
inline constexpr u32 kPakHeaderSize = 16u;  // magic(4) + version(4) + entry_count(4) + flags(4)
inline constexpr u32 kPakFooterSize = 12u;  // dir_offset(8) + archive_crc32(4)

inline constexpr u32 kMaxPakEntries = 65536u;
inline constexpr u64 kMaxPakDirBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr u64 kMaxPakEntryBytes = 512ULL * 1024ULL * 1024ULL;
inline constexpr u64 kMaxPakTotalPayloadBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr u32 kMaxVirtualPathLen = 512u;

// ============================================================================
// IEEE 802.3 CRC32 (Zero Dependencies)
// ============================================================================

namespace detail {

constexpr std::array<u32, 256> make_crc32_table() noexcept {
    std::array<u32, 256> table{};
    for (u32 i = 0; i < 256u; ++i) {
        u32 c = i;
        for (u32 j = 0; j < 8u; ++j) {
            if ((c & 1u) != 0u) {
                c = 0xEDB88320u ^ (c >> 1u);
            } else {
                c >>= 1u;
            }
        }
        table[i] = c;
    }
    return table;
}

inline constexpr std::array<u32, 256> kCrc32Table = make_crc32_table();

inline void append_u32_le(std::vector<u8>& buf, u32 value) {
    buf.push_back(static_cast<u8>(value & 0xFFu));
    buf.push_back(static_cast<u8>((value >> 8u) & 0xFFu));
    buf.push_back(static_cast<u8>((value >> 16u) & 0xFFu));
    buf.push_back(static_cast<u8>((value >> 24u) & 0xFFu));
}

inline void append_u64_le(std::vector<u8>& buf, u64 value) {
    for (u32 i = 0; i < 8u; ++i) {
        buf.push_back(static_cast<u8>((value >> (i * 8u)) & 0xFFULL));
    }
}

inline u32 read_u32_le(const u8* ptr) noexcept {
    return static_cast<u32>(ptr[0]) |
           (static_cast<u32>(ptr[1]) << 8u) |
           (static_cast<u32>(ptr[2]) << 16u) |
           (static_cast<u32>(ptr[3]) << 24u);
}

inline u64 read_u64_le(const u8* ptr) noexcept {
    u64 value = 0;
    for (u32 i = 0; i < 8u; ++i) {
        value |= (static_cast<u64>(ptr[i]) << (i * 8u));
    }
    return value;
}

inline bool write_and_hash(std::ofstream& out, const u8* data, size_t size, u32& running_crc,
                           std::string& out_error);

inline std::filesystem::path path_from_utf8(std::string_view utf8) {
    if (utf8.empty()) {
        return {};
    }
    try {
        return std::filesystem::path(
            std::u8string_view(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()));
    } catch (...) {
        return {};
    }
}

inline std::string path_to_utf8(const std::filesystem::path& path) {
    try {
        const std::u8string u8 = path.u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    } catch (...) {
        return path.string();
    }
}

inline std::string path_to_generic_utf8(const std::filesystem::path& path) {
    try {
        const std::u8string u8 = path.generic_u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    } catch (...) {
        return path.generic_string();
    }
}

}  // namespace detail

constexpr u32 crc32_update(u32 state, const u8* data, size_t size) noexcept {
    if (data == nullptr || size == 0u) {
        return state;
    }
    for (size_t i = 0; i < size; ++i) {
        state = detail::kCrc32Table[(state ^ data[i]) & 0xFFu] ^ (state >> 8u);
    }
    return state;
}

constexpr u32 crc32_finalize(u32 state) noexcept {
    return state ^ 0xFFFFFFFFu;
}

constexpr u32 crc32(const u8* data, size_t size) noexcept {
    return crc32_finalize(crc32_update(0xFFFFFFFFu, data, size));
}

inline u32 crc32(std::string_view text) noexcept {
    return crc32(reinterpret_cast<const u8*>(text.data()), text.size());
}

// ============================================================================
// Virtual Path Normalization & Traversal Protection
// ============================================================================

inline bool normalize_virtual_path(std::string_view raw, std::string& out_normalized) {
    out_normalized.clear();
    if (raw.empty() || raw.size() > kMaxVirtualPathLen) {
        return false;
    }

    // Reject control characters (including null byte), drive-letter/stream specifiers, and invalid filename chars.
    for (char ch : raw) {
        if (static_cast<unsigned char>(ch) < 0x20u || ch == ':' ||
            ch == '*' || ch == '?' || ch == '"' || ch == '<' || ch == '>' || ch == '|') {
            return false;
        }
    }

    auto is_windows_reserved_name = [](std::string_view segment) noexcept -> bool {
        const size_t dot = segment.find('.');
        const std::string_view stem = (dot == std::string_view::npos) ? segment : segment.substr(0, dot);
        if (stem.size() == 3u) {
            char u[3]{};
            for (size_t i = 0; i < 3u; ++i) {
                const char c = stem[i];
                u[i] = (c >= 'a' && c <= 'z') ? static_cast<char>(c - ('a' - 'A')) : c;
            }
            const std::string_view up(u, 3u);
            return up == "CON" || up == "PRN" || up == "AUX" || up == "NUL";
        }
        if (stem.size() == 4u && stem[3] >= '1' && stem[3] <= '9') {
            char u[3]{};
            for (size_t i = 0; i < 3u; ++i) {
                const char c = stem[i];
                u[i] = (c >= 'a' && c <= 'z') ? static_cast<char>(c - ('a' - 'A')) : c;
            }
            const std::string_view up(u, 3u);
            return up == "COM" || up == "LPT";
        }
        return false;
    };

    std::string temp;
    temp.reserve(raw.size());
    for (char ch : raw) {
        temp.push_back(ch == '\\' ? '/' : ch);
    }

    std::vector<std::string_view> parts;
    size_t pos = 0;
    while (pos <= temp.size()) {
        const size_t slash = temp.find('/', pos);
        const size_t end = (slash == std::string::npos) ? temp.size() : slash;
        const std::string_view segment(temp.data() + pos, end - pos);

        if (!segment.empty() && segment != ".") {
            if (segment == ".." || segment.back() == '.' || segment.back() == ' ' ||
                is_windows_reserved_name(segment)) {
                out_normalized.clear();
                return false;
            }
            parts.push_back(segment);
        }

        if (slash == std::string::npos) {
            break;
        }
        pos = slash + 1;
    }

    if (parts.empty()) {
        return false;
    }

    for (size_t i = 0; i < parts.size(); ++i) {
        if (i != 0u) {
            out_normalized.push_back('/');
        }
        out_normalized.append(parts[i]);
    }
    return true;
}

inline bool normalize_virtual_prefix(std::string_view raw, std::string& out_prefix) {
    out_prefix.clear();
    if (raw.empty()) {
        return true;
    }
    return normalize_virtual_path(raw, out_prefix);
}

namespace detail {

inline bool write_and_hash(std::ofstream& out, const u8* data, size_t size, u32& running_crc,
                           std::string& out_error) {
    if (size == 0u) {
        return true;
    }
    running_crc = crc32_update(running_crc, data, size);
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!out) {
        out_error = "Failed to write data to .gpak archive";
        return false;
    }
    return true;
}

}  // namespace detail

// ============================================================================
// Archive Directory Entry
// ============================================================================

struct PakEntry {
    std::string path;
    u64 offset = 0;
    u64 size = 0;
    u32 crc32 = 0;
};

// ============================================================================
// PakWriter
// ============================================================================

class PakWriter {
public:
    bool add_memory(std::string_view virtual_path, const u8* data, size_t size) {
        if (data == nullptr && size > 0u) {
            return false;
        }

        std::string normalized;
        if (!normalize_virtual_path(virtual_path, normalized)) {
            return false;
        }

        PendingEntry entry;
        entry.path = normalized;
        if (size > 0u) {
            entry.data.assign(data, data + size);
        }
        entry.crc = crc32(entry.data.data(), entry.data.size());

        const auto it = index_by_path_.find(normalized);
        if (it != index_by_path_.end()) {
            entries_[it->second] = std::move(entry);
        } else {
            index_by_path_.emplace(std::move(normalized), entries_.size());
            entries_.push_back(std::move(entry));
        }
        return true;
    }

    bool add_file(std::string_view virtual_path, const std::string& disk_path,
                  std::string& out_error) {
        out_error.clear();

        std::string normalized;
        if (!normalize_virtual_path(virtual_path, normalized)) {
            out_error = "Invalid virtual path or path traversal rejected";
            return false;
        }

        std::error_code ec;
        const std::filesystem::path disk_fs_path = detail::path_from_utf8(disk_path);
        const auto file_status = std::filesystem::status(disk_fs_path, ec);
        if (ec || !std::filesystem::is_regular_file(file_status)) {
            out_error = "Disk file does not exist or is not a regular file: " + disk_path;
            return false;
        }

        std::ifstream in(disk_fs_path, std::ios::binary | std::ios::ate);
        if (!in) {
            out_error = "Failed to open disk file for reading: " + disk_path;
            return false;
        }

        const std::streampos end_pos = in.tellg();
        if (end_pos < 0) {
            out_error = "Failed to determine file size: " + disk_path;
            return false;
        }

        const auto size = static_cast<size_t>(end_pos);
        std::vector<u8> buffer(size);
        in.seekg(0, std::ios::beg);
        if (size > 0u) {
            in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(size));
            if (!in) {
                out_error = "Failed to read disk file: " + disk_path;
                return false;
            }
        }

        if (!add_memory(normalized, buffer.data(), buffer.size())) {
            out_error = "Failed to add file to archive: " + normalized;
            return false;
        }
        return true;
    }

    bool add_directory(const std::string& root_dir, std::string_view virtual_prefix,
                       std::string& out_error) {
        out_error.clear();

        std::string prefix;
        if (!normalize_virtual_prefix(virtual_prefix, prefix)) {
            out_error = "Invalid virtual prefix or path traversal rejected";
            return false;
        }

        std::error_code ec;
        const std::filesystem::path root_path = detail::path_from_utf8(root_dir);
        if (!std::filesystem::exists(root_path, ec) || !std::filesystem::is_directory(root_path, ec)) {
            out_error = "Directory does not exist: " + root_dir;
            return false;
        }

        std::vector<std::pair<std::string, std::string>> files;
        std::filesystem::recursive_directory_iterator it(root_path, ec);
        const std::filesystem::recursive_directory_iterator end;
        if (ec) {
            out_error = "Failed to iterate directory: " + root_dir;
            return false;
        }

        for (; it != end; it.increment(ec)) {
            if (ec) {
                out_error = "Error iterating directory: " + root_dir;
                return false;
            }
            if (!it->is_regular_file(ec) || ec) {
                ec.clear();
                continue;
            }

            const std::filesystem::path rel = std::filesystem::relative(it->path(), root_path, ec);
            if (ec) {
                out_error = "Failed to compute relative path for: " + detail::path_to_utf8(it->path());
                return false;
            }

            std::string rel_generic = detail::path_to_generic_utf8(rel);
            std::string vpath = prefix.empty() ? rel_generic : (prefix + "/" + rel_generic);
            std::string normalized;
            if (!normalize_virtual_path(vpath, normalized)) {
                out_error = "Invalid relative path in directory: " + rel_generic;
                return false;
            }
            files.emplace_back(std::move(normalized), detail::path_to_utf8(it->path()));
        }

        std::sort(files.begin(), files.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        for (const auto& [vpath, disk_path] : files) {
            if (!add_file(vpath, disk_path, out_error)) {
                return false;
            }
        }
        return true;
    }

    bool write_to_file(const std::string& out_pak_path, std::string& out_error) const {
        out_error.clear();

        if (entries_.size() > static_cast<size_t>(std::numeric_limits<u32>::max())) {
            out_error = "Archive exceeds maximum entry count";
            return false;
        }

        const std::filesystem::path target_path = detail::path_from_utf8(out_pak_path);
        if (target_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(target_path.parent_path(), ec);
            if (ec) {
                out_error = "Failed to create parent directory for: " + out_pak_path;
                return false;
            }
        }

        // Deterministic ordering by virtual path.
        std::vector<const PendingEntry*> sorted;
        sorted.reserve(entries_.size());
        for (const auto& entry : entries_) {
            sorted.push_back(&entry);
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](const PendingEntry* a, const PendingEntry* b) { return a->path < b->path; });

        std::ofstream out(target_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            out_error = "Failed to open output .gpak file for writing: " + out_pak_path;
            return false;
        }

        u32 running_crc = 0xFFFFFFFFu;

        // 1. Header: magic(4) + version(4) + entry_count(4) + flags(4)
        std::vector<u8> header;
        header.reserve(kPakHeaderSize);
        header.insert(header.end(), kPakMagic.begin(), kPakMagic.end());
        detail::append_u32_le(header, kPakVersion);
        detail::append_u32_le(header, static_cast<u32>(sorted.size()));
        detail::append_u32_le(header, 0u);  // flags

        if (!detail::write_and_hash(out, header.data(), header.size(), running_crc, out_error)) {
            return false;
        }

        // 2. Payload blobs
        std::vector<PakEntry> toc;
        toc.reserve(sorted.size());
        u64 cursor = kPakHeaderSize;

        for (const PendingEntry* src : sorted) {
            PakEntry meta;
            meta.path = src->path;
            meta.offset = cursor;
            meta.size = static_cast<u64>(src->data.size());
            meta.crc32 = src->crc;

            if (!detail::write_and_hash(out, src->data.data(), src->data.size(), running_crc,
                                        out_error)) {
                return false;
            }

            cursor += meta.size;
            toc.push_back(std::move(meta));
        }

        // 3. Directory table
        const u64 dir_offset = cursor;
        std::vector<u8> dir_bytes;
        for (const PakEntry& meta : toc) {
            if (meta.path.size() > static_cast<size_t>(std::numeric_limits<u32>::max())) {
                out_error = "Entry path exceeds maximum length";
                return false;
            }
            detail::append_u32_le(dir_bytes, static_cast<u32>(meta.path.size()));
            dir_bytes.insert(dir_bytes.end(),
                             reinterpret_cast<const u8*>(meta.path.data()),
                             reinterpret_cast<const u8*>(meta.path.data()) + meta.path.size());
            detail::append_u64_le(dir_bytes, meta.offset);
            detail::append_u64_le(dir_bytes, meta.size);
            detail::append_u32_le(dir_bytes, meta.crc32);
        }

        if (!detail::write_and_hash(out, dir_bytes.data(), dir_bytes.size(), running_crc,
                                    out_error)) {
            return false;
        }

        // 4. Footer: dir_offset(8) + archive_crc32(4)
        std::vector<u8> footer_offset;
        footer_offset.reserve(8u);
        detail::append_u64_le(footer_offset, dir_offset);
        if (!detail::write_and_hash(out, footer_offset.data(), footer_offset.size(), running_crc,
                                    out_error)) {
            return false;
        }

        const u32 archive_crc = crc32_finalize(running_crc);
        std::vector<u8> crc_bytes;
        crc_bytes.reserve(4u);
        detail::append_u32_le(crc_bytes, archive_crc);
        out.write(reinterpret_cast<const char*>(crc_bytes.data()),
                  static_cast<std::streamsize>(crc_bytes.size()));
        out.flush();
        if (!out) {
            out_error = "Failed to finalize .gpak archive: " + out_pak_path;
            return false;
        }

        return true;
    }

    size_t entry_count() const noexcept { return entries_.size(); }

    void clear() noexcept {
        entries_.clear();
        index_by_path_.clear();
    }

private:
    struct PendingEntry {
        std::string path;
        std::vector<u8> data;
        u32 crc = 0;
    };

    std::vector<PendingEntry> entries_;
    std::unordered_map<std::string, size_t> index_by_path_;
};

// ============================================================================
// PakReader
// ============================================================================

class PakReader {
public:
    bool open(const std::string& pak_path, std::string& out_error) {
        close();
        out_error.clear();

        std::ifstream in(detail::path_from_utf8(pak_path), std::ios::binary | std::ios::ate);
        if (!in) {
            out_error = "Failed to open .gpak archive: " + pak_path;
            return false;
        }

        const std::streampos end_pos = in.tellg();
        if (end_pos < static_cast<std::streampos>(kPakHeaderSize + kPakFooterSize)) {
            out_error = "Archive is too small to be a valid GPAK file";
            return false;
        }

        const auto file_size = static_cast<u64>(end_pos);

        // Read header.
        in.seekg(0, std::ios::beg);
        std::array<u8, kPakHeaderSize> header{};
        in.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()));
        if (!in) {
            out_error = "Failed to read GPAK header";
            return false;
        }

        if (std::memcmp(header.data(), kPakMagic.data(), kPakMagic.size()) != 0) {
            out_error = "Invalid GPAK magic bytes";
            return false;
        }

        const u32 version = detail::read_u32_le(header.data() + 4u);
        if (version != kPakVersion) {
            out_error = "Unsupported GPAK version";
            return false;
        }

        const u32 entry_count = detail::read_u32_le(header.data() + 8u);
        if (entry_count > kMaxPakEntries) {
            out_error = "GPAK entry count exceeds maximum allowed limit";
            return false;
        }
        // header[12..15] reserved flags (currently 0)

        // Read footer.
        const u64 footer_offset = file_size - kPakFooterSize;
        in.seekg(static_cast<std::streamoff>(footer_offset), std::ios::beg);
        std::array<u8, kPakFooterSize> footer{};
        in.read(reinterpret_cast<char*>(footer.data()), static_cast<std::streamsize>(footer.size()));
        if (!in) {
            out_error = "Failed to read GPAK footer";
            return false;
        }

        const u64 dir_offset = detail::read_u64_le(footer.data());
        const u32 expected_archive_crc = detail::read_u32_le(footer.data() + 8u);

        if (dir_offset < kPakHeaderSize || dir_offset > footer_offset) {
            out_error = "GPAK directory offset is out of bounds";
            return false;
        }

        // Verify archive-wide IEEE 802.3 CRC32 over [0, file_size - 4).
        const u64 hashed_size = file_size - 4u;
        in.seekg(0, std::ios::beg);
        std::array<u8, 65536> chunk{};
        u32 running_crc = 0xFFFFFFFFu;
        u64 remaining = hashed_size;
        while (remaining > 0u) {
            const size_t to_read =
                static_cast<size_t>(std::min<u64>(remaining, static_cast<u64>(chunk.size())));
            in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(to_read));
            if (!in) {
                out_error = "Failed while verifying GPAK archive CRC32";
                return false;
            }
            running_crc = crc32_update(running_crc, chunk.data(), to_read);
            remaining -= to_read;
        }

        const u32 actual_archive_crc = crc32_finalize(running_crc);
        if (actual_archive_crc != expected_archive_crc) {
            out_error = "GPAK archive CRC32 mismatch (file is corrupted)";
            return false;
        }

        // Parse and bounds-check directory table.
        const u64 dir_size = footer_offset - dir_offset;
        if (dir_size > kMaxPakDirBytes ||
            dir_size > static_cast<u64>(std::numeric_limits<size_t>::max())) {
            out_error = "GPAK directory table exceeds maximum allowed size";
            return false;
        }

        std::vector<u8> dir_bytes(static_cast<size_t>(dir_size));
        in.seekg(static_cast<std::streamoff>(dir_offset), std::ios::beg);
        if (!dir_bytes.empty()) {
            in.read(reinterpret_cast<char*>(dir_bytes.data()),
                    static_cast<std::streamsize>(dir_bytes.size()));
            if (!in) {
                out_error = "Failed to read GPAK directory table";
                return false;
            }
        }

        std::vector<PakEntry> parsed_entries;
        std::unordered_map<std::string, size_t> parsed_index;
        std::unordered_set<std::string> lower_paths;
        struct PayloadRange {
            u64 start = 0u;
            u64 end = 0u;
        };
        std::vector<PayloadRange> ranges;
        parsed_entries.reserve(static_cast<size_t>(entry_count));
        lower_paths.reserve(static_cast<size_t>(entry_count));
        ranges.reserve(static_cast<size_t>(entry_count));

        u64 total_payload_bytes = 0u;
        size_t pos = 0;
        const size_t dir_end = dir_bytes.size();

        for (u32 i = 0; i < entry_count; ++i) {
            if (dir_end - pos < 4u) {
                out_error = "Truncated GPAK directory entry (path length)";
                return false;
            }
            const u32 path_len = detail::read_u32_le(dir_bytes.data() + pos);
            pos += 4u;

            if (path_len == 0u || path_len > kMaxVirtualPathLen ||
                dir_end - pos < static_cast<size_t>(path_len)) {
                out_error = "Truncated, empty, or oversized GPAK directory entry path";
                return false;
            }

            const std::string_view raw_path(
                reinterpret_cast<const char*>(dir_bytes.data() + pos), path_len);
            pos += path_len;

            std::string normalized;
            if (!normalize_virtual_path(raw_path, normalized)) {
                out_error = "GPAK directory entry contains invalid or traversal path";
                return false;
            }

            if (dir_end - pos < 20u) {  // offset(8) + size(8) + crc32(4)
                out_error = "Truncated GPAK directory entry metadata";
                return false;
            }

            PakEntry entry;
            entry.path = std::move(normalized);
            entry.offset = detail::read_u64_le(dir_bytes.data() + pos);
            pos += 8u;
            entry.size = detail::read_u64_le(dir_bytes.data() + pos);
            pos += 8u;
            entry.crc32 = detail::read_u32_le(dir_bytes.data() + pos);
            pos += 4u;

            if (entry.size > kMaxPakEntryBytes) {
                out_error = "GPAK entry size exceeds maximum allowed entry size";
                return false;
            }
            if (entry.size > kMaxPakTotalPayloadBytes - total_payload_bytes) {
                out_error = "GPAK total payload size exceeds maximum allowed limit";
                return false;
            }
            total_payload_bytes += entry.size;

            if (entry.offset < kPakHeaderSize || entry.offset > dir_offset ||
                entry.size > dir_offset - entry.offset) {
                out_error = "GPAK entry payload bounds exceed archive payload section";
                return false;
            }

            if (parsed_index.find(entry.path) != parsed_index.end()) {
                out_error = "GPAK archive contains duplicate entry path: " + entry.path;
                return false;
            }

            std::string lower_path = entry.path;
            for (char& ch : lower_path) {
                if (ch >= 'A' && ch <= 'Z') {
                    ch = static_cast<char>(ch + ('a' - 'A'));
                }
            }
            if (!lower_paths.insert(std::move(lower_path)).second) {
                out_error = "GPAK archive contains case-colliding entry path: " + entry.path;
                return false;
            }

            if (entry.size > 0u) {
                ranges.push_back(PayloadRange{entry.offset, entry.offset + entry.size});
            }

            parsed_index.emplace(entry.path, parsed_entries.size());
            parsed_entries.push_back(std::move(entry));
        }

        if (pos != dir_end) {
            out_error = "GPAK directory table has unexpected trailing bytes";
            return false;
        }

        std::sort(ranges.begin(), ranges.end(), [](const PayloadRange& a, const PayloadRange& b) noexcept {
            if (a.start != b.start) {
                return a.start < b.start;
            }
            return a.end < b.end;
        });
        for (size_t i = 1u; i < ranges.size(); ++i) {
            if (ranges[i].start < ranges[i - 1u].end) {
                out_error = "GPAK archive contains overlapping entry payload ranges";
                return false;
            }
        }

        pak_path_ = pak_path;
        entries_ = std::move(parsed_entries);
        index_by_path_ = std::move(parsed_index);
        is_open_ = true;
        return true;
    }

    void close() noexcept {
        pak_path_.clear();
        entries_.clear();
        index_by_path_.clear();
        is_open_ = false;
    }

    bool is_open() const noexcept { return is_open_; }

    bool contains(std::string_view virtual_path) const {
        if (!is_open_) {
            return false;
        }
        std::string normalized;
        if (!normalize_virtual_path(virtual_path, normalized)) {
            return false;
        }
        return index_by_path_.find(normalized) != index_by_path_.end();
    }

    const std::vector<PakEntry>& list_entries() const noexcept { return entries_; }

    bool read_entry(std::string_view virtual_path, std::vector<u8>& out_data,
                    std::string& out_error) const {
        out_data.clear();
        out_error.clear();

        if (!is_open_) {
            out_error = "GPAK archive is not open";
            return false;
        }

        std::string normalized;
        if (!normalize_virtual_path(virtual_path, normalized)) {
            out_error = "Invalid virtual path or path traversal rejected";
            return false;
        }

        const auto it = index_by_path_.find(normalized);
        if (it == index_by_path_.end()) {
            out_error = "Entry not found in GPAK archive: " + normalized;
            return false;
        }

        const PakEntry& entry = entries_[it->second];
        if (entry.size > kMaxPakEntryBytes ||
            entry.size > static_cast<u64>(std::numeric_limits<size_t>::max())) {
            out_error = "Entry exceeds maximum allowed size: " + normalized;
            return false;
        }

        std::ifstream in(detail::path_from_utf8(pak_path_), std::ios::binary);
        if (!in) {
            out_error = "Failed to reopen GPAK archive: " + pak_path_;
            return false;
        }

        out_data.resize(static_cast<size_t>(entry.size));
        if (!out_data.empty()) {
            in.seekg(static_cast<std::streamoff>(entry.offset), std::ios::beg);
            in.read(reinterpret_cast<char*>(out_data.data()),
                    static_cast<std::streamsize>(out_data.size()));
            if (!in) {
                out_data.clear();
                out_error = "Failed to read entry payload: " + normalized;
                return false;
            }
        }

        const u32 actual_crc = crc32(out_data.data(), out_data.size());
        if (actual_crc != entry.crc32) {
            out_data.clear();
            out_error = "Per-entry CRC32 mismatch for: " + normalized;
            return false;
        }

        return true;
    }

    bool extract_all(const std::string& dest_dir, std::string& out_error) const {
        out_error.clear();

        if (!is_open_) {
            out_error = "GPAK archive is not open";
            return false;
        }

        namespace fs = std::filesystem;
        const fs::path dest_root = detail::path_from_utf8(dest_dir);
        std::error_code ec;
        fs::create_directories(dest_root, ec);
        if (ec) {
            out_error = "Failed to create destination directory: " + dest_dir;
            return false;
        }
        const fs::path canon_root = fs::weakly_canonical(dest_root, ec);
        if (ec) {
            out_error = "Failed to canonicalize destination directory: " + dest_dir;
            return false;
        }

        auto split_parts = [](const fs::path& p) {
            std::vector<std::string> parts;
            for (const fs::path& part : p) {
                const std::string s = detail::path_to_utf8(part);
                if (!s.empty()) {
                    parts.push_back(s);
                }
            }
            return parts;
        };
        auto parts_equal = [](std::string_view a, std::string_view b) noexcept {
#if defined(_WIN32)
            if (a.size() != b.size()) {
                return false;
            }
            for (size_t i = 0u; i < a.size(); ++i) {
                unsigned char ca = static_cast<unsigned char>(a[i]);
                unsigned char cb = static_cast<unsigned char>(b[i]);
                if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
                if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
                if (ca != cb) {
                    return false;
                }
            }
            return true;
#else
            return a == b;
#endif
        };
        const std::vector<std::string> root_parts = split_parts(canon_root);

        std::vector<u8> data;
        for (const PakEntry& entry : entries_) {
            std::string normalized;
            if (!normalize_virtual_path(entry.path, normalized)) {
                out_error = "Refusing to extract unsafe path: " + entry.path;
                return false;
            }

            if (!read_entry(normalized, data, out_error)) {
                return false;
            }

            const fs::path rel_path = detail::path_from_utf8(normalized);
            fs::path cur_dir = dest_root;
            const fs::path rel_parent = rel_path.parent_path();
            for (const fs::path& seg : rel_parent) {
                if (seg.empty()) {
                    continue;
                }
                cur_dir /= seg;
                ec.clear();
                const fs::file_status st = fs::symlink_status(cur_dir, ec);
                if (!ec && fs::is_symlink(st)) {
                    out_error = "Refusing to traverse symlink during extraction: " + detail::path_to_utf8(cur_dir);
                    return false;
                }
                if (ec && st.type() != fs::file_type::not_found) {
                    out_error = "Failed to inspect extraction directory: " + detail::path_to_utf8(cur_dir);
                    return false;
                }
                if (st.type() == fs::file_type::not_found) {
                    ec.clear();
                    if (!fs::create_directory(cur_dir, ec) && ec) {
                        out_error = "Failed to create directory for: " + detail::path_to_utf8(cur_dir);
                        return false;
                    }
                } else if (!fs::is_directory(st)) {
                    out_error = "Extraction path component is not a directory: " + detail::path_to_utf8(cur_dir);
                    return false;
                }
            }

            const fs::path out_path = dest_root / rel_path;
            ec.clear();
            const fs::file_status out_st = fs::symlink_status(out_path, ec);
            if (!ec && fs::is_symlink(out_st)) {
                out_error = "Refusing to overwrite symlink during extraction: " + detail::path_to_utf8(out_path);
                return false;
            }

            ec.clear();
            const fs::path canon_parent = fs::weakly_canonical(out_path.parent_path(), ec);
            if (ec) {
                out_error = "Failed to canonicalize extraction directory: " + detail::path_to_utf8(out_path.parent_path());
                return false;
            }
            const std::vector<std::string> parent_parts = split_parts(canon_parent);
            if (parent_parts.size() < root_parts.size()) {
                out_error = "Refusing to extract outside destination root: " + detail::path_to_utf8(out_path);
                return false;
            }
            for (size_t i = 0u; i < root_parts.size(); ++i) {
                if (!parts_equal(root_parts[i], parent_parts[i])) {
                    out_error = "Refusing to extract outside destination root: " + detail::path_to_utf8(out_path);
                    return false;
                }
            }

            std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                out_error = "Failed to create output file: " + detail::path_to_utf8(out_path);
                return false;
            }

            if (!data.empty()) {
                out.write(reinterpret_cast<const char*>(data.data()),
                          static_cast<std::streamsize>(data.size()));
            }
            out.flush();
            if (!out) {
                out_error = "Failed to write extracted file: " + detail::path_to_utf8(out_path);
                return false;
            }
        }

        return true;
    }

private:
    std::string pak_path_;
    std::vector<PakEntry> entries_;
    std::unordered_map<std::string, size_t> index_by_path_;
    bool is_open_ = false;
};

}  // namespace geai::pak
