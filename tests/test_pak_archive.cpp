#include "test_support.hpp"

#include "geai/pak_archive.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace fs = std::filesystem;
using geai::u8;
using geai::u32;

bool write_disk_file(const fs::path& path, const std::vector<u8>& data) {
    std::error_code ec;
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path(), ec);
        if (ec) {
            return false;
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    out.flush();
    return static_cast<bool>(out);
}

bool read_disk_file(const fs::path& path, std::vector<u8>& out_data) {
    out_data.clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    const std::streampos end_pos = in.tellg();
    if (end_pos < 0) {
        return false;
    }
    const auto size = static_cast<size_t>(end_pos);
    out_data.resize(size);
    in.seekg(0, std::ios::beg);
    if (size > 0u) {
        in.read(reinterpret_cast<char*>(out_data.data()), static_cast<std::streamsize>(size));
        if (!in) {
            out_data.clear();
            return false;
        }
    }
    return true;
}

void write_u32_le(u8* dst, u32 value) {
    dst[0] = static_cast<u8>(value & 0xFFu);
    dst[1] = static_cast<u8>((value >> 8u) & 0xFFu);
    dst[2] = static_cast<u8>((value >> 16u) & 0xFFu);
    dst[3] = static_cast<u8>((value >> 24u) & 0xFFu);
}

struct ScopedTempDir {
    fs::path path;

    explicit ScopedTempDir(const std::string& name) : path(fs::temp_directory_path() / name) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void test_crc32_vector() {
    const std::string_view vec = "123456789";
    CHECK(geai::pak::crc32(vec) == 0xCBF43926u);
    CHECK(geai::pak::crc32(nullptr, 0u) == 0x00000000u);
}

void test_path_normalization_and_traversal() {
    std::string norm;
    CHECK(geai::pak::normalize_virtual_path("assets\\sprites\\hero.png", norm));
    CHECK(norm == "assets/sprites/hero.png");

    CHECK(geai::pak::normalize_virtual_path("/assets//./audio\\hit.wav", norm));
    CHECK(norm == "assets/audio/hit.wav");

    // Traversal and invalid paths must be rejected.
    CHECK(!geai::pak::normalize_virtual_path("", norm));
    CHECK(!geai::pak::normalize_virtual_path(".", norm));
    CHECK(!geai::pak::normalize_virtual_path("..", norm));
    CHECK(!geai::pak::normalize_virtual_path("../secret.txt", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/../../secret.txt", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets\\..\\secret.txt", norm));
    CHECK(!geai::pak::normalize_virtual_path("C:/Windows/System32/cmd.exe", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/file:stream", norm));

    geai::pak::PakWriter writer;
    const u8 byte = 42;
    CHECK(!writer.add_memory("../escape.bin", &byte, 1u));
    CHECK(!writer.add_memory("dir\\..\\escape.bin", &byte, 1u));
    CHECK(!writer.add_memory("C:\\abs.bin", &byte, 1u));
    CHECK(!writer.add_memory("null.bin", nullptr, 4u));
    CHECK(writer.entry_count() == 0u);
}

void test_pack_read_and_extract() {
    ScopedTempDir tmp("geai_test_pak_archive");
    const fs::path src_dir = tmp.path / "src_assets";
    const fs::path extract_dir = tmp.path / "extracted";
    const fs::path pak_path = tmp.path / "bundle" / "game.gpak";

    const std::vector<u8> tex_bytes = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0xAA, 0x55};
    const std::vector<u8> shader_bytes = {'f', 'l', 'o', 'a', 't', '4', ' ', 'm', 'a', 'i', 'n', ';'};
    const std::vector<u8> empty_bytes = {};

    CHECK(write_disk_file(src_dir / "textures" / "player.png", tex_bytes));
    CHECK(write_disk_file(src_dir / "shaders" / "post.hlsl", shader_bytes));
    CHECK(write_disk_file(src_dir / "empty.dat", empty_bytes));

    const std::string mem_text = "Virtual Engine v3.0.0 GPAK Payload";
    const std::vector<u8> mem_bytes(mem_text.begin(), mem_text.end());

    const std::string cfg_text = "{\"version\":3}";
    const std::vector<u8> cfg_bytes(cfg_text.begin(), cfg_text.end());
    const fs::path cfg_path = tmp.path / "config.json";
    CHECK(write_disk_file(cfg_path, cfg_bytes));

    geai::pak::PakWriter writer;
    std::string err;

    // Backslash path should normalize to forward slashes.
    CHECK(writer.add_memory("meta\\readme.txt", mem_bytes.data(), mem_bytes.size()));
    // Overwrite same normalized path with forward slash.
    CHECK(writer.add_memory("meta/readme.txt", mem_bytes.data(), mem_bytes.size()));
    CHECK(writer.add_memory("meta/empty_mem.bin", nullptr, 0u));
    CHECK(writer.add_file("config\\main.json", cfg_path.string(), err));
    CHECK(writer.add_directory(src_dir.string(), "assets", err));
    CHECK(writer.entry_count() == 6u);

    CHECK(writer.write_to_file(pak_path.string(), err));
    CHECK(err.empty());

    geai::pak::PakReader reader;
    CHECK(reader.open(pak_path.string(), err));
    CHECK(reader.is_open());
    CHECK(reader.list_entries().size() == 6u);

    // Check contains with both slash styles and traversal rejection.
    CHECK(reader.contains("meta/readme.txt"));
    CHECK(reader.contains("meta\\readme.txt"));
    CHECK(reader.contains("assets/textures/player.png"));
    CHECK(reader.contains("assets/shaders/post.hlsl"));
    CHECK(reader.contains("assets/empty.dat"));
    CHECK(reader.contains("config/main.json"));
    CHECK(!reader.contains("../meta/readme.txt"));
    CHECK(!reader.contains("assets/does_not_exist.png"));

    // Read entries & verify payload bytes.
    std::vector<u8> out;
    CHECK(reader.read_entry("meta/readme.txt", out, err));
    CHECK(out == mem_bytes);

    CHECK(reader.read_entry("assets\\textures\\player.png", out, err));
    CHECK(out == tex_bytes);

    CHECK(reader.read_entry("assets/empty.dat", out, err));
    CHECK(out.empty());

    CHECK(reader.read_entry("config/main.json", out, err));
    CHECK(out == cfg_bytes);

    // Round-trip extract_all.
    CHECK(reader.extract_all(extract_dir.string(), err));
    std::vector<u8> extracted;
    CHECK(read_disk_file(extract_dir / "meta" / "readme.txt", extracted));
    CHECK(extracted == mem_bytes);
    CHECK(read_disk_file(extract_dir / "assets" / "textures" / "player.png", extracted));
    CHECK(extracted == tex_bytes);
    CHECK(read_disk_file(extract_dir / "assets" / "shaders" / "post.hlsl", extracted));
    CHECK(extracted == shader_bytes);
    CHECK(read_disk_file(extract_dir / "assets" / "empty.dat", extracted));
    CHECK(extracted.empty());
    CHECK(read_disk_file(extract_dir / "config" / "main.json", extracted));
    CHECK(extracted == cfg_bytes);
}

void test_corruption_detection() {
    ScopedTempDir tmp("geai_test_pak_corrupt");
    const fs::path pak_path = tmp.path / "good.gpak";
    const std::string payload = "deterministic integrity check payload 123456";

    geai::pak::PakWriter writer;
    CHECK(writer.add_memory("data/payload.bin",
                            reinterpret_cast<const u8*>(payload.data()),
                            payload.size()));
    std::string err;
    CHECK(writer.write_to_file(pak_path.string(), err));

    std::vector<u8> bytes;
    CHECK(read_disk_file(pak_path, bytes));
    CHECK(bytes.size() > geai::pak::kPakHeaderSize + geai::pak::kPakFooterSize + payload.size());

    // 1. Flip a payload byte -> open() must fail archive CRC32.
    {
        std::vector<u8> bad = bytes;
        bad[geai::pak::kPakHeaderSize] ^= 0x01u;
        const fs::path bad_path = tmp.path / "bad_archive_crc.gpak";
        CHECK(write_disk_file(bad_path, bad));

        geai::pak::PakReader reader;
        CHECK(!reader.open(bad_path.string(), err));
        CHECK(!reader.is_open());
    }

    // 2. Flip magic byte -> open() must fail magic validation.
    {
        std::vector<u8> bad = bytes;
        bad[0] = 'X';
        const fs::path bad_path = tmp.path / "bad_magic.gpak";
        CHECK(write_disk_file(bad_path, bad));

        geai::pak::PakReader reader;
        CHECK(!reader.open(bad_path.string(), err));
    }

    // 3. Bad version -> open() must fail.
    {
        std::vector<u8> bad = bytes;
        write_u32_le(bad.data() + 4u, 99u);
        const u32 new_crc = geai::pak::crc32(bad.data(), bad.size() - 4u);
        write_u32_le(bad.data() + (bad.size() - 4u), new_crc);
        const fs::path bad_path = tmp.path / "bad_version.gpak";
        CHECK(write_disk_file(bad_path, bad));

        geai::pak::PakReader reader;
        CHECK(!reader.open(bad_path.string(), err));
    }

    // 4. Flip a payload byte AND update archive CRC32 -> open() succeeds,
    //    but read_entry() MUST fail per-entry CRC32!
    {
        std::vector<u8> bad = bytes;
        bad[geai::pak::kPakHeaderSize + 2u] ^= 0x80u;
        const u32 new_crc = geai::pak::crc32(bad.data(), bad.size() - 4u);
        write_u32_le(bad.data() + (bad.size() - 4u), new_crc);
        const fs::path bad_path = tmp.path / "bad_entry_crc.gpak";
        CHECK(write_disk_file(bad_path, bad));

        geai::pak::PakReader reader;
        CHECK(reader.open(bad_path.string(), err));
        std::vector<u8> out;
        CHECK(!reader.read_entry("data/payload.bin", out, err));
        CHECK(out.empty());
    }

    // 5. Truncated archive -> open() must fail.
    {
        std::vector<u8> bad(bytes.begin(), bytes.begin() + 12);
        const fs::path bad_path = tmp.path / "truncated.gpak";
        CHECK(write_disk_file(bad_path, bad));

        geai::pak::PakReader reader;
        CHECK(!reader.open(bad_path.string(), err));
    }
}

void write_u64_le(u8* dst, geai::u64 value) {
    for (size_t i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<u8>((value >> (i * 8u)) & 0xFFu);
    }
}

std::vector<u8> build_raw_gpak(u32 entry_count,
                               const std::vector<u8>& payload,
                               const std::vector<std::tuple<std::string, geai::u64, geai::u64, u32>>& dir_entries) {
    std::vector<u8> out;
    out.resize(geai::pak::kPakHeaderSize, 0u);
    std::memcpy(out.data(), geai::pak::kPakMagic.data(), 4u);
    write_u32_le(out.data() + 4u, geai::pak::kPakVersion);
    write_u32_le(out.data() + 8u, entry_count);
    write_u32_le(out.data() + 12u, 0u);

    out.insert(out.end(), payload.begin(), payload.end());
    const geai::u64 dir_offset = static_cast<geai::u64>(out.size());
    for (const auto& [path, off, sz, crc] : dir_entries) {
        u8 tmp[20]{};
        write_u32_le(tmp, static_cast<u32>(path.size()));
        out.insert(out.end(), tmp, tmp + 4u);
        out.insert(out.end(), path.begin(), path.end());
        write_u64_le(tmp, off);
        write_u64_le(tmp + 8u, sz);
        write_u32_le(tmp + 16u, crc);
        out.insert(out.end(), tmp, tmp + 20u);
    }

    u8 footer[geai::pak::kPakFooterSize]{};
    write_u64_le(footer, dir_offset);
    out.insert(out.end(), footer, footer + sizeof(footer));
    const u32 arch_crc = geai::pak::crc32(out.data(), out.size() - 4u);
    write_u32_le(out.data() + (out.size() - 4u), arch_crc);
    return out;
}

void test_security_hardening() {
    std::string norm;
    // Reject trailing dots/spaces and invalid Windows filename chars.
    CHECK(!geai::pak::normalize_virtual_path("assets/bad./file.png", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/bad /file.png", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/file.png.", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/file.png ", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/a*b.png", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/a?b.png", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/a\"b.png", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/a<b.png", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/a>b.png", norm));
    CHECK(!geai::pak::normalize_virtual_path("assets/a|b.png", norm));
    CHECK(!geai::pak::normalize_virtual_path(std::string(geai::pak::kMaxVirtualPathLen + 1u, 'a'), norm));

    ScopedTempDir tmp("geai_test_pak_security");
    std::string err;

    // 1. Overlapping payload bomb (two entries pointing to exact same slice)
    {
        const std::vector<u8> payload(16u, 0xABu);
        const u32 pcrc = geai::pak::crc32(payload.data(), payload.size());
        const std::vector<u8> raw = build_raw_gpak(2u, payload, {
            {"a.bin", geai::pak::kPakHeaderSize, 16u, pcrc},
            {"b.bin", geai::pak::kPakHeaderSize, 16u, pcrc}
        });
        const fs::path p = tmp.path / "overlap_bomb.gpak";
        CHECK(write_disk_file(p, raw));
        geai::pak::PakReader reader;
        CHECK(!reader.open(p.string(), err));
        CHECK(err.find("overlapping") != std::string::npos);
    }

    // 2. Case-colliding virtual paths
    {
        const std::vector<u8> payload(8u, 0x11u);
        const u32 pcrc = geai::pak::crc32(payload.data(), 4u);
        const std::vector<u8> raw = build_raw_gpak(2u, payload, {
            {"Assets/Hero.png", geai::pak::kPakHeaderSize, 4u, pcrc},
            {"assets/hero.png", geai::pak::kPakHeaderSize + 4u, 4u, pcrc}
        });
        const fs::path p = tmp.path / "case_collision.gpak";
        CHECK(write_disk_file(p, raw));
        geai::pak::PakReader reader;
        CHECK(!reader.open(p.string(), err));
    }

    // 3. Oversized entry_count
    {
        const std::vector<u8> raw = build_raw_gpak(geai::pak::kMaxPakEntries + 1u, {}, {});
        const fs::path p = tmp.path / "too_many_entries.gpak";
        CHECK(write_disk_file(p, raw));
        geai::pak::PakReader reader;
        CHECK(!reader.open(p.string(), err));
    }

    // 4. Symlink escape protection in extract_all (when OS permits creating directory symlinks)
    {
        geai::pak::PakWriter writer;
        const std::string data = "should_not_escape";
        CHECK(writer.add_memory("assets/pwned.txt", reinterpret_cast<const u8*>(data.data()), data.size()));
        const fs::path pak_path = tmp.path / "sym.gpak";
        CHECK(writer.write_to_file(pak_path.string(), err));

        const fs::path outside_dir = tmp.path / "sym_outside";
        const fs::path extract_dir = tmp.path / "sym_extract";
        std::error_code ec;
        fs::create_directories(outside_dir, ec);
        fs::create_directories(extract_dir, ec);
        fs::create_directory_symlink(outside_dir, extract_dir / "assets", ec);
        if (!ec) {
            geai::pak::PakReader reader;
            CHECK(reader.open(pak_path.string(), err));
            CHECK(!reader.extract_all(extract_dir.string(), err));
            CHECK(!fs::exists(outside_dir / "pwned.txt", ec));
        }
    }
}

}  // namespace

int main() {
    test_crc32_vector();
    test_path_normalization_and_traversal();
    test_pack_read_and_extract();
    test_corruption_detection();
    test_security_hardening();
    return ::test::finish("test_pak_archive");
}
