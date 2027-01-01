#include "agent/agent_common.hpp"
#include "agent/host_bridge.hpp"

#include "geai/module_host.hpp"
#include "geai/sequencer_qa.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace geai::agent {

// ============================================================================
// Formatting & Parsing Helpers
// ============================================================================

std::string json_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char ch : input) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20u) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string cpp_string_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char ch : input) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20u || ch >= 0x7Fu) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\%03o", static_cast<unsigned int>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string format_hex_u64(u64 value) {
    char buf[19];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(value));
    return std::string(buf);
}

std::string format_double(double value) {
    const double safe = std::isfinite(value) ? value : 0.0;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", safe);
    return std::string(buf);
}

void print_json_error(std::string_view message) {
    std::cout << "{\"ok\":false,\"error\":\"" << json_escape(message) << "\"}\n";
}

bool parse_u32_arg(const char* text, u32& out_value) {
    if (!text || text[0] == '\0' || text[0] < '0' || text[0] > '9') {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || parsed > 0xFFFFFFFFULL) {
        return false;
    }
    out_value = static_cast<u32>(parsed);
    return true;
}

bool parse_u64_arg(const char* text, u64& out_value) {
    if (!text || text[0] == '\0' || text[0] < '0' || text[0] > '9') {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const int base = (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) ? 16 : 10;
    const unsigned long long parsed = std::strtoull(text, &end, base);
    if (errno == ERANGE || end == text || *end != '\0') {
        return false;
    }
    out_value = static_cast<u64>(parsed);
    return true;
}

bool parse_double_arg(const char* text, double& out_value) {
    if (!text || text[0] == '\0') {
        return false;
    }
    char* end = nullptr;
    const double parsed = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(parsed)) {
        return false;
    }
    out_value = parsed;
    return true;
}

bool read_text_file(const std::string& path, std::string& out_text, std::string& out_error) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        out_error = "Failed to open file: " + path;
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        out_error = "Failed to determine file size: " + path;
        return false;
    }
    const usize byte_count = static_cast<usize>(size);
    if (byte_count > kMaxTextFileBytes) {
        out_error = "File exceeds 32 MiB size limit: " + path;
        return false;
    }
    file.seekg(0, std::ios::beg);
    out_text.resize(byte_count);
    if (byte_count > 0u) {
        file.read(out_text.data(), static_cast<std::streamsize>(byte_count));
        if (!file || static_cast<usize>(file.gcount()) != byte_count) {
            out_text.clear();
            out_error = "Failed to read file: " + path;
            return false;
        }
    }
    return true;
}

bool write_text_file_exclusive(const fs::path& path, const std::string& text, std::string& out_error) {
#if defined(_WIN32)
    const std::wstring wpath = path.wstring();
    HANDLE h = CreateFileW(
        wpath.c_str(),
        GENERIC_WRITE,
        0,
        nullptr,
        CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) {
            out_error = "File already exists (refusing to overwrite): " + path.string();
        } else {
            out_error = "Failed to create file: " + path.string();
        }
        return false;
    }

    bool write_ok = true;
    usize offset = 0u;
    while (offset < text.size()) {
        const usize remaining = text.size() - offset;
        const DWORD chunk = static_cast<DWORD>(std::min<usize>(remaining, 16u * 1024u * 1024u));
        DWORD written = 0u;
        if (!WriteFile(h, text.data() + offset, chunk, &written, nullptr) || written != chunk) {
            write_ok = false;
            break;
        }
        offset += written;
    }
    CloseHandle(h);
    if (!write_ok) {
        std::error_code rm_ec;
        fs::remove(path, rm_ec);
        out_error = "Failed to write file: " + path.string();
        return false;
    }
    return true;
#else
    const std::string spath = path.string();
    const int fd = ::open(spath.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) {
        if (errno == EEXIST) {
            out_error = "File already exists (refusing to overwrite): " + spath;
        } else {
            out_error = "Failed to create file: " + spath;
        }
        return false;
    }
    bool write_ok = true;
    usize offset = 0u;
    while (offset < text.size()) {
        const ssize_t n = ::write(fd, text.data() + offset, text.size() - offset);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            write_ok = false;
            break;
        }
        offset += static_cast<usize>(n);
    }
    ::close(fd);
    if (!write_ok) {
        std::error_code rm_ec;
        fs::remove(path, rm_ec);
        out_error = "Failed to write file: " + spath;
        return false;
    }
    return true;
#endif
}

bool is_windows_reserved_name(std::string_view name) noexcept {
    if (name.size() < 3u || name.size() > 4u) {
        return false;
    }
    char upper[5]{};
    for (usize i = 0u; i < name.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        upper[i] = (c >= 'a' && c <= 'z') ? static_cast<char>(c - ('a' - 'A')) : static_cast<char>(c);
    }
    const std::string_view u(upper, name.size());
    if (u == "CON" || u == "PRN" || u == "AUX" || u == "NUL") {
        return true;
    }
    if (u.size() == 4u && u[3] >= '1' && u[3] <= '9') {
        const std::string_view prefix = u.substr(0u, 3u);
        if (prefix == "COM" || prefix == "LPT") {
            return true;
        }
    }
    return false;
}

bool is_safe_identifier(std::string_view name) noexcept {
    if (name.empty() || name.size() > kMaxIdentifierLen) {
        return false;
    }
    for (unsigned char ch : name) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        if (!ok) {
            return false;
        }
    }
    if (is_windows_reserved_name(name)) {
        return false;
    }
    return true;
}

bool is_safe_relative_path(std::string_view path) noexcept {
    if (path.empty() || path.size() > 256u) {
        return false;
    }
    if (path.front() == '/' || path.front() == '\\') {
        return false;
    }
    if (path.find("..") != std::string_view::npos) {
        return false;
    }
    for (unsigned char ch : path) {
        if (ch == ':' || ch == '\0' || ch < 0x20u) {
            return false;
        }
    }
    const fs::path p(std::string(path).c_str());
    if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) {
        return false;
    }
    return true;
}

bool is_safe_launcher_filename(std::string_view name) noexcept {
    if (name.empty() || name.size() > 128u) {
        return false;
    }
    if (name == "." || name == ".." || name.find("..") != std::string_view::npos) {
        return false;
    }
    if (name.front() == '.' || name.back() == '.' || name.front() == '-') {
        return false;
    }
    for (unsigned char ch : name) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
        if (!ok) {
            return false;
        }
    }
    const usize dot = name.find('.');
    const std::string_view stem = (dot == std::string_view::npos) ? name : name.substr(0u, dot);
    if (stem.empty() || is_windows_reserved_name(stem)) {
        return false;
    }
    return true;
}

bool is_safe_workspace_dir_path(std::string_view path, std::string& out_error) {
    out_error.clear();
    if (path.empty() || path.size() > 512u) {
        out_error = "Invalid game directory path: must be non-empty and at most 512 bytes";
        return false;
    }
    for (char ch : path) {
        if (static_cast<unsigned char>(ch) < 0x20u || ch == '\0') {
            out_error = "Invalid game directory path: control characters are not allowed";
            return false;
        }
    }
    if (path.size() >= 2u &&
        ((path[0] == '\\' && path[1] == '\\') || (path[0] == '/' && path[1] == '/'))) {
        out_error = "Invalid game directory path: UNC and device paths are not allowed";
        return false;
    }

    auto has_invalid_segment_chars = [](std::string_view seg) noexcept {
        for (char c : seg) {
            if (c == ':' || c == '*' || c == '?' || c == '"' ||
                c == '<' || c == '>' || c == '|') {
                return true;
            }
        }
        return false;
    };
    auto segment_is_reserved = [](std::string_view seg) noexcept {
        const usize dot = seg.find('.');
        const std::string_view stem = (dot == std::string_view::npos) ? seg : seg.substr(0u, dot);
        return is_windows_reserved_name(stem);
    };

    const fs::path target{std::string(path)};
    for (const fs::path& part : target.relative_path()) {
        const std::string seg = part.string();
        if (seg.empty() || seg == ".") {
            continue;
        }
        if (seg == "..") {
            out_error = "Invalid game directory path: '..' traversal is not allowed";
            return false;
        }
        if (seg.back() == '.' || seg.back() == ' ') {
            out_error = "Invalid game directory path: segments must not end with '.' or space";
            return false;
        }
        if (has_invalid_segment_chars(seg)) {
            out_error = "Invalid game directory path: segment contains invalid characters";
            return false;
        }
        if (segment_is_reserved(seg)) {
            out_error = "Invalid game directory path: Windows reserved device names are not allowed";
            return false;
        }
    }

    std::error_code ec;
    const fs::path cwd = fs::current_path(ec);
    if (ec) {
        out_error = "Failed to determine current working directory: " + ec.message();
        return false;
    }
    const fs::path canon_cwd = fs::weakly_canonical(cwd, ec);
    if (ec) {
        out_error = "Failed to canonicalize current working directory: " + ec.message();
        return false;
    }
    const fs::path abs_target = target.is_absolute() ? target : (cwd / target);
    const fs::path canon_target = fs::weakly_canonical(abs_target, ec);
    if (ec) {
        out_error = "Failed to canonicalize game directory path: " + ec.message();
        return false;
    }

    auto split_parts = [](const fs::path& p) {
        std::vector<std::string> parts;
        for (const fs::path& part : p) {
            const std::string s = part.string();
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
        for (usize i = 0u; i < a.size(); ++i) {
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

    const std::vector<std::string> cwd_parts = split_parts(canon_cwd);
    const std::vector<std::string> target_parts = split_parts(canon_target);

    if (target_parts.size() <= cwd_parts.size()) {
        out_error = "Invalid game directory path: must be a subdirectory inside the current workspace";
        return false;
    }
    for (usize i = 0u; i < cwd_parts.size(); ++i) {
        if (!parts_equal(cwd_parts[i], target_parts[i])) {
            out_error = "Invalid game directory path: escapes the current workspace directory";
            return false;
        }
    }
    for (usize i = cwd_parts.size(); i < target_parts.size(); ++i) {
        const std::string_view seg = target_parts[i];
        if (seg == ".." || seg.back() == '.' || seg.back() == ' ' || segment_is_reserved(seg)) {
            out_error = "Invalid game directory path: resolved path contains a forbidden segment";
            return false;
        }
    }

    return true;
}

std::string normalize_slashes(std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    return path;
}

void print_usage() {
    std::cout
        << "geai_agent - GameEngineForAI v10.2.0 (ABI v5.2) CLI-First Agent Processor & Live DX11 Host\n"
        << "\n"
        << "Usage:\n"
        << "  geai_agent capabilities\n"
        << "  geai_agent daemon  (persistent newline-delimited JSON-RPC over stdin/stdout)\n"
        << "  geai_agent style-init <out.style.json> [--preset tactical_clean|pixel_art|noir|cozy_pastel|retro_crt|cyberpunk|custom]\n"
        << "  geai_agent asset-gen <out.png> --kind <hd_hero|hd_enemy|hd_orb|hd_tile|hd_crate|brick|metal|wood|grass|water|grid|hero_sheet|enemy_sheet>\n"
        << "                                   [--vector-json <recipe.json>] [--size N] [--style <file.json|preset>] [--seed S]\n"
        << "  geai_agent asset-gen-3d <out.glb> [--kind <pillar|crate|tree|rock|building|vehicle|sword|character> | --mesh-json <recipe.json>]\n"
        << "                                   [--preview-out <turntable.png>] [--size N] [--color #RRGGBB] [--scale S] [--metallic M] [--roughness R]\n"
        << "  geai_agent sfx-gen <out.wav> --kind <laser|explosion|jump|coin|hit|footstep|engine|ambient>\n"
        << "                                   [--duration S] [--seed N]\n"
        << "  geai_agent audit-visual <image.png> [--frames N] [--style <file.json|preset>]\n"
        << "  geai_agent new-game <game_dir> --name <game_name> [--template topdown|platformer|fps3d|racing3d] [--style <preset>]\n"
        << "  geai_agent build-game <game_dir>\n"
        << "  geai_agent scene-validate <scene.json>\n"
        << "  geai_agent scene-patch <scene.json> <patch.json> [--out <out.json>]\n"
        << "  geai_agent asset-verify <assets.manifest.json> [--repo-root <dir>]\n"
        << "  geai_agent asset-cook <in.png> <out.png> [--tolerance N] [--no-remove-bg] [--no-crop] [--width W] [--height H] [--pixel-art]\n"
        << "  geai_agent asset-cook-3d <in.glb> --out <dir>\n"
        << "  geai_agent qa-gate <dll_path> --manifests <dir> --scenario <file.json> [--style <preset|file>] [--out strip.png]\n"
        << "  geai_agent playtest-bot <dll_path> [--persona explorer|combat|speedrunner] [--ticks N] [--seed S] [--visual-audit] [--style <file.json|preset>] [--out heatmap.json]\n"
        << "  geai_agent package <dll_path> --out <dir> [--assets <dir>] [--name <game_name>]\n"
        << "  geai_agent input-validate <input_map.json>\n"
        << "  geai_agent level-validate <level.json>\n"
        << "  geai_agent level3d-validate <level3d.json>\n"
        << "  geai_agent level3d-preview <level3d.json> --out <preview.png> [--multi-cam] [--som] [--width W] [--height H] [--audit-visual]\n"
        << "  geai_agent level3d-patch <level3d.json> <patch.json> [--out <out.json>]\n"
        << "  geai_agent vfx-init <out.vfx.json> [--preset fire|explosion|magic_portal|sparks|smoke] [--overwrite]\n"
        << "  geai_agent vfx-validate <file.vfx.json>\n"
        << "  geai_agent vfx-preview <file.vfx.json> --out <strip.png> [--frames N] [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset|file>]\n"
        << "  geai_agent mat-init <out.mat.json> [--preset brushed_steel|obsidian_stone|neon_emissive|toon_hero|gold_alloy|matte_wood] [--overwrite]\n"
        << "  geai_agent mat-validate <file.mat.json>\n"
        << "  geai_agent mat-preview <file.mat.json> --out <strip.png> [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset|file>]\n"
        << "  geai_agent fx-init <out.fx.json> [--preset cinematic_agx|cyberpunk_bloom|noir_contrast|retro_warm|clean_tactical] [--overwrite]\n"
        << "  geai_agent fx-validate <file.fx.json>\n"
        << "  geai_agent fx-preview <file.fx.json> --out <strip.png> [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset|file>]\n"
        << "  geai_agent test-scenario <dll_path> <scenario.json>\n"
        << "  geai_agent verify-conflicts <manifest_dir> [--check-files] [--repo-root <dir>] [--mermaid]\n"
        << "  geai_agent module-run <dll_path> [dll_path2 ...] [--ticks N] [--frames K]\n"
        << "                                   [--debug] [--out strip.png] [--width W] [--height H]\n"
        << "                                   [--shader file.hlsl] [--style <file.json|preset>]\n"
        << "                                   [--pak archive.gpak ...] [--trace trace.json] [--trace-out trace.json]\n"
        << "                                   [--verify-determinism] [--verify-snapshot]\n"
        << "                                   [--fuzz-ticks N] [--seed S]\n"
        << "                                   [--record-inputs file.bin] [--replay-inputs file.bin]\n"
        << "                                   [--export-wav file.wav] [--profile] [--window] [--context-window]\n"
        << "                                   [--som] [--som-json file.json] [--multi-cam]\n"
        << "                                   [--debug-view lit|depth|normal|wireframe]\n"
        << "  geai_agent context-dump <dll_path> [dll_path2 ...] [--ticks N]\n"
        << "  geai_agent render-3d-demo [--out demo3d.png] [--width W] [--height H] [--obj mesh.obj]\n"
        << "  geai_agent check-shader <hlsl_file> [--entry main] [--profile ps_5_0]\n"
        << "  geai_agent diff-png <a.png> <b.png> [--out diff.png] [--threshold T]\n"
        << "  geai_agent inspect-dll <dll_path>\n"
        << "  geai_agent benchmark <dll_path> [dll_path2 ...] [--ticks 3600] [--trace-out trace.json]\n"
        << "  geai_agent scaffold <game_dir> <system_name> --phase <phase> --owner <agent>\n"
        << "                                   [--3d] [--with-shader]\n"
        << "  geai_agent --help\n";
}


bool write_input_records(const std::string& path,
                         const std::vector<GeaiInputRecord>& records,
                         std::string& out_error) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        out_error = "Failed to open input recording file for writing: " + path;
        return false;
    }
    file.write(kInputRecordMagic, sizeof(kInputRecordMagic));
    if (!records.empty()) {
        file.write(reinterpret_cast<const char*>(records.data()),
                   static_cast<std::streamsize>(records.size() * sizeof(GeaiInputRecord)));
    }
    if (!file.good()) {
        out_error = "Failed to write input recording file: " + path;
        return false;
    }
    return true;
}

bool read_input_records(const std::string& path,
                        std::vector<GeaiInputRecord>& out_records,
                        std::string& out_error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        out_error = "Failed to open input recording file: " + path;
        return false;
    }
    char magic[8]{};
    file.read(magic, sizeof(magic));
    if (!file || std::memcmp(magic, kInputRecordMagic, sizeof(kInputRecordMagic)) != 0) {
        out_error = "Invalid input recording header (expected GEAIINP1): " + path;
        return false;
    }
    file.seekg(0, std::ios::end);
    const std::streamoff total_size = file.tellg();
    if (total_size < static_cast<std::streamoff>(sizeof(kInputRecordMagic))) {
        out_error = "Truncated input recording file: " + path;
        return false;
    }
    if (static_cast<usize>(total_size) > kMaxInputRecordsBytes) {
        out_error = "Input recording file exceeds 64 MiB limit: " + path;
        return false;
    }
    const usize payload_bytes = static_cast<usize>(total_size) - sizeof(kInputRecordMagic);
    if ((payload_bytes % sizeof(GeaiInputRecord)) != 0u) {
        out_error = "Corrupted input recording payload size: " + path;
        return false;
    }
    const usize count = payload_bytes / sizeof(GeaiInputRecord);
    out_records.resize(count);
    file.seekg(static_cast<std::streamoff>(sizeof(kInputRecordMagic)), std::ios::beg);
    if (count > 0u) {
        file.read(reinterpret_cast<char*>(out_records.data()),
                  static_cast<std::streamsize>(payload_bytes));
        if (!file) {
            out_records.clear();
            out_error = "Failed to read input records: " + path;
            return false;
        }
        for (const auto& rec : out_records) {
            if (!std::isfinite(rec.mouse_world_x) || !std::isfinite(rec.mouse_world_y)) {
                out_records.clear();
                out_error = "Non-finite mouse coordinates in input recording: " + path;
                return false;
            }
        }
    }
    return true;
}



bool load_style_arg(std::string_view spec,
                    geai::style::StyleProfile& out,
                    std::string& out_error) {
    if (spec.empty()) {
        out = geai::style::make_preset("tactical_clean");
        return true;
    }
    if (geai::style::is_valid_preset(spec)) {
        out = geai::style::make_preset(spec);
        return true;
    }
    std::string text;
    if (!read_text_file(std::string(spec), text, out_error)) {
        return false;
    }
    return geai::style::parse_style_json(text, out, out_error);
}

void apply_scenario_tick_inputs(FrameCaptureBuffer& capture,
                                GeaiHostContext& ctx,
                                u32 t,
                                const std::vector<geai::sequencer::ScriptedStep>* steps) noexcept {
    u8 prev_keys[256]{};
    std::memcpy(prev_keys, capture.input_state.keys, sizeof(prev_keys));
    u8 next_keys[256]{};

    if ((ctx.buttons & GEAI_BTN_UP) != 0u) next_keys['W'] = 1u;
    if ((ctx.buttons & GEAI_BTN_DOWN) != 0u) next_keys['S'] = 1u;
    if ((ctx.buttons & GEAI_BTN_LEFT) != 0u) next_keys['A'] = 1u;
    if ((ctx.buttons & GEAI_BTN_RIGHT) != 0u) next_keys['D'] = 1u;
    if ((ctx.buttons & GEAI_BTN_INTERACT) != 0u) next_keys['E'] = 1u;
    if ((ctx.buttons & (GEAI_BTN_JUMP | GEAI_BTN_ACTION)) != 0u) next_keys[0x20u] = 1u;
    if ((ctx.buttons & GEAI_BTN_DASH) != 0u) next_keys[0x10u] = 1u;

    if (steps != nullptr) {
        for (const auto& step : *steps) {
            if (t >= step.start_tick && t <= step.end_tick) {
                for (u8 vk : step.keys) {
                    next_keys[vk] = 1u;
                }
                if (step.has_mouse_screen) {
                    ctx.mouse_x = step.mouse_x;
                    ctx.mouse_y = step.mouse_y;
                    capture.ui_mouse_x = step.mouse_x;
                    capture.ui_mouse_y = step.mouse_y;
                }
            }
        }
    }

    for (usize vk = 0u; vk < 256u; ++vk) {
        capture.input_state.keys[vk] = next_keys[vk];
        capture.input_state.keys_pressed[vk] = (next_keys[vk] != 0u && prev_keys[vk] == 0u) ? 1u : 0u;
    }
}

bool run_determinism_check(const std::vector<std::string>& dll_paths,
                           u32 ticks,
                           const std::vector<GeaiInputRecord>& inputs,
                           const GeaiArtStyle* art_style,
                           u64 expected_hash,
                           std::string& out_error,
                           const std::vector<geai::sequencer::ScriptedStep>* steps) {
    geai::module::MultiModuleOrchestrator check_orch;
    for (const auto& path : dll_paths) {
        if (!check_orch.load_module(path, kModulePersistentBytes, out_error)) {
            return false;
        }
    }
    if (!check_orch.finalize_schedule(out_error)) {
        return false;
    }
    FrameCaptureBuffer check_buf;
    if (art_style) {
        check_buf.art_style = *art_style;
        check_buf.has_art_style = true;
    }
    GeaiHostContext check_ctx{};
    init_host_context(check_ctx, check_buf);
    if (check_orch.init_all(check_ctx) != 0) {
        out_error = "Determinism replay init_all failed";
        check_orch.unload_all(&check_ctx);
        return false;
    }
    for (u32 t = 0u; t < ticks; ++t) {
        check_ctx.prev_buttons = check_ctx.buttons;
        if (t < inputs.size()) {
            check_ctx.buttons = inputs[t].buttons;
            check_ctx.mouse_buttons = inputs[t].mouse_buttons;
            check_ctx.mouse_world_x = inputs[t].mouse_world_x;
            check_ctx.mouse_world_y = inputs[t].mouse_world_y;
        } else {
            check_ctx.buttons = 0u;
            check_ctx.mouse_buttons = 0u;
            check_ctx.mouse_world_x = 0.0f;
            check_ctx.mouse_world_y = 0.0f;
        }
        check_ctx.tick = t;
        check_ctx.dt = 1.0f / 60.0f;
        check_buf.clear_frame();
        clear_host_error(&check_buf);
        apply_scenario_tick_inputs(check_buf, check_ctx, t, steps);
        check_buf.ui_prev_mouse_buttons = check_buf.ui_mouse_buttons;
        check_buf.ui_mouse_buttons = check_ctx.mouse_buttons;
        check_buf.ui_buttons_mask = check_ctx.buttons;
        if ((check_buf.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
            check_buf.ui_active_slider_id = 0u;
        }
        if (check_orch.tick_all(check_ctx) != 0) {
            out_error = "Determinism replay tick_all failed";
            check_orch.unload_all(&check_ctx);
            return false;
        }
    }
    const u64 replay_hash = check_orch.combined_state_hash(check_ctx);
    check_orch.unload_all(&check_ctx);
    if (replay_hash != expected_hash) {
        out_error = "State hash mismatch: run1=" + format_hex_u64(expected_hash) +
                    " run2=" + format_hex_u64(replay_hash);
        return false;
    }
    return true;
}

}  // namespace geai::agent
