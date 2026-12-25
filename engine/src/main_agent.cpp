#include "geai/anti_slop.hpp"
#include "geai/asset_cook.hpp"
#include "geai/audio.hpp"
#include "geai/audio_output.hpp"
#include "geai/conflict_checker.hpp"
#include "geai/game_templates.hpp"
#include "geai/gltf.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/image.hpp"
#include "geai/input_map.hpp"
#include "geai/level_kit.hpp"
#include "geai/materials_assets.hpp"
#include "geai/memory.hpp"
#include "geai/module_api.h"
#include "geai/module_host.hpp"
#include "geai/pak_archive.hpp"
#include "geai/picture.hpp"
#include "geai/scene.hpp"
#include "geai/sequencer_qa.hpp"
#include "geai/style.hpp"
#include "geai/types.hpp"
#include "geai/ui.hpp"
#include "geai/vector_art.hpp"
#include "geai/wav_loader.hpp"
#include "geai/window.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using geai::f32;
using geai::f64;
using geai::i32;
using geai::u32;
using geai::u64;
using geai::u8;
using geai::usize;

namespace fs = std::filesystem;

constexpr usize kModulePersistentBytes  = 1024ULL * 1024ULL;          // 1 MiB per DLL
constexpr u32   kMaxTicks               = 10'000'000u;
constexpr u32   kMaxWavTicks            = 60u * 600u;                 // 10 minutes at 60 Hz
constexpr u32   kMaxDimension           = 8192u;
constexpr u32   kMaxFrames              = 256u;
constexpr usize kMaxTextFileBytes       = 32ULL * 1024ULL * 1024ULL;  // 32 MiB
constexpr usize kMaxInputRecordsBytes   = 64ULL * 1024ULL * 1024ULL;  // 64 MiB
constexpr usize kMaxFrameQuads          = 65536u;
constexpr usize kMaxFrameMeshes3D       = 65536u;
constexpr usize kMaxFrameDebugBoxes     = 65536u;
constexpr usize kMaxFrameTexts          = 65536u;
constexpr usize kMaxFrameLights         = 1024u;
constexpr usize kMaxIdentifierLen       = 64u;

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
    if (!text || text[0] == '\0' || text[0] == '-') {
        return false;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || parsed > 0xFFFFFFFFULL) {
        return false;
    }
    out_value = static_cast<u32>(parsed);
    return true;
}

bool parse_u64_arg(const char* text, u64& out_value) {
    if (!text || text[0] == '\0' || text[0] == '-') {
        return false;
    }
    char* end = nullptr;
    const int base = (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) ? 16 : 10;
    const unsigned long long parsed = std::strtoull(text, &end, base);
    if (end == text || *end != '\0') {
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

std::string normalize_slashes(std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    return path;
}

void print_usage() {
    std::cout
        << "geai_agent - GameEngineForAI v4.1 CLI-First Agent Processor & Live DX11 Host\n"
        << "\n"
        << "Usage:\n"
        << "  geai_agent capabilities\n"
        << "  geai_agent style-init <out.style.json> [--preset tactical_clean|pixel_art|noir|cozy_pastel|retro_crt|cyberpunk|custom]\n"
        << "  geai_agent asset-gen <out.png> --kind <brick|metal|wood|grass|water|grid|hero_sheet|enemy_sheet>\n"
        << "                                   [--size N] [--style <file.json|preset>] [--seed S]\n"
        << "  geai_agent audit-visual <image.png> [--frames N] [--style <file.json|preset>]\n"
        << "  geai_agent new-game <game_dir> --name <game_name> [--style <preset>] [--3d]\n"
        << "  geai_agent scene-validate <scene.json>\n"
        << "  geai_agent scene-patch <scene.json> <patch.json> [--out <out.json>]\n"
        << "  geai_agent asset-verify <assets.manifest.json> [--repo-root <dir>]\n"
        << "  geai_agent asset-cook <in.png> <out.png> [--tolerance N] [--no-remove-bg] [--no-crop] [--width W] [--height H] [--pixel-art]\n"
        << "  geai_agent qa-gate <dll_path> --manifests <dir> --scenario <file.json> [--style <preset|file>] [--out strip.png]\n"
        << "  geai_agent input-validate <input_map.json>\n"
        << "  geai_agent level-validate <level.json>\n"
        << "  geai_agent test-scenario <dll_path> <scenario.json>\n"
        << "  geai_agent verify-conflicts <manifest_dir> [--check-files] [--repo-root <dir>] [--mermaid]\n"
        << "  geai_agent module-run <dll_path> [dll_path2 ...] [--ticks N] [--frames K]\n"
        << "                                   [--debug] [--out strip.png] [--width W] [--height H]\n"
        << "                                   [--shader file.hlsl] [--style <file.json|preset>]\n"
        << "                                   [--verify-determinism] [--verify-snapshot]\n"
        << "                                   [--fuzz-ticks N] [--seed S]\n"
        << "                                   [--record-inputs file.bin] [--replay-inputs file.bin]\n"
        << "                                   [--export-wav file.wav] [--profile] [--window] [--context-window]\n"
        << "  geai_agent context-dump <dll_path> [dll_path2 ...] [--ticks N]\n"
        << "  geai_agent render-3d-demo [--out demo3d.png] [--width W] [--height H] [--obj mesh.obj]\n"
        << "  geai_agent check-shader <hlsl_file> [--entry main] [--profile ps_5_0]\n"
        << "  geai_agent diff-png <a.png> <b.png> [--out diff.png] [--threshold T]\n"
        << "  geai_agent inspect-dll <dll_path>\n"
        << "  geai_agent benchmark <dll_path> [dll_path2 ...] [--ticks 3600]\n"
        << "  geai_agent scaffold <game_dir> <system_name> --phase <phase> --owner <agent>\n"
        << "                                   [--3d] [--with-shader]\n"
        << "  geai_agent --help\n";
}

// ============================================================================
// Procedural Chiptune SFX Bank (for GeaiSfxId in --window mode)
// ============================================================================

std::vector<geai::audio::Sound> build_agent_sfx_bank() {
    using geai::audio::Note;
    using geai::audio::Sound;
    using geai::audio::Wave;

    auto make_sound = [](const char* name,
                         Wave wave,
                         f32 volume,
                         f32 step_sec,
                         f32 slide,
                         f32 vibrato,
                         f32 fade,
                         const char* notes_str) -> Sound {
        Sound s{};
        s.name = name;
        s.wave = wave;
        s.volume = volume;
        s.step_seconds = step_sec;
        s.slide = slide;
        s.vibrato = vibrato;
        s.fade = fade;
        std::string parse_err;
        geai::audio::parse_notes(notes_str, s.notes, parse_err);
        return s;
    };

    std::vector<Sound> bank;
    bank.reserve(9u);
    // Index matches GeaiSfxId directly (0 = NONE).
    bank.push_back(make_sound("none", Wave::Sine, 0.0f, 0.01f, 0.0f, 0.0f, 1.0f, "-"));
    bank.push_back(make_sound("shoot", Wave::Pulse, 0.40f, 0.045f, -12.0f, 0.0f, 0.9f, "C6 G5"));
    bank.push_back(make_sound("hit", Wave::Noise, 0.48f, 0.05f, -8.0f, 0.0f, 1.0f, "E4 C3"));
    bank.push_back(make_sound("explosion", Wave::Noise, 0.60f, 0.09f, -16.0f, 0.0f, 1.0f, "G3:2 D3:2 A2:3"));
    bank.push_back(make_sound("pickup", Wave::Square, 0.42f, 0.055f, 4.0f, 0.0f, 0.7f, "E5 G5 B5 E6"));
    bank.push_back(make_sound("dash", Wave::Saw, 0.36f, 0.04f, 10.0f, 0.0f, 0.95f, "A4 D5 G5"));
    bank.push_back(make_sound("boss_roar", Wave::Saw, 0.58f, 0.11f, -10.0f, 2.5f, 0.85f, "C3:2 B2:2 A2:3 G2:3"));
    bank.push_back(make_sound("level_up", Wave::Triangle, 0.50f, 0.07f, 0.0f, 0.5f, 0.5f, "C5 E5 G5 C6:2 E6:2"));
    bank.push_back(make_sound("game_over", Wave::Square, 0.48f, 0.12f, -3.0f, 1.0f, 0.8f, "E4 D#4 D4 C#4:3"));
    return bank;
}

// ============================================================================
// Built-in Procedural 3D Mesh Cache (cube, plane, sphere, cylinder)
// ============================================================================

struct BuiltinMesh3D {
    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
};

struct BuiltinMeshCache {
    BuiltinMesh3D meshes[4];  // 0=cube, 1=plane, 2=sphere, 3=cylinder
    std::vector<geai::gpu::MeshVertex3D> tinted_scratch;
    bool initialized = false;

    void init() {
        if (initialized) {
            return;
        }
        geai::gpu::build_cube_mesh(
            1.0f, 1.0f, 1.0f, 1.0f,
            meshes[GEAI_MESH_CUBE].verts, meshes[GEAI_MESH_CUBE].indices);
        geai::gpu::build_plane_mesh(
            1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
            meshes[GEAI_MESH_PLANE].verts, meshes[GEAI_MESH_PLANE].indices);
        geai::gpu::build_sphere_mesh(
            0.5f, 12u, 16u, 1.0f, 1.0f, 1.0f,
            meshes[GEAI_MESH_SPHERE].verts, meshes[GEAI_MESH_SPHERE].indices);
        geai::gpu::build_cylinder_mesh(
            0.5f, 1.0f, 16u, 1.0f, 1.0f, 1.0f,
            meshes[GEAI_MESH_CYLINDER].verts, meshes[GEAI_MESH_CYLINDER].indices);
        initialized = true;
    }
};

// ============================================================================
// Frame Capture Callbacks (ABI v4)
// ============================================================================

struct UiRectDraw {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 w = 0.0f;
    f32 h = 0.0f;
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
};

struct DeferredTexture {
    u32 w = 0u;
    u32 h = 0u;
    std::vector<u8> rgba;
    std::string png_path;
    bool pixel_art = true;
    u32 gpu_id = 0u;
    bool attempted = false;
};

struct FrameCaptureBuffer {
    std::vector<geai::gpu::Quad2D> quads;
    std::vector<geai::gpu::PointLight2D> lights;
    std::vector<geai::gpu::DebugBox2D> debug_boxes;
    std::vector<geai::gpu::Occluder2D> occluders;
    std::vector<geai::gpu::TextDraw> texts;
    std::vector<UiRectDraw> ui_rects;
    std::vector<GeaiMesh3DInstance> meshes_3d;
    std::vector<GeaiMesh3DPbrInstance> meshes_3d_pbr;
    std::vector<geai::gpu::Billboard3D> billboards_3d;
    std::vector<geai::gpu::PointLight3D> lights_3d;
    std::vector<DeferredTexture> textures;        // 1-based handles returned to DLLs
    std::vector<BuiltinMesh3D> custom_meshes;     // 100-based handles returned to DLLs
    geai::audio::wav::SampleMixer wav_mixer;
    geai::gpu::Camera2D camera{};
    geai::gpu::Camera3D camera_3d{};
    f32 target_aspect = 16.0f / 9.0f;
    bool has_camera_3d = false;
    f32 ambient_intensity = 0.18f;
    f32 clear_r = 0.03f;
    f32 clear_g = 0.04f;
    f32 clear_b = 0.07f;
    bool has_post_process_override = false;
    geai::gpu::PostProcessConfig post_process_override{};
    bool has_fog_3d_override = false;
    geai::gpu::Fog3D fog_3d_override{};
    bool has_skybox_3d_override = false;
    geai::gpu::Skybox3D skybox_3d_override{};
    GeaiArtStyle art_style{};
    bool has_art_style = false;
    u32 music_track_id = geai::audio::Mixer::kNoMusic;
    f32 music_intensity = 0.0f;
    u64 sfx_events = 0u;
    u64 anomalies = 0u;
    geai::audio::Mixer* mixer = nullptr;  // Non-null in --window or --export-wav mode

    void clear_frame() noexcept {
        quads.clear();
        lights.clear();
        debug_boxes.clear();
        occluders.clear();
        texts.clear();
        ui_rects.clear();
        meshes_3d.clear();
        meshes_3d_pbr.clear();
        billboards_3d.clear();
        lights_3d.clear();
        has_camera_3d = false;
    }
};

inline bool finite_f32(f32 v) noexcept {
    return std::isfinite(v);
}

void cb_set_camera_2d(void* user, float center_x, float center_y, float view_w, float view_h, float ambient) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(center_x) || !finite_f32(center_y) || !finite_f32(view_w) ||
        !finite_f32(view_h) || !finite_f32(ambient) || view_w <= 0.0f || view_h <= 0.0f) {
        ++buf->anomalies;
        return;
    }
    buf->camera.center_x = center_x;
    buf->camera.center_y = center_y;
    buf->camera.view_height = view_h;
    buf->camera.view_width = (buf->target_aspect > 0.01f) ? (view_h * buf->target_aspect) : view_w;
    buf->ambient_intensity = std::clamp(ambient, 0.0f, 1.0f);
}

void cb_emit_ui_rect(void* user, float x, float y, float w, float h, float r, float g, float b, float a) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(w) || !finite_f32(h) ||
        !finite_f32(r) || !finite_f32(g) || !finite_f32(b) || !finite_f32(a) ||
        w <= 0.0f || h <= 0.0f) {
        ++buf->anomalies;
        return;
    }
    if (buf->ui_rects.size() >= kMaxFrameQuads) {
        ++buf->anomalies;
        return;
    }
    buf->ui_rects.push_back(UiRectDraw{x, y, w, h, r, g, b, a});
}

void cb_emit_quad(void* user, const GeaiDrawQuad* q) {
    if (!user || !q) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(q->x) || !finite_f32(q->y) || !finite_f32(q->w) || !finite_f32(q->h) ||
        !finite_f32(q->rot) || !finite_f32(q->r) || !finite_f32(q->g) || !finite_f32(q->b) ||
        !finite_f32(q->a) || !finite_f32(q->emissive) ||
        !finite_f32(q->u0) || !finite_f32(q->v0) || !finite_f32(q->u1) || !finite_f32(q->v1)) {
        ++buf->anomalies;
        return;
    }
    if (buf->quads.size() >= kMaxFrameQuads) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::Quad2D out{};
    out.x = q->x;
    out.y = q->y;
    out.w = q->w;
    out.h = q->h;
    out.rotation = q->rot;
    out.r = q->r;
    out.g = q->g;
    out.b = q->b;
    out.a = q->a;
    out.emissive = q->emissive;
    out.texture_id = q->texture_id;
    out.u0 = q->u0;
    out.v0 = q->v0;
    out.u1 = q->u1;
    out.v1 = q->v1;
    out.blend = (q->blend_mode == static_cast<uint32_t>(GEAI_BLEND_ADDITIVE))
                    ? geai::gpu::BlendMode::Additive
                    : geai::gpu::BlendMode::Alpha;
    buf->quads.push_back(out);
}

void cb_emit_light(void* user, const GeaiPointLight* l) {
    if (!user || !l) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(l->x) || !finite_f32(l->y) || !finite_f32(l->radius) ||
        !finite_f32(l->intensity) || !finite_f32(l->r) || !finite_f32(l->g) || !finite_f32(l->b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->lights.size() >= kMaxFrameLights) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::PointLight2D out{};
    out.x = l->x;
    out.y = l->y;
    out.radius = l->radius;
    out.intensity = l->intensity;
    out.r = l->r;
    out.g = l->g;
    out.b = l->b;
    buf->lights.push_back(out);
}

void cb_emit_debug_box(void* user, const GeaiDebugBox* b) {
    if (!user || !b) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(b->min_x) || !finite_f32(b->min_y) || !finite_f32(b->max_x) || !finite_f32(b->max_y) ||
        !finite_f32(b->r) || !finite_f32(b->g) || !finite_f32(b->b)) {
        ++buf->anomalies;
        return;
    }
    if (buf->debug_boxes.size() >= kMaxFrameDebugBoxes) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::DebugBox2D out{};
    out.min_x = b->min_x;
    out.min_y = b->min_y;
    out.max_x = b->max_x;
    out.max_y = b->max_y;
    out.r = b->r;
    out.g = b->g;
    out.b = b->b;
    buf->debug_boxes.push_back(out);
}

void cb_emit_text(void* user, const GeaiDrawText* text) {
    if (!user || !text || !text->text || text->text[0] == '\0') {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(text->x) || !finite_f32(text->y) || !finite_f32(text->scale) ||
        !finite_f32(text->r) || !finite_f32(text->g) || !finite_f32(text->b) || !finite_f32(text->a)) {
        ++buf->anomalies;
        return;
    }
    if (buf->texts.size() >= kMaxFrameTexts) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::TextDraw out{};
    out.x = text->x;
    out.y = text->y;
    out.scale = text->scale;
    out.r = text->r;
    out.g = text->g;
    out.b = text->b;
    out.a = text->a;
    out.text = text->text;
    buf->texts.push_back(std::move(out));
}

void cb_emit_sfx(void* user, GeaiSfxId sfx, float volume, float /*pitch*/) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (sfx == GEAI_SFX_NONE) {
        return;
    }
    ++buf->sfx_events;
    if (buf->mixer) {
        const u32 idx = static_cast<u32>(sfx);
        if (idx >= 1u && idx <= 8u) {
            const f32 vol = finite_f32(volume) ? std::clamp(volume, 0.0f, 1.0f) : 0.7f;
            buf->mixer->play(idx, vol, 0.0f);
        }
    }
}

void cb_emit_sfx_spatial(void* user, GeaiSfxId sfx, float world_x, float world_y, float volume, float pitch) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (sfx == GEAI_SFX_NONE) {
        return;
    }
    if (!finite_f32(world_x) || !finite_f32(world_y) || !finite_f32(volume) || !finite_f32(pitch)) {
        ++buf->anomalies;
        return;
    }
    ++buf->sfx_events;
    if (buf->mixer) {
        const u32 idx = static_cast<u32>(sfx);
        if (idx >= 1u && idx <= 8u) {
            const f32 base_vol = std::clamp(volume, 0.0f, 1.0f);
            const geai::audio::SpatialParams sp = geai::audio::compute_spatial_2d(
                buf->camera.center_x, buf->camera.center_y, world_x, world_y, 26.0f, base_vol);
            if (sp.gain > 0.0f) {
                buf->mixer->play_panned(idx, sp.gain, sp.pan);
            }
        }
    }
}

void cb_set_music_state(void* user, uint32_t track_id, float intensity) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(intensity)) {
        ++buf->anomalies;
        return;
    }
    buf->music_track_id = track_id;
    buf->music_intensity = std::clamp(intensity, 0.0f, 1.0f);
    if (buf->mixer) {
        const auto builtin = geai::audio::builtin_music();
        if (track_id == geai::audio::Mixer::kNoMusic || buf->music_intensity <= 0.0f || builtin.empty()) {
            buf->mixer->set_music(geai::audio::Mixer::kNoMusic);
        } else {
            const u32 resolved = track_id % static_cast<u32>(builtin.size());
            buf->mixer->set_music(resolved);
        }
    }
}

void cb_set_camera_3d(void* user, const GeaiCamera3D* cam) {
    if (!user || !cam) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cam->px) || !finite_f32(cam->py) || !finite_f32(cam->pz) ||
        !finite_f32(cam->tx) || !finite_f32(cam->ty) || !finite_f32(cam->tz) ||
        !finite_f32(cam->ux) || !finite_f32(cam->uy) || !finite_f32(cam->uz) ||
        !finite_f32(cam->fov_deg) || !finite_f32(cam->near_z) || !finite_f32(cam->far_z) ||
        cam->fov_deg <= 0.0f || cam->fov_deg >= 179.0f || cam->near_z <= 0.0f || cam->far_z <= cam->near_z) {
        ++buf->anomalies;
        return;
    }
    buf->camera_3d.pos = {cam->px, cam->py, cam->pz};
    buf->camera_3d.target = {cam->tx, cam->ty, cam->tz};
    buf->camera_3d.up = {cam->ux, cam->uy, cam->uz};
    buf->camera_3d.fov_deg = cam->fov_deg;
    buf->camera_3d.near_z = cam->near_z;
    buf->camera_3d.far_z = cam->far_z;
    buf->has_camera_3d = true;
}

void cb_emit_mesh_3d(void* user, const GeaiMesh3DInstance* mesh) {
    if (!user || !mesh) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    bool ok = finite_f32(mesh->r) && finite_f32(mesh->g) && finite_f32(mesh->b) && finite_f32(mesh->a);
    for (int i = 0; i < 16 && ok; ++i) {
        if (!finite_f32(mesh->model_mat4[i])) {
            ok = false;
        }
    }
    if (!ok) {
        ++buf->anomalies;
        return;
    }
    if (buf->meshes_3d.size() >= kMaxFrameMeshes3D) {
        ++buf->anomalies;
        return;
    }
    buf->meshes_3d.push_back(*mesh);
}

void cb_emit_light_3d(void* user, const GeaiPointLight3D* light) {
    if (!user || !light) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(light->x) || !finite_f32(light->y) || !finite_f32(light->z) ||
        !finite_f32(light->radius) || !finite_f32(light->r) || !finite_f32(light->g) ||
        !finite_f32(light->b) || !finite_f32(light->intensity)) {
        ++buf->anomalies;
        return;
    }
    if (buf->lights_3d.size() >= kMaxFrameLights) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::PointLight3D out{};
    out.pos = {light->x, light->y, light->z};
    out.radius = light->radius;
    out.r = light->r;
    out.g = light->g;
    out.b = light->b;
    out.intensity = light->intensity;
    buf->lights_3d.push_back(out);
}

void cb_log_msg(void* /*user*/, const char* msg) {
    if (msg) {
        std::cerr << "[module] " << msg << '\n';
    }
}

uint32_t cb_create_texture_rgba8(void* user, uint32_t w, uint32_t h, const uint8_t* rgba, uint32_t pixel_art) {
    if (!user || !rgba || w == 0u || h == 0u || w > 4096u || h > 4096u) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->textures.size() >= 256u) {
        ++buf->anomalies;
        return 0u;
    }
    const usize bytes = static_cast<usize>(w) * static_cast<usize>(h) * 4u;
    DeferredTexture tex{};
    tex.w = w;
    tex.h = h;
    tex.rgba.assign(rgba, rgba + bytes);
    tex.pixel_art = (pixel_art != 0u);
    buf->textures.push_back(std::move(tex));
    return static_cast<uint32_t>(buf->textures.size());  // 1-based handle
}

uint32_t cb_load_texture_png(void* user, const char* path_utf8, uint32_t pixel_art) {
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->textures.size() >= 256u) {
        ++buf->anomalies;
        return 0u;
    }
    DeferredTexture tex{};
    tex.png_path = path_utf8;
    tex.pixel_art = (pixel_art != 0u);
    buf->textures.push_back(std::move(tex));
    return static_cast<uint32_t>(buf->textures.size());  // 1-based handle
}

uint32_t cb_load_mesh_obj(void* user, const char* path_utf8, float r, float g, float b) {
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        return 0u;
    }
    BuiltinMesh3D mesh{};
    std::string parse_err;
    const std::string_view psv(path_utf8);
    const bool is_glb = (psv.size() >= 4u &&
                         (psv.substr(psv.size() - 4u) == ".glb" || psv.substr(psv.size() - 4u) == ".GLB"));
    if (is_glb) {
        if (!geai::gltf::load_glb_file(path_utf8, mesh.verts, mesh.indices, parse_err)) {
            return 0u;
        }
    } else {
        std::string obj_text;
        std::string io_err;
        if (!read_text_file(path_utf8, obj_text, io_err)) {
            return 0u;
        }
        if (!geai::gpu::load_obj_mesh(obj_text, r, g, b, mesh.verts, mesh.indices, parse_err)) {
            return 0u;
        }
    }
    buf->custom_meshes.push_back(std::move(mesh));
    return 100u + static_cast<uint32_t>(buf->custom_meshes.size() - 1u);
}

void cb_emit_occluder_2d(void* user, float min_x, float min_y, float max_x, float max_y) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(max_x) || !finite_f32(max_y)) {
        ++buf->anomalies;
        return;
    }
    if (buf->occluders.size() >= geai::gpu::kMaxOccluders2D) {
        return;
    }
    buf->occluders.push_back(geai::gpu::Occluder2D{min_x, min_y, max_x, max_y});
}

void cb_set_post_process(void* user, const GeaiPostProcess* pp) {
    if (!user || !pp) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(pp->bloom_threshold) || !finite_f32(pp->bloom_intensity) ||
        !finite_f32(pp->exposure) || !finite_f32(pp->vignette)) {
        ++buf->anomalies;
        return;
    }
    buf->post_process_override.enable_bloom = (pp->enable_bloom != 0u);
    buf->post_process_override.bloom_threshold = std::clamp(pp->bloom_threshold, 0.1f, 4.0f);
    buf->post_process_override.bloom_intensity = std::clamp(pp->bloom_intensity, 0.0f, 2.5f);
    buf->post_process_override.exposure = std::clamp(pp->exposure, 0.2f, 3.0f);
    buf->post_process_override.vignette = std::clamp(pp->vignette, 0.0f, 1.0f);
    buf->has_post_process_override = true;
}

void cb_set_fog_3d(void* user, const GeaiFog3D* fog) {
    if (!user || !fog) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(fog->start) || !finite_f32(fog->end) ||
        !finite_f32(fog->r) || !finite_f32(fog->g) || !finite_f32(fog->b)) {
        ++buf->anomalies;
        return;
    }
    buf->fog_3d_override.enabled = (fog->enabled != 0u);
    buf->fog_3d_override.start = std::clamp(fog->start, 0.5f, 500.0f);
    buf->fog_3d_override.end = std::max(buf->fog_3d_override.start + 1.0f, std::clamp(fog->end, 1.0f, 1000.0f));
    buf->fog_3d_override.r = std::clamp(fog->r, 0.0f, 1.0f);
    buf->fog_3d_override.g = std::clamp(fog->g, 0.0f, 1.0f);
    buf->fog_3d_override.b = std::clamp(fog->b, 0.0f, 1.0f);
    buf->has_fog_3d_override = true;
}

void cb_set_skybox_3d(void* user, const GeaiSkybox3D* sky) {
    if (!user || !sky) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->skybox_3d_override.enabled = (sky->enabled != 0u);
    buf->skybox_3d_override.zenith_r = std::clamp(sky->zenith_r, 0.0f, 4.0f);
    buf->skybox_3d_override.zenith_g = std::clamp(sky->zenith_g, 0.0f, 4.0f);
    buf->skybox_3d_override.zenith_b = std::clamp(sky->zenith_b, 0.0f, 4.0f);
    buf->skybox_3d_override.horizon_r = std::clamp(sky->horizon_r, 0.0f, 4.0f);
    buf->skybox_3d_override.horizon_g = std::clamp(sky->horizon_g, 0.0f, 4.0f);
    buf->skybox_3d_override.horizon_b = std::clamp(sky->horizon_b, 0.0f, 4.0f);
    buf->skybox_3d_override.ground_r = std::clamp(sky->ground_r, 0.0f, 4.0f);
    buf->skybox_3d_override.ground_g = std::clamp(sky->ground_g, 0.0f, 4.0f);
    buf->skybox_3d_override.ground_b = std::clamp(sky->ground_b, 0.0f, 4.0f);
    buf->skybox_3d_override.sun_dir = {sky->sun_dir_x, sky->sun_dir_y, sky->sun_dir_z};
    buf->skybox_3d_override.sun_r = std::clamp(sky->sun_r, 0.0f, 4.0f);
    buf->skybox_3d_override.sun_g = std::clamp(sky->sun_g, 0.0f, 4.0f);
    buf->skybox_3d_override.sun_b = std::clamp(sky->sun_b, 0.0f, 4.0f);
    buf->skybox_3d_override.sun_intensity = std::clamp(sky->sun_intensity, 0.0f, 10.0f);
    buf->has_skybox_3d_override = true;
}

void cb_emit_mesh_3d_pbr(void* user, const GeaiMesh3DPbrInstance* mesh) {
    if (!user || !mesh) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->meshes_3d_pbr.size() >= kMaxFrameMeshes3D * 4u) {
        ++buf->anomalies;
        return;
    }
    buf->meshes_3d_pbr.push_back(*mesh);
}

void cb_emit_billboard_3d(void* user, const GeaiBillboard3D* bb) {
    if (!user || !bb) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->billboards_3d.size() >= kMaxFrameQuads) {
        ++buf->anomalies;
        return;
    }
    geai::gpu::Billboard3D out{};
    out.pos = {bb->x, bb->y, bb->z};
    out.size = bb->size;
    out.r = bb->r;
    out.g = bb->g;
    out.b = bb->b;
    out.a = bb->a;
    out.emissive = bb->emissive;
    out.texture_id = bb->texture_id;
    out.blend = (bb->blend_mode == static_cast<uint32_t>(GEAI_BLEND_ADDITIVE))
                    ? geai::gpu::BlendMode::Additive
                    : geai::gpu::BlendMode::Alpha;
    buf->billboards_3d.push_back(out);
}

uint32_t cb_create_mesh_3d(void* user,
                           const float* pos_xyz,
                           const float* norm_xyz,
                           const float* uv_xy,
                           const float* col_rgba,
                           uint32_t vert_count,
                           const uint32_t* indices,
                           uint32_t index_count) {
    if (!user || !pos_xyz || !indices || vert_count == 0u || index_count < 3u || vert_count > 500000u) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->custom_meshes.size() >= 128u) {
        ++buf->anomalies;
        return 0u;
    }
    BuiltinMesh3D mesh{};
    mesh.verts.resize(vert_count);
    for (uint32_t i = 0u; i < vert_count; ++i) {
        auto& v = mesh.verts[i];
        v.px = pos_xyz[i * 3u + 0u];
        v.py = pos_xyz[i * 3u + 1u];
        v.pz = pos_xyz[i * 3u + 2u];
        v.nx = norm_xyz ? norm_xyz[i * 3u + 0u] : 0.0f;
        v.ny = norm_xyz ? norm_xyz[i * 3u + 1u] : 1.0f;
        v.nz = norm_xyz ? norm_xyz[i * 3u + 2u] : 0.0f;
        v.r = col_rgba ? col_rgba[i * 4u + 0u] : 1.0f;
        v.g = col_rgba ? col_rgba[i * 4u + 1u] : 1.0f;
        v.b = col_rgba ? col_rgba[i * 4u + 2u] : 1.0f;
        v.a = col_rgba ? col_rgba[i * 4u + 3u] : 1.0f;
        v.u = uv_xy ? uv_xy[i * 2u + 0u] : 0.0f;
        v.v = uv_xy ? uv_xy[i * 2u + 1u] : 0.0f;
    }
    mesh.indices.assign(indices, indices + index_count);
    buf->custom_meshes.push_back(std::move(mesh));
    return 100u + static_cast<uint32_t>(buf->custom_meshes.size() - 1u);
}

uint32_t cb_load_mesh_glb(void* user, const char* path_utf8) {
    return cb_load_mesh_obj(user, path_utf8, 1.0f, 1.0f, 1.0f);
}

uint32_t cb_load_wav_clip(void* user, const char* path_utf8) {
    if (!user || !path_utf8 || path_utf8[0] == '\0') {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->wav_mixer.clip_count() >= 128u) {
        return 0u;
    }
    geai::audio::wav::AudioClip clip{};
    std::string err;
    if (!geai::audio::wav::load_wav_file(path_utf8, clip, err)) {
        return 0u;
    }
    return buf->wav_mixer.add_clip(std::move(clip)) + 1u;  // 1-based handle
}

void cb_play_wav_clip(void* user, uint32_t clip_id, float volume, float pan) {
    if (!user || clip_id == 0u) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->wav_mixer.play(clip_id - 1u, std::clamp(volume, 0.0f, 2.0f), std::clamp(pan, -1.0f, 1.0f), 1.0f, false)) {
        ++buf->sfx_events;
    }
}

void init_host_context(GeaiHostContext& ctx, FrameCaptureBuffer& capture) noexcept {
    ctx = GeaiHostContext{};
    ctx.api_version = GEAI_MODULE_API_VERSION;
    ctx.tick = 0u;
    ctx.dt = 1.0f / 60.0f;
    ctx.buttons = 0u;
    ctx.prev_buttons = 0u;
    ctx.mouse_buttons = 0u;
    ctx.mouse_x = 0.0f;
    ctx.mouse_y = 0.0f;
    ctx.mouse_world_x = 0.0f;
    ctx.mouse_world_y = 0.0f;
    ctx.persistent_state = nullptr;
    ctx.persistent_capacity = 0u;
    ctx.set_camera_2d = &cb_set_camera_2d;
    ctx.emit_quad = &cb_emit_quad;
    ctx.emit_light = &cb_emit_light;
    ctx.emit_debug_box = &cb_emit_debug_box;
    ctx.emit_text = &cb_emit_text;
    ctx.emit_sfx = &cb_emit_sfx;
    ctx.log_msg = &cb_log_msg;
    ctx.render_user = &capture;
    ctx.set_camera_3d = &cb_set_camera_3d;
    ctx.emit_mesh_3d = &cb_emit_mesh_3d;
    ctx.emit_light_3d = &cb_emit_light_3d;
    ctx.emit_sfx_spatial = &cb_emit_sfx_spatial;
    ctx.set_music_state = &cb_set_music_state;
    ctx.emit_ui_rect = &cb_emit_ui_rect;
    ctx.create_texture_rgba8 = &cb_create_texture_rgba8;
    ctx.load_texture_png = &cb_load_texture_png;
    ctx.load_mesh_obj = &cb_load_mesh_obj;
    ctx.emit_occluder_2d = &cb_emit_occluder_2d;
    ctx.set_post_process = &cb_set_post_process;
    ctx.set_fog_3d = &cb_set_fog_3d;
    ctx.art_style = capture.has_art_style ? &capture.art_style : nullptr;
    ctx.mouse_wheel = 0.0f;
    ctx.set_skybox_3d = &cb_set_skybox_3d;
    ctx.emit_mesh_3d_pbr = &cb_emit_mesh_3d_pbr;
    ctx.emit_billboard_3d = &cb_emit_billboard_3d;
    ctx.create_mesh_3d = &cb_create_mesh_3d;
    ctx.load_mesh_glb = &cb_load_mesh_glb;
    ctx.load_wav_clip = &cb_load_wav_clip;
    ctx.play_wav_clip = &cb_play_wav_clip;
}

void draw_captured_ui(geai::gpu::Dx11Renderer& renderer,
                      const std::vector<UiRectDraw>& ui_rects,
                      const std::vector<geai::gpu::TextDraw>& texts) {
    const f32 sx = static_cast<f32>(renderer.width()) / 640.0f;
    const f32 sy = static_cast<f32>(renderer.height()) / 360.0f;
    const f32 s_uniform = std::min(sx, sy);
    for (const auto& r : ui_rects) {
        renderer.draw_ui_rect_screen(r.x * sx, r.y * sy, r.w * sx, r.h * sy, r.r, r.g, r.b, r.a);
    }
    for (const auto& t : texts) {
        renderer.draw_text_screen(t.x * sx, t.y * sy, t.scale * s_uniform, t.r, t.g, t.b, t.a, t.text);
    }
}

u32 resolve_gpu_texture(geai::gpu::Dx11Renderer& renderer,
                        FrameCaptureBuffer& capture,
                        u32 logical_id) {
    if (logical_id == 0u || logical_id > capture.textures.size()) {
        return 0u;
    }
    DeferredTexture& dt = capture.textures[logical_id - 1u];
    if (!dt.attempted) {
        dt.attempted = true;
        if (!dt.png_path.empty()) {
            dt.gpu_id = renderer.create_texture_from_png_file(dt.png_path, dt.pixel_art);
        } else if (!dt.rgba.empty() && dt.w > 0u && dt.h > 0u) {
            dt.gpu_id = renderer.create_texture_rgba8(dt.w, dt.h, dt.rgba.data(), dt.pixel_art);
        }
    }
    return dt.gpu_id;
}

void render_captured_frame(geai::gpu::Dx11Renderer& renderer,
                           FrameCaptureBuffer& capture,
                           BuiltinMeshCache& mesh_cache,
                           bool debug,
                           f32 sim_time_sec,
                           bool call_end_frame = true,
                           bool auto_3d_bloom = true) {
    geai::gpu::PostProcessConfig pp =
        capture.has_post_process_override ? capture.post_process_override : renderer.post_process();
    pp.time_sec = sim_time_sec;
    if (auto_3d_bloom && !capture.meshes_3d.empty() && !capture.has_post_process_override) {
        pp.enable_bloom = true;
    }
    renderer.set_post_process(pp);

    const bool has_any_3d = !capture.meshes_3d.empty() || !capture.meshes_3d_pbr.empty() || !capture.billboards_3d.empty();

    if (capture.has_fog_3d_override) {
        renderer.set_fog_3d(capture.fog_3d_override);
    } else if (has_any_3d) {
        geai::gpu::Fog3D fog{};
        fog.enabled = true;
        fog.start = 18.0f;
        fog.end = 65.0f;
        fog.r = capture.clear_r;
        fog.g = capture.clear_g;
        fog.b = capture.clear_b;
        renderer.set_fog_3d(fog);
    }

    if (capture.has_skybox_3d_override) {
        renderer.set_skybox_3d(capture.skybox_3d_override);
    } else {
        geai::gpu::Skybox3D sky{};
        sky.enabled = false;
        renderer.set_skybox_3d(sky);
    }

    renderer.begin_frame(capture.clear_r, capture.clear_g, capture.clear_b);

    if (has_any_3d) {
        mesh_cache.init();
        const geai::gpu::Camera3D cam3d = capture.has_camera_3d ? capture.camera_3d : geai::gpu::Camera3D{};
        const geai::gpu::Vec3 sun_dir = capture.has_skybox_3d_override
                                            ? capture.skybox_3d_override.sun_dir
                                            : geai::gpu::Vec3{0.45f, 0.85f, -0.45f};

        // 1. Directional Shadow Map Pass
        geai::gpu::ShadowConfig3D scfg{};
        scfg.enabled = true;
        scfg.light_dir = sun_dir;
        scfg.focus_pos = cam3d.target;
        scfg.ortho_half_size = 36.0f;
        scfg.near_z = 0.5f;
        scfg.far_z = 140.0f;
        renderer.begin_shadow_pass(scfg);
        auto resolve_mesh = [&](u32 mesh_id) -> const BuiltinMesh3D& {
            if (mesh_id >= 100u && (mesh_id - 100u) < capture.custom_meshes.size()) {
                return capture.custom_meshes[mesh_id - 100u];
            }
            return mesh_cache.meshes[mesh_id < 4u ? mesh_id : 0u];
        };
        for (const auto& inst : capture.meshes_3d) {
            const auto& base = resolve_mesh(inst.mesh_id);
            geai::gpu::Mat4 model{};
            std::memcpy(model.m, inst.model_mat4, sizeof(model.m));
            renderer.draw_shadow_caster(base.verts.data(), static_cast<u32>(base.verts.size()),
                                        base.indices.data(), static_cast<u32>(base.indices.size()), &model);
        }
        for (const auto& inst : capture.meshes_3d_pbr) {
            if (inst.cast_shadow == 0u) continue;
            const auto& base = resolve_mesh(inst.mesh_id);
            geai::gpu::Mat4 model{};
            std::memcpy(model.m, inst.model_mat4, sizeof(model.m));
            renderer.draw_shadow_caster(base.verts.data(), static_cast<u32>(base.verts.size()),
                                        base.indices.data(), static_cast<u32>(base.indices.size()), &model);
        }
        renderer.end_shadow_pass();

        // 2. Procedural 3D Skybox Pass
        if (capture.has_skybox_3d_override && capture.skybox_3d_override.enabled) {
            renderer.draw_skybox_3d(cam3d);
        }

        const geai::gpu::PointLight3D* l3d =
            capture.lights_3d.empty() ? nullptr : capture.lights_3d.data();
        const u32 l3d_count = static_cast<u32>(
            std::min<usize>(capture.lights_3d.size(), geai::gpu::kMaxPointLights3D));

        // 3. Legacy v4 3D meshes
        for (const auto& inst : capture.meshes_3d) {
            const auto& base = resolve_mesh(inst.mesh_id);
            geai::gpu::Mat4 model{};
            std::memcpy(model.m, inst.model_mat4, sizeof(model.m));

            const bool tinted = (inst.r != 1.0f || inst.g != 1.0f || inst.b != 1.0f || inst.a != 1.0f);
            const geai::gpu::MeshVertex3D* vptr = base.verts.data();
            if (tinted) {
                mesh_cache.tinted_scratch = base.verts;
                for (auto& v : mesh_cache.tinted_scratch) {
                    v.r = inst.r;
                    v.g = inst.g;
                    v.b = inst.b;
                    v.a = inst.a;
                }
                vptr = mesh_cache.tinted_scratch.data();
            }

            const u32 gpu_tex = resolve_gpu_texture(renderer, capture, inst.texture_id);
            renderer.draw_3d_mesh(
                cam3d, vptr, static_cast<u32>(base.verts.size()),
                base.indices.data(), static_cast<u32>(base.indices.size()),
                sun_dir, l3d, l3d_count, &model, gpu_tex);
        }

        // 4. v4.2 PBR 3D meshes (auto-batched into GPU Instancing when consecutive meshes share mesh_id + material!)
        usize pbr_i = 0u;
        std::vector<geai::gpu::MeshInstance3D> inst_batch;
        while (pbr_i < capture.meshes_3d_pbr.size()) {
            const auto& first = capture.meshes_3d_pbr[pbr_i];
            usize pbr_end = pbr_i + 1u;
            while (pbr_end < capture.meshes_3d_pbr.size()) {
                const auto& cur = capture.meshes_3d_pbr[pbr_end];
                if (cur.mesh_id != first.mesh_id ||
                    cur.albedo_tex_id != first.albedo_tex_id ||
                    cur.normal_tex_id != first.normal_tex_id ||
                    cur.orm_tex_id != first.orm_tex_id ||
                    cur.roughness != first.roughness ||
                    cur.metallic != first.metallic ||
                    cur.emissive != first.emissive) {
                    break;
                }
                ++pbr_end;
            }
            const auto& base = resolve_mesh(first.mesh_id);
            geai::gpu::Material3D mat{};
            mat.roughness = first.roughness;
            mat.metallic = first.metallic;
            mat.emissive = first.emissive;
            mat.normal_scale = first.normal_scale;
            mat.albedo_tex_id = resolve_gpu_texture(renderer, capture, first.albedo_tex_id);
            mat.normal_tex_id = resolve_gpu_texture(renderer, capture, first.normal_tex_id);
            mat.orm_tex_id = resolve_gpu_texture(renderer, capture, first.orm_tex_id);

            const usize batch_count = pbr_end - pbr_i;
            if (batch_count >= 2u) {
                inst_batch.resize(batch_count);
                for (usize k = 0u; k < batch_count; ++k) {
                    const auto& src = capture.meshes_3d_pbr[pbr_i + k];
                    std::memcpy(inst_batch[k].model.m, src.model_mat4, sizeof(inst_batch[k].model.m));
                    inst_batch[k].r = src.r;
                    inst_batch[k].g = src.g;
                    inst_batch[k].b = src.b;
                    inst_batch[k].a = src.a;
                }
                renderer.draw_3d_mesh_instanced(
                    cam3d, base.verts.data(), static_cast<u32>(base.verts.size()),
                    base.indices.data(), static_cast<u32>(base.indices.size()),
                    inst_batch.data(), static_cast<u32>(batch_count),
                    mat, sun_dir, l3d, l3d_count);
            } else {
                geai::gpu::Mat4 model{};
                std::memcpy(model.m, first.model_mat4, sizeof(model.m));
                const bool tinted = (first.r != 1.0f || first.g != 1.0f || first.b != 1.0f || first.a != 1.0f);
                const geai::gpu::MeshVertex3D* vptr = base.verts.data();
                if (tinted) {
                    mesh_cache.tinted_scratch = base.verts;
                    for (auto& v : mesh_cache.tinted_scratch) {
                        v.r *= first.r; v.g *= first.g; v.b *= first.b; v.a *= first.a;
                    }
                    vptr = mesh_cache.tinted_scratch.data();
                }
                renderer.draw_3d_mesh_pbr(
                    cam3d, vptr, static_cast<u32>(base.verts.size()),
                    base.indices.data(), static_cast<u32>(base.indices.size()),
                    mat, sun_dir, l3d, l3d_count, &model);
            }
            pbr_i = pbr_end;
        }

        // 5. 3D Billboard Particles
        if (!capture.billboards_3d.empty()) {
            for (auto& bb : capture.billboards_3d) {
                if (bb.texture_id != 0u) {
                    bb.texture_id = resolve_gpu_texture(renderer, capture, bb.texture_id);
                }
            }
            renderer.draw_3d_billboards(cam3d, capture.billboards_3d.data(), static_cast<u32>(capture.billboards_3d.size()));
        }
    }

    if (!capture.quads.empty() || !has_any_3d) {
        for (auto& q : capture.quads) {
            if (q.texture_id != 0u) {
                q.texture_id = resolve_gpu_texture(renderer, capture, q.texture_id);
            }
        }
        renderer.draw_2d_scene(
            capture.camera,
            capture.quads.empty() ? nullptr : capture.quads.data(),
            static_cast<u32>(capture.quads.size()),
            capture.lights.empty() ? nullptr : capture.lights.data(),
            static_cast<u32>(capture.lights.size()),
            capture.ambient_intensity,
            (debug && !capture.debug_boxes.empty()) ? capture.debug_boxes.data() : nullptr,
            debug ? static_cast<u32>(capture.debug_boxes.size()) : 0u,
            capture.occluders.empty() ? nullptr : capture.occluders.data(),
            static_cast<u32>(capture.occluders.size()));
    }

    draw_captured_ui(renderer, capture.ui_rects, capture.texts);
    if (call_end_frame) {
        renderer.end_frame();
    }
}

// ============================================================================
// Live Interactive Engine Context Window (Zero-Heap UiContext Overlay)
// ============================================================================

struct ContextWindowParams {
    u64 tick = 0u;
    u64 state_hash = 0u;
    double fps = 60.0;
    double cpu_ms = 0.0;
    double gpu_ms = 0.0;
    u32 quads = 0u;
    u32 meshes_3d = 0u;
    u32 lights = 0u;
    u32 events = 0u;
    u64 anomalies = 0u;
    u32 reloads = 0u;
    const std::vector<geai::module::ScheduledSystem>* schedule = nullptr;
    bool interactive = false;
    geai::ui::UiInput ui_input{};
};

struct ContextWindowActions {
    bool toggle_pause = false;
    bool step_once = false;
    bool save_snap = false;
    bool restore_snap = false;
    bool hot_reload = false;
    bool screenshot = false;
    bool debug_toggled = false;
    bool bloom_toggled = false;
    bool volume_changed = false;
};

void compute_context_panel_rect(u32 screen_w,
                                u32 screen_h,
                                f32& out_x,
                                f32& out_y,
                                f32& out_w,
                                f32& out_h) noexcept {
    const f32 sw = static_cast<f32>(screen_w);
    const f32 sh = static_cast<f32>(screen_h);
    out_w = std::min(std::max(228.0f, sw * 0.24f), std::min(300.0f, sw * 0.42f));
    out_x = sw - out_w - 8.0f;
    out_y = (sh >= 480.0f) ? 88.0f : std::max(8.0f, sh * 0.11f);
    const f32 desired_h = 336.0f;
    const f32 avail_h = (sh > out_y + 8.0f) ? (sh - out_y - 8.0f) : sh;
    out_h = std::min(desired_h, avail_h);
}

ContextWindowActions draw_context_window(geai::gpu::Dx11Renderer& renderer,
                                         geai::ui::UiContext& ui_ctx,
                                         const ContextWindowParams& params,
                                         bool& paused,
                                         bool& debug,
                                         bool& bloom_enabled,
                                         f32& master_volume) {
    ContextWindowActions actions{};
    f32 panel_x = 0.0f;
    f32 panel_y = 0.0f;
    f32 panel_w = 0.0f;
    f32 panel_h = 0.0f;
    compute_context_panel_rect(renderer.width(), renderer.height(), panel_x, panel_y, panel_w, panel_h);

    geai::ui::UiDrawCmd cmd_buf[256];
    geai::ui::UiTheme theme{};
    theme.panel[0] = 0.05f;
    theme.panel[1] = 0.08f;
    theme.panel[2] = 0.14f;
    theme.panel[3] = 0.90f;
    theme.border[0] = 0.22f;
    theme.border[1] = 0.72f;
    theme.border[2] = 0.90f;
    theme.border[3] = 0.95f;
    theme.padding = 3.0f;
    theme.font_scale = 1.0f;

    geai::ui::UiInput in = params.ui_input;
    in.screen_w = static_cast<f32>(renderer.width());
    in.screen_h = static_cast<f32>(renderer.height());
    ui_ctx.begin(in, cmd_buf, 256u, theme);
    ui_ctx.begin_panel(panel_x, panel_y, panel_w, panel_h, "ENGINE CONTEXT [F2]");

    char line[64];
    const u32 hash32 = static_cast<u32>(params.state_hash & 0xFFFFFFFFULL);
    std::snprintf(line, sizeof(line), "TICK: %llu  HASH: 0x%08x",
                  static_cast<unsigned long long>(params.tick),
                  static_cast<unsigned int>(hash32));
    ui_ctx.label(line);

    std::snprintf(line, sizeof(line), "FPS:%.1f CPU:%.2fms GPU:%.2fms",
                  params.fps, params.cpu_ms, params.gpu_ms);
    ui_ctx.label(line);

    std::snprintf(line, sizeof(line), "Q:%u 3D:%u L:%u EV:%u",
                  static_cast<unsigned int>(params.quads),
                  static_cast<unsigned int>(params.meshes_3d),
                  static_cast<unsigned int>(params.lights),
                  static_cast<unsigned int>(params.events));
    ui_ctx.label(line);

    const auto mem = geai::memory::MemoryTracker::instance().get_total_stats();
    const u64 cur_kb = static_cast<u64>(mem.current_bytes / 1024u);
    const u64 peak_kb = static_cast<u64>(mem.peak_bytes / 1024u);
    std::snprintf(line, sizeof(line), "MEM: %lluKB / PEAK %lluKB",
                  static_cast<unsigned long long>(cur_kb),
                  static_cast<unsigned long long>(peak_kb));
    ui_ctx.label(line);

    std::snprintf(line, sizeof(line), "ANOM: %llu  RELOADS: %u",
                  static_cast<unsigned long long>(params.anomalies),
                  static_cast<unsigned int>(params.reloads));
    ui_ctx.label(line);

    const usize sys_count = params.schedule ? params.schedule->size() : 0u;
    std::snprintf(line, sizeof(line), "SYSTEMS (%u):", static_cast<unsigned int>(sys_count));
    ui_ctx.label(line);

    if (params.schedule && !params.schedule->empty()) {
        char sys_buf[64]{};
        usize pos = 0u;
        constexpr usize kMaxChars = 34u;
        auto append_str = [&](std::string_view sv) noexcept {
            for (char ch : sv) {
                if (pos >= kMaxChars) {
                    break;
                }
                sys_buf[pos++] = ch;
            }
        };
        append_str("> ");
        const usize show_n = std::min<usize>(params.schedule->size(), 5u);
        for (usize i = 0u; i < show_n && pos < kMaxChars; ++i) {
            if (i > 0u) {
                append_str(", ");
            }
            append_str((*params.schedule)[i].name);
        }
        if (params.schedule->size() > 5u || pos >= kMaxChars) {
            if (pos > kMaxChars - 3u) {
                pos = kMaxChars - 3u;
            }
            sys_buf[pos++] = '.';
            sys_buf[pos++] = '.';
            sys_buf[pos++] = '.';
        }
        sys_buf[pos] = '\0';
        ui_ctx.label(sys_buf);
    }

    const f32 btn_h = (panel_h >= 320.0f) ? 18.0f : 15.0f;
    bool tmp_debug = debug;
    bool tmp_bloom = bloom_enabled;
    f32 tmp_vol = master_volume;

    if (ui_ctx.button(1u, paused ? "RESUME" : "PAUSE", 0.0f, btn_h) && params.interactive) {
        paused = !paused;
        actions.toggle_pause = true;
    }
    if (ui_ctx.button(2u, "STEP +1", 0.0f, btn_h) && params.interactive) {
        if (paused) {
            actions.step_once = true;
        }
    }
    if (ui_ctx.button(3u, "SAVE SNAP", 0.0f, btn_h) && params.interactive) {
        actions.save_snap = true;
    }
    if (ui_ctx.button(4u, "RESTORE SNAP", 0.0f, btn_h) && params.interactive) {
        actions.restore_snap = true;
    }
    if (ui_ctx.button(5u, "HOT-RELOAD", 0.0f, btn_h) && params.interactive) {
        actions.hot_reload = true;
    }
    if (ui_ctx.button(6u, "SCREENSHOT", 0.0f, btn_h) && params.interactive) {
        actions.screenshot = true;
    }
    if (ui_ctx.checkbox(7u, "DEBUG HITBOX", tmp_debug) && params.interactive) {
        debug = tmp_debug;
        actions.debug_toggled = true;
    }
    if (ui_ctx.checkbox(8u, "HDR BLOOM", tmp_bloom) && params.interactive) {
        bloom_enabled = tmp_bloom;
        actions.bloom_toggled = true;
    }
    if (ui_ctx.slider(9u, "VOLUME", tmp_vol, 0.0f, 1.0f, 0.0f) && params.interactive) {
        master_volume = tmp_vol;
        actions.volume_changed = true;
    }

    ui_ctx.end_panel();
    ui_ctx.flush_to_renderer(renderer);
    return actions;
}

// ============================================================================
// Binary Input Recording / Replay (Phase 6)
// ============================================================================

constexpr char kInputRecordMagic[8] = {'G', 'E', 'A', 'I', 'I', 'N', 'P', '1'};

#pragma pack(push, 1)
struct GeaiInputRecord {
    u64 tick = 0u;
    u32 buttons = 0u;
    u32 mouse_buttons = 0u;
    f32 mouse_world_x = 0.0f;
    f32 mouse_world_y = 0.0f;
};
#pragma pack(pop)
static_assert(sizeof(GeaiInputRecord) == 24, "GeaiInputRecord must be 24 bytes");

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

// ============================================================================
// Command 1: verify-conflicts
// ============================================================================

std::string mermaid_safe_id(std::string_view name) {
    std::string id = "sys_";
    id.reserve(name.size() + 4);
    for (unsigned char ch : name) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_') {
            id.push_back(static_cast<char>(ch));
        } else {
            id.push_back('_');
        }
    }
    return id;
}

std::string mermaid_escape_label(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 4);
    for (unsigned char ch : input) {
        if (ch == '"') {
            out += "&quot;";
        } else if (ch == '\r' || ch == '\n') {
            out.push_back(' ');
        } else if (ch >= 0x20u) {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

void print_mermaid_dag(const std::vector<geai::conflict::AgentSystemSpec>& specs,
                       const geai::conflict::ConflictReport& report) {
    std::cout << "flowchart LR\n";
    for (const auto& s : specs) {
        const std::string id = mermaid_safe_id(s.name);
        std::cout << "  " << id << "[\"" << mermaid_escape_label(s.name) << " ("
                  << geai::conflict::phase_name(s.phase) << ")\"]\n";
    }
    for (const auto& s : specs) {
        const std::string dst = mermaid_safe_id(s.name);
        for (const auto& dep : s.after) {
            std::cout << "  " << mermaid_safe_id(dep) << " --> " << dst << '\n';
        }
    }
    for (const auto& ev : report.event_edges) {
        std::cout << "  " << mermaid_safe_id(ev.publisher)
                  << " -. \"" << mermaid_escape_label(ev.event_name) << "\" .-> "
                  << mermaid_safe_id(ev.subscriber) << '\n';
    }
}

int cmd_verify_conflicts(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <manifest_dir>");
        return 1;
    }

    const std::string dir = argv[2];
    bool check_files = false;
    bool mermaid = false;
    std::string repo_root = ".";

    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--check-files") {
            check_files = true;
        } else if (arg == "--mermaid") {
            mermaid = true;
        } else if (arg == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    std::vector<geai::conflict::AgentSystemSpec> specs;
    std::string err;
    if (!geai::conflict::load_manifest_directory(dir, specs, err)) {
        print_json_error(err);
        return 1;
    }

    geai::conflict::ConflictReport report = geai::conflict::analyze_systems(specs);
    if (check_files) {
        geai::conflict::verify_owned_files_exist(specs, repo_root, report);
    }

    if (mermaid) {
        print_mermaid_dag(specs, report);
    } else {
        std::cout << report.to_json() << '\n';
    }
    return report.ok ? 0 : 1;
}

// ============================================================================
// Win32 Interactive Window Helpers (for module-run --window)
// ============================================================================

#if defined(_WIN32)
void enable_dpi_awareness() noexcept {
    HMODULE user32 = GetModuleHandleA("user32.dll");
    if (user32) {
        using SetCtxFn = BOOL(WINAPI*)(HANDLE);
        auto* set_ctx = reinterpret_cast<SetCtxFn>(
            reinterpret_cast<void*>(GetProcAddress(user32, "SetProcessDpiAwarenessContext")));
        if (set_ctx) {
            // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
            if (set_ctx(reinterpret_cast<HANDLE>(static_cast<intptr_t>(-4)))) {
                return;
            }
        }
    }
    SetProcessDPIAware();
}

struct WindowState {
    bool should_close = false;
    bool resized = false;
    u32 client_w = 0u;
    u32 client_h = 0u;
    i32 mouse_x = 0;
    i32 mouse_y = 0;
    u32 mouse_buttons = 0u;
    bool f1_pressed = false;
    bool f2_pressed = false;
    bool f3_pressed = false;
    bool f12_pressed = false;
    bool esc_pressed = false;
    bool m_pressed = false;
    bool vol_up_pressed = false;
    bool vol_down_pressed = false;
};

LRESULT CALLBACK agent_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTA*>(lp);
        SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return DefWindowProcA(hwnd, msg, wp, lp);
    }
    auto* state = reinterpret_cast<WindowState*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    if (!state) {
        return DefWindowProcA(hwnd, msg, wp, lp);
    }

    switch (msg) {
        case WM_CLOSE:
        case WM_DESTROY:
            state->should_close = true;
            return 0;

        case WM_SIZE: {
            const u32 nw = static_cast<u32>(LOWORD(lp));
            const u32 nh = static_cast<u32>(HIWORD(lp));
            if (nw > 0u && nh > 0u && (nw != state->client_w || nh != state->client_h)) {
                state->client_w = nw;
                state->client_h = nh;
                state->resized = true;
            }
            return 0;
        }

        case WM_MOUSEMOVE:
            state->mouse_x = static_cast<i32>(static_cast<short>(LOWORD(lp)));
            state->mouse_y = static_cast<i32>(static_cast<short>(HIWORD(lp)));
            return 0;

        case WM_LBUTTONDOWN:
            state->mouse_x = static_cast<i32>(static_cast<short>(LOWORD(lp)));
            state->mouse_y = static_cast<i32>(static_cast<short>(HIWORD(lp)));
            state->mouse_buttons |= GEAI_MOUSE_LMB;
            SetCapture(hwnd);
            return 0;

        case WM_LBUTTONUP:
            state->mouse_x = static_cast<i32>(static_cast<short>(LOWORD(lp)));
            state->mouse_y = static_cast<i32>(static_cast<short>(HIWORD(lp)));
            state->mouse_buttons &= ~GEAI_MOUSE_LMB;
            if (state->mouse_buttons == 0u) {
                ReleaseCapture();
            }
            return 0;

        case WM_RBUTTONDOWN:
            state->mouse_x = static_cast<i32>(static_cast<short>(LOWORD(lp)));
            state->mouse_y = static_cast<i32>(static_cast<short>(HIWORD(lp)));
            state->mouse_buttons |= GEAI_MOUSE_RMB;
            SetCapture(hwnd);
            return 0;

        case WM_RBUTTONUP:
            state->mouse_x = static_cast<i32>(static_cast<short>(LOWORD(lp)));
            state->mouse_y = static_cast<i32>(static_cast<short>(HIWORD(lp)));
            state->mouse_buttons &= ~GEAI_MOUSE_RMB;
            if (state->mouse_buttons == 0u) {
                ReleaseCapture();
            }
            return 0;

        case WM_KILLFOCUS:
            state->mouse_buttons = 0u;
            return 0;

        case WM_KEYDOWN: {
            const bool is_repeat = (lp & (1LL << 30)) != 0;
            if (!is_repeat) {
                if (wp == VK_F1) {
                    state->f1_pressed = true;
                } else if (wp == VK_F2) {
                    state->f2_pressed = true;
                } else if (wp == VK_F3) {
                    state->f3_pressed = true;
                } else if (wp == VK_F12) {
                    state->f12_pressed = true;
                } else if (wp == VK_ESCAPE) {
                    state->esc_pressed = true;
                } else if (wp == 'M') {
                    state->m_pressed = true;
                } else if (wp == VK_OEM_PLUS || wp == VK_ADD) {
                    state->vol_up_pressed = true;
                } else if (wp == VK_OEM_MINUS || wp == VK_SUBTRACT) {
                    state->vol_down_pressed = true;
                }
            }
            return 0;
        }

        default:
            break;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

u32 poll_win32_buttons(HWND hwnd) noexcept {
    if (GetForegroundWindow() != hwnd) {
        return 0u;
    }
    u32 buttons = 0u;
    if ((GetAsyncKeyState(VK_LEFT) & 0x8000) || (GetAsyncKeyState('A') & 0x8000)) {
        buttons |= GEAI_BTN_LEFT;
    }
    if ((GetAsyncKeyState(VK_RIGHT) & 0x8000) || (GetAsyncKeyState('D') & 0x8000)) {
        buttons |= GEAI_BTN_RIGHT;
    }
    if ((GetAsyncKeyState(VK_UP) & 0x8000) || (GetAsyncKeyState('W') & 0x8000)) {
        buttons |= GEAI_BTN_UP;
    }
    if ((GetAsyncKeyState(VK_DOWN) & 0x8000) || (GetAsyncKeyState('S') & 0x8000)) {
        buttons |= GEAI_BTN_DOWN;
    }
    if ((GetAsyncKeyState(VK_SPACE) & 0x8000) || (GetAsyncKeyState('J') & 0x8000)) {
        buttons |= GEAI_BTN_ACTION;
    }
    if ((GetAsyncKeyState(VK_SHIFT) & 0x8000) || (GetAsyncKeyState('K') & 0x8000)) {
        buttons |= GEAI_BTN_DASH;
    }
    if ((GetAsyncKeyState('Z') & 0x8000)) {
        buttons |= GEAI_BTN_JUMP;
    }
    if ((GetAsyncKeyState('E') & 0x8000)) {
        buttons |= GEAI_BTN_INTERACT;
    }
    if ((GetAsyncKeyState('P') & 0x8000)) {
        buttons |= GEAI_BTN_PAUSE;
    }
    return buttons;
}

u32 map_gamepad_buttons(const geai::platform::GamepadState& gp) noexcept {
    constexpr i32 kDeadzone = 10000;
    u32 buttons = 0u;
    if ((gp.buttons & geai::platform::PAD_LEFT) || gp.left_x < -kDeadzone) {
        buttons |= GEAI_BTN_LEFT;
    }
    if ((gp.buttons & geai::platform::PAD_RIGHT) || gp.left_x > kDeadzone) {
        buttons |= GEAI_BTN_RIGHT;
    }
    if ((gp.buttons & geai::platform::PAD_UP) || gp.left_y > kDeadzone) {
        buttons |= GEAI_BTN_UP;
    }
    if ((gp.buttons & geai::platform::PAD_DOWN) || gp.left_y < -kDeadzone) {
        buttons |= GEAI_BTN_DOWN;
    }
    if ((gp.buttons & (geai::platform::PAD_A | geai::platform::PAD_X)) || gp.right_trigger > 64u) {
        buttons |= GEAI_BTN_ACTION;
    }
    if (gp.buttons & (geai::platform::PAD_B | geai::platform::PAD_Y)) {
        buttons |= GEAI_BTN_DASH;
    }
    return buttons;
}
#endif

// ============================================================================
// Command 2: module-run (Multi-DLL v3 Orchestrator)
// ============================================================================

struct ProfileStats {
    double min_us = 0.0;
    double avg_us = 0.0;
    double p99_us = 0.0;
};

ProfileStats compute_profile_stats(std::vector<double>& samples_us) {
    ProfileStats s{};
    if (samples_us.empty()) {
        return s;
    }
    std::sort(samples_us.begin(), samples_us.end());
    s.min_us = samples_us.front();
    double sum = 0.0;
    for (double v : samples_us) {
        sum += v;
    }
    s.avg_us = sum / static_cast<double>(samples_us.size());
    const usize p99_idx = std::min<usize>(
        samples_us.size() - 1u,
        static_cast<usize>(static_cast<double>(samples_us.size()) * 0.99));
    s.p99_us = samples_us[p99_idx];
    return s;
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

bool run_determinism_check(const std::vector<std::string>& dll_paths,
                           u32 ticks,
                           const std::vector<GeaiInputRecord>& inputs,
                           const GeaiArtStyle* art_style,
                           u64 expected_hash,
                           std::string& out_error) {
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

int cmd_module_run(int argc, char** argv) {
    std::vector<std::string> dll_paths;
    u32 ticks = 180u;
    bool explicit_ticks = false;
    u32 frames = 4u;
    u32 width = 640u;
    u32 height = 360u;
    bool explicit_width = false;
    bool explicit_height = false;
    bool debug = false;
    bool window_mode = false;
    bool context_window = false;
    bool verify_determinism = false;
    bool verify_snapshot = false;
    bool fuzz_mode = false;
    u64 fuzz_seed = 0x1337C0DEULL;
    bool profile = false;
    std::string out_path = "strip.png";
    std::string shader_path;
    std::string style_spec;
    std::string record_inputs_path;
    std::string replay_inputs_path;
    std::string export_wav_path;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u || ticks > kMaxTicks) {
                print_json_error("Invalid --ticks value (must be 1..10000000)");
                return 1;
            }
            explicit_ticks = true;
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], frames) || frames == 0u || frames > kMaxFrames) {
                print_json_error("Invalid --frames value (must be 1..256)");
                return 1;
            }
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width == 0u || width > kMaxDimension) {
                print_json_error("Invalid --width value (must be 1..8192)");
                return 1;
            }
            explicit_width = true;
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height == 0u || height > kMaxDimension) {
                print_json_error("Invalid --height value (must be 1..8192)");
                return 1;
            }
            explicit_height = true;
        } else if (arg == "--fuzz-ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u || ticks > kMaxTicks) {
                print_json_error("Invalid --fuzz-ticks value (must be 1..10000000)");
                return 1;
            }
            fuzz_mode = true;
        } else if (arg == "--seed" && i + 1 < argc) {
            if (!parse_u64_arg(argv[++i], fuzz_seed)) {
                print_json_error("Invalid --seed value");
                return 1;
            }
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--shader" && i + 1 < argc) {
            shader_path = argv[++i];
        } else if (arg == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (arg == "--record-inputs" && i + 1 < argc) {
            record_inputs_path = argv[++i];
        } else if (arg == "--replay-inputs" && i + 1 < argc) {
            replay_inputs_path = argv[++i];
        } else if (arg == "--export-wav" && i + 1 < argc) {
            export_wav_path = argv[++i];
        } else if (arg == "--debug") {
            debug = true;
        } else if (arg == "--window") {
            window_mode = true;
        } else if (arg == "--context-window") {
            context_window = true;
        } else if (arg == "--verify-determinism") {
            verify_determinism = true;
        } else if (arg == "--verify-snapshot") {
            verify_snapshot = true;
        } else if (arg == "--profile") {
            profile = true;
        } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else {
            dll_paths.emplace_back(arg);
        }
    }

    if (window_mode && !explicit_width && !explicit_height) {
        width = 1280u;
        height = 720u;
    }

    if (dll_paths.empty()) {
        print_json_error("Missing required argument: <dll_path>");
        return 1;
    }

    if (!replay_inputs_path.empty() && fuzz_mode) {
        print_json_error("--replay-inputs and --fuzz-ticks are mutually exclusive");
        return 1;
    }

    if (!export_wav_path.empty() && ticks > kMaxWavTicks) {
        print_json_error("Invalid --ticks with --export-wav (must be <= 36000 / 10 min)");
        return 1;
    }

    geai::module::MultiModuleOrchestrator orchestrator;
    std::string err;
    for (const auto& path : dll_paths) {
        if (!orchestrator.load_module(path, kModulePersistentBytes, err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(err);
            return 1;
        }
    }

    if (!orchestrator.finalize_schedule(err)) {
        const auto& rep = orchestrator.schedule_report();
        if (!rep.ok) {
            std::cout << rep.to_json() << '\n';
        } else {
            print_json_error(err);
        }
        orchestrator.unload_all(nullptr);
        return 1;
    }

    FrameCaptureBuffer capture;
    capture.camera.center_x = 0.0f;
    capture.camera.center_y = 0.0f;
    capture.camera.view_height = 18.0f;
    capture.camera.view_width = capture.camera.view_height * (static_cast<f32>(width) / static_cast<f32>(height));
    capture.ambient_intensity = 0.18f;

    geai::style::StyleProfile loaded_style{};
    if (!style_spec.empty()) {
        std::string style_err;
        if (!load_style_arg(style_spec, loaded_style, style_err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(style_err);
            return 1;
        }
        capture.art_style = geai::style::to_c_art_style(loaded_style);
        capture.has_art_style = true;
        capture.ambient_intensity = loaded_style.ambient;
        capture.clear_r = loaded_style.bg.r;
        capture.clear_g = loaded_style.bg.g;
        capture.clear_b = loaded_style.bg.b;
        capture.has_post_process_override = true;
        capture.post_process_override.enable_bloom = loaded_style.enable_bloom;
        capture.post_process_override.bloom_threshold = loaded_style.bloom_threshold;
        capture.post_process_override.bloom_intensity = loaded_style.bloom_intensity;
        capture.post_process_override.exposure = loaded_style.exposure;
        capture.post_process_override.vignette = loaded_style.vignette;
        capture.has_fog_3d_override = loaded_style.fog_enabled;
        capture.fog_3d_override.enabled = loaded_style.fog_enabled;
        capture.fog_3d_override.start = loaded_style.fog_start;
        capture.fog_3d_override.end = loaded_style.fog_end;
        capture.fog_3d_override.r = loaded_style.bg.r;
        capture.fog_3d_override.g = loaded_style.bg.g;
        capture.fog_3d_override.b = loaded_style.bg.b;
    }

    GeaiHostContext ctx{};
    init_host_context(ctx, capture);

    const int init_rc = orchestrator.init_all(ctx);
    if (init_rc != 0) {
        orchestrator.unload_all(&ctx);
        print_json_error("Module init_all returned non-zero status: " + std::to_string(init_rc));
        return 1;
    }

    std::string shader_source;
    fs::file_time_type shader_mtime{};
    if (!shader_path.empty()) {
        if (!read_text_file(shader_path, shader_source, err)) {
            orchestrator.unload_all(&ctx);
            print_json_error(err);
            return 1;
        }
        std::error_code ec;
        shader_mtime = fs::last_write_time(shader_path, ec);
    }

    capture.target_aspect = static_cast<f32>(width) / static_cast<f32>(height);
    const u32 systems_scheduled = static_cast<u32>(orchestrator.schedule().size());

    // ------------------------------------------------------------------------
    // Interactive Window Mode (--window on Windows)
    // ------------------------------------------------------------------------
    if (window_mode) {
#if defined(_WIN32)
        enable_dpi_awareness();

        const char* kClassName = "GeaiAgentWindowClassV1_1";
        HINSTANCE hinst = GetModuleHandleA(nullptr);
        WNDCLASSA wc{};
        wc.lpfnWndProc = &agent_wnd_proc;
        wc.hInstance = hinst;
        wc.lpszClassName = kClassName;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        RegisterClassA(&wc);

        RECT rect{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
        AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);

        WindowState win_state{};
        win_state.client_w = width;
        win_state.client_h = height;

        const std::string title = "geai_agent v1.1 - " + dll_paths.front();
        HWND hwnd = CreateWindowExA(
            0,
            kClassName,
            title.c_str(),
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            nullptr,
            nullptr,
            hinst,
            &win_state);
        if (!hwnd) {
            UnregisterClassA(kClassName, hinst);
            orchestrator.unload_all(&ctx);
            print_json_error("Failed to create Win32 window");
            return 1;
        }

        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);

        geai::gpu::Dx11Renderer renderer;
        geai::gpu::GpuConfig cfg{};
        cfg.width = width;
        cfg.height = height;
        cfg.headless = false;
        cfg.native_hwnd = hwnd;
        cfg.prefer_warp = false;
        if (!renderer.init(cfg, err)) {
            DestroyWindow(hwnd);
            UnregisterClassA(kClassName, hinst);
            orchestrator.unload_all(&ctx);
            print_json_error(err);
            return 1;
        }

        if (!shader_source.empty()) {
            std::string shader_err;
            if (!renderer.compile_custom_post_shader(shader_source, shader_err)) {
                renderer.shutdown();
                DestroyWindow(hwnd);
                UnregisterClassA(kClassName, hinst);
                orchestrator.unload_all(&ctx);
                print_json_error("Custom post shader failed: " + shader_err);
                return 1;
            }
        }

        // Open 44.1 kHz WASAPI procedural audio mixer (SFX + built-in music)
        const auto sfx_bank = build_agent_sfx_bank();
        geai::audio::Mixer mixer;
        mixer.load(sfx_bank, geai::audio::builtin_music());
        f32 master_volume = 0.8f;
        bool audio_muted = false;
        mixer.set_volume(master_volume);
        geai::platform::AudioOutput audio_out;
        const bool audio_opened = audio_out.open(mixer);
        if (audio_opened) {
            capture.mixer = &mixer;
        }

        geai::platform::Gamepad gamepad;
        BuiltinMeshCache mesh_cache;
        std::vector<GeaiInputRecord> recorded_inputs;
        if (!record_inputs_path.empty()) {
            recorded_inputs.reserve(3600u);
        }

        LARGE_INTEGER freq{};
        LARGE_INTEGER last_counter{};
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&last_counter);
        constexpr double kDt = 1.0 / 60.0;
        constexpr double kMaxAccumulator = 0.1;
        double accumulator = 0.0;
        double sim_time = 0.0;
        double fps_smooth = 60.0;
        double last_tick_ms = 0.0;

        u64 total_ticks = 0u;
        u32 total_reloads = 0u;
        bool show_stats = false;
        bool show_context_window = context_window;
        bool paused = false;
        bool step_once = false;
        bool bloom_enabled = renderer.post_process().enable_bloom;
        bool bloom_user_override = false;
        geai::module::MultiModuleSnapshot live_snap;
        u64 live_snap_tick = 0u;
        bool has_live_snap = false;
        geai::ui::UiContext ui_ctx;
        u32 prev_ui_mouse_buttons = 0u;
        bool take_screenshot = false;
        bool running = true;
        int tick_error = 0;

        auto do_hot_reload = [&]() {
            std::string reload_err;
            const u32 reloaded = orchestrator.check_and_reload_all(ctx, reload_err);
            if (reloaded > 0u) {
                total_reloads += reloaded;
                std::cerr << "[geai_agent] Hot-reloaded " << reloaded
                          << " module(s) (total=" << total_reloads << ")\n";
            }
            if (!reload_err.empty()) {
                std::cerr << "[geai_agent] Hot-reload warning: " << reload_err << '\n';
            }

            if (!shader_path.empty()) {
                std::error_code ec;
                const auto cur_mtime = fs::last_write_time(shader_path, ec);
                if (!ec && cur_mtime > shader_mtime) {
                    std::string new_src;
                    std::string io_err;
                    if (read_text_file(shader_path, new_src, io_err)) {
                        std::string compile_err;
                        if (renderer.compile_custom_post_shader(new_src, compile_err)) {
                            shader_mtime = cur_mtime;
                            shader_source = std::move(new_src);
                            std::cerr << "[geai_agent] Hot-reloaded shader: " << shader_path << '\n';
                        } else {
                            std::cerr << "[geai_agent] Shader reload failed: " << compile_err << '\n';
                        }
                    }
                }
            }
        };

        while (running && !win_state.should_close) {
            MSG msg{};
            while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageA(&msg);
                if (msg.message == WM_QUIT) {
                    running = false;
                }
            }

            if (win_state.esc_pressed) {
                win_state.esc_pressed = false;
                running = false;
            }
            if (win_state.f1_pressed) {
                win_state.f1_pressed = false;
                show_stats = !show_stats;
            }
            if (win_state.f2_pressed) {
                win_state.f2_pressed = false;
                show_context_window = !show_context_window;
            }
            if (win_state.f3_pressed) {
                win_state.f3_pressed = false;
                debug = !debug;
            }
            if (win_state.m_pressed) {
                win_state.m_pressed = false;
                audio_muted = !audio_muted;
                if (!audio_muted && master_volume <= 0.01f) {
                    master_volume = 0.5f;
                }
                mixer.set_volume(audio_muted ? 0.0f : master_volume);
            }
            if (win_state.vol_up_pressed) {
                win_state.vol_up_pressed = false;
                master_volume = std::min(1.0f, master_volume + 0.1f);
                audio_muted = false;
                mixer.set_volume(master_volume);
            }
            if (win_state.vol_down_pressed) {
                win_state.vol_down_pressed = false;
                master_volume = std::max(0.0f, master_volume - 0.1f);
                audio_muted = (master_volume <= 0.001f);
                mixer.set_volume(audio_muted ? 0.0f : master_volume);
            }
            if (win_state.f12_pressed) {
                win_state.f12_pressed = false;
                take_screenshot = true;
            }

            if (!running || win_state.should_close) {
                break;
            }

            if (win_state.resized) {
                win_state.resized = false;
                std::string resize_err;
                if (renderer.resize(win_state.client_w, win_state.client_h, resize_err)) {
                    const f32 aspect =
                        static_cast<f32>(win_state.client_w) / static_cast<f32>(win_state.client_h);
                    capture.target_aspect = aspect;
                    capture.camera.view_width = capture.camera.view_height * aspect;
                } else {
                    std::cerr << "[geai_agent] Resize failed: " << resize_err << '\n';
                }
            }

            LARGE_INTEGER now{};
            QueryPerformanceCounter(&now);
            const double elapsed =
                static_cast<double>(now.QuadPart - last_counter.QuadPart) / static_cast<double>(freq.QuadPart);
            last_counter = now;
            if (elapsed > 1e-6) {
                const double inst_fps = 1.0 / elapsed;
                fps_smooth = fps_smooth * 0.9 + inst_fps * 0.1;
            }
            accumulator = std::min(accumulator + elapsed, kMaxAccumulator);

            bool should_render = false;
            while (accumulator >= kDt) {
                accumulator -= kDt;
                should_render = true;

                if (paused && !step_once) {
                    continue;
                }
                const bool stepping_while_paused = paused && step_once;
                if (stepping_while_paused) {
                    step_once = false;
                }

                if (total_ticks > 0u && (total_ticks % 30u) == 0u) {
                    do_hot_reload();
                }

                const u32 cur_w = win_state.client_w > 0u ? win_state.client_w : width;
                const u32 cur_h = win_state.client_h > 0u ? win_state.client_h : height;
                const f32 nx = (static_cast<f32>(win_state.mouse_x) / static_cast<f32>(cur_w)) - 0.5f;
                const f32 ny = 0.5f - (static_cast<f32>(win_state.mouse_y) / static_cast<f32>(cur_h));

                bool mouse_over_context = false;
                if (show_context_window) {
                    f32 px = 0.0f;
                    f32 py = 0.0f;
                    f32 pw = 0.0f;
                    f32 ph = 0.0f;
                    compute_context_panel_rect(cur_w, cur_h, px, py, pw, ph);
                    const f32 mx = static_cast<f32>(win_state.mouse_x);
                    const f32 my = static_cast<f32>(win_state.mouse_y);
                    mouse_over_context = (mx >= px && mx <= px + pw && my >= py && my <= py + ph);
                }

                u32 buttons = poll_win32_buttons(hwnd);
                if (GetForegroundWindow() == hwnd) {
                    const u64 now_ms = static_cast<u64>(GetTickCount64());
                    geai::platform::GamepadState gp{};
                    if (gamepad.poll(now_ms, gp)) {
                        buttons |= map_gamepad_buttons(gp);
                    }
                }

                ctx.prev_buttons = ctx.buttons;
                ctx.buttons = buttons;
                ctx.mouse_buttons = (GetForegroundWindow() == hwnd && !mouse_over_context)
                                        ? win_state.mouse_buttons
                                        : 0u;
                ctx.mouse_x = static_cast<f32>(win_state.mouse_x);
                ctx.mouse_y = static_cast<f32>(win_state.mouse_y);
                ctx.mouse_world_x = capture.camera.center_x + nx * capture.camera.view_width;
                ctx.mouse_world_y = capture.camera.center_y + ny * capture.camera.view_height;
                ctx.tick = total_ticks;
                ctx.dt = static_cast<f32>(kDt);
                capture.clear_frame();

                if (!record_inputs_path.empty()) {
                    recorded_inputs.push_back(GeaiInputRecord{
                        ctx.tick,
                        ctx.buttons,
                        ctx.mouse_buttons,
                        ctx.mouse_world_x,
                        ctx.mouse_world_y,
                    });
                }

                const auto t_start = std::chrono::steady_clock::now();
                tick_error = orchestrator.tick_all(ctx);
                const auto t_end = std::chrono::steady_clock::now();
                last_tick_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

                if (tick_error != 0) {
                    std::cerr << "[geai_agent] tick_all returned error: " << tick_error << '\n';
                    running = false;
                    break;
                }

                sim_time += kDt;
                ++total_ticks;
                if (stepping_while_paused) {
                    break;
                }
            }

            if (should_render && running) {
                render_captured_frame(
                    renderer,
                    capture,
                    mesh_cache,
                    debug,
                    static_cast<f32>(sim_time),
                    false,
                    !bloom_user_override);

                if (!bloom_user_override) {
                    bloom_enabled = renderer.post_process().enable_bloom;
                }

                if (show_stats) {
                    const auto& st = renderer.stats();
                    renderer.draw_ui_rect_screen(8.0f, 8.0f, 420.0f, 62.0f, 0.04f, 0.06f, 0.11f, 0.82f);
                    char line1[128];
                    std::snprintf(line1, sizeof(line1),
                                  "FPS: %.1f | TICK: %.2fms | GPU: %.2fms",
                                  fps_smooth, last_tick_ms, static_cast<double>(st.gpu_frame_ms));
                    char line2[128];
                    std::snprintf(line2, sizeof(line2),
                                  "QUADS:%u MESH3D:%u LIGHTS:%u RELOADS:%u",
                                  static_cast<unsigned>(capture.quads.size()),
                                  static_cast<unsigned>(capture.meshes_3d.size()),
                                  static_cast<unsigned>(capture.lights.size() + capture.lights_3d.size()),
                                  static_cast<unsigned>(total_reloads));
                    char line3[128];
                    const char* audio_tag = !audio_opened ? " [NO AUDIO]" : (audio_muted ? " [MUTED]" : "");
                    std::snprintf(line3, sizeof(line3),
                                  "VOL:%u%%%s | F1:STATS F2:CTX F3:DBG M:MUTE",
                                  static_cast<unsigned>(std::lround(master_volume * 100.0f)),
                                  audio_tag);
                    renderer.draw_text_screen(14.0f, 14.0f, 1.4f, 0.35f, 1.0f, 0.85f, 1.0f, line1);
                    renderer.draw_text_screen(14.0f, 32.0f, 1.4f, 0.85f, 0.92f, 1.0f, 1.0f, line2);
                    renderer.draw_text_screen(14.0f, 50.0f, 1.3f, 0.72f, 0.78f, 0.90f, 1.0f, line3);
                }

                const u32 cur_ui_mouse =
                    (GetForegroundWindow() == hwnd && (win_state.mouse_buttons & GEAI_MOUSE_LMB) != 0u)
                        ? geai::ui::kMouseLeft
                        : 0u;

                if (show_context_window) {
                    ContextWindowParams cwp{};
                    cwp.tick = total_ticks;
                    cwp.state_hash = orchestrator.combined_state_hash(ctx);
                    cwp.fps = fps_smooth;
                    cwp.cpu_ms = last_tick_ms;
                    cwp.gpu_ms = static_cast<double>(renderer.stats().gpu_frame_ms);
                    cwp.quads = static_cast<u32>(capture.quads.size());
                    cwp.meshes_3d = static_cast<u32>(capture.meshes_3d.size());
                    cwp.lights = static_cast<u32>(capture.lights.size() + capture.lights_3d.size());
                    cwp.events = static_cast<u32>(orchestrator.events().size());
                    cwp.anomalies = capture.anomalies;
                    cwp.reloads = total_reloads;
                    cwp.schedule = &orchestrator.schedule();
                    cwp.interactive = true;
                    cwp.ui_input.mouse_x = static_cast<f32>(win_state.mouse_x);
                    cwp.ui_input.mouse_y = static_cast<f32>(win_state.mouse_y);
                    cwp.ui_input.mouse_buttons = cur_ui_mouse;
                    cwp.ui_input.prev_mouse_buttons = prev_ui_mouse_buttons;

                    const ContextWindowActions act = draw_context_window(
                        renderer, ui_ctx, cwp, paused, debug, bloom_enabled, master_volume);

                    if (act.step_once) {
                        step_once = true;
                    }
                    if (act.save_snap) {
                        if (orchestrator.save_all_snapshots(live_snap)) {
                            live_snap_tick = total_ticks;
                            has_live_snap = true;
                            std::cerr << "[geai_agent] Saved live snapshot at tick " << live_snap_tick << '\n';
                        }
                    }
                    if (act.restore_snap && has_live_snap) {
                        if (orchestrator.restore_all_snapshots(live_snap)) {
                            total_ticks = live_snap_tick;
                            sim_time = static_cast<double>(total_ticks) * kDt;
                            std::cerr << "[geai_agent] Restored live snapshot to tick " << total_ticks << '\n';
                        }
                    }
                    if (act.hot_reload) {
                        do_hot_reload();
                    }
                    if (act.screenshot) {
                        take_screenshot = true;
                    }
                    if (act.bloom_toggled) {
                        bloom_user_override = true;
                        geai::gpu::PostProcessConfig pp = renderer.post_process();
                        pp.enable_bloom = bloom_enabled;
                        renderer.set_post_process(pp);
                    }
                    if (act.volume_changed) {
                        audio_muted = (master_volume <= 0.001f);
                        mixer.set_volume(audio_muted ? 0.0f : master_volume);
                    }
                }
                prev_ui_mouse_buttons = cur_ui_mouse;

                renderer.end_frame();

                if (take_screenshot) {
                    take_screenshot = false;
                    const std::string shot_path = "agent_shot_" + std::to_string(total_ticks) + ".png";
                    if (renderer.save_png(shot_path)) {
                        std::cerr << "[geai_agent] Saved screenshot: " << shot_path << '\n';
                    } else {
                        std::cerr << "[geai_agent] Failed to save screenshot: " << shot_path << '\n';
                    }
                }

                if (!renderer.present(true)) {
                    std::cerr << "[geai_agent] Swap chain present() failed\n";
                    running = false;
                }
            } else {
                Sleep(1);
            }
        }

        bool record_ok = true;
        if (!record_inputs_path.empty()) {
            std::string rec_err;
            if (!write_input_records(record_inputs_path, recorded_inputs, rec_err)) {
                std::cerr << "[geai_agent] " << rec_err << '\n';
                record_ok = false;
            }
        }

        const bool used_warp = renderer.stats().used_warp;
        const u64 state_hash = orchestrator.combined_state_hash(ctx);

        capture.mixer = nullptr;
        if (audio_opened) {
            audio_out.close();
        }
        renderer.shutdown();
        DestroyWindow(hwnd);
        UnregisterClassA(kClassName, hinst);
        orchestrator.unload_all(&ctx);

        const bool window_ok = (tick_error == 0) && record_ok;
        std::cout << "{\"ok\":" << (window_ok ? "true" : "false")
                  << ",\"modules\":[";
        for (usize i = 0; i < dll_paths.size(); ++i) {
            if (i > 0) std::cout << ',';
            std::cout << '"' << json_escape(dll_paths[i]) << '"';
        }
        std::cout << "]"
                  << ",\"systems_scheduled\":" << systems_scheduled
                  << ",\"ticks\":" << total_ticks
                  << ",\"reloads\":" << total_reloads
                  << ",\"sfx_events\":" << capture.sfx_events
                  << ",\"anomalies\":" << capture.anomalies
                  << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
                  << ",\"used_warp\":" << (used_warp ? "true" : "false")
                  << ",\"window\":true"
                  << "}\n";
        return window_ok ? 0 : 1;
#else
        orchestrator.unload_all(&ctx);
        print_json_error("--window mode is only supported on Windows");
        return 1;
#endif
    }

    // ------------------------------------------------------------------------
    // Headless Mode (default)
    // ------------------------------------------------------------------------
    std::vector<GeaiInputRecord> scripted_inputs;
    if (!replay_inputs_path.empty()) {
        if (!read_input_records(replay_inputs_path, scripted_inputs, err)) {
            orchestrator.unload_all(&ctx);
            print_json_error(err);
            return 1;
        }
        if (!explicit_ticks && !scripted_inputs.empty()) {
            const usize clamped = std::min<usize>(scripted_inputs.size(), static_cast<usize>(kMaxTicks));
            ticks = static_cast<u32>(std::max<usize>(1u, clamped));
            if (!export_wav_path.empty() && ticks > kMaxWavTicks) {
                orchestrator.unload_all(&ctx);
                print_json_error("Invalid --ticks with --export-wav (must be <= 36000 / 10 min)");
                return 1;
            }
        }
    } else if (fuzz_mode) {
        geai::PCG32 rng(fuzz_seed);
        scripted_inputs.reserve(ticks);
        for (u32 t = 0u; t < ticks; ++t) {
            GeaiInputRecord rec{};
            rec.tick = t;
            rec.buttons = rng.next_u32() & 0x3Fu;
            rec.mouse_buttons = rng.next_u32() & 0x3u;
            rec.mouse_world_x = rng.range_f32(-16.0f, 16.0f);
            rec.mouse_world_y = rng.range_f32(-9.0f, 9.0f);
            scripted_inputs.push_back(rec);
        }
    }

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = width;
    cfg.height = height;
    cfg.headless = true;
    cfg.native_hwnd = nullptr;
    cfg.prefer_warp = false;
    if (!renderer.init(cfg, err)) {
        orchestrator.unload_all(&ctx);
        print_json_error(err);
        return 1;
    }

    if (!shader_source.empty()) {
        std::string shader_err;
        if (!renderer.compile_custom_post_shader(shader_source, shader_err)) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Custom post shader failed: " + shader_err);
            return 1;
        }
    }

    // Optional deterministic offline WAV audio mixer (--export-wav)
    constexpr u32 kAudioFramesPerTick = geai::audio::kSampleRate / 60u;  // 735 stereo frames/tick
    geai::audio::Mixer wav_mixer;
    std::vector<geai::i16> wav_pcm;
    std::vector<geai::i16> tick_pcm;
    const bool export_wav = !export_wav_path.empty();
    if (export_wav) {
        const auto sfx_bank = build_agent_sfx_bank();
        wav_mixer.load(sfx_bank, geai::audio::builtin_music());
        wav_mixer.set_volume(0.85f);
        capture.mixer = &wav_mixer;
        wav_pcm.reserve(static_cast<usize>(ticks) * kAudioFramesPerTick * 2u);
        tick_pcm.resize(static_cast<usize>(kAudioFramesPerTick) * 2u);
    }

    const u32 capture_count = frames < ticks ? frames : ticks;
    std::vector<u32> capture_ticks;
    capture_ticks.reserve(capture_count);
    if (capture_count == 1u || ticks == 1u) {
        capture_ticks.push_back(ticks - 1u);
    } else {
        for (u32 i = 0u; i < capture_count; ++i) {
            const u64 idx =
                (static_cast<u64>(i) * static_cast<u64>(ticks - 1u)) / static_cast<u64>(capture_count - 1u);
            capture_ticks.push_back(static_cast<u32>(idx));
        }
    }

    geai::gpu::KeyframeStrip strip;
    strip.init(width, height, capture_count);
    BuiltinMeshCache mesh_cache;
    std::vector<u8> rgb24;
    std::vector<double> tick_times_us;
    tick_times_us.reserve(ticks);
    std::vector<GeaiInputRecord> recorded_inputs;
    if (!record_inputs_path.empty()) {
        recorded_inputs.reserve(ticks);
    }

    const u32 snap_tick = ticks / 2u;
    geai::module::MultiModuleSnapshot mid_snapshot;
    u32 snap_prev_buttons = 0u;
    bool mid_snapshot_saved = false;
    usize next_capture = 0u;

    for (u32 t = 0u; t < ticks; ++t) {
        if (verify_snapshot && t == snap_tick) {
            mid_snapshot_saved = orchestrator.save_all_snapshots(mid_snapshot);
            snap_prev_buttons = ctx.buttons;
        }

        ctx.prev_buttons = ctx.buttons;
        if (t < scripted_inputs.size()) {
            ctx.buttons = scripted_inputs[t].buttons;
            ctx.mouse_buttons = scripted_inputs[t].mouse_buttons;
            ctx.mouse_world_x = scripted_inputs[t].mouse_world_x;
            ctx.mouse_world_y = scripted_inputs[t].mouse_world_y;
        } else {
            ctx.buttons = 0u;
            ctx.mouse_buttons = 0u;
            ctx.mouse_world_x = 0.0f;
            ctx.mouse_world_y = 0.0f;
        }
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        capture.clear_frame();

        if (!record_inputs_path.empty()) {
            recorded_inputs.push_back(GeaiInputRecord{
                ctx.tick,
                ctx.buttons,
                ctx.mouse_buttons,
                ctx.mouse_world_x,
                ctx.mouse_world_y,
            });
        }

        const auto t0 = std::chrono::steady_clock::now();
        const int rc = orchestrator.tick_all(ctx);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        tick_times_us.push_back(us);

        if (rc != 0) {
            capture.mixer = nullptr;
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Module tick_all returned non-zero status: " + std::to_string(rc));
            return 1;
        }

        if (export_wav) {
            wav_mixer.render(tick_pcm);
            wav_pcm.insert(wav_pcm.end(), tick_pcm.begin(), tick_pcm.end());
        }

        if (next_capture < capture_ticks.size() && t == capture_ticks[next_capture]) {
            render_captured_frame(
                renderer,
                capture,
                mesh_cache,
                debug,
                static_cast<f32>(t) * (1.0f / 60.0f),
                !context_window);

            if (context_window) {
                geai::ui::UiContext headless_ui;
                ContextWindowParams cwp{};
                cwp.tick = static_cast<u64>(t + 1u);
                cwp.state_hash = orchestrator.combined_state_hash(ctx);
                cwp.fps = 60.0;
                cwp.cpu_ms = us * 0.001;
                cwp.gpu_ms = static_cast<double>(renderer.stats().gpu_frame_ms);
                cwp.quads = static_cast<u32>(capture.quads.size());
                cwp.meshes_3d = static_cast<u32>(capture.meshes_3d.size());
                cwp.lights = static_cast<u32>(capture.lights.size() + capture.lights_3d.size());
                cwp.events = static_cast<u32>(orchestrator.events().size());
                cwp.anomalies = capture.anomalies;
                cwp.reloads = 0u;
                cwp.schedule = &orchestrator.schedule();
                cwp.interactive = false;
                bool dummy_paused = false;
                bool dummy_debug = debug;
                bool dummy_bloom = renderer.post_process().enable_bloom;
                f32 dummy_vol = 0.8f;
                draw_context_window(
                    renderer, headless_ui, cwp, dummy_paused, dummy_debug, dummy_bloom, dummy_vol);
                renderer.end_frame();
            }

            if (!renderer.readback_rgb24(rgb24)) {
                capture.mixer = nullptr;
                renderer.shutdown();
                orchestrator.unload_all(&ctx);
                print_json_error("Failed to read back GPU frame");
                return 1;
            }
            strip.push_frame(rgb24.data());
            ++next_capture;
        }
    }

    capture.mixer = nullptr;

    if (!strip.save_png(out_path)) {
        renderer.shutdown();
        orchestrator.unload_all(&ctx);
        print_json_error("Failed to save PNG strip to: " + out_path);
        return 1;
    }

    if (export_wav) {
        if (!geai::audio::write_wav(export_wav_path.c_str(), wav_pcm)) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Failed to export WAV audio to: " + export_wav_path);
            return 1;
        }
    }

    if (!record_inputs_path.empty()) {
        std::string rec_err;
        if (!write_input_records(record_inputs_path, recorded_inputs, rec_err)) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error(rec_err);
            return 1;
        }
    }

    const bool used_warp = renderer.stats().used_warp;
    const u64 state_hash = orchestrator.combined_state_hash(ctx);
    const ProfileStats prof = compute_profile_stats(tick_times_us);

    bool snapshot_verified = true;
    std::string snapshot_error;
    if (verify_snapshot) {
        if (!mid_snapshot_saved || !orchestrator.restore_all_snapshots(mid_snapshot)) {
            snapshot_verified = false;
            snapshot_error = "Failed to save or restore mid-run snapshot";
        } else {
            ctx.buttons = snap_prev_buttons;
            for (u32 t = snap_tick; t < ticks; ++t) {
                ctx.prev_buttons = ctx.buttons;
                if (t < scripted_inputs.size()) {
                    ctx.buttons = scripted_inputs[t].buttons;
                    ctx.mouse_buttons = scripted_inputs[t].mouse_buttons;
                    ctx.mouse_world_x = scripted_inputs[t].mouse_world_x;
                    ctx.mouse_world_y = scripted_inputs[t].mouse_world_y;
                } else {
                    ctx.buttons = 0u;
                    ctx.mouse_buttons = 0u;
                    ctx.mouse_world_x = 0.0f;
                    ctx.mouse_world_y = 0.0f;
                }
                ctx.tick = t;
                ctx.dt = 1.0f / 60.0f;
                capture.clear_frame();
                const int rc = orchestrator.tick_all(ctx);
                if (rc != 0) {
                    snapshot_verified = false;
                    snapshot_error = "Snapshot replay tick_all failed with status " + std::to_string(rc);
                    break;
                }
            }
            if (snapshot_verified) {
                const u64 hash2 = orchestrator.combined_state_hash(ctx);
                if (hash2 != state_hash) {
                    snapshot_verified = false;
                    snapshot_error = "Snapshot hash mismatch: hash1=" + format_hex_u64(state_hash) +
                                     " hash2=" + format_hex_u64(hash2);
                }
            }
        }
    }

    renderer.shutdown();
    orchestrator.unload_all(&ctx);

    bool deterministic = true;
    std::string det_error;
    if (verify_determinism) {
        deterministic = run_determinism_check(
            dll_paths,
            ticks,
            scripted_inputs,
            capture.has_art_style ? &capture.art_style : nullptr,
            state_hash,
            det_error);
    }

    const bool anomalies_ok = (capture.anomalies == 0u);
    const bool overall_ok = (!verify_determinism || deterministic) &&
                            (!verify_snapshot || snapshot_verified) &&
                            anomalies_ok;

    std::cout << "{\"ok\":" << (overall_ok ? "true" : "false")
              << ",\"modules\":[";
    for (usize i = 0; i < dll_paths.size(); ++i) {
        if (i > 0) std::cout << ',';
        std::cout << '"' << json_escape(dll_paths[i]) << '"';
    }
    std::cout << "]"
              << ",\"systems_scheduled\":" << systems_scheduled
              << ",\"ticks\":" << ticks
              << ",\"frames\":" << strip.frame_count()
              << ",\"sfx_events\":" << capture.sfx_events
              << ",\"anomalies\":" << capture.anomalies
              << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\"";
    if (verify_determinism) {
        std::cout << ",\"deterministic\":" << (deterministic ? "true" : "false");
        if (!deterministic && !det_error.empty()) {
            std::cout << ",\"determinism_error\":\"" << json_escape(det_error) << "\"";
        }
    }
    if (verify_snapshot) {
        std::cout << ",\"snapshot_verified\":" << (snapshot_verified ? "true" : "false");
        if (!snapshot_verified && !snapshot_error.empty()) {
            std::cout << ",\"snapshot_error\":\"" << json_escape(snapshot_error) << "\"";
        }
    }
    if (fuzz_mode) {
        std::cout << ",\"fuzz_seed\":" << fuzz_seed;
    }
    if (export_wav) {
        std::cout << ",\"wav_out\":\"" << json_escape(export_wav_path) << "\""
                  << ",\"wav_frames\":" << (wav_pcm.size() / 2u);
    }
    if (!record_inputs_path.empty()) {
        std::cout << ",\"recorded_inputs\":\"" << json_escape(record_inputs_path) << "\"";
    }
    if (!replay_inputs_path.empty()) {
        std::cout << ",\"replayed_inputs\":\"" << json_escape(replay_inputs_path) << "\"";
    }
    (void)profile;
    std::cout << ",\"profile_us\":{\"min\":" << format_double(prof.min_us)
              << ",\"avg\":" << format_double(prof.avg_us)
              << ",\"p99\":" << format_double(prof.p99_us) << "}";
    std::cout << ",\"used_warp\":" << (used_warp ? "true" : "false")
              << ",\"out\":\"" << json_escape(out_path) << "\""
              << "}\n";

    return overall_ok ? 0 : 1;
}

// ============================================================================
// Command 3: render-3d-demo
// ============================================================================

void append_transformed_mesh(std::vector<geai::gpu::MeshVertex3D>& dst_v,
                             std::vector<u32>& dst_i,
                             const std::vector<geai::gpu::MeshVertex3D>& src_v,
                             const std::vector<u32>& src_i,
                             f32 sx,
                             f32 sy,
                             f32 sz,
                             f32 yaw_rad,
                             f32 tx,
                             f32 ty,
                             f32 tz) {
    const u32 base_index = static_cast<u32>(dst_v.size());
    const f32 c = std::cos(yaw_rad);
    const f32 s = std::sin(yaw_rad);

    for (const auto& v : src_v) {
        geai::gpu::MeshVertex3D out = v;
        const f32 lx = v.px * sx;
        const f32 ly = v.py * sy;
        const f32 lz = v.pz * sz;

        out.px = lx * c + lz * s + tx;
        out.py = ly + ty;
        out.pz = -lx * s + lz * c + tz;

        const f32 inx = (std::fabs(sx) > 1e-6f) ? (v.nx / sx) : v.nx;
        const f32 iny = (std::fabs(sy) > 1e-6f) ? (v.ny / sy) : v.ny;
        const f32 inz = (std::fabs(sz) > 1e-6f) ? (v.nz / sz) : v.nz;
        const f32 rnx = inx * c + inz * s;
        const f32 rnz = -inx * s + inz * c;
        const f32 nlen = std::sqrt(rnx * rnx + iny * iny + rnz * rnz);
        if (nlen > 1e-6f) {
            out.nx = rnx / nlen;
            out.ny = iny / nlen;
            out.nz = rnz / nlen;
        } else {
            out.nx = 0.0f;
            out.ny = 1.0f;
            out.nz = 0.0f;
        }
        dst_v.push_back(out);
    }

    for (u32 idx : src_i) {
        dst_i.push_back(base_index + idx);
    }
}

int cmd_render_3d_demo(int argc, char** argv) {
    std::string out_path = "demo3d.png";
    std::string obj_path;
    u32 width = 640u;
    u32 height = 360u;
    bool explicit_width = false;
    bool explicit_height = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--obj" && i + 1 < argc) {
            obj_path = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width == 0u || width > kMaxDimension) {
                print_json_error("Invalid --width value (must be 1..8192)");
                return 1;
            }
            explicit_width = true;
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height == 0u || height > kMaxDimension) {
                print_json_error("Invalid --height value (must be 1..8192)");
                return 1;
            }
            explicit_height = true;
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
    std::vector<geai::gpu::MeshVertex3D> tmp_v;
    std::vector<u32> tmp_i;
    std::string err;

    // Ground plane
    geai::gpu::build_plane_mesh(16.0f, 16.0f, 0.14f, 0.17f, 0.24f, tmp_v, tmp_i);
    append_transformed_mesh(verts, indices, tmp_v, tmp_i, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f);

    // Pedestal base
    tmp_v.clear();
    tmp_i.clear();
    geai::gpu::build_cube_mesh(1.0f, 0.28f, 0.33f, 0.44f, tmp_v, tmp_i);
    append_transformed_mesh(verts, indices, tmp_v, tmp_i, 3.6f, 0.5f, 3.6f, 0.0f, 0.0f, 0.25f, 0.0f);

    if (!obj_path.empty()) {
        std::string obj_text;
        if (!read_text_file(obj_path, obj_text, err)) {
            print_json_error(err);
            return 1;
        }
        tmp_v.clear();
        tmp_i.clear();
        if (!geai::gpu::load_obj_mesh(obj_text, 0.85f, 0.88f, 0.94f, tmp_v, tmp_i, err)) {
            print_json_error("Failed to load OBJ mesh: " + err);
            return 1;
        }
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 1.0f, 1.0f, 1.0f, 0.35f, 0.0f, 0.5f, 0.0f);
    } else {
        // Pedestal mid tier
        tmp_v.clear();
        tmp_i.clear();
        geai::gpu::build_cube_mesh(1.0f, 0.20f, 0.58f, 0.78f, tmp_v, tmp_i);
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 2.2f, 0.45f, 2.2f, 0.35f, 0.0f, 0.725f, 0.0f);

        // Central tower core
        tmp_v.clear();
        tmp_i.clear();
        geai::gpu::build_cube_mesh(1.0f, 0.92f, 0.42f, 0.22f, tmp_v, tmp_i);
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 1.0f, 2.4f, 1.0f, 0.0f, 0.0f, 2.15f, 0.0f);

        // Crown diamond cube
        tmp_v.clear();
        tmp_i.clear();
        geai::gpu::build_cube_mesh(1.0f, 0.30f, 0.94f, 0.86f, tmp_v, tmp_i);
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 0.75f, 0.75f, 0.75f, 0.785398f, 0.0f, 3.85f, 0.0f);
    }

    // Four flanking pillars
    tmp_v.clear();
    tmp_i.clear();
    geai::gpu::build_cube_mesh(1.0f, 0.46f, 0.48f, 0.60f, tmp_v, tmp_i);
    const f32 pillar_offset = 3.2f;
    const f32 coords[4][2] = {
        {-pillar_offset, -pillar_offset},
        { pillar_offset, -pillar_offset},
        {-pillar_offset,  pillar_offset},
        { pillar_offset,  pillar_offset},
    };
    for (const auto& p : coords) {
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 0.65f, 1.8f, 0.65f, 0.0f, p[0], 0.9f, p[1]);
    }

    // 3 colored dynamic 3D point lights
    const geai::gpu::PointLight3D lights[3] = {
        {{-2.8f, 2.8f, -2.6f}, 11.0f, 0.15f, 0.95f, 1.0f, 3.2f},   // Cyan key
        {{ 3.0f, 2.4f, -1.8f}, 10.5f, 1.0f,  0.30f, 0.72f, 3.0f},  // Magenta fill
        {{ 0.0f, 4.6f,  2.8f}, 12.0f, 1.0f,  0.72f, 0.20f, 3.4f},  // Amber rim
    };

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = width;
    cfg.height = height;
    cfg.headless = true;
    if (!renderer.init(cfg, err)) {
        print_json_error(err);
        return 1;
    }

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = true;
    pp.bloom_threshold = 0.75f;
    pp.bloom_intensity = 0.70f;
    pp.exposure = 1.20f;
    pp.vignette = 0.22f;
    renderer.set_post_process(pp);

    geai::gpu::Camera3D cam{};
    cam.pos = {5.8f, 4.4f, -6.2f};
    cam.target = {0.0f, 1.6f, 0.0f};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fov_deg = 52.0f;
    cam.near_z = 0.1f;
    cam.far_z = 100.0f;

    renderer.begin_frame(0.03f, 0.04f, 0.09f);
    renderer.draw_3d_mesh(
        cam,
        verts.data(),
        static_cast<u32>(verts.size()),
        indices.data(),
        static_cast<u32>(indices.size()),
        {0.55f, 0.85f, -0.45f},
        lights,
        3u);
    renderer.draw_text_screen(
        16.0f,
        16.0f,
        2.0f,
        0.92f,
        0.98f,
        1.0f,
        1.0f,
        "GEAI DX11 3D + HDR BLOOM");
    renderer.end_frame();

    if (!renderer.save_png(out_path)) {
        renderer.shutdown();
        print_json_error("Failed to save PNG to: " + out_path);
        return 1;
    }

    const u32 triangles = static_cast<u32>(indices.size() / 3u);
    const bool used_warp = renderer.stats().used_warp;
    renderer.shutdown();

    std::cout << "{\"ok\":true"
              << ",\"command\":\"render-3d-demo\""
              << ",\"width\":" << width
              << ",\"height\":" << height
              << ",\"triangles\":" << triangles
              << ",\"point_lights\":3";
    if (!obj_path.empty()) {
        std::cout << ",\"obj\":\"" << json_escape(obj_path) << "\"";
    }
    std::cout << ",\"used_warp\":" << (used_warp ? "true" : "false")
              << ",\"out\":\"" << json_escape(out_path) << "\""
              << "}\n";
    return 0;
}

// ============================================================================
// Command 4: check-shader
// ============================================================================

int cmd_check_shader(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <hlsl_file>");
        return 1;
    }

    const std::string hlsl_path = argv[2];
    std::string entry = "main";
    std::string profile = "ps_5_0";

    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--entry" && i + 1 < argc) {
            entry = argv[++i];
        } else if (arg == "--profile" && i + 1 < argc) {
            profile = argv[++i];
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    std::string source;
    std::string err;
    if (!read_text_file(hlsl_path, source, err)) {
        print_json_error(err);
        return 1;
    }

    if (!geai::gpu::Dx11Renderer::validate_hlsl_source(source, entry, profile, err)) {
        std::cout << "{\"ok\":false"
                  << ",\"file\":\"" << json_escape(hlsl_path) << "\""
                  << ",\"entry\":\"" << json_escape(entry) << "\""
                  << ",\"profile\":\"" << json_escape(profile) << "\""
                  << ",\"error\":\"" << json_escape(err) << "\""
                  << "}\n";
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"file\":\"" << json_escape(hlsl_path) << "\""
              << ",\"entry\":\"" << json_escape(entry) << "\""
              << ",\"profile\":\"" << json_escape(profile) << "\""
              << "}\n";
    return 0;
}

// ============================================================================
// Command 5: diff-png (Vision-QA Visual Regression Diff)
// ============================================================================

int cmd_diff_png(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: diff-png <a.png> <b.png> [--out diff.png] [--threshold T]");
        return 1;
    }

    const std::string path_a = argv[2];
    const std::string path_b = argv[3];
    if (path_a.rfind("--", 0u) == 0u || path_b.rfind("--", 0u) == 0u) {
        print_json_error("Usage: diff-png <a.png> <b.png> [--out diff.png] [--threshold T]");
        return 1;
    }
    std::string out_diff_path;
    double threshold = 0.0;

    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_diff_path = argv[++i];
        } else if (arg == "--threshold" && i + 1 < argc) {
            if (!parse_double_arg(argv[++i], threshold) || threshold < 0.0) {
                print_json_error("Invalid --threshold value (must be >= 0.0)");
                return 1;
            }
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    geai::platform::Picture pic_a{};
    geai::platform::Picture pic_b{};
    if (!geai::platform::load_picture(path_a, pic_a)) {
        print_json_error("Failed to load PNG: " + path_a);
        return 1;
    }
    if (!geai::platform::load_picture(path_b, pic_b)) {
        print_json_error("Failed to load PNG: " + path_b);
        return 1;
    }
    if (pic_a.width == 0u || pic_a.height == 0u ||
        pic_a.width != pic_b.width || pic_a.height != pic_b.height) {
        print_json_error("Image dimensions mismatch: " +
                         std::to_string(pic_a.width) + "x" + std::to_string(pic_a.height) +
                         " vs " +
                         std::to_string(pic_b.width) + "x" + std::to_string(pic_b.height));
        return 1;
    }

    const u32 w = pic_a.width;
    const u32 h = pic_a.height;
    const u64 pixel_count_u64 = static_cast<u64>(w) * static_cast<u64>(h);
    if (pixel_count_u64 == 0u || pixel_count_u64 > (static_cast<u64>(SIZE_MAX) / 4u)) {
        print_json_error("Image dimensions overflow pixel buffer size");
        return 1;
    }
    const usize pixel_count = static_cast<usize>(pixel_count_u64);
    if (pic_a.rgba.size() < pixel_count * 4u || pic_b.rgba.size() < pixel_count * 4u) {
        print_json_error("Image pixel buffer is truncated");
        return 1;
    }
    std::vector<u8> diff_rgb;
    if (!out_diff_path.empty()) {
        diff_rgb.resize(pixel_count * 3u);
    }

    u64 diff_pixels = 0u;
    u32 max_channel_diff = 0u;
    double sum_abs = 0.0;
    double sum_sq = 0.0;

    for (usize i = 0u; i < pixel_count; ++i) {
        const usize src = i * 4u;
        const int dr = std::abs(static_cast<int>(pic_a.rgba[src + 0u]) - static_cast<int>(pic_b.rgba[src + 0u]));
        const int dg = std::abs(static_cast<int>(pic_a.rgba[src + 1u]) - static_cast<int>(pic_b.rgba[src + 1u]));
        const int db = std::abs(static_cast<int>(pic_a.rgba[src + 2u]) - static_cast<int>(pic_b.rgba[src + 2u]));
        const u32 local_max = static_cast<u32>(std::max({dr, dg, db}));
        if (local_max > 0u) {
            ++diff_pixels;
            if (local_max > max_channel_diff) {
                max_channel_diff = local_max;
            }
        }
        sum_abs += static_cast<double>(dr + dg + db);
        sum_sq += static_cast<double>(dr * dr + dg * dg + db * db);

        if (!out_diff_path.empty()) {
            const usize dst = i * 3u;
            if (local_max > 0u) {
                const u32 intensity = std::min<u32>(255u, 110u + local_max);
                diff_rgb[dst + 0u] = static_cast<u8>(intensity);
                diff_rgb[dst + 1u] = 24u;
                diff_rgb[dst + 2u] = 24u;
            } else {
                diff_rgb[dst + 0u] = static_cast<u8>(pic_a.rgba[src + 0u] / 4u);
                diff_rgb[dst + 1u] = static_cast<u8>(std::min<u32>(255u, static_cast<u32>(pic_a.rgba[src + 1u]) / 4u + 44u));
                diff_rgb[dst + 2u] = static_cast<u8>(pic_a.rgba[src + 2u] / 4u);
            }
        }
    }

    const double total_channels = static_cast<double>(pixel_count) * 3.0;
    const double mae = sum_abs / total_channels;
    const double mse = sum_sq / total_channels;
    const double psnr_db = (mse <= 0.0) ? 99.99 : (10.0 * std::log10((255.0 * 255.0) / mse));

    if (!out_diff_path.empty()) {
        if (!geai::observer::write_png(out_diff_path.c_str(), diff_rgb.data(), w, h)) {
            print_json_error("Failed to write diff PNG: " + out_diff_path);
            return 1;
        }
    }

    const bool ok = (mae <= threshold);
    char mae_buf[32];
    std::snprintf(mae_buf, sizeof(mae_buf), "%.4f", mae);

    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"width\":" << w
              << ",\"height\":" << h
              << ",\"diff_pixels\":" << diff_pixels
              << ",\"max_channel_diff\":" << max_channel_diff
              << ",\"mae\":" << mae_buf
              << ",\"psnr_db\":" << format_double(psnr_db)
              << ",\"threshold\":" << format_double(threshold);
    if (!out_diff_path.empty()) {
        std::cout << ",\"out\":\"" << json_escape(out_diff_path) << "\"";
    }
    std::cout << "}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Command 6: inspect-dll (ABI v4 Module Metadata & Conflict Inspector)
// ============================================================================

void write_csv_json_array(std::ostream& os, const char* csv) {
    os << '[';
    if (csv && csv[0] != '\0') {
        std::string_view view(csv);
        bool first = true;
        usize pos = 0u;
        while (pos < view.size()) {
            const usize comma = view.find(',', pos);
            const usize end = (comma == std::string_view::npos) ? view.size() : comma;
            std::string_view token = view.substr(pos, end - pos);
            while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) {
                token.remove_prefix(1u);
            }
            while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) {
                token.remove_suffix(1u);
            }
            if (!token.empty()) {
                if (!first) os << ',';
                os << '"' << json_escape(token) << '"';
                first = false;
            }
            if (comma == std::string_view::npos) {
                break;
            }
            pos = comma + 1u;
        }
    }
    os << ']';
}

int cmd_inspect_dll(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <dll_path>");
        return 1;
    }

    const std::string dll_path = argv[2];
    geai::module::ModuleHost host;
    std::string err;
    if (!host.load(dll_path, err)) {
        print_json_error(err);
        return 1;
    }

    const GeaiModuleExports* exp = host.exports();
    const auto& manifests = host.manifests();
    const geai::conflict::ConflictReport report = geai::conflict::analyze_manifests(
        manifests.empty() ? nullptr : manifests.data(),
        static_cast<u32>(manifests.size()));

    std::cout << "{\"ok\":" << (report.ok ? "true" : "false")
              << ",\"dll\":\"" << json_escape(dll_path) << "\""
              << ",\"api_version\":" << (exp ? exp->api_version : 0u)
              << ",\"module_name\":\"" << json_escape((exp && exp->module_name) ? exp->module_name : "") << "\""
              << ",\"system_count\":" << (exp ? exp->system_count : 0u)
              << ",\"manifests\":[";
    for (usize i = 0u; i < manifests.size(); ++i) {
        const auto& m = manifests[i];
        if (i > 0u) std::cout << ',';
        std::cout << "{\"name\":\"" << json_escape(m.name ? m.name : "") << "\""
                  << ",\"owner_agent\":\"" << json_escape(m.owner_agent ? m.owner_agent : "") << "\""
                  << ",\"phase\":\"" << geai::conflict::phase_name(m.phase) << "\""
                  << ",\"reads_mask\":\"" << format_hex_u64(m.reads_mask) << "\""
                  << ",\"writes_mask\":\"" << format_hex_u64(m.writes_mask) << "\""
                  << ",\"after\":";
        write_csv_json_array(std::cout, m.after_systems);
        std::cout << ",\"events_published\":";
        write_csv_json_array(std::cout, m.events_published);
        std::cout << ",\"events_subscribed\":";
        write_csv_json_array(std::cout, m.events_subscribed);
        std::cout << ",\"owned_files\":";
        write_csv_json_array(std::cout, m.owned_files);
        std::cout << '}';
    }
    std::cout << "],\"conflicts\":" << report.to_json() << "}\n";

    host.unload(nullptr);
    return report.ok ? 0 : 1;
}

// ============================================================================
// Command 7: benchmark (Headless Simulation Throughput & Memory Gate)
// ============================================================================

int cmd_benchmark(int argc, char** argv) {
    std::vector<std::string> dll_paths;
    u32 ticks = 3600u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u || ticks > kMaxTicks) {
                print_json_error("Invalid --ticks value (must be 1..10000000)");
                return 1;
            }
        } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else {
            dll_paths.emplace_back(arg);
        }
    }

    if (dll_paths.empty()) {
        print_json_error("Missing required argument: <dll_path>");
        return 1;
    }

    geai::module::MultiModuleOrchestrator orchestrator;
    std::string err;
    for (const auto& path : dll_paths) {
        if (!orchestrator.load_module(path, kModulePersistentBytes, err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(err);
            return 1;
        }
    }

    if (!orchestrator.finalize_schedule(err)) {
        orchestrator.unload_all(nullptr);
        print_json_error(err);
        return 1;
    }

    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);

    const int init_rc = orchestrator.init_all(ctx);
    if (init_rc != 0) {
        orchestrator.unload_all(&ctx);
        print_json_error("Module init_all returned non-zero status: " + std::to_string(init_rc));
        return 1;
    }

    std::vector<double> tick_times_us;
    tick_times_us.reserve(ticks);

    const auto wall_start = std::chrono::steady_clock::now();
    for (u32 t = 0u; t < ticks; ++t) {
        ctx.prev_buttons = ctx.buttons;
        ctx.buttons = 0u;
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        capture.clear_frame();

        const auto t0 = std::chrono::steady_clock::now();
        const int rc = orchestrator.tick_all(ctx);
        const auto t1 = std::chrono::steady_clock::now();
        tick_times_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        if (rc != 0) {
            orchestrator.unload_all(&ctx);
            print_json_error("Module tick_all returned non-zero status: " + std::to_string(rc));
            return 1;
        }
    }
    const auto wall_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double ticks_per_sec = (total_ms > 1e-6) ? (static_cast<double>(ticks) * 1000.0 / total_ms) : 0.0;
    const ProfileStats prof = compute_profile_stats(tick_times_us);
    const u64 state_hash = orchestrator.combined_state_hash(ctx);
    const std::string mem_json = geai::memory::MemoryTracker::instance().export_memory_stats_json();

    orchestrator.unload_all(&ctx);

    std::cout << "{\"ok\":true"
              << ",\"command\":\"benchmark\""
              << ",\"ticks\":" << ticks
              << ",\"total_ms\":" << format_double(total_ms)
              << ",\"avg_us\":" << format_double(prof.avg_us)
              << ",\"p99_us\":" << format_double(prof.p99_us)
              << ",\"ticks_per_sec\":" << format_double(ticks_per_sec)
              << ",\"anomalies\":" << capture.anomalies
              << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
              << ",\"memory_stats\":" << mem_json
              << "}\n";
    return 0;
}

// ============================================================================
// Command 8: scaffold
// ============================================================================

int cmd_scaffold(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: scaffold <game_dir> <system_name> --phase <phase> --owner <agent> [--3d] [--with-shader]");
        return 1;
    }

    const std::string game_dir = argv[2];
    const std::string system_name = argv[3];
    std::string phase_str = "simulation";
    std::string owner = "agent-" + system_name;
    bool mode_3d = false;
    bool with_shader = false;

    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--phase" && i + 1 < argc) {
            phase_str = argv[++i];
        } else if (arg == "--owner" && i + 1 < argc) {
            owner = argv[++i];
        } else if (arg == "--3d") {
            mode_3d = true;
        } else if (arg == "--with-shader") {
            with_shader = true;
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    if (!is_safe_relative_path(game_dir)) {
        print_json_error("Invalid <game_dir>: must be a safe relative path without '..', ':', or leading '/'");
        return 1;
    }
    if (!is_safe_identifier(system_name)) {
        print_json_error("Invalid <system_name>: use 1..64 chars [A-Za-z0-9_-] and avoid reserved device names");
        return 1;
    }
    if (!is_safe_identifier(owner)) {
        print_json_error("Invalid --owner: use 1..64 chars [A-Za-z0-9_-] and avoid reserved device names");
        return 1;
    }

    GeaiSystemPhase phase = GEAI_PHASE_SIMULATION;
    if (!geai::conflict::parse_phase(phase_str, phase)) {
        print_json_error("Invalid --phase: " + phase_str);
        return 1;
    }
    const char* canonical_phase = geai::conflict::phase_name(phase);

    const fs::path base_dir(game_dir);
    const fs::path systems_dir = base_dir / "systems";
    const fs::path manifests_dir = base_dir / "manifests";
    const fs::path shaders_dir = base_dir / "shaders";
    const fs::path cpp_path = systems_dir / (system_name + ".cpp");
    const fs::path manifest_path = manifests_dir / (system_name + ".manifest.json");
    const fs::path shader_path = shaders_dir / (system_name + ".hlsl");

    std::error_code ec;
    if (fs::exists(cpp_path, ec)) {
        print_json_error("System file already exists (refusing to overwrite): " + cpp_path.string());
        return 1;
    }
    if (fs::exists(manifest_path, ec)) {
        print_json_error("Manifest file already exists (refusing to overwrite): " + manifest_path.string());
        return 1;
    }
    if (with_shader && fs::exists(shader_path, ec)) {
        print_json_error("Shader file already exists (refusing to overwrite): " + shader_path.string());
        return 1;
    }

    fs::create_directories(systems_dir, ec);
    if (ec) {
        print_json_error("Failed to create systems directory: " + ec.message());
        return 1;
    }
    fs::create_directories(manifests_dir, ec);
    if (ec) {
        print_json_error("Failed to create manifests directory: " + ec.message());
        return 1;
    }
    if (with_shader) {
        fs::create_directories(shaders_dir, ec);
        if (ec) {
            print_json_error("Failed to create shaders directory: " + ec.message());
            return 1;
        }
    }

    const std::string owned_rel = normalize_slashes(cpp_path.string());
    const std::string shader_rel = normalize_slashes(shader_path.string());
    const std::string owned_csv = with_shader ? (owned_rel + "," + shader_rel) : owned_rel;

    std::string phase_enum_name = "GEAI_PHASE_SIMULATION";
    switch (phase) {
        case GEAI_PHASE_INPUT:        phase_enum_name = "GEAI_PHASE_INPUT"; break;
        case GEAI_PHASE_AI:           phase_enum_name = "GEAI_PHASE_AI"; break;
        case GEAI_PHASE_SIMULATION:   phase_enum_name = "GEAI_PHASE_SIMULATION"; break;
        case GEAI_PHASE_PHYSICS:      phase_enum_name = "GEAI_PHASE_PHYSICS"; break;
        case GEAI_PHASE_POST_PHYSICS: phase_enum_name = "GEAI_PHASE_POST_PHYSICS"; break;
        case GEAI_PHASE_RENDER:       phase_enum_name = "GEAI_PHASE_RENDER"; break;
        case GEAI_PHASE_UI:           phase_enum_name = "GEAI_PHASE_UI"; break;
    }

    std::ostringstream cpp;
    cpp << "#include \"geai/module_api.h\"\n"
        << "\n"
        << "#include <cmath>\n"
        << "#include <cstdint>\n"
        << "\n"
        << "namespace {\n"
        << "\n"
        << "struct SystemState {\n"
        << "    uint64_t ticks = 0u;\n"
        << "    float angle = 0.0f;\n"
        << "};\n"
        << "\n"
        << "SystemState* get_state(GeaiHostContext* ctx) noexcept {\n"
        << "    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(SystemState)) {\n"
        << "        return nullptr;\n"
        << "    }\n"
        << "    return static_cast<SystemState*>(ctx->persistent_state);\n"
        << "}\n"
        << "\n"
        << "int sys_tick(GeaiHostContext* ctx) {\n"
        << "    auto* state = get_state(ctx);\n"
        << "    if (!state) {\n"
        << "        return -1;\n"
        << "    }\n"
        << "    ++state->ticks;\n"
        << "    state->angle += ctx->dt;\n";
    if (mode_3d) {
        cpp << "    if (ctx->set_camera_3d) {\n"
            << "        const GeaiCamera3D cam{0.0f, 3.5f, -7.0f, 0.0f, 0.5f, 0.0f, 0.0f, 1.0f, 0.0f, 55.0f, 0.1f, 120.0f};\n"
            << "        ctx->set_camera_3d(ctx->render_user, &cam);\n"
            << "    }\n"
            << "    if (ctx->emit_light_3d) {\n"
            << "        const GeaiPointLight3D light{2.5f, 3.5f, -2.5f, 12.0f, 0.3f, 0.9f, 1.0f, 2.8f};\n"
            << "        ctx->emit_light_3d(ctx->render_user, &light);\n"
            << "    }\n"
            << "    if (ctx->emit_mesh_3d) {\n"
            << "        const float c = std::cos(state->angle);\n"
            << "        const float s = std::sin(state->angle);\n"
            << "        GeaiMesh3DInstance inst{};\n"
            << "        inst.mesh_id = GEAI_MESH_CUBE;\n"
            << "        inst.model_mat4[0] = c;  inst.model_mat4[2] = s;\n"
            << "        inst.model_mat4[5] = 1.0f;\n"
            << "        inst.model_mat4[8] = -s; inst.model_mat4[10] = c;\n"
            << "        inst.model_mat4[13] = 0.5f;\n"
            << "        inst.model_mat4[15] = 1.0f;\n"
            << "        inst.r = 0.25f; inst.g = 0.85f; inst.b = 0.95f; inst.a = 1.0f;\n"
            << "        ctx->emit_mesh_3d(ctx->render_user, &inst);\n"
            << "    }\n";
    }
    cpp << "    return 0;\n"
        << "}\n"
        << "\n"
        << "int mod_init(GeaiHostContext* ctx) {\n"
        << "    auto* state = get_state(ctx);\n"
        << "    if (!state) {\n"
        << "        return -1;\n"
        << "    }\n"
        << "    *state = SystemState{};\n"
        << "    return 0;\n"
        << "}\n"
        << "\n"
        << "int mod_hot_reload(GeaiHostContext* /*ctx*/) {\n"
        << "    return 0;\n"
        << "}\n"
        << "\n"
        << "void mod_shutdown(GeaiHostContext* /*ctx*/) {}\n"
        << "\n"
        << "uint64_t mod_state_hash(const GeaiHostContext* ctx) {\n"
        << "    if (!ctx || !ctx->persistent_state || ctx->persistent_capacity < sizeof(SystemState)) {\n"
        << "        return 0ULL;\n"
        << "    }\n"
        << "    const auto* state = static_cast<const SystemState*>(ctx->persistent_state);\n"
        << "    return state->ticks * 1099511628211ULL;\n"
        << "}\n"
        << "\n"
        << "const GeaiSystemManifest kManifest = {\n"
        << "    \"" << cpp_string_escape(system_name) << "\",\n"
        << "    \"" << cpp_string_escape(owner) << "\",\n"
        << "    " << phase_enum_name << ",\n"
        << "    GEAI_COMP_TRANSFORM,\n"
        << "    GEAI_COMP_NONE,\n"
        << "    nullptr,\n"
        << "    \"" << cpp_string_escape(owned_csv) << "\",\n"
        << "    &sys_tick,\n"
        << "    nullptr,\n"
        << "    nullptr\n"
        << "};\n"
        << "\n"
        << "const GeaiSystemManifest* get_manifest(uint32_t index) {\n"
        << "    return index == 0u ? &kManifest : nullptr;\n"
        << "}\n"
        << "\n"
        << "const GeaiModuleExports kExports = {\n"
        << "    GEAI_MODULE_API_VERSION,\n"
        << "    \"" << cpp_string_escape(system_name) << "\",\n"
        << "    1u,\n"
        << "    &get_manifest,\n"
        << "    &mod_init,\n"
        << "    &sys_tick,\n"
        << "    &mod_hot_reload,\n"
        << "    &mod_shutdown,\n"
        << "    &mod_state_hash\n"
        << "};\n"
        << "\n"
        << "}  // namespace\n"
        << "\n"
        << "extern \"C\" GEAI_MODULE_EXPORT const GeaiModuleExports* geai_module_exports(void) {\n"
        << "    return &kExports;\n"
        << "}\n";

    std::ostringstream manifest;
    manifest << "{\n"
             << "  \"name\": \"" << json_escape(system_name) << "\",\n"
             << "  \"owner_agent\": \"" << json_escape(owner) << "\",\n"
             << "  \"phase\": \"" << canonical_phase << "\",\n"
             << "  \"reads\": [\"transform\"],\n"
             << "  \"writes\": [],\n"
             << "  \"after\": [],\n"
             << "  \"owned_files\": [\"" << json_escape(owned_rel) << "\"";
    if (with_shader) {
        manifest << ", \"" << json_escape(shader_rel) << "\"";
    }
    manifest << "]\n"
             << "}\n";

    std::string io_err;
    if (!write_text_file_exclusive(cpp_path, cpp.str(), io_err)) {
        print_json_error(io_err);
        return 1;
    }
    if (!write_text_file_exclusive(manifest_path, manifest.str(), io_err)) {
        std::error_code rm_ec;
        fs::remove(cpp_path, rm_ec);
        print_json_error(io_err);
        return 1;
    }

    if (with_shader) {
        std::ostringstream hlsl;
        hlsl << "// " << system_name << " HDR Post-Process Pixel Shader (ps_5_0)\n"
             << "cbuffer PostCB : register(b0)\n"
             << "{\n"
             << "    float4 params0; // x = time_sec, y = exposure, z = bloom_intensity, w = vignette\n"
             << "    float4 params1; // x = inv_width, y = inv_height, z = bloom_threshold, w = enable_bloom\n"
             << "};\n"
             << "Texture2D g_scene_tex : register(t0);\n"
             << "Texture2D g_bloom_tex : register(t1);\n"
             << "SamplerState g_linear_clamp : register(s0);\n"
             << "struct PSIn { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
             << "float4 main(PSIn input) : SV_TARGET\n"
             << "{\n"
             << "    float3 hdr = g_scene_tex.Sample(g_linear_clamp, input.uv).rgb;\n"
             << "    float3 bloom = g_bloom_tex.Sample(g_linear_clamp, input.uv).rgb;\n"
             << "    float3 color = (hdr + bloom * params0.z * params1.w) * max(params0.y, 0.001f);\n"
             << "    float2 d = input.uv - float2(0.5f, 0.5f);\n"
             << "    color *= saturate(1.0f - dot(d, d) * params0.w * 2.0f);\n"
             << "    color = color / (1.0f + max(color, 0.0f));\n"
             << "    color = pow(max(color, 0.0f), float3(1.0f / 2.2f, 1.0f / 2.2f, 1.0f / 2.2f));\n"
             << "    return float4(saturate(color), 1.0f);\n"
             << "}\n";
        if (!write_text_file_exclusive(shader_path, hlsl.str(), io_err)) {
            std::error_code rm_ec;
            fs::remove(cpp_path, rm_ec);
            fs::remove(manifest_path, rm_ec);
            print_json_error(io_err);
            return 1;
        }
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"scaffold\""
              << ",\"system\":\"" << json_escape(system_name) << "\""
              << ",\"phase\":\"" << canonical_phase << "\""
              << ",\"owner\":\"" << json_escape(owner) << "\""
              << ",\"mode_3d\":" << (mode_3d ? "true" : "false")
              << ",\"source\":\"" << json_escape(owned_rel) << "\""
              << ",\"manifest\":\"" << json_escape(normalize_slashes(manifest_path.string())) << "\"";
    if (with_shader) {
        std::cout << ",\"shader\":\"" << json_escape(shader_rel) << "\"";
    }
    std::cout << "}\n";
    return 0;
}

// ============================================================================
// Command 9: context-dump (Low-Token Engine Telemetry & Schedule Dump)
// ============================================================================

int cmd_context_dump(int argc, char** argv) {
    std::vector<std::string> dll_paths;
    u32 ticks = 60u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u || ticks > kMaxTicks) {
                print_json_error("Invalid --ticks value (must be 1..10000000)");
                return 1;
            }
        } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else {
            dll_paths.emplace_back(arg);
        }
    }

    if (dll_paths.empty()) {
        print_json_error("Missing required argument: <dll_path>");
        return 1;
    }

    geai::module::MultiModuleOrchestrator orchestrator;
    std::string err;
    for (const auto& path : dll_paths) {
        if (!orchestrator.load_module(path, kModulePersistentBytes, err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(err);
            return 1;
        }
    }

    if (!orchestrator.finalize_schedule(err)) {
        orchestrator.unload_all(nullptr);
        print_json_error(err);
        return 1;
    }

    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);

    const int init_rc = orchestrator.init_all(ctx);
    if (init_rc != 0) {
        orchestrator.unload_all(&ctx);
        print_json_error("Module init_all returned non-zero status: " + std::to_string(init_rc));
        return 1;
    }

    for (u32 t = 0u; t < ticks; ++t) {
        ctx.prev_buttons = ctx.buttons;
        ctx.buttons = 0u;
        ctx.mouse_buttons = 0u;
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        capture.clear_frame();

        const int rc = orchestrator.tick_all(ctx);
        if (rc != 0) {
            orchestrator.unload_all(&ctx);
            print_json_error("Module tick_all returned non-zero status: " + std::to_string(rc));
            return 1;
        }
    }

    const u64 state_hash = orchestrator.combined_state_hash(ctx);
    const auto& sched = orchestrator.schedule();
    const auto batches = orchestrator.compute_parallel_batches();
    const usize events_last_tick = orchestrator.events().size();
    const std::string mem_json = geai::memory::MemoryTracker::instance().export_memory_stats_json();

    std::cout << "{\"ok\":true"
              << ",\"command\":\"context-dump\""
              << ",\"modules\":[";
    for (usize i = 0u; i < dll_paths.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(dll_paths[i]) << '"';
    }
    std::cout << "],\"schedule\":[";
    for (usize i = 0u; i < sched.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(sched[i].name) << '"';
    }
    std::cout << "],\"parallel_batches\":" << batches.size()
              << ",\"tick\":" << ticks
              << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
              << ",\"anomalies\":" << capture.anomalies
              << ",\"events_last_tick\":" << events_last_tick
              << ",\"sfx_events\":" << capture.sfx_events
              << ",\"draw_stats\":{"
              << "\"quads\":" << capture.quads.size()
              << ",\"meshes_3d\":" << capture.meshes_3d.size()
              << ",\"lights_2d\":" << capture.lights.size()
              << ",\"lights_3d\":" << capture.lights_3d.size()
              << ",\"texts\":" << capture.texts.size()
              << ",\"ui_rects\":" << capture.ui_rects.size()
              << "}"
              << ",\"memory_stats\":" << mem_json
              << ",\"controls\":[\"F1:stats\",\"F2:context-window\",\"F3:debug\",\"F12:screenshot\",\"M:mute\"]"
              << "}\n";

    orchestrator.unload_all(&ctx);
    return 0;
}

// ============================================================================
// Command 10: capabilities (Compact Machine-Readable Engine Toolset Discovery)
// ============================================================================

int cmd_capabilities() {
    std::cout
        << "{"
        << "\"ok\":true,"
        << "\"engine\":\"Virtual Engine (GameEngineForAI)\","
        << "\"version\":\"2.3.0\","
        << "\"module_abi_version\":" << GEAI_MODULE_API_VERSION << ","
        << "\"zero_mcp\":true,"
        << "\"zero_third_party_deps\":true,"
        << "\"cli_commands\":["
        << "\"capabilities\",\"style-init\",\"asset-gen\",\"asset-cook\",\"asset-verify\",\"audit-visual\",\"new-game\",\"qa-gate\","
        << "\"scene-validate\",\"scene-patch\",\"input-validate\",\"level-validate\",\"test-scenario\","
        << "\"verify-conflicts\",\"module-run\",\"context-dump\",\"render-3d-demo\","
        << "\"check-shader\",\"diff-png\",\"inspect-dll\",\"benchmark\",\"scaffold\""
        << "],"
        << "\"game_templates\":[\"topdown\",\"platformer\",\"fps3d\",\"racing3d\"],"
        << "\"style_presets\":[\"tactical_clean\",\"pixel_art\",\"noir\",\"cozy_pastel\",\"retro_crt\",\"cyberpunk\",\"custom\"],"
        << "\"asset_generators\":[\"hd_hero\",\"hd_enemy\",\"hd_orb\",\"hd_tile\",\"hd_crate\",\"vector_json\",\"brick\",\"metal\",\"wood\",\"grass\",\"water\",\"grid\",\"hero_sheet\",\"enemy_sheet\"],"
        << "\"host_callbacks\":["
        << "\"set_camera_2d\",\"emit_quad\",\"emit_light\",\"emit_occluder_2d\",\"emit_debug_box\",\"emit_text\",\"emit_ui_rect\","
        << "\"set_camera_3d\",\"emit_mesh_3d\",\"emit_mesh_3d_pbr\",\"emit_billboard_3d\","
        << "\"emit_light_3d\",\"set_skybox_3d\",\"set_post_process\",\"set_fog_3d\","
        << "\"create_texture_rgba8\",\"load_texture_png\",\"load_mesh_obj\",\"load_mesh_glb\","
        << "\"create_mesh_3d\",\"load_wav_clip\",\"play_wav_clip\","
        << "\"emit_sfx\",\"emit_sfx_spatial\",\"set_music_state\","
        << "\"publish_event\",\"poll_events\",\"art_style\""
        << "],"
        << "\"render_features\":[\"dx11_2d\",\"dx11_3d\",\"fxaa\",\"hd_truetype_font\",\"cook_torrance_ggx_pbr\",\"dynamic_2d_shadows\",\"hdr_bloom\",\"custom_hlsl\",\"hd_vector_sdf_4x_ssaa\",\"sprite_atlas\",\"obj_meshes\",\"gltf_2_0_glb\",\"skeletal_animation_lbs\",\"fog_3d\",\"headless_png_strip\",\"live_context_window\"],"
        << "\"engine_pillars\":[\"behavior_tree_utility_ai\",\"boids_steering\",\"skeletal_skinning\",\"ik_two_bone_fabrik\",\"gltf_2_0_glb\",\"audio_dsp_reverb_fm\",\"wav_sample_loader\",\"rpg_dialogue_quest_loot\",\"cinemachine_camera_rig\",\"i18n_localization\",\"chrome_trace_profiler\",\"heightmap_terrain_biomes\",\"splines_3d_triggers\",\"quadtree_2d_bvh_3d\",\"character_controller_3d_verlet_joints\",\"vehicle_4wheel_physics\",\"time_of_day_weather\",\"inventory_crafting_skilltree\",\"combat_frame_data_parry\",\"playtest_telemetry_heatmap\",\"udp_winsock2_transport\",\"asset_cook_pipeline\",\"zero_slop_genre_templates\"],"
        << "\"anti_slop_gates\":[\"BLACK_SCREEN\",\"LOW_COLOR_VARIETY\",\"MONOCHROME_SLOP\",\"LOW_CONTRAST\",\"LOW_DETAIL_PRIMITIVES\",\"FROZEN_FRAMES\"]"
        << "}\n";
    return 0;
}

// ============================================================================
// Command 11: style-init (Generate User-Editable Art Direction & QA Contract)
// ============================================================================

int cmd_style_init(int argc, char** argv) {
    std::string out_path;
    std::string preset = "tactical_clean";
    bool overwrite = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--preset" && i + 1 < argc) {
            preset = argv[++i];
        } else if (arg == "--overwrite") {
            overwrite = true;
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (out_path.empty()) {
            out_path = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (out_path.empty()) {
        print_json_error("Missing required argument: <out.style.json>");
        return 1;
    }
    if (!geai::style::is_valid_preset(preset)) {
        print_json_error("Invalid --preset: " + preset +
                         " (valid: tactical_clean, pixel_art, noir, cozy_pastel, retro_crt, cyberpunk, custom)");
        return 1;
    }

    const geai::style::StyleProfile profile = geai::style::make_preset(preset);
    const std::string json_text = geai::style::serialize_style_json(profile);

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }

    if (overwrite) {
        std::ofstream f(dst, std::ios::binary | std::ios::trunc);
        if (!f || !(f << json_text)) {
            print_json_error("Failed to write style file: " + out_path);
            return 1;
        }
    } else {
        std::string io_err;
        if (!write_text_file_exclusive(dst, json_text, io_err)) {
            print_json_error(io_err);
            return 1;
        }
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"style-init\""
              << ",\"preset\":\"" << json_escape(preset) << "\""
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

// ============================================================================
// Command 12: asset-gen (Zero-Dep Procedural Texture & Sprite Sheet Generator)
// ============================================================================

int cmd_asset_gen(int argc, char** argv) {
    std::string out_path;
    std::string kind = "hd_hero";
    std::string vector_json_path;
    std::string style_spec;
    u32 size = 0u;
    u32 seed = 1337u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--kind" && i + 1 < argc) {
            kind = argv[++i];
        } else if (arg == "--vector-json" && i + 1 < argc) {
            vector_json_path = argv[++i];
        } else if (arg == "--size" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], size) || size < 16u || size > 1024u) {
                print_json_error("Invalid --size value (must be 16..1024)");
                return 1;
            }
        } else if (arg == "--seed" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], seed)) {
                print_json_error("Invalid --seed value");
                return 1;
            }
        } else if (arg == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (out_path.empty()) {
            out_path = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (out_path.empty()) {
        print_json_error("Missing required argument: <out.png>");
        return 1;
    }

    geai::style::StyleProfile profile{};
    std::string style_err;
    if (!load_style_arg(style_spec, profile, style_err)) {
        print_json_error(style_err);
        return 1;
    }

    u32 out_w = 0u;
    u32 out_h = 0u;
    std::vector<u8> rgba;

    if (!vector_json_path.empty()) {
        std::string vtext;
        std::string verr;
        if (!read_text_file(vector_json_path, vtext, verr)) {
            print_json_error(verr);
            return 1;
        }
        const u32 target_size = (size > 0u) ? size : 256u;
        if (!geai::art::rasterize_vector_json(vtext, target_size, out_w, out_h, rgba, verr)) {
            print_json_error(verr);
            return 1;
        }
        kind = "vector_json";
    } else if (geai::art::is_valid_hd_kind(kind)) {
        const u32 target_size = (size > 0u) ? size : 256u;
        if (!geai::art::generate_hd_vector_rgba8(kind, target_size, profile, out_w, out_h, rgba)) {
            print_json_error("Failed to generate HD vector asset");
            return 1;
        }
    } else if (geai::assets::is_valid_asset_kind(kind)) {
        const u32 target_size = (size > 0u) ? size : 64u;
        if (!geai::assets::generate_procedural_rgba8(kind, target_size, seed, profile, out_w, out_h, rgba)) {
            print_json_error("Failed to generate procedural asset");
            return 1;
        }
    } else {
        print_json_error("Invalid --kind: " + kind +
                         " (valid: hd_hero, hd_enemy, hd_orb, hd_tile, hd_crate, brick, metal, wood, grass, water, grid, hero_sheet, enemy_sheet)");
        return 1;
    }

    const u8 bg_r = geai::assets::f32_to_u8(profile.bg.r);
    const u8 bg_g = geai::assets::f32_to_u8(profile.bg.g);
    const u8 bg_b = geai::assets::f32_to_u8(profile.bg.b);

    const usize px_count = static_cast<usize>(out_w) * static_cast<usize>(out_h);
    std::vector<u8> rgb24(px_count * 3u);
    for (usize i = 0u; i < px_count; ++i) {
        const u8 a = rgba[i * 4u + 3u];
        if (a == 255u) {
            rgb24[i * 3u + 0u] = rgba[i * 4u + 0u];
            rgb24[i * 3u + 1u] = rgba[i * 4u + 1u];
            rgb24[i * 3u + 2u] = rgba[i * 4u + 2u];
        } else {
            const u32 inv = 255u - static_cast<u32>(a);
            rgb24[i * 3u + 0u] = static_cast<u8>((static_cast<u32>(rgba[i * 4u + 0u]) * a + bg_r * inv) / 255u);
            rgb24[i * 3u + 1u] = static_cast<u8>((static_cast<u32>(rgba[i * 4u + 1u]) * a + bg_g * inv) / 255u);
            rgb24[i * 3u + 2u] = static_cast<u8>((static_cast<u32>(rgba[i * 4u + 2u]) * a + bg_b * inv) / 255u);
        }
    }

    const fs::path dst(out_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }

    if (!geai::observer::write_png(out_path.c_str(), rgb24.data(), out_w, out_h)) {
        print_json_error("Failed to write PNG file: " + out_path);
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"asset-gen\""
              << ",\"kind\":\"" << json_escape(kind) << "\""
              << ",\"preset\":\"" << json_escape(profile.preset) << "\""
              << ",\"width\":" << out_w
              << ",\"height\":" << out_h
              << ",\"seed\":" << seed
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

// ============================================================================
// Command 13: audit-visual (Deterministic Anti-Slop Visual QA Auditor)
// ============================================================================

int cmd_audit_visual(int argc, char** argv) {
    std::string image_path;
    std::string style_spec;
    u32 frames = 1u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], frames) || frames == 0u || frames > kMaxFrames) {
                print_json_error("Invalid --frames value (must be 1..256)");
                return 1;
            }
        } else if (arg == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (image_path.empty()) {
            image_path = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (image_path.empty()) {
        print_json_error("Missing required argument: <image.png>");
        return 1;
    }

    geai::style::StyleProfile profile{};
    std::string style_err;
    if (!load_style_arg(style_spec, profile, style_err)) {
        print_json_error(style_err);
        return 1;
    }

    geai::platform::Picture pic{};
    if (!geai::platform::load_picture(image_path, pic)) {
        print_json_error("Failed to load image: " + image_path);
        return 1;
    }

    const geai::qa::VisualAuditReport rep =
        geai::qa::audit_rgba8_strip(pic.rgba.data(), pic.width, pic.height, frames, profile.qa);

    std::cout << "{\"ok\":" << (rep.pass ? "true" : "false")
              << ",\"command\":\"audit-visual\""
              << ",\"image\":\"" << json_escape(normalize_slashes(image_path)) << "\""
              << ",\"preset\":\"" << json_escape(profile.preset) << "\""
              << ",\"width\":" << rep.width
              << ",\"height\":" << rep.height
              << ",\"frames\":" << rep.frames
              << ",\"unique_color_buckets\":" << rep.unique_color_buckets
              << ",\"dominant_color_ratio\":" << format_double(rep.dominant_color_ratio)
              << ",\"luminance_mean\":" << format_double(rep.luminance_mean)
              << ",\"luminance_stddev\":" << format_double(rep.luminance_stddev)
              << ",\"edge_density\":" << format_double(rep.edge_density)
              << ",\"inter_frame_motion_pct\":" << format_double(rep.inter_frame_motion_pct)
              << ",\"quality_score\":" << rep.quality_score
              << ",\"pass\":" << (rep.pass ? "true" : "false")
              << ",\"slop_flags\":[";
    for (usize i = 0u; i < rep.slop_flags.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.slop_flags[i]) << '"';
    }
    std::cout << "]}\n";
    return rep.pass ? 0 : 1;
}

// ============================================================================
// Command 14: new-game (Non-Slop Multi-Agent Starter Game Generator)
// ============================================================================

int cmd_new_game(int argc, char** argv) {
    std::string game_dir;
    std::string game_name;
    std::string preset = "tactical_clean";
    std::string tmpl_name;
    bool mode_3d = false;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--name" && i + 1 < argc) {
            game_name = argv[++i];
        } else if (arg == "--style" && i + 1 < argc) {
            preset = argv[++i];
        } else if (arg == "--template" && i + 1 < argc) {
            tmpl_name = argv[++i];
        } else if (arg == "--3d") {
            mode_3d = true;
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (game_dir.empty()) {
            game_dir = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (game_dir.empty() || game_name.empty()) {
        print_json_error("Usage: geai_agent new-game <game_dir> --name <game_name> [--template topdown|platformer|fps3d|racing3d] [--style <preset>] [--3d]");
        return 1;
    }
    if (!is_safe_identifier(game_name)) {
        print_json_error("Invalid --name identifier (allowed: [A-Za-z0-9_-], max 64 chars)");
        return 1;
    }
    if (!geai::style::is_valid_preset(preset)) {
        print_json_error("Invalid --style preset: " + preset);
        return 1;
    }
    if (tmpl_name.empty()) {
        tmpl_name = mode_3d ? "fps3d" : "topdown";
    }
    if (!geai::templates::is_valid_template(tmpl_name)) {
        print_json_error("Invalid --template: " + tmpl_name + " (valid: topdown, platformer, fps3d, racing3d)");
        return 1;
    }

    const fs::path root(game_dir);
    std::error_code ec;
    fs::create_directories(root / "manifests", ec);
    fs::create_directories(root / "systems", ec);
    fs::create_directories(root / "assets", ec);
    if (ec) {
        print_json_error("Failed to create game directories: " + ec.message());
        return 1;
    }

    const fs::path style_path = root / "style.json";
    const fs::path state_path = root / (game_name + "_state.hpp");
    const fs::path module_path = root / (game_name + "_module.cpp");
    const fs::path manifest_path = root / "manifests" / "core_loop.manifest.json";
    const fs::path scenario_path = root / "smoke.scenario.json";
    const std::string module_rel = normalize_slashes(module_path.string());

    const geai::templates::GenreTemplate genre = geai::templates::parse_template_name(tmpl_name);
    const geai::templates::GeneratedGameFiles gen =
        geai::templates::generate_game_template(game_name, genre, preset, module_rel);

    std::string io_err;
    if (!write_text_file_exclusive(style_path, gen.style_json, io_err) ||
        !write_text_file_exclusive(state_path, gen.state_hpp, io_err) ||
        !write_text_file_exclusive(module_path, gen.module_cpp, io_err) ||
        !write_text_file_exclusive(manifest_path, gen.manifest_json, io_err) ||
        !write_text_file_exclusive(scenario_path, gen.scenario_json, io_err)) {
        print_json_error(io_err);
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"new-game\""
              << ",\"name\":\"" << json_escape(game_name) << "\""
              << ",\"template\":\"" << json_escape(tmpl_name) << "\""
              << ",\"style_preset\":\"" << json_escape(preset) << "\""
              << ",\"style_file\":\"" << json_escape(normalize_slashes(style_path.string())) << "\""
              << ",\"module\":\"" << json_escape(module_rel) << "\""
              << ",\"manifest\":\"" << json_escape(normalize_slashes(manifest_path.string())) << "\""
              << ",\"scenario\":\"" << json_escape(normalize_slashes(scenario_path.string())) << "\"}\n";
    return 0;
}

// ============================================================================
// Command 21: asset-cook (Auto Background Removal, Crop & Resize Pipeline)
// ============================================================================

int cmd_asset_cook(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: geai_agent asset-cook <in.png> <out.png> [--tolerance N] [--no-remove-bg] [--no-crop] [--width W] [--height H] [--pixel-art]");
        return 1;
    }
    const std::string in_path = argv[2];
    const std::string out_path = argv[3];
    geai::cook::CookOptions opts{};

    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--tolerance" && i + 1 < argc) {
            u32 tol = 28u;
            if (!parse_u32_arg(argv[++i], tol) || tol > 255u) {
                print_json_error("Invalid --tolerance (0..255)");
                return 1;
            }
            opts.bg_tolerance = static_cast<u8>(tol);
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.target_w) || opts.target_w > 4096u) {
                print_json_error("Invalid --width (0..4096)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.target_h) || opts.target_h > 4096u) {
                print_json_error("Invalid --height (0..4096)");
                return 1;
            }
        } else if (arg == "--no-remove-bg") {
            opts.remove_bg = false;
        } else if (arg == "--no-crop") {
            opts.auto_crop = false;
        } else if (arg == "--pixel-art") {
            opts.pixel_art = true;
        } else {
            print_json_error("Unknown argument: " + std::string(arg));
            return 1;
        }
    }

    geai::platform::Picture src{};
    if (!geai::platform::load_picture(in_path, src)) {
        print_json_error("Failed to load input image: " + in_path);
        return 1;
    }

    geai::platform::Picture dst{};
    const geai::cook::CookReport rep = geai::cook::cook_picture(src, opts, dst);
    if (dst.width == 0u || dst.height == 0u) {
        print_json_error("Cooked image is empty");
        return 1;
    }

    const usize px = static_cast<usize>(dst.width) * static_cast<usize>(dst.height);
    std::vector<u8> rgb24(px * 3u, 0u);
    for (usize i = 0u; i < px; ++i) {
        const u32 a = dst.rgba[i * 4u + 3u];
        rgb24[i * 3u + 0u] = static_cast<u8>((static_cast<u32>(dst.rgba[i * 4u + 0u]) * a) / 255u);
        rgb24[i * 3u + 1u] = static_cast<u8>((static_cast<u32>(dst.rgba[i * 4u + 1u]) * a) / 255u);
        rgb24[i * 3u + 2u] = static_cast<u8>((static_cast<u32>(dst.rgba[i * 4u + 2u]) * a) / 255u);
    }

    if (!geai::observer::write_png(out_path.c_str(), rgb24.data(), dst.width, dst.height)) {
        print_json_error("Failed to write cooked PNG: " + out_path);
        return 1;
    }

    std::cout << "{\"ok\":true,\"command\":\"asset-cook\""
              << ",\"src_w\":" << rep.src_w << ",\"src_h\":" << rep.src_h
              << ",\"out_w\":" << rep.out_w << ",\"out_h\":" << rep.out_h
              << ",\"bg_pixels_removed\":" << rep.bg_pixels_removed
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

// ============================================================================
// Command 22: qa-gate (Unified Anti-Slop Master Gatekeeper)
// ============================================================================

int cmd_qa_gate(int argc, char** argv) {
    std::string dll_path;
    std::string manifests_dir;
    std::string scenario_path;
    std::string style_spec = "tactical_clean";
    std::string out_path = "qa_gate_strip.png";
    std::string repo_root = ".";

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--manifests" && i + 1 < argc) {
            manifests_dir = argv[++i];
        } else if (arg == "--scenario" && i + 1 < argc) {
            scenario_path = argv[++i];
        } else if (arg == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else if (dll_path.empty()) {
            dll_path = std::string(arg);
        } else {
            print_json_error("Unknown argument: " + std::string(arg));
            return 1;
        }
    }

    if (dll_path.empty() || manifests_dir.empty() || scenario_path.empty()) {
        print_json_error("Usage: geai_agent qa-gate <dll_path> --manifests <dir> --scenario <file.json> [--style <preset|file>] [--repo-root <dir>] [--out strip.png]");
        return 1;
    }

    std::vector<std::string> gate_failures;

    // Gate 1: Static multi-agent conflict check
    std::vector<geai::conflict::AgentSystemSpec> manifests;
    std::string merr;
    bool conflicts_ok = false;
    if (geai::conflict::load_manifest_directory(manifests_dir, manifests, merr)) {
        auto crep = geai::conflict::analyze_systems(manifests);
        geai::conflict::verify_owned_files_exist(manifests, repo_root, crep);
        conflicts_ok = crep.ok;
        if (!crep.ok) gate_failures.emplace_back("Conflict gate failed");
    } else {
        gate_failures.push_back("Manifest load failed: " + merr);
    }

    // Gate 2: Scenario + Determinism + Headless DX11 4-frame render
    geai::style::StyleProfile style_prof{};
    std::string serr;
    if (!load_style_arg(style_spec, style_prof, serr)) {
        print_json_error(serr);
        return 1;
    }
    std::string scen_text;
    if (!read_text_file(scenario_path, scen_text, serr)) {
        print_json_error(serr);
        return 1;
    }
    geai::sequencer::ScenarioSpec spec{};
    if (!geai::sequencer::parse_scenario_json(scen_text, spec, serr)) {
        print_json_error(serr);
        return 1;
    }

    geai::module::MultiModuleOrchestrator orch;
    if (!orch.load_module(dll_path, kModulePersistentBytes, serr) || !orch.finalize_schedule(serr)) {
        orch.unload_all(nullptr);
        print_json_error(serr);
        return 1;
    }

    FrameCaptureBuffer capture;
    capture.art_style = geai::style::to_c_art_style(style_prof);
    capture.has_art_style = true;
    capture.ambient_intensity = style_prof.ambient;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    if (orch.init_all(ctx) != 0) {
        orch.unload_all(&ctx);
        print_json_error("qa-gate init_all failed");
        return 1;
    }

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 640u;
    gcfg.height = 360u;
    gcfg.headless = true;
    if (!renderer.init(gcfg, serr)) {
        orch.unload_all(&ctx);
        print_json_error(serr);
        return 1;
    }

    geai::gpu::KeyframeStrip strip;
    strip.init(640u, 360u, 4u);
    BuiltinMeshCache mesh_cache;
    std::vector<u8> rgb_tmp;

    std::vector<GeaiInputRecord> inputs(spec.ticks);
    for (u32 t = 0u; t < spec.ticks; ++t) {
        inputs[t].tick = t;
        for (const auto& step : spec.steps) {
            if (t >= step.start_tick && t <= step.end_tick) {
                inputs[t].buttons |= step.buttons;
                inputs[t].mouse_buttons |= step.mouse_buttons;
                inputs[t].mouse_world_x = step.mouse_world_x;
                inputs[t].mouse_world_y = step.mouse_world_y;
            }
        }
    }

    const u64 init_hash = orch.combined_state_hash(ctx);
    u32 max_quads = 0u, max_meshes = 0u, max_lights = 0u;
    const u32 stride = std::max(1u, spec.ticks / 4u);
    for (u32 t = 0u; t < spec.ticks; ++t) {
        ctx.prev_buttons = ctx.buttons;
        ctx.buttons = inputs[t].buttons;
        ctx.mouse_buttons = inputs[t].mouse_buttons;
        ctx.mouse_world_x = inputs[t].mouse_world_x;
        ctx.mouse_world_y = inputs[t].mouse_world_y;
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        capture.clear_frame();
        if (orch.tick_all(ctx) != 0) {
            renderer.shutdown();
            orch.unload_all(&ctx);
            print_json_error("qa-gate tick_all failed");
            return 1;
        }
        max_quads = std::max<u32>(max_quads, static_cast<u32>(capture.quads.size()));
        max_meshes = std::max<u32>(max_meshes, static_cast<u32>(capture.meshes_3d.size()));
        max_lights = std::max<u32>(max_lights, static_cast<u32>(capture.lights.size() + capture.lights_3d.size()));
        if (strip.frame_count() < 4u && (t == 0u || ((t + 1u) % stride == 0u))) {
            render_captured_frame(renderer, capture, mesh_cache, false, static_cast<f32>(t) / 60.0f);
            if (renderer.readback_rgb24(rgb_tmp)) {
                strip.push_frame(rgb_tmp.data());
            }
        }
    }

    const u64 final_hash = orch.combined_state_hash(ctx);
    strip.save_png(out_path);
    renderer.shutdown();
    orch.unload_all(&ctx);

    if (max_quads < spec.assertions.min_quads) gate_failures.emplace_back("min_quads failed");
    if (max_meshes < spec.assertions.min_meshes_3d) gate_failures.emplace_back("min_meshes_3d failed");
    if (max_lights < spec.assertions.min_lights) gate_failures.emplace_back("min_lights failed");
    if (capture.anomalies > spec.assertions.max_anomalies) gate_failures.emplace_back("anomalies exceeded");
    if (spec.assertions.require_state_change && final_hash == init_hash) gate_failures.emplace_back("state unchanged");

    std::string det_err;
    const bool deterministic = run_determinism_check({dll_path}, spec.ticks, inputs, &capture.art_style, final_hash, det_err);
    if (!deterministic) gate_failures.push_back("determinism failed: " + det_err);

    // Gate 3: Anti-slop visual audit on captured 4-frame strip
    geai::platform::Picture strip_pic{};
    u32 visual_score = 0u;
    bool visual_pass = false;
    if (geai::platform::load_picture(out_path, strip_pic)) {
        const auto vrep = geai::qa::audit_rgba8_strip(strip_pic.rgba.data(), strip_pic.width, strip_pic.height, strip.frame_count(), style_prof.qa);
        visual_score = vrep.quality_score;
        visual_pass = vrep.pass;
        if (!vrep.pass) gate_failures.emplace_back("visual anti-slop audit failed");
    } else {
        gate_failures.emplace_back("failed to reload qa_gate strip PNG");
    }

    const bool pass = gate_failures.empty();
    std::cout << "{\"ok\":" << (pass ? "true" : "false")
              << ",\"command\":\"qa-gate\""
              << ",\"pass\":" << (pass ? "true" : "false")
              << ",\"conflicts_ok\":" << (conflicts_ok ? "true" : "false")
              << ",\"deterministic\":" << (deterministic ? "true" : "false")
              << ",\"visual_pass\":" << (visual_pass ? "true" : "false")
              << ",\"visual_score\":" << visual_score
              << ",\"state_hash\":\"" << format_hex_u64(final_hash) << "\""
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\""
              << ",\"failures\":[";
    for (usize i = 0u; i < gate_failures.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(gate_failures[i]) << '"';
    }
    std::cout << "]}\n";
    return pass ? 0 : 1;
}

// ============================================================================
// Command 15: scene-validate / Command 16: scene-patch (Agent Scene Graph)
// ============================================================================

int cmd_scene_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent scene-validate <scene.json>");
        return 1;
    }
    std::string text;
    std::string io_err;
    if (!read_text_file(argv[2], text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::scene::SceneDoc doc{};
    geai::scene::SceneValidationReport rep{};
    const bool ok = geai::scene::parse_scene_json(text, doc, rep);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"scene-validate\""
              << ",\"name\":\"" << json_escape(doc.name) << "\""
              << ",\"entities\":" << rep.entity_count
              << ",\"prefabs\":" << rep.prefab_count
              << ",\"errors\":[";
    for (usize i = 0u; i < rep.errors.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.errors[i]) << '"';
    }
    std::cout << "]}\n";
    return ok ? 0 : 1;
}

int cmd_scene_patch(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: geai_agent scene-patch <scene.json> <patch.json> [--out <out.json>]");
        return 1;
    }
    const std::string scene_path = argv[2];
    const std::string patch_path = argv[3];
    std::string out_path = scene_path;
    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            print_json_error("Unknown argument: " + std::string(arg));
            return 1;
        }
    }

    std::string scene_text, patch_text, io_err;
    if (!read_text_file(scene_path, scene_text, io_err) ||
        !read_text_file(patch_path, patch_text, io_err)) {
        print_json_error(io_err);
        return 1;
    }

    std::string patched_json;
    geai::scene::SceneValidationReport rep{};
    if (!geai::scene::apply_scene_patch_json(scene_text, patch_text, patched_json, rep)) {
        std::cout << "{\"ok\":false,\"command\":\"scene-patch\",\"errors\":[";
        for (usize i = 0u; i < rep.errors.size(); ++i) {
            if (i > 0u) std::cout << ',';
            std::cout << '"' << json_escape(rep.errors[i]) << '"';
        }
        std::cout << "]}\n";
        return 1;
    }

    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
    if (!f || !(f << patched_json)) {
        print_json_error("Failed to write patched scene: " + out_path);
        return 1;
    }

    std::cout << "{\"ok\":true,\"command\":\"scene-patch\",\"out\":\""
              << json_escape(normalize_slashes(out_path))
              << "\",\"entities\":" << rep.entity_count
              << ",\"prefabs\":" << rep.prefab_count << "}\n";
    return 0;
}

// ============================================================================
// Command 17: asset-verify (Central Asset Manifest & Integrity Gate)
// ============================================================================

int cmd_asset_verify(int argc, char** argv) {
    std::string manifest_path;
    std::string repo_root = ".";
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else if (manifest_path.empty()) {
            manifest_path = std::string(arg);
        } else {
            print_json_error("Unexpected argument: " + std::string(arg));
            return 1;
        }
    }
    if (manifest_path.empty()) {
        print_json_error("Usage: geai_agent asset-verify <assets.manifest.json> [--repo-root <dir>]");
        return 1;
    }
    std::string text, io_err;
    if (!read_text_file(manifest_path, text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::assets::AssetVerifyReport rep{};
    const bool ok = geai::assets::verify_asset_manifest_json(text, fs::path(repo_root), rep);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"asset-verify\""
              << ",\"assets_checked\":" << rep.assets_checked
              << ",\"errors\":[";
    for (usize i = 0u; i < rep.errors.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.errors[i]) << '"';
    }
    std::cout << "]}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Command 18: input-validate (Declarative Input Action Map Gate)
// ============================================================================

int cmd_input_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent input-validate <input_map.json>");
        return 1;
    }
    std::string text, io_err;
    if (!read_text_file(argv[2], text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::input::InputMap map{};
    std::string err;
    if (!geai::input::parse_input_map_json(text, map, err)) {
        print_json_error(err);
        return 1;
    }
    std::cout << "{\"ok\":true,\"command\":\"input-validate\",\"name\":\""
              << json_escape(map.name) << "\",\"actions\":" << map.bindings.size() << "}\n";
    return 0;
}

// ============================================================================
// Command 19: level-validate (Auto-Tiler & Shortest-Path Reachability Gate)
// ============================================================================

int cmd_level_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent level-validate <level.json>");
        return 1;
    }
    std::string text, io_err;
    if (!read_text_file(argv[2], text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::level::LevelMap lvl{};
    geai::level::LevelValidationReport rep{};
    const bool ok = geai::level::parse_and_validate_level_json(text, lvl, rep);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"level-validate\""
              << ",\"name\":\"" << json_escape(lvl.name) << "\""
              << ",\"width\":" << rep.width
              << ",\"height\":" << rep.height
              << ",\"spawns\":" << rep.spawn_count
              << ",\"goals\":" << rep.goal_count
              << ",\"goal_reachable\":" << (rep.goal_reachable ? "true" : "false")
              << ",\"shortest_path_steps\":" << rep.shortest_path_steps
              << ",\"errors\":[";
    for (usize i = 0u; i < rep.errors.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.errors[i]) << '"';
    }
    std::cout << "]}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Command 20: test-scenario (Declarative Scripted Playtest & Assertion Runner)
// ============================================================================

int cmd_test_scenario(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: geai_agent test-scenario <dll_path> <scenario.json>");
        return 1;
    }
    const std::string dll_path = argv[2];
    const std::string scen_path = argv[3];

    std::string scen_text, io_err;
    if (!read_text_file(scen_path, scen_text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::sequencer::ScenarioSpec spec{};
    std::string serr;
    if (!geai::sequencer::parse_scenario_json(scen_text, spec, serr)) {
        print_json_error(serr);
        return 1;
    }

    geai::module::MultiModuleOrchestrator orch;
    std::string err;
    if (!orch.load_module(dll_path, kModulePersistentBytes, err) || !orch.finalize_schedule(err)) {
        orch.unload_all(nullptr);
        print_json_error(err);
        return 1;
    }

    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    if (orch.init_all(ctx) != 0) {
        orch.unload_all(&ctx);
        print_json_error("Scenario init_all failed");
        return 1;
    }

    const u64 initial_hash = orch.combined_state_hash(ctx);
    std::vector<GeaiInputRecord> inputs(spec.ticks);
    for (u32 t = 0u; t < spec.ticks; ++t) {
        inputs[t].tick = t;
        for (const auto& step : spec.steps) {
            if (t >= step.start_tick && t <= step.end_tick) {
                inputs[t].buttons |= step.buttons;
                inputs[t].mouse_buttons |= step.mouse_buttons;
                inputs[t].mouse_world_x = step.mouse_world_x;
                inputs[t].mouse_world_y = step.mouse_world_y;
            }
        }
    }

    u32 max_quads = 0u, max_meshes = 0u, max_lights = 0u;
    for (u32 t = 0u; t < spec.ticks; ++t) {
        ctx.prev_buttons = ctx.buttons;
        ctx.buttons = inputs[t].buttons;
        ctx.mouse_buttons = inputs[t].mouse_buttons;
        ctx.mouse_world_x = inputs[t].mouse_world_x;
        ctx.mouse_world_y = inputs[t].mouse_world_y;
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        capture.clear_frame();
        if (orch.tick_all(ctx) != 0) {
            orch.unload_all(&ctx);
            print_json_error("Scenario tick_all failed at tick " + std::to_string(t));
            return 1;
        }
        max_quads = std::max<u32>(max_quads, static_cast<u32>(capture.quads.size()));
        max_meshes = std::max<u32>(max_meshes, static_cast<u32>(capture.meshes_3d.size()));
        max_lights = std::max<u32>(max_lights, static_cast<u32>(capture.lights.size() + capture.lights_3d.size()));
    }

    const u64 final_hash = orch.combined_state_hash(ctx);
    orch.unload_all(&ctx);

    std::vector<std::string> failures;
    if (max_quads < spec.assertions.min_quads)
        failures.push_back("max_quads (" + std::to_string(max_quads) + ") < min_quads (" + std::to_string(spec.assertions.min_quads) + ")");
    if (max_meshes < spec.assertions.min_meshes_3d)
        failures.push_back("max_meshes_3d (" + std::to_string(max_meshes) + ") < min_meshes_3d (" + std::to_string(spec.assertions.min_meshes_3d) + ")");
    if (max_lights < spec.assertions.min_lights)
        failures.push_back("max_lights (" + std::to_string(max_lights) + ") < min_lights (" + std::to_string(spec.assertions.min_lights) + ")");
    if (capture.sfx_events < spec.assertions.min_sfx)
        failures.push_back("sfx_events (" + std::to_string(capture.sfx_events) + ") < min_sfx (" + std::to_string(spec.assertions.min_sfx) + ")");
    if (capture.anomalies > spec.assertions.max_anomalies)
        failures.push_back("anomalies (" + std::to_string(capture.anomalies) + ") > max_anomalies (" + std::to_string(spec.assertions.max_anomalies) + ")");
    if (spec.assertions.require_state_change && final_hash == initial_hash)
        failures.emplace_back("Simulation state did not change from initial_hash");
    if (spec.assertions.require_deterministic) {
        std::string det_err;
        if (!run_determinism_check({dll_path}, spec.ticks, inputs, nullptr, final_hash, det_err)) {
            failures.push_back("Determinism check failed: " + det_err);
        }
    }

    const bool pass = failures.empty();
    std::cout << "{\"ok\":" << (pass ? "true" : "false")
              << ",\"command\":\"test-scenario\""
              << ",\"scenario\":\"" << json_escape(spec.name) << "\""
              << ",\"ticks\":" << spec.ticks
              << ",\"max_quads\":" << max_quads
              << ",\"max_meshes_3d\":" << max_meshes
              << ",\"max_lights\":" << max_lights
              << ",\"sfx_events\":" << capture.sfx_events
              << ",\"anomalies\":" << capture.anomalies
              << ",\"state_hash\":\"" << format_hex_u64(final_hash) << "\""
              << ",\"failures\":[";
    for (usize i = 0u; i < failures.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(failures[i]) << '"';
    }
    std::cout << "]}\n";
    return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage();
        return 0;
    }
    if (cmd == "capabilities") {
        return cmd_capabilities();
    }
    if (cmd == "style-init") {
        return cmd_style_init(argc, argv);
    }
    if (cmd == "asset-gen") {
        return cmd_asset_gen(argc, argv);
    }
    if (cmd == "audit-visual") {
        return cmd_audit_visual(argc, argv);
    }
    if (cmd == "new-game") {
        return cmd_new_game(argc, argv);
    }
    if (cmd == "scene-validate") {
        return cmd_scene_validate(argc, argv);
    }
    if (cmd == "scene-patch") {
        return cmd_scene_patch(argc, argv);
    }
    if (cmd == "asset-verify") {
        return cmd_asset_verify(argc, argv);
    }
    if (cmd == "asset-cook") {
        return cmd_asset_cook(argc, argv);
    }
    if (cmd == "qa-gate") {
        return cmd_qa_gate(argc, argv);
    }
    if (cmd == "package") {
        // Usage: geai_agent package <dll_path> --out <dir> [--assets <dir>] [--name <game_name>]
        if (argc < 4) {
            print_json_error("Usage: geai_agent package <dll_path> --out <dir> [--assets <dir>] [--name <game_name>]");
            return 1;
        }
        const std::filesystem::path dll_path = argv[2];
        std::filesystem::path out_dir;
        std::filesystem::path assets_dir;
        std::string game_name = dll_path.stem().string();
        for (int i = 3; i < argc; ++i) {
            const std::string_view a = argv[i];
            if (a == "--out" && i + 1 < argc) {
                out_dir = argv[++i];
            } else if (a == "--assets" && i + 1 < argc) {
                assets_dir = argv[++i];
            } else if (a == "--name" && i + 1 < argc) {
                game_name = argv[++i];
            }
        }
        if (out_dir.empty() || !std::filesystem::exists(dll_path)) {
            print_json_error("Missing --out <dir> or DLL does not exist.");
            return 1;
        }
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        if (ec) {
            print_json_error("Failed to create output directory: " + ec.message());
            return 1;
        }
        const std::filesystem::path dst_dll = out_dir / dll_path.filename();
        std::filesystem::copy_file(dll_path, dst_dll, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
            print_json_error("Failed to copy DLL: " + ec.message());
            return 1;
        }
        // Copy host runner executable if accessible
        std::filesystem::path exe_path = argv[0];
        if (std::filesystem::exists(exe_path)) {
            std::filesystem::copy_file(exe_path, out_dir / exe_path.filename(),
                                       std::filesystem::copy_options::overwrite_existing, ec);
        }
        // Pack assets into assets.gpak if --assets provided
        size_t packed_entries = 0u;
        if (!assets_dir.empty() && std::filesystem::exists(assets_dir)) {
            geai::pak::PakWriter writer;
            std::string pak_err;
            if (!writer.add_directory(assets_dir.string(), "assets", pak_err) ||
                !writer.write_to_file((out_dir / "assets.gpak").string(), pak_err)) {
                print_json_error("Failed to pack assets.gpak: " + pak_err);
                return 1;
            }
            packed_entries = writer.entry_count();
        }
        // Write one-click play.bat launcher
        {
            std::ofstream bat(out_dir / "play.bat", std::ios::binary);
            bat << "@echo off\r\n"
                << "cd /d \"%~dp0\"\r\n"
                << "geai_agent.exe module-run \"" << dll_path.filename().string() << "\" --window\r\n";
        }
        std::cout << "{\"ok\":true,\"game\":\"" << json_escape(game_name)
                  << "\",\"out_dir\":\"" << json_escape(out_dir.generic_string())
                  << "\",\"dll\":\"" << json_escape(dll_path.filename().string())
                  << "\",\"pak_entries\":" << packed_entries << "}\n";
        return 0;
    }
    if (cmd == "input-validate") {
        return cmd_input_validate(argc, argv);
    }
    if (cmd == "level-validate") {
        return cmd_level_validate(argc, argv);
    }
    if (cmd == "test-scenario") {
        return cmd_test_scenario(argc, argv);
    }
    if (cmd == "verify-conflicts") {
        return cmd_verify_conflicts(argc, argv);
    }
    if (cmd == "module-run") {
        return cmd_module_run(argc, argv);
    }
    if (cmd == "render-3d-demo") {
        return cmd_render_3d_demo(argc, argv);
    }
    if (cmd == "check-shader") {
        return cmd_check_shader(argc, argv);
    }
    if (cmd == "diff-png") {
        return cmd_diff_png(argc, argv);
    }
    if (cmd == "inspect-dll") {
        return cmd_inspect_dll(argc, argv);
    }
    if (cmd == "benchmark") {
        return cmd_benchmark(argc, argv);
    }
    if (cmd == "scaffold") {
        return cmd_scaffold(argc, argv);
    }
    if (cmd == "context-dump") {
        return cmd_context_dump(argc, argv);
    }

    print_json_error("Unknown command: " + std::string(cmd));
    return 1;
}
