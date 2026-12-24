#include "geai/audio.hpp"
#include "geai/audio_output.hpp"
#include "geai/conflict_checker.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/module_api.h"
#include "geai/module_host.hpp"
#include "geai/types.hpp"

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

constexpr usize kModulePersistentBytes = 1024ULL * 1024ULL;  // 1 MiB per DLL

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

std::string format_hex_u64(u64 value) {
    char buf[19];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(value));
    return std::string(buf);
}

std::string format_double(double value) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", value);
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

bool read_text_file(const std::string& path, std::string& out_text, std::string& out_error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        out_error = "Failed to open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (!file.good() && !file.eof()) {
        out_error = "Failed to read file: " + path;
        return false;
    }
    out_text = ss.str();
    return true;
}

bool write_text_file_exclusive(const fs::path& path, const std::string& text, std::string& out_error) {
    std::error_code ec;
    if (fs::exists(path, ec)) {
        out_error = "File already exists (refusing to overwrite): " + path.string();
        return false;
    }
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        out_error = "Failed to create file: " + path.string();
        return false;
    }
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!file.good()) {
        out_error = "Failed to write file: " + path.string();
        return false;
    }
    return true;
}

bool is_safe_identifier(std::string_view name) noexcept {
    if (name.empty()) {
        return false;
    }
    for (unsigned char ch : name) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        if (!ok) {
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
        << "geai_agent - GameEngineForAI v3 CLI-First Agent Processor & Live DX11 Host\n"
        << "\n"
        << "Usage:\n"
        << "  geai_agent verify-conflicts <manifest_dir> [--check-files] [--repo-root <dir>]\n"
        << "  geai_agent module-run <dll_path> [dll_path2 ...] [--ticks N] [--frames K]\n"
        << "                                   [--debug] [--out strip.png] [--width W] [--height H]\n"
        << "                                   [--shader file.hlsl] [--verify-determinism]\n"
        << "                                   [--profile] [--window]\n"
        << "  geai_agent render-3d-demo [--out demo3d.png] [--width W] [--height H] [--obj mesh.obj]\n"
        << "  geai_agent check-shader <hlsl_file> [--entry main] [--profile ps_5_0]\n"
        << "  geai_agent scaffold <game_dir> <system_name> --phase <phase> --owner <agent>\n"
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
// Frame Capture Callbacks (ABI v3)
// ============================================================================

struct FrameCaptureBuffer {
    std::vector<geai::gpu::Quad2D> quads;
    std::vector<geai::gpu::PointLight2D> lights;
    std::vector<geai::gpu::DebugBox2D> debug_boxes;
    std::vector<geai::gpu::TextDraw> texts;
    geai::gpu::Camera2D camera{};
    f32 ambient_intensity = 0.18f;
    u64 sfx_events = 0u;
    u64 anomalies = 0u;
    geai::audio::Mixer* mixer = nullptr;  // Non-null only in --window mode

    void clear_frame() noexcept {
        quads.clear();
        lights.clear();
        debug_boxes.clear();
        texts.clear();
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
    buf->camera.view_width = view_w;
    buf->camera.view_height = view_h;
    buf->ambient_intensity = std::clamp(ambient, 0.0f, 1.0f);
}

void cb_emit_quad(void* user, const GeaiDrawQuad* q) {
    if (!user || !q) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(q->x) || !finite_f32(q->y) || !finite_f32(q->w) || !finite_f32(q->h) ||
        !finite_f32(q->rot) || !finite_f32(q->r) || !finite_f32(q->g) || !finite_f32(q->b) ||
        !finite_f32(q->a) || !finite_f32(q->emissive)) {
        ++buf->anomalies;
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
    if (!finite_f32(b->min_x) || !finite_f32(b->min_y) || !finite_f32(b->max_x) || !finite_f32(b->max_y)) {
        ++buf->anomalies;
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
    if (!finite_f32(text->x) || !finite_f32(text->y) || !finite_f32(text->scale)) {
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

void cb_log_msg(void* /*user*/, const char* msg) {
    if (msg) {
        std::cerr << "[module] " << msg << '\n';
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
}

void draw_captured_texts(geai::gpu::Dx11Renderer& renderer, const std::vector<geai::gpu::TextDraw>& texts) {
    for (const auto& t : texts) {
        renderer.draw_text_screen(t.x, t.y, t.scale, t.r, t.g, t.b, t.a, t.text);
    }
}

// ============================================================================
// Command 1: verify-conflicts
// ============================================================================

int cmd_verify_conflicts(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <manifest_dir>");
        return 1;
    }

    const std::string dir = argv[2];
    bool check_files = false;
    std::string repo_root = ".";

    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--check-files") {
            check_files = true;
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

    std::cout << report.to_json() << '\n';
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
    bool f3_pressed = false;
    bool f12_pressed = false;
    bool esc_pressed = false;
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
                if (wp == VK_F3) {
                    state->f3_pressed = true;
                } else if (wp == VK_F12) {
                    state->f12_pressed = true;
                } else if (wp == VK_ESCAPE) {
                    state->esc_pressed = true;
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

bool run_determinism_check(const std::vector<std::string>& dll_paths,
                           u32 ticks,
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
    GeaiHostContext check_ctx{};
    init_host_context(check_ctx, check_buf);
    if (check_orch.init_all(check_ctx) != 0) {
        out_error = "Determinism replay init_all failed";
        check_orch.unload_all(&check_ctx);
        return false;
    }
    for (u32 t = 0u; t < ticks; ++t) {
        check_ctx.prev_buttons = check_ctx.buttons;
        check_ctx.buttons = 0u;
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
    u32 frames = 4u;
    u32 width = 640u;
    u32 height = 360u;
    bool debug = false;
    bool window_mode = false;
    bool verify_determinism = false;
    bool profile = false;
    std::string out_path = "strip.png";
    std::string shader_path;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u) {
                print_json_error("Invalid --ticks value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], frames) || frames == 0u) {
                print_json_error("Invalid --frames value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width == 0u) {
                print_json_error("Invalid --width value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height == 0u) {
                print_json_error("Invalid --height value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--shader" && i + 1 < argc) {
            shader_path = argv[++i];
        } else if (arg == "--debug") {
            debug = true;
        } else if (arg == "--window") {
            window_mode = true;
        } else if (arg == "--verify-determinism") {
            verify_determinism = true;
        } else if (arg == "--profile") {
            profile = true;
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

    const u32 systems_scheduled = static_cast<u32>(orchestrator.schedule().size());

    // ------------------------------------------------------------------------
    // Interactive Window Mode (--window on Windows)
    // ------------------------------------------------------------------------
    if (window_mode) {
#if defined(_WIN32)
        enable_dpi_awareness();

        const char* kClassName = "GeaiAgentWindowClassV3";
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

        const std::string title = "geai_agent v3 - " + dll_paths.front();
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

        // Open 44.1 kHz WASAPI procedural audio mixer
        const auto sfx_bank = build_agent_sfx_bank();
        geai::audio::Mixer mixer;
        mixer.load(sfx_bank, {});
        geai::platform::AudioOutput audio_out;
        const bool audio_opened = audio_out.open(mixer);
        if (audio_opened) {
            capture.mixer = &mixer;
        }

        LARGE_INTEGER freq{};
        LARGE_INTEGER last_counter{};
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&last_counter);
        constexpr double kDt = 1.0 / 60.0;
        constexpr double kMaxAccumulator = 0.1;
        double accumulator = 0.0;
        double sim_time = 0.0;

        u64 total_ticks = 0u;
        u32 total_reloads = 0u;
        bool running = true;
        int tick_error = 0;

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
            if (win_state.f3_pressed) {
                win_state.f3_pressed = false;
                debug = !debug;
            }
            bool take_screenshot = false;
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
            accumulator = std::min(accumulator + elapsed, kMaxAccumulator);

            bool stepped = false;
            while (accumulator >= kDt) {
                accumulator -= kDt;
                stepped = true;

                if (total_ticks > 0u && (total_ticks % 30u) == 0u) {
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
                }

                const u32 cur_w = win_state.client_w > 0u ? win_state.client_w : width;
                const u32 cur_h = win_state.client_h > 0u ? win_state.client_h : height;
                const f32 nx = (static_cast<f32>(win_state.mouse_x) / static_cast<f32>(cur_w)) - 0.5f;
                const f32 ny = 0.5f - (static_cast<f32>(win_state.mouse_y) / static_cast<f32>(cur_h));

                ctx.prev_buttons = ctx.buttons;
                ctx.buttons = poll_win32_buttons(hwnd);
                ctx.mouse_buttons = (GetForegroundWindow() == hwnd) ? win_state.mouse_buttons : 0u;
                ctx.mouse_x = static_cast<f32>(win_state.mouse_x);
                ctx.mouse_y = static_cast<f32>(win_state.mouse_y);
                ctx.mouse_world_x = capture.camera.center_x + nx * capture.camera.view_width;
                ctx.mouse_world_y = capture.camera.center_y + ny * capture.camera.view_height;
                ctx.tick = total_ticks;
                ctx.dt = static_cast<f32>(kDt);
                capture.clear_frame();

                tick_error = orchestrator.tick_all(ctx);
                if (tick_error != 0) {
                    std::cerr << "[geai_agent] tick_all returned error: " << tick_error << '\n';
                    running = false;
                    break;
                }

                sim_time += kDt;
                ++total_ticks;
            }

            if (stepped && running) {
                geai::gpu::PostProcessConfig pp = renderer.post_process();
                pp.time_sec = static_cast<f32>(sim_time);
                renderer.set_post_process(pp);

                renderer.begin_frame();
                renderer.draw_2d_scene(
                    capture.camera,
                    capture.quads.empty() ? nullptr : capture.quads.data(),
                    static_cast<u32>(capture.quads.size()),
                    capture.lights.empty() ? nullptr : capture.lights.data(),
                    static_cast<u32>(capture.lights.size()),
                    capture.ambient_intensity,
                    (debug && !capture.debug_boxes.empty()) ? capture.debug_boxes.data() : nullptr,
                    debug ? static_cast<u32>(capture.debug_boxes.size()) : 0u);
                draw_captured_texts(renderer, capture.texts);
                renderer.end_frame();

                if (take_screenshot) {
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

        std::cout << "{\"ok\":" << (tick_error == 0 ? "true" : "false")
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
        return tick_error == 0 ? 0 : 1;
#else
        orchestrator.unload_all(&ctx);
        print_json_error("--window mode is only supported on Windows");
        return 1;
#endif
    }

    // ------------------------------------------------------------------------
    // Headless Mode (default)
    // ------------------------------------------------------------------------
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
    std::vector<u8> rgb24;
    std::vector<double> tick_times_us;
    tick_times_us.reserve(ticks);
    usize next_capture = 0u;

    for (u32 t = 0u; t < ticks; ++t) {
        ctx.prev_buttons = ctx.buttons;
        ctx.buttons = 0u;
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        capture.clear_frame();

        const auto t0 = std::chrono::steady_clock::now();
        const int rc = orchestrator.tick_all(ctx);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        tick_times_us.push_back(us);

        if (rc != 0) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Module tick_all returned non-zero status: " + std::to_string(rc));
            return 1;
        }

        if (next_capture < capture_ticks.size() && t == capture_ticks[next_capture]) {
            geai::gpu::PostProcessConfig pp = renderer.post_process();
            pp.time_sec = static_cast<f32>(t) * (1.0f / 60.0f);
            renderer.set_post_process(pp);

            renderer.begin_frame();
            renderer.draw_2d_scene(
                capture.camera,
                capture.quads.empty() ? nullptr : capture.quads.data(),
                static_cast<u32>(capture.quads.size()),
                capture.lights.empty() ? nullptr : capture.lights.data(),
                static_cast<u32>(capture.lights.size()),
                capture.ambient_intensity,
                (debug && !capture.debug_boxes.empty()) ? capture.debug_boxes.data() : nullptr,
                debug ? static_cast<u32>(capture.debug_boxes.size()) : 0u);
            draw_captured_texts(renderer, capture.texts);
            renderer.end_frame();

            if (!renderer.readback_rgb24(rgb24)) {
                renderer.shutdown();
                orchestrator.unload_all(&ctx);
                print_json_error("Failed to read back GPU frame");
                return 1;
            }
            strip.push_frame(rgb24.data());
            ++next_capture;
        }
    }

    if (!strip.save_png(out_path)) {
        renderer.shutdown();
        orchestrator.unload_all(&ctx);
        print_json_error("Failed to save PNG strip to: " + out_path);
        return 1;
    }

    const bool used_warp = renderer.stats().used_warp;
    const u64 state_hash = orchestrator.combined_state_hash(ctx);
    const ProfileStats prof = compute_profile_stats(tick_times_us);

    renderer.shutdown();
    orchestrator.unload_all(&ctx);

    bool deterministic = true;
    std::string det_error;
    if (verify_determinism) {
        deterministic = run_determinism_check(dll_paths, ticks, state_hash, det_error);
    }

    const bool overall_ok = !verify_determinism || deterministic;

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

        const f32 rnx = v.nx * c + v.nz * s;
        const f32 rnz = -v.nx * s + v.nz * c;
        out.nx = rnx;
        out.ny = v.ny;
        out.nz = rnz;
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

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--obj" && i + 1 < argc) {
            obj_path = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width == 0u) {
                print_json_error("Invalid --width value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height == 0u) {
                print_json_error("Invalid --height value (must be >= 1)");
                return 1;
            }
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
        "GEAI v3 DX11 3D + HDR BLOOM");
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
// Command 5: scaffold
// ============================================================================

int cmd_scaffold(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: scaffold <game_dir> <system_name> --phase <phase> --owner <agent>");
        return 1;
    }

    const std::string game_dir = argv[2];
    const std::string system_name = argv[3];
    std::string phase_str = "simulation";
    std::string owner = "agent-" + system_name;

    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--phase" && i + 1 < argc) {
            phase_str = argv[++i];
        } else if (arg == "--owner" && i + 1 < argc) {
            owner = argv[++i];
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    if (!is_safe_identifier(system_name)) {
        print_json_error("Invalid <system_name>: use only alphanumeric, '_', or '-'");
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
    const fs::path cpp_path = systems_dir / (system_name + ".cpp");
    const fs::path manifest_path = manifests_dir / (system_name + ".manifest.json");

    std::error_code ec;
    if (fs::exists(cpp_path, ec)) {
        print_json_error("System file already exists (refusing to overwrite): " + cpp_path.string());
        return 1;
    }
    if (fs::exists(manifest_path, ec)) {
        print_json_error("Manifest file already exists (refusing to overwrite): " + manifest_path.string());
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

    const std::string owned_rel = normalize_slashes(cpp_path.string());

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
        << "#include <cstdint>\n"
        << "\n"
        << "namespace {\n"
        << "\n"
        << "struct SystemState {\n"
        << "    uint64_t ticks = 0u;\n"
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
        << "    return 0;\n"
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
        << "    \"" << system_name << "\",\n"
        << "    \"" << owner << "\",\n"
        << "    " << phase_enum_name << ",\n"
        << "    GEAI_COMP_TRANSFORM,\n"
        << "    GEAI_COMP_NONE,\n"
        << "    nullptr,\n"
        << "    \"" << owned_rel << "\",\n"
        << "    &sys_tick\n"
        << "};\n"
        << "\n"
        << "const GeaiSystemManifest* get_manifest(uint32_t index) {\n"
        << "    return index == 0u ? &kManifest : nullptr;\n"
        << "}\n"
        << "\n"
        << "const GeaiModuleExports kExports = {\n"
        << "    GEAI_MODULE_API_VERSION,\n"
        << "    \"" << system_name << "\",\n"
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
             << "  \"owned_files\": [\"" << json_escape(owned_rel) << "\"]\n"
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

    std::cout << "{\"ok\":true"
              << ",\"command\":\"scaffold\""
              << ",\"system\":\"" << json_escape(system_name) << "\""
              << ",\"phase\":\"" << canonical_phase << "\""
              << ",\"owner\":\"" << json_escape(owner) << "\""
              << ",\"source\":\"" << json_escape(owned_rel) << "\""
              << ",\"manifest\":\"" << json_escape(normalize_slashes(manifest_path.string())) << "\""
              << "}\n";
    return 0;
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
    if (cmd == "scaffold") {
        return cmd_scaffold(argc, argv);
    }

    print_json_error("Unknown command: " + std::string(cmd));
    return 1;
}
