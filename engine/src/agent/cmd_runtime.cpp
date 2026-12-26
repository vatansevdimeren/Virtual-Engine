#include "agent/agent_common.hpp"
#include "agent/context_window.hpp"
#include "agent/host_bridge.hpp"

#include "geai/audio.hpp"
#include "geai/audio_output.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/image.hpp"
#include "geai/memory.hpp"
#include "geai/module_api.h"
#include "geai/module_host.hpp"
#include "geai/style.hpp"
#include "geai/ui.hpp"
#include "geai/window.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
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

namespace geai::agent {

namespace {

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


/// ============================================================================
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
    f32 mouse_wheel = 0.0f;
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

        case WM_MOUSEWHEEL:
            state->mouse_wheel += static_cast<f32>(GET_WHEEL_DELTA_WPARAM(wp)) / static_cast<f32>(WHEEL_DELTA);
            return 0;

        case WM_KILLFOCUS:
            state->mouse_buttons = 0u;
            state->mouse_wheel = 0.0f;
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

}  // namespace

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
    std::string trace_path;
    std::vector<std::string> pak_paths;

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
        } else if (arg == "--trace" && i + 1 < argc) {
            trace_path = argv[++i];
        } else if (arg == "--pak" && i + 1 < argc) {
            pak_paths.emplace_back(argv[++i]);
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

    if (!pak_paths.empty()) {
        for (const auto& pak_path : pak_paths) {
            if (cb_mount_pak(&capture, pak_path.c_str()) != 0) {
                orchestrator.unload_all(&ctx);
                print_json_error("Failed to mount .gpak archive: " + pak_path);
                return 1;
            }
        }
    } else if (!dll_paths.empty()) {
        const fs::path auto_pak = fs::path(dll_paths.front()).parent_path() / "assets.gpak";
        std::error_code pak_ec;
        if (fs::exists(auto_pak, pak_ec) && !pak_ec) {
            (void)cb_mount_pak(&capture, auto_pak.string().c_str());
        }
    }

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
        capture.master_volume.store(master_volume, std::memory_order_relaxed);
        geai::platform::AudioOutput audio_out;
        audio_out.set_post_mix_callback(
            [](void* user, i16* stereo_pcm, usize sample_count) noexcept {
                if (user && stereo_pcm && sample_count > 0u) {
                    mix_wav_clips_into_pcm(*static_cast<FrameCaptureBuffer*>(user),
                                           std::span<i16>(stereo_pcm, sample_count));
                }
            },
            &capture);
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
                const f32 eff_vol = audio_muted ? 0.0f : master_volume;
                mixer.set_volume(eff_vol);
                capture.master_volume.store(eff_vol, std::memory_order_relaxed);
            }
            if (win_state.vol_up_pressed) {
                win_state.vol_up_pressed = false;
                master_volume = std::min(1.0f, master_volume + 0.1f);
                audio_muted = false;
                mixer.set_volume(master_volume);
                capture.master_volume.store(master_volume, std::memory_order_relaxed);
            }
            if (win_state.vol_down_pressed) {
                win_state.vol_down_pressed = false;
                master_volume = std::max(0.0f, master_volume - 0.1f);
                audio_muted = (master_volume <= 0.001f);
                const f32 eff_vol = audio_muted ? 0.0f : master_volume;
                mixer.set_volume(eff_vol);
                capture.master_volume.store(eff_vol, std::memory_order_relaxed);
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
                ctx.mouse_wheel = (GetForegroundWindow() == hwnd && !mouse_over_context)
                                      ? win_state.mouse_wheel
                                      : 0.0f;
                win_state.mouse_wheel = 0.0f;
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
                                  static_cast<unsigned>(capture.quads.size() + capture.billboards_3d.size()),
                                  static_cast<unsigned>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.skinned_meshes_3d.size()),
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
                    cwp.quads = static_cast<u32>(capture.quads.size() + capture.billboards_3d.size());
                    cwp.meshes_3d = static_cast<u32>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.skinned_meshes_3d.size());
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
                        const f32 eff_vol = audio_muted ? 0.0f : master_volume;
                        mixer.set_volume(eff_vol);
                        capture.master_volume.store(eff_vol, std::memory_order_relaxed);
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
            audio_out.set_post_mix_callback(nullptr, nullptr);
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
        capture.master_volume.store(0.85f, std::memory_order_relaxed);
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
            mix_wav_clips_into_pcm(capture, tick_pcm);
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
                cwp.quads = static_cast<u32>(capture.quads.size() + capture.billboards_3d.size());
                cwp.meshes_3d = static_cast<u32>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.skinned_meshes_3d.size());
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

    if (!trace_path.empty()) {
        std::ofstream tf(trace_path, std::ios::binary | std::ios::trunc);
        if (!tf) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Failed to write Chrome trace JSON to: " + trace_path);
            return 1;
        }
        tf << orchestrator.export_chrome_trace_json();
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
              << "\"quads\":" << (capture.quads.size() + capture.billboards_3d.size())
              << ",\"meshes_3d\":" << (capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.skinned_meshes_3d.size())
              << ",\"billboards_3d\":" << capture.billboards_3d.size()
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


}  // namespace geai::agent
