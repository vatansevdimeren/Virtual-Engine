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
    bool moved = false;
    bool focus_lost = false;
    bool focus_gained = false;
    u32 client_w = 0u;
    u32 client_h = 0u;
    i32 mouse_x = 0;
    i32 mouse_y = 0;
    i32 prev_mouse_x = 0;
    i32 prev_mouse_y = 0;
    bool has_prev_mouse = false;
    f32 raw_mouse_dx = 0.0f;
    f32 raw_mouse_dy = 0.0f;
    bool raw_mouse_received = false;
    f32 move_mouse_dx = 0.0f;
    f32 move_mouse_dy = 0.0f;
    u32 mouse_buttons = 0u;
    f32 mouse_wheel = 0.0f;
    uint8_t keys[256]{};
    uint8_t prev_keys[256]{};
    uint32_t text_utf32[16]{};
    uint32_t text_len = 0u;
    bool f1_pressed = false;
    bool f2_pressed = false;
    bool f3_pressed = false;
    bool f12_pressed = false;
    bool esc_pressed = false;
    bool alt_enter_pressed = false;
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

        case WM_MOVE:
            state->moved = true;
            return 0;

        case WM_INPUT: {
            UINT size = 0u;
            if (GetRawInputData(reinterpret_cast<HRAWINPUT>(lp), RID_INPUT, nullptr, &size, sizeof(RAWINPUTHEADER)) == 0u &&
                size > 0u && size <= sizeof(RAWINPUT)) {
                RAWINPUT raw{};
                if (GetRawInputData(reinterpret_cast<HRAWINPUT>(lp), RID_INPUT, &raw, &size, sizeof(RAWINPUTHEADER)) == size) {
                    if (raw.header.dwType == RIM_TYPEMOUSE &&
                        (raw.data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0u) {
                        state->raw_mouse_dx += static_cast<f32>(raw.data.mouse.lLastX);
                        state->raw_mouse_dy += static_cast<f32>(raw.data.mouse.lLastY);
                        state->raw_mouse_received = true;
                    }
                }
            }
            break;
        }

        case WM_MOUSEMOVE: {
            const i32 nx = static_cast<i32>(static_cast<short>(LOWORD(lp)));
            const i32 ny = static_cast<i32>(static_cast<short>(HIWORD(lp)));
            if (state->has_prev_mouse) {
                state->move_mouse_dx += static_cast<f32>(nx - state->prev_mouse_x);
                state->move_mouse_dy += static_cast<f32>(ny - state->prev_mouse_y);
            }
            state->prev_mouse_x = nx;
            state->prev_mouse_y = ny;
            state->has_prev_mouse = true;
            state->mouse_x = nx;
            state->mouse_y = ny;
            return 0;
        }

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

        case WM_MBUTTONDOWN:
            state->mouse_x = static_cast<i32>(static_cast<short>(LOWORD(lp)));
            state->mouse_y = static_cast<i32>(static_cast<short>(HIWORD(lp)));
            state->mouse_buttons |= GEAI_MOUSE_MMB;
            SetCapture(hwnd);
            return 0;

        case WM_MBUTTONUP:
            state->mouse_x = static_cast<i32>(static_cast<short>(LOWORD(lp)));
            state->mouse_y = static_cast<i32>(static_cast<short>(HIWORD(lp)));
            state->mouse_buttons &= ~GEAI_MOUSE_MMB;
            if (state->mouse_buttons == 0u) {
                ReleaseCapture();
            }
            return 0;

        case WM_MOUSEWHEEL:
            state->mouse_wheel += static_cast<f32>(GET_WHEEL_DELTA_WPARAM(wp)) / static_cast<f32>(WHEEL_DELTA);
            return 0;

        case WM_CHAR:
            if (wp > 0u && state->text_len < 16u) {
                state->text_utf32[state->text_len++] = static_cast<uint32_t>(wp);
            }
            return 0;

        case WM_KILLFOCUS:
            state->mouse_buttons = 0u;
            state->mouse_wheel = 0.0f;
            std::memset(state->keys, 0, sizeof(state->keys));
            state->raw_mouse_dx = 0.0f;
            state->raw_mouse_dy = 0.0f;
            state->raw_mouse_received = false;
            state->move_mouse_dx = 0.0f;
            state->move_mouse_dy = 0.0f;
            state->has_prev_mouse = false;
            state->text_len = 0u;
            state->focus_lost = true;
            return 0;

        case WM_SETFOCUS:
            state->focus_gained = true;
            return 0;

        case WM_KEYDOWN:
        case WM_SYSKEYDOWN: {
            const u32 vk = static_cast<u32>(wp & 0xFFu);
            state->keys[vk] = 1u;
            const bool is_repeat = (lp & (1LL << 30)) != 0;
            if (msg == WM_SYSKEYDOWN) {
                if (wp == VK_RETURN && !is_repeat && (lp & (1LL << 29)) != 0) {
                    state->alt_enter_pressed = true;
                    return 0;
                }
                break;  // Allow DefWindowProcA to handle Alt+F4 and system menus
            }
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

        case WM_KEYUP:
        case WM_SYSKEYUP: {
            const u32 vk = static_cast<u32>(wp & 0xFFu);
            state->keys[vk] = 0u;
            if (msg == WM_SYSKEYUP) {
                break;
            }
            return 0;
        }

        default:
            break;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

struct FullGamepadState {
    f32 left_x = 0.0f;
    f32 left_y = 0.0f;
    f32 right_x = 0.0f;
    f32 right_y = 0.0f;
    f32 left_trigger = 0.0f;
    f32 right_trigger = 0.0f;
    u32 buttons = 0u;
    bool connected = false;
};

class FullXInputPoller {
public:
    FullXInputPoller() noexcept = default;
    ~FullXInputPoller() {
        if (lib_) {
            FreeLibrary(lib_);
            lib_ = nullptr;
        }
    }
    FullXInputPoller(const FullXInputPoller&) = delete;
    FullXInputPoller& operator=(const FullXInputPoller&) = delete;

    bool poll(u64 now_ms, FullGamepadState& out) noexcept {
        out = FullGamepadState{};
        if (!loaded_) {
            load();
        }
        if (!get_state_) {
            return false;
        }
        if (slot_ < 4u) {
            if (read_slot(slot_, out)) {
                return true;
            }
            slot_ = 4u;
            next_search_ms_ = now_ms + 250u;
            return false;
        }
        if (now_ms < next_search_ms_) {
            return false;
        }
        next_search_ms_ = now_ms + 250u;
        const u32 try_slot = next_slot_;
        next_slot_ = (next_slot_ + 1u) & 3u;
        if (read_slot(try_slot, out)) {
            slot_ = try_slot;
            return true;
        }
        return false;
    }

private:
    struct RawXInputGamepad {
        WORD wButtons;
        BYTE bLeftTrigger;
        BYTE bRightTrigger;
        SHORT sThumbLX;
        SHORT sThumbLY;
        SHORT sThumbRX;
        SHORT sThumbRY;
    };
    struct RawXInputState {
        DWORD dwPacketNumber;
        RawXInputGamepad Gamepad;
    };
    using GetStateFn = DWORD(WINAPI*)(DWORD, RawXInputState*);

    void load() noexcept {
        loaded_ = true;
        static constexpr const char* kDlls[] = {"xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"};
        for (const char* name : kDlls) {
            lib_ = LoadLibraryA(name);
            if (lib_) {
                get_state_ = reinterpret_cast<GetStateFn>(
                    reinterpret_cast<void*>(GetProcAddress(lib_, "XInputGetState")));
                if (get_state_) {
                    return;
                }
                FreeLibrary(lib_);
                lib_ = nullptr;
            }
        }
    }

    static f32 norm_stick(SHORT v, f32 deadzone) noexcept {
        const f32 fv = static_cast<f32>(v);
        const f32 mag = std::fabs(fv);
        if (mag <= deadzone) {
            return 0.0f;
        }
        const f32 norm = (mag - deadzone) / (32767.0f - deadzone);
        return std::clamp(fv < 0.0f ? -norm : norm, -1.0f, 1.0f);
    }

    static f32 norm_trigger(BYTE v) noexcept {
        constexpr f32 kThresh = 30.0f;
        const f32 fv = static_cast<f32>(v);
        if (fv <= kThresh) {
            return 0.0f;
        }
        return std::clamp((fv - kThresh) / (255.0f - kThresh), 0.0f, 1.0f);
    }

    bool read_slot(u32 slot, FullGamepadState& out) const noexcept {
        RawXInputState st{};
        if (!get_state_ || get_state_(slot, &st) != 0u) {
            return false;
        }
        out.left_x = norm_stick(st.Gamepad.sThumbLX, 7849.0f);
        out.left_y = norm_stick(st.Gamepad.sThumbLY, 7849.0f);
        out.right_x = norm_stick(st.Gamepad.sThumbRX, 8689.0f);
        out.right_y = norm_stick(st.Gamepad.sThumbRY, 8689.0f);
        out.left_trigger = norm_trigger(st.Gamepad.bLeftTrigger);
        out.right_trigger = norm_trigger(st.Gamepad.bRightTrigger);
        out.buttons = static_cast<u32>(st.Gamepad.wButtons);
        out.connected = true;
        return true;
    }

    HMODULE lib_ = nullptr;
    GetStateFn get_state_ = nullptr;
    bool loaded_ = false;
    u32 slot_ = 4u;
    u32 next_slot_ = 0u;
    u64 next_search_ms_ = 0u;
};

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
    if ((GetAsyncKeyState('P') & 0x8000) || (GetAsyncKeyState(VK_ESCAPE) & 0x8000)) {
        buttons |= GEAI_BTN_PAUSE;
    }
    return buttons;
}

u32 map_full_gamepad_buttons(const FullGamepadState& gp) noexcept {
    constexpr f32 kStickThresh = 0.30f;
    u32 buttons = 0u;
    if ((gp.buttons & geai::platform::PAD_LEFT) || gp.left_x < -kStickThresh) {
        buttons |= GEAI_BTN_LEFT;
    }
    if ((gp.buttons & geai::platform::PAD_RIGHT) || gp.left_x > kStickThresh) {
        buttons |= GEAI_BTN_RIGHT;
    }
    if ((gp.buttons & geai::platform::PAD_UP) || gp.left_y > kStickThresh) {
        buttons |= GEAI_BTN_UP;
    }
    if ((gp.buttons & geai::platform::PAD_DOWN) || gp.left_y < -kStickThresh) {
        buttons |= GEAI_BTN_DOWN;
    }
    if ((gp.buttons & (geai::platform::PAD_A | geai::platform::PAD_X)) || gp.right_trigger > 0.25f) {
        buttons |= GEAI_BTN_ACTION;
    }
    if (gp.buttons & (geai::platform::PAD_B | geai::platform::PAD_Y)) {
        buttons |= GEAI_BTN_DASH;
    }
    if (gp.buttons & geai::platform::PAD_START) {
        buttons |= GEAI_BTN_PAUSE;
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

std::vector<std::string> build_context_entity_lines(const FrameCaptureBuffer& capture) {
    std::vector<std::string> lines;
    const usize count = std::min<usize>(capture.entities_meta.size(), 6u);
    lines.reserve(count);
    for (usize i = 0u; i < count; ++i) {
        const auto& m = capture.entities_meta[i];
        char buf[128]{};
        if (!m.name.empty() && !m.tag.empty()) {
            std::snprintf(buf, sizeof(buf), "[%u] %s (%s) %.1f,%.1f,%.1f",
                          static_cast<unsigned int>(m.entity_id),
                          m.name.c_str(), m.tag.c_str(),
                          m.x, m.y, m.z);
        } else if (!m.name.empty()) {
            std::snprintf(buf, sizeof(buf), "[%u] %s %.1f,%.1f,%.1f",
                          static_cast<unsigned int>(m.entity_id),
                          m.name.c_str(),
                          m.x, m.y, m.z);
        } else if (!m.tag.empty()) {
            std::snprintf(buf, sizeof(buf), "[%u] (%s) %.1f,%.1f,%.1f",
                          static_cast<unsigned int>(m.entity_id),
                          m.tag.c_str(),
                          m.x, m.y, m.z);
        } else {
            std::snprintf(buf, sizeof(buf), "[%u] %.1f,%.1f,%.1f",
                          static_cast<unsigned int>(m.entity_id),
                          m.x, m.y, m.z);
        }
        lines.emplace_back(buf);
    }
    return lines;
}

void apply_style_profile_to_capture(const geai::style::StyleProfile& style_prof, FrameCaptureBuffer& capture) noexcept {
    capture.art_style = geai::style::to_c_art_style(style_prof);
    capture.has_art_style = true;
    capture.ambient_intensity = style_prof.ambient;
    capture.clear_r = style_prof.bg.r;
    capture.clear_g = style_prof.bg.g;
    capture.clear_b = style_prof.bg.b;
    capture.has_post_process_override = true;
    capture.post_process_override.enable_bloom = style_prof.enable_bloom;
    capture.post_process_override.bloom_threshold = style_prof.bloom_threshold;
    capture.post_process_override.bloom_intensity = style_prof.bloom_intensity;
    capture.post_process_override.exposure = style_prof.exposure;
    capture.post_process_override.vignette = style_prof.vignette;
    capture.has_fog_3d_override = style_prof.fog_enabled;
    capture.fog_3d_override.enabled = style_prof.fog_enabled;
    capture.fog_3d_override.start = style_prof.fog_start;
    capture.fog_3d_override.end = style_prof.fog_end;
    capture.fog_3d_override.r = style_prof.bg.r;
    capture.fog_3d_override.g = style_prof.bg.g;
    capture.fog_3d_override.b = style_prof.bg.b;
}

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
    bool som_overlay = false;
    bool multi_cam = false;
    geai::gpu::DebugViewMode debug_view_mode = geai::gpu::DebugViewMode::Lit;
    bool verify_determinism = false;
    bool verify_snapshot = false;
    bool fuzz_mode = false;
    u64 fuzz_seed = 0x1337C0DEULL;
    bool profile = false;
    std::string out_path = "strip.png";
    std::string som_json_path;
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
        } else if (arg == "--som-json" && i + 1 < argc) {
            som_json_path = argv[++i];
            som_overlay = true;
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
        } else if (arg == "--som") {
            som_overlay = true;
        } else if (arg == "--multi-cam") {
            multi_cam = true;
        } else if (arg == "--debug-view" && i + 1 < argc) {
            const std::string_view dv = argv[++i];
            if (dv == "lit") {
                debug_view_mode = geai::gpu::DebugViewMode::Lit;
            } else if (dv == "depth") {
                debug_view_mode = geai::gpu::DebugViewMode::Depth;
            } else if (dv == "normal") {
                debug_view_mode = geai::gpu::DebugViewMode::WorldNormal;
            } else if (dv == "wireframe") {
                debug_view_mode = geai::gpu::DebugViewMode::Wireframe;
            } else {
                print_json_error("Invalid --debug-view value (valid: lit, depth, normal, wireframe)");
                return 1;
            }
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
    std::string style_file_path;
    fs::file_time_type style_mtime{};
    if (!style_spec.empty()) {
        std::string style_err;
        if (!load_style_arg(style_spec, loaded_style, style_err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(style_err);
            return 1;
        }
        apply_style_profile_to_capture(loaded_style, capture);
        std::error_code ec;
        if (fs::exists(style_spec, ec) && !ec && fs::is_regular_file(style_spec, ec) && !ec) {
            style_file_path = style_spec;
            style_mtime = fs::last_write_time(style_file_path, ec);
        }
    }

    std::string input_map_path;
    fs::file_time_type input_map_mtime{};
    {
        std::error_code ec;
        const fs::path cwd_map = fs::path("input_map.json");
        if (fs::exists(cwd_map, ec) && !ec && fs::is_regular_file(cwd_map, ec) && !ec) {
            input_map_path = cwd_map.string();
            input_map_mtime = fs::last_write_time(cwd_map, ec);
        } else if (!dll_paths.empty()) {
            const fs::path dll_map = fs::path(dll_paths.front()).parent_path() / "input_map.json";
            ec.clear();
            if (fs::exists(dll_map, ec) && !ec && fs::is_regular_file(dll_map, ec) && !ec) {
                input_map_path = dll_map.string();
                input_map_mtime = fs::last_write_time(dll_map, ec);
            }
        }
    }

    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    capture.window_info.framebuffer_w = width;
    capture.window_info.framebuffer_h = height;
    capture.window_info.is_fullscreen = 0u;
    capture.window_info.cursor_locked = 0u;
    capture.window_info.vsync = window_mode ? 1u : 0u;
    capture.window_info.render_alpha = 1.0f;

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

        // Register HID generic mouse for WM_INPUT raw mouse delta (falls back to WM_MOUSEMOVE if unavailable).
        {
            RAWINPUTDEVICE rid{};
            rid.usUsagePage = 0x01;  // HID_USAGE_PAGE_GENERIC
            rid.usUsage = 0x02;      // HID_USAGE_GENERIC_MOUSE
            rid.dwFlags = 0u;
            rid.hwndTarget = hwnd;
            (void)RegisterRawInputDevices(&rid, 1u, sizeof(rid));
        }

        bool is_fullscreen = false;
        DWORD saved_window_style = static_cast<DWORD>(GetWindowLongA(hwnd, GWL_STYLE));
        RECT saved_window_rect{};
        GetWindowRect(hwnd, &saved_window_rect);
        bool cursor_locked = false;
        bool cursor_hidden = false;

        auto apply_cursor_lock = [&](bool lock) {
            cursor_locked = lock;
            if (lock && GetForegroundWindow() == hwnd) {
                RECT cr{};
                if (GetClientRect(hwnd, &cr)) {
                    POINT tl{cr.left, cr.top};
                    POINT br{cr.right, cr.bottom};
                    ClientToScreen(hwnd, &tl);
                    ClientToScreen(hwnd, &br);
                    RECT clip{tl.x, tl.y, br.x, br.y};
                    ClipCursor(&clip);
                }
                if (!cursor_hidden) {
                    ShowCursor(FALSE);
                    cursor_hidden = true;
                }
            } else {
                ClipCursor(nullptr);
                if (cursor_hidden) {
                    ShowCursor(TRUE);
                    cursor_hidden = false;
                }
            }
        };

        auto apply_fullscreen = [&](bool want_fs) {
            if (want_fs == is_fullscreen) {
                return;
            }
            if (want_fs) {
                saved_window_style = static_cast<DWORD>(GetWindowLongA(hwnd, GWL_STYLE));
                GetWindowRect(hwnd, &saved_window_rect);
                HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
                MONITORINFO mi{};
                mi.cbSize = sizeof(mi);
                if (GetMonitorInfoA(mon, &mi)) {
                    const DWORD fs_style =
                        (saved_window_style & ~static_cast<DWORD>(WS_OVERLAPPEDWINDOW)) | WS_POPUP | WS_VISIBLE;
                    SetWindowLongA(hwnd, GWL_STYLE, static_cast<LONG>(fs_style));
                    SetWindowPos(hwnd,
                                 HWND_TOP,
                                 mi.rcMonitor.left,
                                 mi.rcMonitor.top,
                                 mi.rcMonitor.right - mi.rcMonitor.left,
                                 mi.rcMonitor.bottom - mi.rcMonitor.top,
                                 SWP_FRAMECHANGED | SWP_NOOWNERZORDER);
                    is_fullscreen = true;
                }
            } else {
                SetWindowLongA(hwnd, GWL_STYLE, static_cast<LONG>(saved_window_style));
                SetWindowPos(hwnd,
                             HWND_NOTOPMOST,
                             saved_window_rect.left,
                             saved_window_rect.top,
                             saved_window_rect.right - saved_window_rect.left,
                             saved_window_rect.bottom - saved_window_rect.top,
                             SWP_FRAMECHANGED | SWP_NOOWNERZORDER);
                is_fullscreen = false;
            }
            if (cursor_locked) {
                apply_cursor_lock(true);
            }
        };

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
        renderer.set_debug_view_mode(debug_view_mode);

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

        FullXInputPoller gamepad;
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

            if (!style_file_path.empty()) {
                std::error_code ec;
                const auto cur_mtime = fs::last_write_time(style_file_path, ec);
                if (!ec && cur_mtime > style_mtime) {
                    geai::style::StyleProfile reloaded_style{};
                    std::string s_err;
                    if (load_style_arg(style_file_path, reloaded_style, s_err)) {
                        style_mtime = cur_mtime;
                        loaded_style = std::move(reloaded_style);
                        apply_style_profile_to_capture(loaded_style, capture);
                        std::cerr << "[geai_agent] Hot-reloaded style: " << style_file_path << '\n';
                    } else {
                        std::cerr << "[geai_agent] Style reload failed: " << s_err << '\n';
                    }
                }
            }

            if (!input_map_path.empty()) {
                std::error_code ec;
                const auto cur_mtime = fs::last_write_time(input_map_path, ec);
                if (!ec && cur_mtime > input_map_mtime) {
                    if (cb_load_input_map(&capture, input_map_path.c_str()) == 0) {
                        input_map_mtime = cur_mtime;
                        std::cerr << "[geai_agent] Hot-reloaded input_map: " << input_map_path << '\n';
                    } else {
                        std::cerr << "[geai_agent] Input map reload failed: " << input_map_path << '\n';
                    }
                }
            }
        };

        auto apply_host_window_requests = [&]() {
            if (capture.want_fullscreen_change) {
                capture.want_fullscreen_change = false;
                apply_fullscreen(capture.req_fullscreen);
            }
            if (capture.want_cursor_lock_change) {
                capture.want_cursor_lock_change = false;
                apply_cursor_lock(capture.req_cursor_locked);
            }
            if (capture.want_title_change) {
                capture.want_title_change = false;
                SetWindowTextA(hwnd, capture.req_window_title.c_str());
            }
            if (capture.req_quit) {
                running = false;
            }
        };

        // Apply any window control requests emitted during module init_all.
        apply_host_window_requests();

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
                // Pause-safe ESC: unlock cursor first; never terminate the window.
                if (cursor_locked) {
                    apply_cursor_lock(false);
                }
            }
            if (win_state.alt_enter_pressed) {
                win_state.alt_enter_pressed = false;
                apply_fullscreen(!is_fullscreen);
            }
            if (win_state.focus_lost) {
                win_state.focus_lost = false;
                if (cursor_locked) {
                    ClipCursor(nullptr);
                    if (cursor_hidden) {
                        ShowCursor(TRUE);
                        cursor_hidden = false;
                    }
                }
            }
            if (win_state.focus_gained) {
                win_state.focus_gained = false;
                if (cursor_locked) {
                    apply_cursor_lock(true);
                }
            }
            if (win_state.moved) {
                win_state.moved = false;
                if (cursor_locked) {
                    apply_cursor_lock(true);
                }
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
                    if (cursor_locked) {
                        apply_cursor_lock(true);
                    }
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

                const bool is_fg = (GetForegroundWindow() == hwnd);
                u32 buttons = poll_win32_buttons(hwnd);
                FullGamepadState gp{};
                if (is_fg) {
                    const u64 now_ms = static_cast<u64>(GetTickCount64());
                    if (gamepad.poll(now_ms, gp)) {
                        buttons |= map_full_gamepad_buttons(gp);
                    }
                }

                // Populate ABI v4.5 full input state
                GeaiInputState& inp = capture.input_state;
                for (u32 k = 0u; k < 256u; ++k) {
                    const uint8_t cur_k = is_fg ? win_state.keys[k] : 0u;
                    inp.keys[k] = cur_k;
                    inp.keys_pressed[k] = (cur_k != 0u && win_state.prev_keys[k] == 0u) ? 1u : 0u;
                    win_state.prev_keys[k] = cur_k;
                }
                const f32 dx = win_state.raw_mouse_received ? win_state.raw_mouse_dx : win_state.move_mouse_dx;
                const f32 dy = win_state.raw_mouse_received ? win_state.raw_mouse_dy : win_state.move_mouse_dy;
                inp.mouse_dx = (is_fg && !mouse_over_context) ? dx : 0.0f;
                inp.mouse_dy = (is_fg && !mouse_over_context) ? dy : 0.0f;
                win_state.raw_mouse_dx = 0.0f;
                win_state.raw_mouse_dy = 0.0f;
                win_state.raw_mouse_received = false;
                win_state.move_mouse_dx = 0.0f;
                win_state.move_mouse_dy = 0.0f;

                inp.gamepad_lx = gp.left_x;
                inp.gamepad_ly = gp.left_y;
                inp.gamepad_rx = gp.right_x;
                inp.gamepad_ry = gp.right_y;
                inp.gamepad_lt = gp.left_trigger;
                inp.gamepad_rt = gp.right_trigger;
                inp.gamepad_buttons = gp.buttons;

                const u32 tlen = is_fg ? std::min<u32>(win_state.text_len, 16u) : 0u;
                inp.text_len = tlen;
                for (u32 ti = 0u; ti < tlen; ++ti) {
                    inp.text_utf32[ti] = win_state.text_utf32[ti];
                }
                win_state.text_len = 0u;

                // Populate ABI v4.5 window info
                capture.window_info.framebuffer_w = cur_w;
                capture.window_info.framebuffer_h = cur_h;
                capture.window_info.is_fullscreen = is_fullscreen ? 1u : 0u;
                capture.window_info.cursor_locked = cursor_locked ? 1u : 0u;
                capture.window_info.vsync = capture.req_vsync ? 1u : 0u;
                capture.window_info.render_alpha = static_cast<f32>(std::clamp(accumulator / kDt, 0.0, 1.0));

                ctx.prev_buttons = ctx.buttons;
                ctx.buttons = buttons;
                ctx.mouse_buttons = (is_fg && !mouse_over_context)
                                        ? win_state.mouse_buttons
                                        : 0u;
                ctx.mouse_wheel = (is_fg && !mouse_over_context)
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
                capture.ui_prev_mouse_buttons = capture.ui_mouse_buttons;
                capture.ui_mouse_x = ctx.mouse_x * 640.0f / static_cast<f32>(cur_w);
                capture.ui_mouse_y = ctx.mouse_y * 360.0f / static_cast<f32>(cur_h);
                capture.ui_mouse_buttons = ctx.mouse_buttons;
                capture.ui_buttons_mask = ctx.buttons;
                if ((capture.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
                    capture.ui_active_slider_id = 0u;
                }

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

                apply_host_window_requests();

                if (tick_error != 0) {
                    std::cerr << "[geai_agent] tick_all returned error: " << tick_error << '\n';
                    running = false;
                    break;
                }
                if (!running) {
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
                    !bloom_user_override,
                    som_overlay,
                    nullptr);

                if (!bloom_user_override) {
                    bloom_enabled = renderer.post_process().enable_bloom;
                }

                if (show_stats) {
                    renderer.draw_ui_rect_screen(8.0f, 8.0f, 420.0f, 62.0f, 0.04f, 0.06f, 0.11f, 0.82f);
                    char line1[128];
                    std::snprintf(line1, sizeof(line1),
                                  "FPS: %.1f | TICK: %.2fms | GPU: %.2fms",
                                  fps_smooth, last_tick_ms, static_cast<double>(renderer.last_gpu_frame_ms()));
                    char line2[128];
                    std::snprintf(line2, sizeof(line2),
                                  "QUADS:%u MESH3D:%u LIGHTS:%u RELOADS:%u",
                                  static_cast<unsigned>(capture.quads.size() + capture.billboards_3d.size()),
                                  static_cast<unsigned>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size()),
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
                    cwp.meshes_3d = static_cast<u32>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size());
                    cwp.lights = static_cast<u32>(capture.lights.size() + capture.lights_3d.size());
                    cwp.events = static_cast<u32>(orchestrator.events().size());
                    cwp.anomalies = capture.anomalies;
                    cwp.reloads = total_reloads;
                    cwp.entity_count = static_cast<u32>(capture.entities_meta.size());
                    cwp.entity_lines = build_context_entity_lines(capture);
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

                if (!renderer.present(capture.req_vsync)) {
                    std::cerr << "[geai_agent] Swap chain present() failed\n";
                    running = false;
                }
            } else {
                Sleep(1);
            }
        }

        // Always release cursor clip & visibility before tearing down the window.
        apply_cursor_lock(false);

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
    renderer.set_debug_view_mode(debug_view_mode);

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

    const u32 capture_count = multi_cam ? 3u : (frames < ticks ? frames : ticks);
    std::vector<u32> capture_ticks;
    capture_ticks.reserve(capture_count);
    if (multi_cam) {
        capture_ticks.push_back(ticks - 1u);
    } else if (capture_count == 1u || ticks == 1u) {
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
    std::vector<SomMark> last_som_marks;
    std::vector<double> tick_times_us;
    tick_times_us.reserve(ticks);
    std::vector<GeaiInputRecord> recorded_inputs;
    if (!record_inputs_path.empty()) {
        recorded_inputs.reserve(ticks);
    }

    const u32 snap_tick = ticks / 2u;
    geai::module::MultiModuleSnapshot mid_snapshot;
    u32 snap_prev_buttons = 0u;
    u32 snap_ui_mouse_buttons = 0u;
    u32 snap_ui_prev_mouse_buttons = 0u;
    u32 snap_ui_active_slider_id = 0u;
    bool mid_snapshot_saved = false;
    usize next_capture = 0u;

    for (u32 t = 0u; t < ticks; ++t) {
        if (verify_snapshot && t == snap_tick) {
            mid_snapshot_saved = orchestrator.save_all_snapshots(mid_snapshot);
            snap_prev_buttons = ctx.buttons;
            snap_ui_mouse_buttons = capture.ui_mouse_buttons;
            snap_ui_prev_mouse_buttons = capture.ui_prev_mouse_buttons;
            snap_ui_active_slider_id = capture.ui_active_slider_id;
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
        capture.ui_prev_mouse_buttons = capture.ui_mouse_buttons;
        capture.ui_mouse_x = ctx.mouse_x * 640.0f / static_cast<f32>(width);
        capture.ui_mouse_y = ctx.mouse_y * 360.0f / static_cast<f32>(height);
        capture.ui_mouse_buttons = ctx.mouse_buttons;
        capture.ui_buttons_mask = ctx.buttons;
        if ((capture.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
            capture.ui_active_slider_id = 0u;
        }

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
            auto capture_panel = [&](bool collect_som) -> bool {
                render_captured_frame(
                    renderer,
                    capture,
                    mesh_cache,
                    debug,
                    static_cast<f32>(t) * (1.0f / 60.0f),
                    !context_window,
                    true,
                    som_overlay,
                    collect_som ? &last_som_marks : nullptr);

                if (context_window) {
                    geai::ui::UiContext headless_ui;
                    ContextWindowParams cwp{};
                    cwp.tick = static_cast<u64>(t + 1u);
                    cwp.state_hash = orchestrator.combined_state_hash(ctx);
                    cwp.fps = 60.0;
                    cwp.cpu_ms = us * 0.001;
                    cwp.gpu_ms = static_cast<double>(renderer.stats().gpu_frame_ms);
                    cwp.quads = static_cast<u32>(capture.quads.size() + capture.billboards_3d.size());
                    cwp.meshes_3d = static_cast<u32>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size());
                    cwp.lights = static_cast<u32>(capture.lights.size() + capture.lights_3d.size());
                    cwp.events = static_cast<u32>(orchestrator.events().size());
                    cwp.anomalies = capture.anomalies;
                    cwp.reloads = 0u;
                    cwp.entity_count = static_cast<u32>(capture.entities_meta.size());
                    cwp.entity_lines = build_context_entity_lines(capture);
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
                    return false;
                }
                strip.push_frame(rgb24.data());
                return true;
            };

            if (multi_cam) {
                const geai::gpu::Camera3D orig_cam = capture.camera_3d;
                const bool orig_has_3d = capture.has_camera_3d;
                const geai::gpu::Camera3D base_cam = orig_has_3d ? orig_cam : geai::gpu::Camera3D{};

                geai::gpu::Camera3D overhead_cam = base_cam;
                overhead_cam.pos = {base_cam.target.x, base_cam.target.y + 28.0f, base_cam.target.z - 0.5f};
                overhead_cam.up = {0.0f, 1.0f, 0.0f};

                geai::gpu::Camera3D iso_cam = base_cam;
                iso_cam.pos = {base_cam.target.x + 16.0f, base_cam.target.y + 16.0f, base_cam.target.z - 16.0f};
                iso_cam.up = {0.0f, 1.0f, 0.0f};

                const geai::gpu::Camera3D cams[3] = {base_cam, overhead_cam, iso_cam};
                const bool has_any_3d_scene =
                    orig_has_3d || !capture.meshes_3d.empty() || !capture.meshes_3d_pbr.empty() ||
                    !capture.meshes_3d_pbr_v2.empty() || !capture.skinned_meshes_3d.empty() ||
                    !capture.billboards_3d.empty() || !capture.decals_3d.empty() ||
                    !capture.waters_3d.empty() || !capture.debug_boxes_3d.empty() ||
                    !capture.lines_3d.empty() || !capture.spheres_wire_3d.empty();

                for (u32 cam_idx = 0u; cam_idx < 3u; ++cam_idx) {
                    if (has_any_3d_scene) {
                        capture.camera_3d = cams[cam_idx];
                        capture.has_camera_3d = true;
                    }
                    if (!capture_panel(cam_idx == 0u)) {
                        capture.camera_3d = orig_cam;
                        capture.has_camera_3d = orig_has_3d;
                        capture.mixer = nullptr;
                        renderer.shutdown();
                        orchestrator.unload_all(&ctx);
                        print_json_error("Failed to read back GPU frame");
                        return 1;
                    }
                }
                capture.camera_3d = orig_cam;
                capture.has_camera_3d = orig_has_3d;
            } else {
                if (!capture_panel(true)) {
                    capture.mixer = nullptr;
                    renderer.shutdown();
                    orchestrator.unload_all(&ctx);
                    print_json_error("Failed to read back GPU frame");
                    return 1;
                }
            }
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

    if (!som_json_path.empty()) {
        std::ofstream sf(som_json_path, std::ios::binary | std::ios::trunc);
        if (!sf) {
            renderer.shutdown();
            orchestrator.unload_all(&ctx);
            print_json_error("Failed to write Set-of-Mark JSON to: " + som_json_path);
            return 1;
        }
        sf << serialize_som_marks_json(last_som_marks);
    }

    const bool used_warp = renderer.stats().used_warp;
    const f32 gpu_frame_ms = renderer.last_gpu_frame_ms();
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
            capture.ui_mouse_buttons = snap_ui_mouse_buttons;
            capture.ui_prev_mouse_buttons = snap_ui_prev_mouse_buttons;
            capture.ui_active_slider_id = snap_ui_active_slider_id;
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
                capture.ui_prev_mouse_buttons = capture.ui_mouse_buttons;
                capture.ui_mouse_x = ctx.mouse_x * 640.0f / static_cast<f32>(width);
                capture.ui_mouse_y = ctx.mouse_y * 360.0f / static_cast<f32>(height);
                capture.ui_mouse_buttons = ctx.mouse_buttons;
                capture.ui_buttons_mask = ctx.buttons;
                if ((capture.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
                    capture.ui_active_slider_id = 0u;
                }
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
    if (som_overlay) {
        std::cout << ",\"som_marks_count\":" << last_som_marks.size();
        if (!som_json_path.empty()) {
            std::cout << ",\"som_json\":\"" << json_escape(som_json_path) << "\"";
        }
    }
    if (multi_cam) {
        std::cout << ",\"multi_cam\":true";
    }
    (void)profile;
    std::cout << ",\"profile_us\":{\"min\":" << format_double(prof.min_us)
              << ",\"avg\":" << format_double(prof.avg_us)
              << ",\"p99\":" << format_double(prof.p99_us) << "}"
              << ",\"gpu_frame_ms\":" << format_double(static_cast<double>(gpu_frame_ms));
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
    capture.window_info.framebuffer_w = 640u;
    capture.window_info.framebuffer_h = 360u;
    capture.window_info.render_alpha = 1.0f;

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
    capture.window_info.framebuffer_w = 640u;
    capture.window_info.framebuffer_h = 360u;
    capture.window_info.render_alpha = 1.0f;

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
              << ",\"meshes_3d\":" << (capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size())
              << ",\"billboards_3d\":" << capture.billboards_3d.size()
              << ",\"lights_2d\":" << capture.lights.size()
              << ",\"lights_3d\":" << capture.lights_3d.size()
              << ",\"texts\":" << capture.texts.size()
              << ",\"ui_rects\":" << capture.ui_rects.size()
              << "}"
              << ",\"entities\":" << serialize_entities_meta_json(capture)
              << ",\"memory_stats\":" << mem_json
              << ",\"controls\":[\"F1:stats\",\"F2:context-window\",\"F3:debug\",\"F12:screenshot\",\"M:mute\"]"
              << "}\n";

    orchestrator.unload_all(&ctx);
    return 0;
}


}  // namespace geai::agent
