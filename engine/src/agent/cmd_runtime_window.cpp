#include "agent/cmd_runtime_internal.hpp"
#include "agent/context_window.hpp"

#include "geai/audio_output.hpp"
#include "geai/ui.hpp"
#include "geai/window.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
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

#if defined(_WIN32)
namespace {

// ============================================================================
// Win32 DPI Awareness & Window State
// ============================================================================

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

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) {
        return {};
    }
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) {
        return std::wstring(s.begin(), s.end());
    }
    std::wstring out(static_cast<usize>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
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
    bool has_recenter_target = false;
    i32 recenter_x = 0;
    i32 recenter_y = 0;
    f32 raw_mouse_dx = 0.0f;
    f32 raw_mouse_dy = 0.0f;
    bool raw_mouse_received = false;
    f32 move_mouse_dx = 0.0f;
    f32 move_mouse_dy = 0.0f;
    u32 mouse_buttons = 0u;
    f32 mouse_wheel = 0.0f;
    uint8_t keys[256]{};
    uint8_t prev_keys[256]{};
    uint8_t pressed[256]{};
    wchar_t high_surrogate = 0;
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
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    auto* state = reinterpret_cast<WindowState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (!state) {
        return DefWindowProcW(hwnd, msg, wp, lp);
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
            if (state->has_recenter_target && nx == state->recenter_x && ny == state->recenter_y) {
                state->has_recenter_target = false;
            } else if (state->has_prev_mouse) {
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

        case WM_CAPTURECHANGED:
            if (reinterpret_cast<HWND>(lp) != hwnd) {
                state->mouse_buttons = 0u;
            }
            return 0;

        case WM_DPICHANGED: {
            if (const auto* suggested = reinterpret_cast<const RECT*>(lp)) {
                SetWindowPos(hwnd, nullptr,
                             suggested->left, suggested->top,
                             suggested->right - suggested->left,
                             suggested->bottom - suggested->top,
                             SWP_NOZORDER | SWP_NOACTIVATE);
            }
            return 0;
        }

        case WM_SYSCOMMAND:
            if ((wp & 0xFFF0u) == SC_KEYMENU) {
                return 0;
            }
            break;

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

        case WM_CHAR: {
            const wchar_t ch = static_cast<wchar_t>(wp & 0xFFFFu);
            if (ch >= 0xD800 && ch <= 0xDBFF) {
                state->high_surrogate = ch;
            } else if (ch >= 0xDC00 && ch <= 0xDFFF) {
                if (state->high_surrogate != 0 && state->text_len < 16u) {
                    const uint32_t hi = static_cast<uint32_t>(state->high_surrogate - 0xD800);
                    const uint32_t lo = static_cast<uint32_t>(ch - 0xDC00);
                    state->text_utf32[state->text_len++] = 0x10000u + ((hi << 10u) | lo);
                }
                state->high_surrogate = 0;
            } else {
                state->high_surrogate = 0;
                if (ch > 0 && state->text_len < 16u) {
                    state->text_utf32[state->text_len++] = static_cast<uint32_t>(ch);
                }
            }
            return 0;
        }

        case WM_KILLFOCUS:
            state->mouse_buttons = 0u;
            state->mouse_wheel = 0.0f;
            std::memset(state->keys, 0, sizeof(state->keys));
            std::memset(state->pressed, 0, sizeof(state->pressed));
            state->high_surrogate = 0;
            state->raw_mouse_dx = 0.0f;
            state->raw_mouse_dy = 0.0f;
            state->raw_mouse_received = false;
            state->move_mouse_dx = 0.0f;
            state->move_mouse_dy = 0.0f;
            state->has_prev_mouse = false;
            state->has_recenter_target = false;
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
            if (!is_repeat) {
                state->pressed[vk] = 1u;
            }
            if (msg == WM_SYSKEYDOWN) {
                if (wp == VK_RETURN && !is_repeat && (lp & (1LL << 29)) != 0) {
                    state->alt_enter_pressed = true;
                    return 0;
                }
                break;  // Allow DefWindowProcW to handle Alt+F4 and system menus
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
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// ============================================================================
// XInput Gamepad & Win32 Input Polling
// ============================================================================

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
            lib_ = LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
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

// ============================================================================
// Live Window Sub-Helpers (Hot Reload, Input Population, Stats Overlay, JSON)
// ============================================================================

void poll_hot_reload(geai::module::MultiModuleOrchestrator& orchestrator,
                     GeaiHostContext& ctx,
                     geai::gpu::Dx11Renderer& renderer,
                     FrameCaptureBuffer& capture,
                     ModuleHotReloadState& reload_state,
                     u32& total_reloads) {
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

    if (!reload_state.shader_path.empty()) {
        std::error_code ec;
        const auto cur_mtime = fs::last_write_time(reload_state.shader_path, ec);
        if (!ec && cur_mtime != reload_state.shader_mtime) {
            reload_state.shader_mtime = cur_mtime;
            std::string new_src;
            std::string io_err;
            if (read_text_file(reload_state.shader_path, new_src, io_err)) {
                std::string compile_err;
                if (renderer.compile_custom_post_shader(new_src, compile_err)) {
                    reload_state.shader_source = std::move(new_src);
                    std::cerr << "[geai_agent] Hot-reloaded shader: " << reload_state.shader_path << '\n';
                } else {
                    std::cerr << "[geai_agent] Shader reload failed: " << compile_err << '\n';
                }
            }
        }
    }

    if (!reload_state.style_file_path.empty()) {
        std::error_code ec;
        const auto cur_mtime = fs::last_write_time(reload_state.style_file_path, ec);
        if (!ec && cur_mtime != reload_state.style_mtime) {
            reload_state.style_mtime = cur_mtime;
            geai::style::StyleProfile reloaded_style{};
            std::string s_err;
            if (load_style_arg(reload_state.style_file_path, reloaded_style, s_err)) {
                reload_state.loaded_style = std::move(reloaded_style);
                apply_style_profile_to_capture(reload_state.loaded_style, capture);
                std::cerr << "[geai_agent] Hot-reloaded style: " << reload_state.style_file_path << '\n';
            } else {
                std::cerr << "[geai_agent] Style reload failed: " << s_err << '\n';
            }
        }
    }

    if (!reload_state.input_map_path.empty()) {
        std::error_code ec;
        const auto cur_mtime = fs::last_write_time(reload_state.input_map_path, ec);
        if (!ec && cur_mtime != reload_state.input_map_mtime) {
            reload_state.input_map_mtime = cur_mtime;
            if (host_load_input_map(capture, reload_state.input_map_path) == 0) {
                std::cerr << "[geai_agent] Hot-reloaded input_map: " << reload_state.input_map_path << '\n';
            } else {
                std::cerr << "[geai_agent] Input map reload failed: " << reload_state.input_map_path << '\n';
            }
        }
    }
}

void populate_window_tick_input(HWND hwnd,
                                WindowState& win_state,
                                FullXInputPoller& gamepad,
                                GeaiHostContext& ctx,
                                FrameCaptureBuffer& capture,
                                u32 cur_w,
                                u32 cur_h,
                                bool show_context_window,
                                bool is_fullscreen,
                                bool cursor_locked,
                                f32 render_alpha,
                                u64 total_ticks,
                                f32 dt) {
    const f32 nx = (static_cast<f32>(win_state.mouse_x) / static_cast<f32>(cur_w)) - 0.5f;
    const f32 ny = 0.5f - (static_cast<f32>(win_state.mouse_y) / static_cast<f32>(cur_h));

    bool mouse_over_context = false;
    if (show_context_window && !cursor_locked) {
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
        const uint8_t latch_p = is_fg ? win_state.pressed[k] : 0u;
        inp.keys[k] = cur_k;
        inp.keys_pressed[k] = ((cur_k != 0u && win_state.prev_keys[k] == 0u) || latch_p != 0u) ? 1u : 0u;
        win_state.prev_keys[k] = cur_k;
        win_state.pressed[k] = 0u;
    }
    const f32 dx = win_state.raw_mouse_received ? win_state.raw_mouse_dx : win_state.move_mouse_dx;
    const f32 dy = win_state.raw_mouse_received ? win_state.raw_mouse_dy : win_state.move_mouse_dy;
    const bool use_fallback_recenter = cursor_locked && is_fg && !win_state.raw_mouse_received;
    inp.mouse_dx = (is_fg && !mouse_over_context) ? dx : 0.0f;
    inp.mouse_dy = (is_fg && !mouse_over_context) ? dy : 0.0f;
    win_state.raw_mouse_dx = 0.0f;
    win_state.raw_mouse_dy = 0.0f;
    win_state.raw_mouse_received = false;
    win_state.move_mouse_dx = 0.0f;
    win_state.move_mouse_dy = 0.0f;
    if (use_fallback_recenter) {
        RECT cr{};
        if (GetClientRect(hwnd, &cr)) {
            const i32 cx = (cr.left + cr.right) / 2;
            const i32 cy = (cr.top + cr.bottom) / 2;
            POINT center{cx, cy};
            ClientToScreen(hwnd, &center);
            win_state.recenter_x = cx;
            win_state.recenter_y = cy;
            win_state.has_recenter_target = true;
            win_state.prev_mouse_x = cx;
            win_state.prev_mouse_y = cy;
            win_state.has_prev_mouse = true;
            SetCursorPos(center.x, center.y);
        }
    }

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
    capture.window_info.render_alpha = render_alpha;

    ctx.prev_buttons = ctx.buttons;
    ctx.buttons = buttons;
    ctx.mouse_buttons = (is_fg && !mouse_over_context) ? win_state.mouse_buttons : 0u;
    ctx.mouse_wheel = (is_fg && !mouse_over_context) ? win_state.mouse_wheel : 0.0f;
    win_state.mouse_wheel = 0.0f;
    ctx.mouse_x = static_cast<f32>(win_state.mouse_x);
    ctx.mouse_y = static_cast<f32>(win_state.mouse_y);
    ctx.mouse_world_x = capture.camera.center_x + nx * capture.camera.view_width;
    ctx.mouse_world_y = capture.camera.center_y + ny * capture.camera.view_height;
    ctx.tick = total_ticks;
    ctx.dt = dt;
    capture.current_tick = static_cast<u32>(total_ticks);
    capture.clear_frame();
    clear_host_error(&capture);
    capture.ui_prev_mouse_buttons = capture.ui_mouse_buttons;
    capture.ui_mouse_x = ctx.mouse_x * 640.0f / static_cast<f32>(cur_w);
    capture.ui_mouse_y = ctx.mouse_y * 360.0f / static_cast<f32>(cur_h);
    capture.ui_mouse_buttons = ctx.mouse_buttons;
    capture.ui_buttons_mask = ctx.buttons;
    if ((capture.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
        capture.ui_active_slider_id = 0u;
    }
}

void draw_stats_overlay(geai::gpu::Dx11Renderer& renderer,
                        const FrameCaptureBuffer& capture,
                        double fps_smooth,
                        double last_tick_ms,
                        u32 total_reloads,
                        bool audio_opened,
                        bool audio_muted,
                        f32 master_volume) {
    renderer.draw_ui_rect_screen(8.0f, 8.0f, 420.0f, 62.0f, 0.04f, 0.06f, 0.11f, 0.82f);
    char line1[128];
    std::snprintf(line1, sizeof(line1),
                  "FPS: %.1f | TICK: %.2fms | GPU: %.2fms",
                  fps_smooth, last_tick_ms, static_cast<double>(renderer.last_gpu_frame_ms()));
    char line2[128];
    std::snprintf(line2, sizeof(line2),
                  "QUADS:%u MESH3D:%u LIGHTS:%u RELOADS:%u",
                  static_cast<unsigned>(capture.quads.size() + capture.billboards_3d.size()),
                  static_cast<unsigned>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() +
                                        capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size()),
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

void print_window_result_json(const ModuleRunOptions& opts,
                              u32 systems_scheduled,
                              u64 total_ticks,
                              u32 total_reloads,
                              const FrameCaptureBuffer& capture,
                              u64 state_hash,
                              bool used_warp,
                              bool window_ok) {
    std::cout << "{\"ok\":" << (window_ok ? "true" : "false")
              << ",\"modules\":[";
    for (usize i = 0; i < opts.dll_paths.size(); ++i) {
        if (i > 0) std::cout << ',';
        std::cout << '"' << json_escape(opts.dll_paths[i]) << '"';
    }
    std::cout << "]"
              << ",\"systems_scheduled\":" << systems_scheduled
              << ",\"ticks\":" << total_ticks
              << ",\"reloads\":" << total_reloads
              << ",\"sfx_events\":" << capture.sfx_events
              << ",\"anomalies\":" << capture.anomalies;
    if (!capture.anomaly_log.empty()) {
        std::cout << ",\"anomaly_details\":[";
        for (usize i = 0u; i < capture.anomaly_log.size(); ++i) {
            if (i > 0u) std::cout << ',';
            const auto& ae = capture.anomaly_log[i];
            std::cout << "{\"tick\":" << ae.tick
                      << ",\"callback\":\"" << json_escape(ae.callback) << "\""
                      << ",\"reason\":\"" << json_escape(ae.reason) << "\"}";
        }
        std::cout << "]";
    }
    std::cout << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
              << ",\"used_warp\":" << (used_warp ? "true" : "false")
              << ",\"window\":true"
              << "}\n";
}

}  // namespace
#endif  // defined(_WIN32)

// ============================================================================
// Interactive Window Mode Entry Point (module-run --window)
// ============================================================================

int run_module_window(const ModuleRunOptions& opts,
                      geai::module::MultiModuleOrchestrator& orchestrator,
                      GeaiHostContext& ctx,
                      FrameCaptureBuffer& capture,
                      ModuleHotReloadState& reload_state,
                      u32 systems_scheduled) {
#if defined(_WIN32)
    enable_dpi_awareness();

    struct ScopedHighResTimer {
        using TimePeriodFn = UINT(WINAPI*)(UINT);
        HMODULE winmm = nullptr;
        TimePeriodFn end_fn = nullptr;
        ScopedHighResTimer() noexcept {
            winmm = LoadLibraryExA("winmm.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (winmm) {
                auto begin_fn = reinterpret_cast<TimePeriodFn>(
                    reinterpret_cast<void*>(GetProcAddress(winmm, "timeBeginPeriod")));
                end_fn = reinterpret_cast<TimePeriodFn>(
                    reinterpret_cast<void*>(GetProcAddress(winmm, "timeEndPeriod")));
                if (begin_fn && end_fn) {
                    (void)begin_fn(1u);
                } else {
                    end_fn = nullptr;
                }
            }
        }
        ~ScopedHighResTimer() {
            if (end_fn) {
                (void)end_fn(1u);
            }
            if (winmm) {
                FreeLibrary(winmm);
            }
        }
        ScopedHighResTimer(const ScopedHighResTimer&) = delete;
        ScopedHighResTimer& operator=(const ScopedHighResTimer&) = delete;
    } high_res_timer;

    const wchar_t* kClassName = L"GeaiAgentWindowClassV10";
    HINSTANCE hinst = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.lpfnWndProc = &agent_wnd_proc;
    wc.hInstance = hinst;
    wc.lpszClassName = kClassName;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));  // IDC_ARROW
    RegisterClassW(&wc);

    RECT rect{0, 0, static_cast<LONG>(opts.width), static_cast<LONG>(opts.height)};
    AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);

    WindowState win_state{};
    win_state.client_w = opts.width;
    win_state.client_h = opts.height;

    const std::wstring title = utf8_to_wide("geai_agent v10.0.1 - " + opts.dll_paths.front());
    HWND hwnd = CreateWindowExW(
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
        UnregisterClassW(kClassName, hinst);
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
    LONG_PTR saved_window_style = GetWindowLongPtrW(hwnd, GWL_STYLE);
    WINDOWPLACEMENT saved_placement{sizeof(WINDOWPLACEMENT)};
    GetWindowPlacement(hwnd, &saved_placement);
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
            saved_window_style = GetWindowLongPtrW(hwnd, GWL_STYLE);
            saved_placement.length = sizeof(WINDOWPLACEMENT);
            GetWindowPlacement(hwnd, &saved_placement);
            HMONITOR mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            MONITORINFO mi{};
            mi.cbSize = sizeof(mi);
            if (GetMonitorInfoW(mon, &mi)) {
                const LONG_PTR fs_style =
                    (saved_window_style & ~static_cast<LONG_PTR>(WS_OVERLAPPEDWINDOW)) | WS_POPUP | WS_VISIBLE;
                SetWindowLongPtrW(hwnd, GWL_STYLE, fs_style);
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
            SetWindowLongPtrW(hwnd, GWL_STYLE, saved_window_style);
            SetWindowPlacement(hwnd, &saved_placement);
            SetWindowPos(hwnd,
                         nullptr,
                         0, 0, 0, 0,
                         SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
            is_fullscreen = false;
        }
        if (cursor_locked) {
            apply_cursor_lock(true);
        }
    };

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = opts.width;
    cfg.height = opts.height;
    cfg.headless = false;
    cfg.native_hwnd = hwnd;
    cfg.prefer_warp = false;
    std::string err;
    if (!renderer.init(cfg, err)) {
        DestroyWindow(hwnd);
        UnregisterClassW(kClassName, hinst);
        orchestrator.unload_all(&ctx);
        print_json_error(err);
        return 1;
    }
    renderer.set_debug_view_mode(opts.debug_view_mode);

    if (!reload_state.shader_source.empty()) {
        std::string shader_err;
        if (!renderer.compile_custom_post_shader(reload_state.shader_source, shader_err)) {
            renderer.shutdown();
            DestroyWindow(hwnd);
            UnregisterClassW(kClassName, hinst);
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
    if (!opts.record_inputs_path.empty()) {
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
    bool debug = opts.debug;
    bool show_stats = false;
    bool show_context_window = opts.context_window;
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
            const std::wstring wtitle = utf8_to_wide(capture.req_window_title);
            SetWindowTextW(hwnd, wtitle.c_str());
        }
        if (capture.req_quit) {
            running = false;
        }
    };

    // Apply any window control requests emitted during module init_all.
    apply_host_window_requests();

    while (running && !win_state.should_close) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) {
                running = false;
            }
        }

        // Process window/focus/hotkey events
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

        // Fixed-timestep simulation loop (60 Hz), capped to prevent spiral of death
        constexpr u32 kMaxTicksPerFrame = 2u;
        u32 ticks_this_frame = 0u;
        bool should_render = false;
        while (accumulator >= kDt && ticks_this_frame < kMaxTicksPerFrame) {
            accumulator -= kDt;
            ++ticks_this_frame;
            should_render = true;

            if (paused && !step_once) {
                continue;
            }
            const bool stepping_while_paused = paused && step_once;
            if (stepping_while_paused) {
                step_once = false;
            }

            if (total_ticks > 0u && (total_ticks % 30u) == 0u) {
                poll_hot_reload(orchestrator, ctx, renderer, capture, reload_state, total_reloads);
            }

            const u32 cur_w = win_state.client_w > 0u ? win_state.client_w : opts.width;
            const u32 cur_h = win_state.client_h > 0u ? win_state.client_h : opts.height;
            const f32 render_alpha = static_cast<f32>(std::clamp(accumulator / kDt, 0.0, 1.0));

            populate_window_tick_input(
                hwnd, win_state, gamepad, ctx, capture,
                cur_w, cur_h, show_context_window, is_fullscreen, cursor_locked,
                render_alpha, total_ticks, static_cast<f32>(kDt));

            if (!opts.record_inputs_path.empty()) {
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
        if (ticks_this_frame >= kMaxTicksPerFrame) {
            accumulator = std::min(accumulator, kDt * static_cast<double>(kMaxTicksPerFrame));
        }

        // Frame rendering & overlays
        if (should_render && running) {
            render_captured_frame(
                renderer,
                capture,
                mesh_cache,
                debug,
                static_cast<f32>(sim_time),
                false,
                !bloom_user_override,
                opts.som_overlay,
                nullptr);

            if (!bloom_user_override) {
                bloom_enabled = renderer.post_process().enable_bloom;
            }

            if (show_stats) {
                draw_stats_overlay(renderer, capture, fps_smooth, last_tick_ms,
                                   total_reloads, audio_opened, audio_muted, master_volume);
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
                cwp.meshes_3d = static_cast<u32>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() +
                                                 capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size());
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
                    poll_hot_reload(orchestrator, ctx, renderer, capture, reload_state, total_reloads);
                }
                if (act.screenshot) {
                    take_screenshot = true;
                }
                if (act.bloom_toggled) {
                    bloom_user_override = true;
                    capture.has_bloom_user_override = true;
                    capture.bloom_user_value = bloom_enabled;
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
    if (!opts.record_inputs_path.empty()) {
        std::string rec_err;
        if (!write_input_records(opts.record_inputs_path, recorded_inputs, rec_err)) {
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
    UnregisterClassW(kClassName, hinst);
    orchestrator.unload_all(&ctx);

    const bool window_ok = (tick_error == 0) && record_ok;
    print_window_result_json(opts, systems_scheduled, total_ticks, total_reloads,
                             capture, state_hash, used_warp, window_ok);
    return window_ok ? 0 : 1;
#else
    (void)opts;
    (void)reload_state;
    (void)systems_scheduled;
    orchestrator.unload_all(&ctx);
    print_json_error("--window mode is only supported on Windows");
    return 1;
#endif
}

}  // namespace geai::agent
